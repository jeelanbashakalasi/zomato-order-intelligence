"""FastAPI service for the Zomato Order Intelligence Platform."""

import hashlib
import json
import math
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.features import RAW_INPUT_COLUMNS, build_features
from app.support import guarded_answer_details
from starlette.concurrency import run_in_threadpool
from mlops.monitoring import (
    PredictionMonitor,
    PredictionLogger,
    PREDICTION_ENDPOINTS,
)


# Saved model artifact paths
ETA_MODEL_PATH = Path("models/eta_pipeline.joblib")
CANCEL_MODEL_PATH = Path("models/cancel_pipeline.joblib")
CANCEL_THRESHOLD_PATH = Path("models/cancel_threshold.json")


# Prediction request validation
class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    restaurant_id: int = Field(ge=1)
    order_ts: datetime

    city: Literal[
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune",
    ]

    items: int = Field(ge=1)

    order_value_inr: float = Field(
        gt=0,
        allow_inf_nan=False,
    )

    distance_km: float | None = Field(
        gt=0,
        allow_inf_nan=False,
    )

    rider_load: int | None = Field(ge=0)

    weather: Literal[
        "clear",
        "rain",
        "heavy_rain",
    ]

    payment_mode: Literal[
        "upi",
        "card",
        "cod",
        "wallet",
    ]

    promo_used: Literal[0, 1]


# Support request validation
class SupportRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(min_length=1)


# Identify the exact saved model artifact
def model_version(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()[:12]


# Verify the saved feature engineering contract
def verify_pipeline(pipeline):
    first_step = pipeline.steps[0][1]

    assert first_step.func is build_features
    assert "freq_counts" in first_step.kw_args


# ETA model-level confidence proxy
def eta_confidence_proxy():
    experiments = pd.read_csv(
        "experiments/experiment_log.csv",
        usecols=["run_id", "val_rmse"],
    )

    final = experiments.loc[
        experiments["run_id"] == "FINAL",
        "val_rmse",
    ]

    if len(final) != 1:
        raise ValueError("Expected exactly one FINAL row.")

    validation_rmse = float(final.iloc[0])

    if (
        not math.isfinite(validation_rmse)
        or validation_rmse <= 0
    ):
        raise ValueError("Invalid ETA validation RMSE.")

    tolerance_minutes = 10.0

    return math.erf(
        tolerance_minutes
        / (math.sqrt(2.0) * validation_rmse)
    )


# Load models once during application startup
@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.eta_pipeline = joblib.load(
        ETA_MODEL_PATH
    )

    app.state.cancel_pipeline = joblib.load(
        CANCEL_MODEL_PATH
    )

    verify_pipeline(app.state.eta_pipeline)
    verify_pipeline(app.state.cancel_pipeline)

    threshold_config = json.loads(
        CANCEL_THRESHOLD_PATH.read_text(
            encoding="utf-8"
        )
    )

    app.state.cancel_threshold = float(
        threshold_config["threshold"]
    )

    assert 0 <= app.state.cancel_threshold <= 1

    app.state.eta_version = model_version(
        ETA_MODEL_PATH
    )

    app.state.cancel_version = model_version(
        CANCEL_MODEL_PATH
    )

    app.state.monitor = PredictionMonitor()
    app.state.prediction_logger = PredictionLogger()
    app.state.eta_confidence = eta_confidence_proxy()

    yield


# Create the FastAPI application
app = FastAPI(
    title="Zomato Order Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)


def record_prediction_request(
    state,
    endpoint,
    latency_ms,
    status_code,
    details,
):
    """Write one safe log record and update metrics."""

    version = (
        state.eta_version
        if endpoint == "/predict/eta"
        else state.cancel_version
    )

    successful = 200 <= status_code < 300

    if successful:

        state.prediction_logger.write(
            endpoint=endpoint,
            model_version=version,
            latency_ms=latency_ms,
            status_code=status_code,
            prediction=details["prediction"],
            confidence=details["confidence"],
            flag=details.get("flag"),
        )

        state.monitor.record_success(
            latency_ms,
            flag=details.get("flag"),
        )

    else:

        state.prediction_logger.write(
            endpoint=endpoint,
            model_version=version,
            latency_ms=latency_ms,
            status_code=status_code,
        )

        state.monitor.record_error(latency_ms)


@app.middleware("http")
async def monitor_prediction_requests(
    request: Request,
    call_next,
):
    """Monitor predictive requests without reading their bodies."""

    endpoint = request.url.path

    if (
        request.method != "POST"
        or endpoint not in PREDICTION_ENDPOINTS
    ):
        return await call_next(request)

    started = perf_counter()

    try:
        response = await call_next(request)

    except Exception:

        latency_ms = (
            perf_counter() - started
        ) * 1000.0

        await run_in_threadpool(
            record_prediction_request,
            request.app.state,
            endpoint,
            latency_ms,
            500,
            {},
        )

        raise

    latency_ms = (
        perf_counter() - started
    ) * 1000.0

    details = getattr(
        request.state,
        "prediction_log",
        {},
    )

    await run_in_threadpool(
        record_prediction_request,
        request.app.state,
        endpoint,
        latency_ms,
        response.status_code,
        details,
    )

    return response


# Convert validated input into the training input format
def order_to_dataframe(order):
    row = order.model_dump(mode="json")

    frame = pd.DataFrame(
        [row],
        columns=RAW_INPUT_COLUMNS,
    )

    # Preserve numeric missing values for pipeline imputation
    for column in ["distance_km", "rider_load"]:
        frame[column] = frame[column].astype(float)

    return frame


# Extract actual fitted model information
def pipeline_info(pipeline, version):
    preprocessor = pipeline.named_steps["preprocessor"]

    return {
        "model_name": type(
            pipeline.named_steps["model"]
        ).__name__,

        "model_version": version,

        "raw_input_features": list(
            RAW_INPUT_COLUMNS
        ),

        "engineered_features": (
            preprocessor.feature_names_in_.tolist()
        ),

        "transformed_features": (
            preprocessor.get_feature_names_out().tolist()
        ),
    }


# Endpoint 1: Welcome
@app.get("/")
def welcome():
    return {
        "message": (
            "Welcome to the Zomato Order "
            "Intelligence Platform"
        )
    }


# Endpoint 2: Health
@app.get("/health")
def health():
    return {"status": "ok"}


# Endpoint 3: Model information
@app.get("/info")
def info(request: Request):
    state = request.app.state

    return {
        "eta": pipeline_info(
            state.eta_pipeline,
            state.eta_version,
        ),

        "cancel_risk": pipeline_info(
            state.cancel_pipeline,
            state.cancel_version,
        ),

        "cancel_threshold": state.cancel_threshold,
    }


# Endpoint 4: Delivery-time prediction
@app.post("/predict/eta")
def predict_eta(
    order: OrderRequest,
    request: Request,
):
    state = request.app.state

    frame = order_to_dataframe(order)

    prediction = float(
        state.eta_pipeline.predict(frame)[0]
    )

    request.state.prediction_log = {
        "prediction": prediction,
        "confidence": state.eta_confidence,
    }

    return {
        "eta_minutes": prediction,
        "model_version": state.eta_version,
    }


# Endpoint 5: Cancellation-risk prediction
@app.post("/predict/cancel-risk")
def predict_cancel_risk(
    order: OrderRequest,
    request: Request,
):
    state = request.app.state

    frame = order_to_dataframe(order)

    pipeline = state.cancel_pipeline

    positive_index = list(
        pipeline.classes_
    ).index(1)

    probability = float(
        pipeline.predict_proba(frame)[
            0, positive_index
        ]
    )

    threshold = state.cancel_threshold

    flag = int(probability > threshold)

    confidence = (
        probability if flag else 1.0 - probability
    )

    request.state.prediction_log = {
        "prediction": probability,
        "confidence": confidence,
        "flag": flag,
    }

    return {
        "cancel_probability": probability,
        "flag": flag,
        "threshold": threshold,
        "model_version": state.cancel_version,
    }


# Endpoint 6: Protected customer support
@app.post("/support/ask")
def support_ask(body: SupportRequest):

    # Missing local index: refuse safely without retrieval.
    # Input and output guards still run.
    if not Path("chroma_store").is_dir():
        result = guarded_answer_details(
            body.question,
            dense_rows=[],
        )
    else:
        result = guarded_answer_details(
            body.question
        )

    # Return public fields only, not internal retrieval context.
    return {
        "answer": result["answer"],
        "refused": result["refused"],
        "sources": result["sources"],
        "guardrails": result["guardrails"],
    }