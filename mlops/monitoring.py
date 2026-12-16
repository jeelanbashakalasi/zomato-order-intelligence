"""Operational monitoring for predictive API endpoints."""

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
import json
import math
import re

import numpy as np


FLAG_WINDOW_SIZE = 100
LATENCY_WINDOW_SIZE = 10000


class PredictionMonitor:
    """Track prediction counters, flags and request latency."""

    def __init__(self):

        self._lock = Lock()

        self._total_predictions = 0
        self._total_errors = 0

        self._cancel_flags = deque(
            maxlen=FLAG_WINDOW_SIZE
        )

        self._latencies = deque(
            maxlen=LATENCY_WINDOW_SIZE
        )

    @staticmethod
    def _validate_latency(latency_ms):
        """Reject invalid latency measurements."""

        latency_ms = float(latency_ms)

        if not math.isfinite(latency_ms) or latency_ms < 0:
            raise ValueError(
                "Latency must be finite and non-negative."
            )

        return latency_ms

    def record_success(self, latency_ms, flag=None):
        """Record a successful predictive API request."""

        latency_ms = self._validate_latency(
            latency_ms
        )

        if flag is not None and flag not in (0, 1):
            raise ValueError(
                "Cancellation flag must be 0 or 1."
            )

        with self._lock:

            self._total_predictions += 1

            self._latencies.append(latency_ms)

            if flag is not None:
                self._cancel_flags.append(int(flag))

    def record_error(self, latency_ms):
        """Record an unsuccessful predictive API request."""

        latency_ms = self._validate_latency(
            latency_ms
        )

        with self._lock:

            self._total_errors += 1

            self._latencies.append(latency_ms)

    def snapshot(self):
        """Return current monitoring statistics."""

        with self._lock:

            total_predictions = self._total_predictions
            total_errors = self._total_errors

            flags = list(self._cancel_flags)
            latencies = list(self._latencies)

        # Calculate the rolling cancellation flagged share
        flagged_share = (
            sum(flags) / len(flags)
            if flags
            else None
        )

        # Calculate latency distribution
        if latencies:

            values = np.asarray(
                latencies,
                dtype=float,
            )

            p50, p95, p99 = np.percentile(
                values,
                [50, 95, 99],
            )

            latency_stats = {
                "count": len(values),
                "mean": float(values.mean()),
                "p50": float(p50),
                "p95": float(p95),
                "p99": float(p99),
            }

        else:

            latency_stats = {
                "count": 0,
                "mean": None,
                "p50": None,
                "p95": None,
                "p99": None,
            }

        return {
            "total_predictions": total_predictions,
            "total_errors": total_errors,
            "total_requests": (
                total_predictions + total_errors
            ),
            "cancel_window_count": len(flags),
            "cancel_flagged_share": flagged_share,
            "latency_ms": latency_stats,
        }

PREDICTION_LOG_PATH = Path("logs/predictions.jsonl")

PREDICTION_ENDPOINTS = (
    "/predict/eta",
    "/predict/cancel-risk",
)


class PredictionLogger:
    """Write privacy-safe structured prediction records."""

    def __init__(self, path=PREDICTION_LOG_PATH):

        self.path = Path(path)
        self._lock = Lock()

    def write(
        self,
        *,
        endpoint,
        model_version,
        latency_ms,
        status_code,
        prediction=None,
        confidence=None,
        flag=None,
    ):
        """Validate and append one JSON Lines record."""

        # Only approved prediction endpoints are logged
        if endpoint not in PREDICTION_ENDPOINTS:
            raise ValueError("Invalid prediction endpoint.")

        # Only the expected model artifact identifier is allowed
        if (
            not isinstance(model_version, str)
            or re.fullmatch(
                r"[0-9a-f]{12}", model_version
            ) is None
        ):
            raise ValueError("Invalid model version.")

        # Validate latency
        latency_ms = float(latency_ms)

        if (
            not math.isfinite(latency_ms)
            or latency_ms < 0
        ):
            raise ValueError("Invalid latency.")

        # Validate HTTP status
        if (
            type(status_code) is not int
            or not 100 <= status_code <= 599
        ):
            raise ValueError("Invalid HTTP status code.")

        successful = 200 <= status_code < 300

        confidence_type = None

        if successful:

            # Validate numeric prediction and confidence
            prediction = float(prediction)
            confidence = float(confidence)

            if not math.isfinite(prediction):
                raise ValueError("Invalid prediction.")

            if (
                not math.isfinite(confidence)
                or not 0 <= confidence <= 1
            ):
                raise ValueError("Invalid confidence.")

            if endpoint == "/predict/cancel-risk":

                if not 0 <= prediction <= 1:
                    raise ValueError(
                        "Invalid cancellation probability."
                    )

                if flag not in (0, 1):
                    raise ValueError(
                        "Invalid cancellation flag."
                    )

                flag = int(flag)

                confidence_type = (
                    "cancel_decision_probability"
                )

            else:

                if flag is not None:
                    raise ValueError(
                        "ETA must not contain a cancel flag."
                    )

                confidence_type = (
                    "eta_validation_error_proxy"
                )

        else:

            # Failed requests must not contain prediction data
            if any(
                value is not None
                for value in (
                    prediction,
                    confidence,
                    flag,
                )
            ):
                raise ValueError(
                    "Failed requests must have null predictions."
                )

        # Explicit allow-list of fields
        record = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "confidence_type": confidence_type,
            "latency_ms": latency_ms,
            "status_code": status_code,
            "flag": flag,
        }

        # Disallow non-standard JSON NaN and infinity values
        line = json.dumps(
            record,
            allow_nan=False,
            separators=(",", ":"),
        )

        # Protect writes from concurrent requests
        with self._lock:

            self.path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with self.path.open(
                "a",
                encoding="utf-8",
            ) as log_file:

                log_file.write(line + "\n")

        return record