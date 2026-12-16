"""Run 200 simulated API predictions and verify monitoring."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from fastapi.testclient import TestClient

from app.main import app
from src.features import RAW_INPUT_COLUMNS


RANDOM_SEED = 42
ETA_REQUESTS = 80
CANCEL_REQUESTS = 120
TOTAL_REQUESTS = ETA_REQUESTS + CANCEL_REQUESTS

LOG_PATH = Path("logs/predictions.jsonl")


def main():

    print("=== E4 API MONITORING SIMULATION ===")

    # Select complete test orders reproducibly
    test = pd.read_csv("data/test.csv")

    eligible = test.dropna(
        subset=RAW_INPUT_COLUMNS
    )

    selected = eligible.sample(
        n=CANCEL_REQUESTS,
        random_state=RANDOM_SEED,
        replace=False,
    )

    payloads = selected[
        RAW_INPUT_COLUMNS
    ].to_dict(orient="records")

    print("Random seed:", RANDOM_SEED)
    print("Selected test orders:", len(payloads))
    print("Planned ETA requests:", ETA_REQUESTS)
    print("Planned cancellation requests:", CANCEL_REQUESTS)
    print("Planned total requests:", TOTAL_REQUESTS)

    # Preserve existing runtime log evidence
    before = (
        LOG_PATH.read_bytes()
        if LOG_PATH.exists()
        else b""
    )

    responses = []
    cancel_flags = []

    with TestClient(app) as client:

        initial = app.state.monitor.snapshot()

        assert initial["total_requests"] == 0

        print("\nInitial monitoring state: PASS")

        for index, payload in enumerate(payloads):

            # Send 80 ETA prediction requests
            if index < ETA_REQUESTS:

                response = client.post(
                    "/predict/eta",
                    json=payload,
                )

                assert response.status_code == 200

                result = response.json()

                assert math.isfinite(
                    result["eta_minutes"]
                )

                assert result["eta_minutes"] > 0

                responses.append(
                    ("/predict/eta", result)
                )

            # Send 120 cancellation requests
            response = client.post(
                "/predict/cancel-risk",
                json=payload,
            )

            assert response.status_code == 200

            result = response.json()

            probability = result["cancel_probability"]
            flag = result["flag"]

            assert 0 <= probability <= 1
            assert flag in (0, 1)

            assert flag == int(
                probability > result["threshold"]
            )

            cancel_flags.append(flag)

            responses.append(
                ("/predict/cancel-risk", result)
            )

            if (index + 1) % 20 == 0:
                print(
                    "Requests completed:",
                    len(responses),
                    "/",
                    TOTAL_REQUESTS,
                )

        snapshot = app.state.monitor.snapshot()

        eta_confidence = app.state.eta_confidence

    # Verify actual monitoring counters
    assert len(responses) == TOTAL_REQUESTS
    assert len(cancel_flags) == CANCEL_REQUESTS

    assert (
        snapshot["total_predictions"]
        == TOTAL_REQUESTS
    )

    assert snapshot["total_errors"] == 0

    assert (
        snapshot["total_requests"]
        == TOTAL_REQUESTS
    )

    assert snapshot["cancel_window_count"] == 100

    expected_share = sum(
        cancel_flags[-100:]
    ) / 100

    assert math.isclose(
        snapshot["cancel_flagged_share"],
        expected_share,
    )

    print("\nAll 200 HTTP requests succeeded: PASS")
    print("Prediction and error counters: PASS")
    print("Last-100 cancellation gauge: PASS")

    # Verify only the records appended by this run
    after = LOG_PATH.read_bytes()

    assert after.startswith(before)

    lines = after[len(before):].decode(
        "utf-8"
    ).splitlines()

    assert len(lines) == TOTAL_REQUESTS

    records = [
        json.loads(line)
        for line in lines
    ]

    expected_keys = {
        "timestamp",
        "model_version",
        "endpoint",
        "prediction",
        "confidence",
        "confidence_type",
        "latency_ms",
        "status_code",
        "flag",
    }

    eta_count = 0
    cancel_count = 0

    # Compare every log against its actual API response
    for record, (endpoint, result) in zip(
        records,
        responses,
    ):

        assert set(record) == expected_keys
        assert record["endpoint"] == endpoint
        assert record["status_code"] == 200

        assert (
            record["model_version"]
            == result["model_version"]
        )

        assert 0 <= record["confidence"] <= 1

        assert math.isfinite(
            record["latency_ms"]
        )

        assert record["latency_ms"] >= 0

        if endpoint == "/predict/eta":

            eta_count += 1

            assert (
                record["prediction"]
                == result["eta_minutes"]
            )

            assert (
                record["confidence"]
                == eta_confidence
            )

            assert record["flag"] is None

            assert record["confidence_type"] == (
                "eta_validation_error_proxy"
            )

        else:

            cancel_count += 1

            probability = result["cancel_probability"]
            flag = result["flag"]

            assert record["prediction"] == probability
            assert record["flag"] == flag

            confidence = (
                probability if flag else 1 - probability
            )

            assert math.isclose(
                record["confidence"],
                confidence,
            )

            assert record["confidence_type"] == (
                "cancel_decision_probability"
            )

    assert eta_count == ETA_REQUESTS
    assert cancel_count == CANCEL_REQUESTS

    print("Exactly 200 new JSON log records: PASS")
    print("Previous log records preserved: PASS")
    print("Log field allow-list: PASS")
    print("API and log prediction agreement: PASS")
    print("Logged confidence values: PASS")
    print("Endpoint request counts: PASS")

    # Independently verify latency from the new logs
    logged_latencies = np.asarray(
        [
            record["latency_ms"]
            for record in records
        ],
        dtype=float,
    )

    p50, p95, p99 = np.percentile(
        logged_latencies,
        [50, 95, 99],
    )

    latency = snapshot["latency_ms"]

    assert latency["count"] == TOTAL_REQUESTS

    for key, value in [
        ("p50", p50),
        ("p95", p95),
        ("p99", p99),
        ("mean", logged_latencies.mean()),
    ]:

        assert math.isclose(
            latency[key],
            float(value),
            abs_tol=1e-9,
        )

    print("Independent latency verification: PASS")

    print("\n=== ACTUAL MONITORING METRICS ===")

    print(json.dumps(snapshot, indent=2))

    print("\n=== LATENCY SUMMARY ===")

    print(f"Mean: {latency['mean']:.6f} ms")
    print(f"P50: {latency['p50']:.6f} ms")
    print(f"P95: {latency['p95']:.6f} ms")
    print(f"P99: {latency['p99']:.6f} ms")

    print(
        "Flagged cancellation predictions:",
        sum(cancel_flags),
        "/",
        len(cancel_flags),
    )

    print(
        "Flags in last 100 cancellation predictions:",
        sum(cancel_flags[-100:]),
    )

    print(
        f"Rolling flagged share: "
        f"{expected_share:.2%}"
    )

    print("\n=== 20 ACTUAL JSON LOG LINES ===")

    for line in lines[:20]:
        print(line)

    print("\n=== FINAL RESULT ===")
    print("All 200 API monitoring requests verified.")
    print("All monitoring simulation checks passed.")


if __name__ == "__main__":
    main()