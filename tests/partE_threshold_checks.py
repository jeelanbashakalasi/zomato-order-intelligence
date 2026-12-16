"""Cancellation threshold boundary regression tests."""

import ast
import json
import hashlib

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from fastapi.testclient import TestClient

from app.main import app
from src.features import RAW_INPUT_COLUMNS
from src.responsible_ai import (
    CITY_NAMES,
    fairness_by_city,
)
from scripts.partB_cancel import calculate_cancel_cost


def main():

    protected_files = [
        "data/train.csv",
        "data/test.csv",
        "models/eta_pipeline.joblib",
        "models/cancel_pipeline.joblib",
        "models/cancel_threshold.json",
    ]

    before_hashes = {
        filename: hashlib.sha256(
            Path(filename).read_bytes()
        ).hexdigest()
        for filename in protected_files
    }

    threshold = float(
        json.loads(
            Path(
                "models/cancel_threshold.json"
            ).read_text(encoding="utf-8")
        )["threshold"]
    )

    assert threshold == 0.10

    probabilities = np.array([
        np.nextafter(threshold, -np.inf),
        threshold,
        np.nextafter(threshold, np.inf),
    ])

    expected_flags = np.array([0, 0, 1])

    print("=== CANCELLATION THRESHOLD BOUNDARY TESTS ===")
    print("Saved threshold:", threshold)

    # Test 1: Original Part B business-cost implementation

    actual_labels = np.array([0, 1, 1])

    result = calculate_cancel_cost(
        actual_labels,
        probabilities,
        threshold,
    )

    assert [
        result["TN"],
        result["FP"],
        result["FN"],
        result["TP"],
    ] == [1, 0, 1, 1]

    print("Part B threshold boundary: PASS")

    # Test 2: E6 fairness implementation

    table, summary, overall = fairness_by_city(
        np.tile(actual_labels, len(CITY_NAMES)),
        np.tile(probabilities, len(CITY_NAMES)),
        np.repeat(CITY_NAMES, 3),
        threshold,
    )

    assert table["flagged_orders"].tolist() == (
        [1] * len(CITY_NAMES)
    )

    assert summary["threshold_ties"] == 5

    assert overall["flagged_orders"] == 5

    assert overall["tp"] == 5
    assert overall["fn"] == 5
    assert overall["fp"] == 0

    print("E6 fairness threshold boundary: PASS")

    # Test 3: Actual release-gate comparison expression

    source = Path(
        "mlops/pipeline_gates.py"
    ).read_text(encoding="utf-8")

    tree = ast.parse(source)

    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == "cancel_probabilities"
        and len(node.comparators) == 1
        and isinstance(node.comparators[0], ast.Name)
        and node.comparators[0].id == "threshold"
    ]

    assert len(matches) == 1

    comparison = matches[0]

    assert isinstance(comparison.ops[0], ast.Gt)

    expression = ast.fix_missing_locations(
        ast.Expression(body=comparison)
    )

    gate_flags = eval(
        compile(
            expression,
            "<gate-boundary-test>",
            "eval",
        ),
        {"__builtins__": {}},
        {
            "cancel_probabilities": probabilities,
            "threshold": threshold,
        },
    ).astype(int)

    np.testing.assert_array_equal(
        gate_flags,
        expected_flags,
    )

    print("Release gate threshold expression: PASS")

    # Test 4: Actual FastAPI endpoint with mocked probabilities

    test = pd.read_csv("data/test.csv")

    complete_rows = test[
        RAW_INPUT_COLUMNS
    ].dropna()

    assert len(complete_rows) > 0

    payload = json.loads(
        complete_rows.iloc[0].to_json()
    )

    with TestClient(app) as client:

        # Find the classifier loaded by the application lifespan.
        candidates = [
            value
            for value in app.state._state.values()
            if callable(
                getattr(value, "predict_proba", None)
            )
            and np.array_equal(
                getattr(value, "classes_", []),
                [0, 1],
            )
        ]

        assert len(candidates) == 1

        classifier = candidates[0]

        for label, probability, expected in zip(
            ["Below", "Equal", "Above"],
            probabilities,
            expected_flags,
        ):

            probability = float(probability)

            with patch.object(
                classifier,
                "predict_proba",
                return_value=np.array([
                    [1.0 - probability, probability]
                ]),
            ) as mocked:

                response = client.post(
                    "/predict/cancel-risk",
                    json=payload,
                )

                assert response.status_code == 200, (
                    response.text
                )

                assert mocked.call_count == 1

            result = response.json()

            assert result["cancel_probability"] == (
                probability
            )

            assert result["threshold"] == threshold
            assert result["flag"] == int(expected)

            print(
                f"API {label}: "
                f"p={probability:.17g}, "
                f"flag={result['flag']} - PASS"
            )

    # Test 5: Original file integrity

    after_hashes = {
        filename: hashlib.sha256(
            Path(filename).read_bytes()
        ).hexdigest()
        for filename in protected_files
    }

    assert before_hashes == after_hashes

    print("Original datasets and model artifacts unchanged: PASS")

    print("\nAll cancellation threshold boundary checks passed.")


if __name__ == "__main__":
    main()