"""Verify leak-free cancellation feature engineering."""

import numpy as np
import pandas as pd

from src.features import (
    RAW_INPUT_COLUMNS,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_features,
    build_preprocessing_pipeline,
)


FORBIDDEN_COLUMNS = [
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "prep_time_min",
    "order_id",
    "customer_id",
    "is_value_outlier",
]


def main():
    print("=== B10: Leak-Free Feature Verification ===")

    # Use original training data only
    train = pd.read_csv("data/train.csv")
    original = train.copy(deep=True)

    assert len(train) == 9568
    assert set(FORBIDDEN_COLUMNS).issubset(train.columns)

    counts = train["restaurant_id"].value_counts().to_dict()

    # Check 1: Raw input exclusions
    assert set(FORBIDDEN_COLUMNS).isdisjoint(
        RAW_INPUT_COLUMNS
    )

    print("1. Raw input leakage exclusions: PASS")

    # Check 2: Engineered feature exclusions
    features = build_features(train, counts)

    approved = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    assert list(features.columns) == approved
    assert len(approved) == 19
    assert set(FORBIDDEN_COLUMNS).isdisjoint(approved)

    print("2. Engineered feature exclusions: PASS")

    # Check 3: Prediction-time availability decisions
    assert "rider_load" in RAW_INPUT_COLUMNS
    assert "rider_load" in NUMERIC_FEATURES
    assert "avg_prep_min" in NUMERIC_FEATURES
    assert "prep_time_min" not in approved

    print("3. Feature availability decisions: PASS")

    # Check 4: Forbidden-column mutation isolation
    modified = train.copy(deep=True)

    for column in FORBIDDEN_COLUMNS:
        modified[column] = -999

    modified_features = build_features(modified, counts)

    pd.testing.assert_frame_equal(
        features,
        modified_features,
    )

    print("4. Forbidden-column mutation isolation: PASS")

    # Check 5: Order-time input compatibility
    serving_inputs = train[RAW_INPUT_COLUMNS].copy()

    serving_features = build_features(
        serving_inputs, counts
    )

    pd.testing.assert_frame_equal(
        features,
        serving_features,
    )

    print("5. Order-time input compatibility: PASS")

    # Check 6: Both preprocessing configurations
    for drop_first, expected_columns in [
        (True, 30),
        (False, 35),
    ]:
        pipeline = build_preprocessing_pipeline(
            counts,
            drop_first=drop_first,
        )

        processed = pipeline.fit_transform(serving_inputs)

        assert processed.shape == (
            9568, expected_columns
        )

        assert np.isfinite(processed).all()

        names = pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        for column in FORBIDDEN_COLUMNS:
            assert all(
                not name.split("__", 1)[-1].startswith(column)
                for name in names
            )

        np.testing.assert_array_equal(
            processed,
            pipeline.transform(modified),
        )

        print(
            f"   drop_first={drop_first}: "
            f"{expected_columns} processed features"
        )

    print("6. Processed feature leakage checks: PASS")

    # Check 7: Original input integrity
    pd.testing.assert_frame_equal(train, original)

    print("7. Original input integrity: PASS")

    print("\nAll 7 leak-free feature checks passed.")
    print("No test data loaded.")
    print("No classifier trained or model artifact written.")


if __name__ == "__main__":
    main()
