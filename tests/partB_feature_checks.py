
"""Reproducible feature engineering checks for Part B."""

import numpy as np
import pandas as pd

from src.features import (
    build_features,
    RAW_INPUT_COLUMNS,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


def main():
    train = pd.read_csv("data/train.csv")
    original = train.copy(deep=True)

    counts = train["restaurant_id"].value_counts().to_dict()
    X = build_features(train, counts)

    # 1. Input integrity
    pd.testing.assert_frame_equal(train, original)
    assert X.index.equals(train.index)
    print("1. Input integrity: PASS")

    # 2. Feature schema
    assert X.columns.tolist() == (
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )
    assert X.shape == (9568, 19)
    print("2. Feature schema: PASS")

    # 3. Hour and peak-hour encoding
    hours = train["order_ts"].str[11:13].astype(int)
    assert np.array_equal(X["hour"], hours)
    assert np.array_equal(
        X["is_peak_hour"],
        hours.isin([19, 20, 21]).astype(int),
    )
    print("3. Hour and peak-hour encoding: PASS")

    # 4. Cyclical encoding consistency
    assert np.allclose(
        X["hour_sin"] ** 2 + X["hour_cos"] ** 2,
        1.0,
        atol=1e-9,
        rtol=0,
    )
    print("4. Cyclical encoding consistency: PASS")

    # 5. Restaurant frequency
    assert np.array_equal(
        X["restaurant_frequency"],
        train["restaurant_id"].map(counts),
    )
    assert sum(counts.values()) == len(train)
    print("5. Restaurant frequency encoding: PASS")

    # 6. Unknown restaurant frequency
    sample = train.iloc[[0]].copy()
    sample["restaurant_id"] = 999999

    unknown = build_features(sample, counts)
    assert unknown["restaurant_frequency"].iloc[0] == 0
    print("6. Unknown restaurant frequency: PASS")

    # 7. Distance bin boundaries
    sample = train.iloc[:6].copy()
    sample["distance_km"] = [
        1.0, 3.0, 3.01, 7.0, 7.01, np.nan
    ]

    bands = build_features(sample, counts)["distance_band"]

    assert bands.iloc[:5].tolist() == [
        "short", "short", "medium", "medium", "long"
    ]
    assert pd.isna(bands.iloc[5])
    print("7. Distance bin boundaries: PASS")

    # 8. Missing-value preservation
    assert X["distance_km"].isna().sum() == 388
    assert X["rider_load"].isna().sum() == 281
    assert X["weather"].isna().sum() == 193

    missing = (
        train["distance_km"].isna()
        | train["weather"].isna()
    )

    assert X.loc[missing, "distance_rain"].isna().all()
    print("8. Missing-value preservation: PASS")

    # 9. Leakage exclusion
    modified = train.copy()

    excluded = [
        "order_id",
        "customer_id",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "prep_time_min",
        "is_value_outlier",
    ]

    for column in excluded:
        modified[column] = 999999

    pd.testing.assert_frame_equal(
        X, build_features(modified, counts)
    )
    print("9. Leakage exclusion test: PASS")

    # 10. Serving input compatibility
    raw_inputs = train[RAW_INPUT_COLUMNS].copy()

    pd.testing.assert_frame_equal(
        X, build_features(raw_inputs, counts)
    )
    print("10. Serving input compatibility: PASS")

    print("\nAll 10 feature engineering checks passed.")


if __name__ == "__main__":
    main()
