
"""Shared feature engineering for predictive models."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)


NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "promo_used",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "rating",
    "avg_prep_min",
    "price_tier",
    "distance_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

RAW_INPUT_COLUMNS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]


def build_features(df, freq_counts):
    """Create leak-free features using fixed training counts."""

    # Select only permitted input columns
    features = df[RAW_INPUT_COLUMNS].copy()

    # Join restaurant information
    restaurants = pd.read_csv("data/restaurants.csv")

    features = features.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )

    assert len(features) == len(df)

    features.index = df.index

    # Extract order hour
    timestamps = pd.to_datetime(
        features["order_ts"],
        format="ISO8601",
        errors="raise",
    )

    features["hour"] = timestamps.dt.hour

    # Peak hours: 19, 20 and 21
    features["is_peak_hour"] = (
        features["hour"].between(19, 21).astype(int)
    )

    # Cyclical hour encoding
    angle = 2 * np.pi * features["hour"] / 24

    features["hour_sin"] = np.sin(angle)
    features["hour_cos"] = np.cos(angle)

    # Restaurant frequency encoding
    features["restaurant_frequency"] = (
        features["restaurant_id"]
        .map(freq_counts)
        .fillna(0)
        .astype(int)
    )

    # Numeric distance
    distance = pd.to_numeric(
        features["distance_km"],
        errors="raise",
    )

    # Rain indicator, preserving missing weather
    rain_indicator = (
        features["weather"]
        .isin(["rain", "heavy_rain"])
        .astype(float)
        .where(features["weather"].notna())
    )

    # Interaction feature
    features["distance_rain"] = distance * rain_indicator

    # Fixed distance bins
    features["distance_band"] = pd.cut(
        distance,
        bins=[0, 3, 7, np.inf],
        labels=["short", "medium", "long"],
        include_lowest=True,
    )

    # Consistent categorical missing-value representation
    for column in CATEGORICAL_FEATURES:
        values = features[column].astype(object)
        features[column] = values.where(
            values.notna(), np.nan
        )

    # Return only approved model features
    return features[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ].copy()



def build_preprocessing_pipeline(
    freq_counts, drop_first=True
):
    """Create reusable feature and preprocessing steps."""

    # Numerical preprocessing
    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical preprocessing
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    # Apply appropriate processing to each feature type
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    # Shared feature engineering and preprocessing
    return Pipeline(
        steps=[
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={
                        "freq_counts": freq_counts.copy()
                    },
                    validate=False,
                ),
            ),
            ("preprocessor", preprocessor),
        ]
    )
