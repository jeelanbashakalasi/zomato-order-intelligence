"""Data cleaning functions for the order intelligence platform."""

import pandas as pd


AUDIT_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]


def audit_counts(df, step):
    """Record row count and total missing cells."""

    return {
        "step": step,
        "rows": len(df),
        "missing_cells": int(
            df[AUDIT_COLUMNS].isna().sum().sum()
        ),
    }


def clean_orders(df):
    """Clean the orders dataset in the required order."""

    cleaned = df.copy()

    audit_log = [
        audit_counts(cleaned, "Raw data")
    ]

    # Cleaning Step 1: Remove exact duplicate rows.
    cleaned = cleaned.drop_duplicates(keep="first")

    audit_log.append(
        audit_counts(cleaned, "Step 1 - Remove duplicates")
    )

    # Cleaning Step 2: Standardise strings.
    for column in cleaned.select_dtypes(
        include=["object", "string"]
    ).columns:
        cleaned[column] = cleaned[column].str.strip()

    cleaned["city"] = (
        cleaned["city"]
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )

    cleaned["weather"] = cleaned["weather"].replace(
        "NA", float("nan")
    )

    audit_log.append(
        audit_counts(
            cleaned, "Step 2 - Standardise strings"
        )
    )

    # Cleaning Step 3: Correct data types.
    cleaned["order_value_inr"] = pd.to_numeric(
        cleaned["order_value_inr"]
        .astype("string")
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="raise",
    ).astype(float)

    timestamps = cleaned["order_ts"]

    day_first = timestamps.str.contains(
        "/", regex=False, na=False
    )

    year_dates = pd.to_datetime(
        timestamps.where(~day_first),
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )

    day_dates = pd.to_datetime(
        timestamps.where(day_first),
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )

    cleaned["order_ts"] = year_dates.where(
        ~day_first, day_dates
    )

    audit_log.append(
        audit_counts(cleaned, "Step 3 - Correct types")
    )

      # Cleaning Step 4: Remove impossible values.
    invalid_items = cleaned["items"].eq(0).fillna(False)

    invalid_distance = (
        cleaned["distance_km"].lt(0).fillna(False)
    )

    invalid_rows = invalid_items | invalid_distance

    cleaned = cleaned.loc[~invalid_rows].copy()

    audit_log.append(
        audit_counts(
            cleaned, "Step 4 - Remove impossible values"
        )
    )

    return cleaned, audit_log

def flag_outliers(train, test):
    """Flag order value outliers using training-only IQR fences."""

    train = train.copy()
    test = test.copy()

    # Calculate fences from training data only.
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    # Apply the same training fences to both datasets.
    for df in (train, test):
        df["is_value_outlier"] = (
            (df["order_value_inr"] < lower_fence)
            | (df["order_value_inr"] > upper_fence)
        ).astype(int)

    outlier_stats = {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower_fence": float(lower_fence),
        "upper_fence": float(upper_fence),
        "train_outliers": int(
            train["is_value_outlier"].sum()
        ),
        "test_outliers": int(
            test["is_value_outlier"].sum()
        ),
    }

    return train, test, outlier_stats

def impute_train_test(train, test):
    """Fill missing values using training-only statistics."""

    train_imputed = train.copy()
    test_imputed = test.copy()

    numeric_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
    ]

    imputation_stats = {}

    # Calculate numeric medians from training data only.
    for column in numeric_columns:
        median = train[column].median()

        assert pd.notna(median), (
            f"Cannot calculate median for {column}"
        )

        imputation_stats[column] = float(median)

        train_imputed[column] = (
            train_imputed[column].fillna(median)
        )

        test_imputed[column] = (
            test_imputed[column].fillna(median)
        )

    # Calculate weather mode from training data only.
    weather_modes = train["weather"].mode()

    assert not weather_modes.empty, (
        "Cannot calculate weather mode"
    )

    weather_mode = weather_modes.iloc[0]
    imputation_stats["weather"] = weather_mode

    train_imputed["weather"] = (
        train_imputed["weather"].fillna(weather_mode)
    )

    test_imputed["weather"] = (
        test_imputed["weather"].fillna(weather_mode)
    )

    # Verify zero missing values in both datasets.
    assert not train_imputed.isna().any().any(), (
        "Missing values remain in imputed training data"
    )

    assert not test_imputed.isna().any().any(), (
        "Missing values remain in imputed testing data"
    )

    return train_imputed, test_imputed, imputation_stats