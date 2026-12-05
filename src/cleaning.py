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