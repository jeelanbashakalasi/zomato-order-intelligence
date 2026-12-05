"""Test Part A assertions with valid and deliberately invalid data."""

import pandas as pd

from src.cleaning import clean_orders
from scripts.partA_clean_and_audit import validate_cleaned_orders


def expect_rejection(df, label, expected_message):
    """Confirm that invalid data triggers the expected assertion."""

    try:
        validate_cleaned_orders(df)

    except AssertionError as error:
        assert str(error) == expected_message, (
            f"{label}: Unexpected assertion: {error}"
        )

        print(f"PASS: {label} rejected correctly")

    else:
        raise AssertionError(
            f"FAIL: {label} was incorrectly accepted"
        )


def main():
    """Run positive and negative validation tests."""

    raw = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    cleaned, _ = clean_orders(raw)
    original = cleaned.copy(deep=True)

    # Positive test: Valid cleaned data must pass.
    validate_cleaned_orders(cleaned)
    print("PASS: Valid cleaned data accepted")

    # Negative tests: Invalid data must be rejected.
    test_cases = [
        (
            pd.concat([cleaned, cleaned.iloc[[0]]]),
            "Duplicate row",
            "Duplicate rows found",
        ),
        (
            cleaned.assign(city="Invalid City"),
            "Invalid city",
            "Unexpected city values",
        ),
        (
            cleaned.assign(items=0),
            "Zero items",
            "Items must be at least 1",
        ),
        (
            cleaned.assign(distance_km=0),
            "Zero distance",
            "Present distances must be positive",
        ),
        (
            cleaned.assign(distance_km=-1),
            "Negative distance",
            "Present distances must be positive",
        ),
        (
            cleaned.assign(order_ts="invalid date"),
            "Text timestamp",
            "order_ts must have datetime dtype",
        ),
        (
            cleaned.assign(order_ts=pd.NaT),
            "Missing timestamp",
            "Unparsed timestamps found",
        ),
        (
            cleaned.assign(
                order_ts=pd.Timestamp("2025-12-31 23:59")
            ),
            "Timestamp before range",
            "Timestamp outside allowed range",
        ),
        (
            cleaned.assign(
                order_ts=pd.Timestamp("2026-05-01 00:00")
            ),
            "Timestamp after range",
            "Timestamp outside allowed range",
        ),
        (
            cleaned.assign(
                order_value_inr=cleaned[
                    "order_value_inr"
                ].astype(str)
            ),
            "Text order amount",
            "Order amount must be numeric",
        ),
    ]

    for df, label, expected_message in test_cases:
        expect_rejection(df, label, expected_message)

    # Confirm that testing did not modify the cleaned data.
    assert cleaned.equals(original), (
        "Original cleaned data was modified"
    )

    print("PASS: Original cleaned data unchanged")
    print("All 12 validation tests passed.")


if __name__ == "__main__":
    main()