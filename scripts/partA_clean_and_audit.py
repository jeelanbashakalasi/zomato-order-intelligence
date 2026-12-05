"""Run Part A cleaning, validation and audit reporting."""

from pathlib import Path

import pandas as pd

from src.cleaning import clean_orders


def validate_cleaned_orders(df):
    """Validate cleaned orders using mandatory assertions."""

    # Check 1: No duplicate rows.
    assert not df.duplicated().any(), (
        "Duplicate rows found"
    )

    # Check 2: Exactly five valid cities.
    expected_cities = {
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune",
    }

    assert (
        df["city"].notna().all()
        and set(df["city"].unique()) == expected_cities
    ), "Unexpected city values"

    # Check 3: Items must be at least one.
    assert (
        df["items"].notna().all()
        and df["items"].ge(1).all()
    ), "Items must be at least 1"

    # Check 4: Present distances must be positive.
    assert df["distance_km"].dropna().gt(0).all(), (
        "Present distances must be positive"
    )

    # Check 5: Timestamps must be parsed.
    assert pd.api.types.is_datetime64_any_dtype(
        df["order_ts"]
    ), "order_ts must have datetime dtype"

    assert df["order_ts"].notna().all(), (
        "Unparsed timestamps found"
    )

    # Check 6: Timestamps must be within the date range.
    assert df["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59"),
    ).all(), "Timestamp outside allowed range"

    # Check 7: Order amounts must be numeric.
    assert pd.api.types.is_numeric_dtype(
        df["order_value_inr"]
    ), "Order amount must be numeric"


def main():
    """Execute the cleaning and validation workflow."""

    # Load the raw dataset using the required NA handling.
    df = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    # A2: Execute all four cleaning operations.
    cleaned, audit_log = clean_orders(df)

    # A3: Validate the cleaned dataset.
    validate_cleaned_orders(cleaned)

    # Prepare the Markdown audit report.
    lines = [
        "# Part A - Data Foundation and Statistical Audit",
        "",
        "## A2 - Data Cleaning",
        "",
        "Missing cells are counted across distance_km, "
        "prep_time_min, rider_load and weather.",
        "",
        "| Processing stage | Rows | Missing cells |",
        "|---|---:|---:|",
    ]

    for record in audit_log:
        lines.append(
            f"| {record['step']} | "
            f"{record['rows']} | "
            f"{record['missing_cells']} |"
        )

    lines.extend([
        "",
        f"Cleaned row count: {len(cleaned)}.",
        "",
        "Remaining missing values are retained for A4.",
        "Extreme basket values are retained for Part C.",
        "The original orders.csv is not overwritten.",
        "",
        "## A3 - Assertion Checks",
        "",
        "| Validation check | Result |",
        "|---|---|",
        "| No duplicate rows | PASS |",
        "| Exactly five valid cities | PASS |",
        "| Items at least 1 | PASS |",
        "| Present distances positive | PASS |",
        "| All timestamps parsed | PASS |",
        "| Timestamps within allowed range | PASS |",
        "| Numeric order amounts | PASS |",
        "",
        f"Verified cleaned row count: {len(cleaned)}.",
        "",
        "All mandatory assertions passed.",
        "",
    ])

    # Save the generated audit report.
    report_path = Path("reports/partA_data_audit.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    # Print reproducible results to the terminal.
    print(pd.DataFrame(audit_log).to_string(index=False))
    print(f"Cleaned rows: {len(cleaned)}")
    print("A3: All mandatory assertions passed.")
    print(f"Audit report saved: {report_path.as_posix()}")


if __name__ == "__main__":
    main()