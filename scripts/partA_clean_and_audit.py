"""Run Part A data cleaning and generate the audit report."""

from pathlib import Path

import pandas as pd

from src.cleaning import clean_orders


def main():
    """Execute the cleaning workflow."""

    # Load the raw dataset using the required NA handling.
    df = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    # Execute all four cleaning operations.
    cleaned, audit_log = clean_orders(df)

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
    print(f"Audit report saved: {report_path.as_posix()}")


if __name__ == "__main__":
    main()