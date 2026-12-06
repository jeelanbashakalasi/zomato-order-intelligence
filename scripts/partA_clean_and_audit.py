"""Run Part A cleaning, validation and audit reporting."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import (
    audit_counts,
    clean_orders,
    flag_outliers,
    impute_train_test,
)
from src.partA_analysis import (
    build_training_analysis,
    verify_numpy_analysis,
    build_eda_analysis,
)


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
    # A4: Stratified train-test split before preprocessing.
    train, test = train_test_split(
        cleaned,
        test_size=0.2,
        random_state=42,
        stratify=cleaned["cancelled"],
    )
    # Verify split integrity.
    train_ids = set(train["order_id"])
    test_ids = set(test["order_id"])

    assert len(train) + len(test) == len(cleaned), (
        "Split row count mismatch"
    )

    assert train["order_id"].is_unique
    assert test["order_id"].is_unique

    assert train_ids.isdisjoint(test_ids), (
        "Train-test order overlap detected"
    )

    assert train_ids | test_ids == set(cleaned["order_id"]), (
        "Orders lost during splitting"
    )

    pd.testing.assert_frame_equal(
        pd.concat([train, test]).sort_index(),
        cleaned.sort_index(),
    )

    print(f"Training rows: {len(train)}")
    print(f"Testing rows: {len(test)}")
    print("Overlapping order IDs: 0")
    print("A4: Split integrity checks passed.")
    # A4: Flag outliers using training-only IQR fences.
    train, test, outlier_stats = flag_outliers(train, test)

    print(pd.Series(outlier_stats).to_string())
    print("A4: Outlier flagging completed.")
    # A4: Impute missing values using training statistics.
    train_imputed, test_imputed, imputation_stats = (
        impute_train_test(train, test)
    )

    print("Training-only imputation values:")
    print(pd.Series(imputation_stats).to_string())

    print("Train missing before:", train.isna().sum().sum())
    print("Test missing before:", test.isna().sum().sum())
    print("Train missing after:", train_imputed.isna().sum().sum())
    print("Test missing after:", test_imputed.isna().sum().sum())

    print("A4: Missing value imputation completed.")
    # A4: Save the four required split datasets.
    split_datasets = {
        "train.csv": train,
        "test.csv": test,
        "train_imputed.csv": train_imputed,
        "test_imputed.csv": test_imputed,
    }

    for filename, dataset in split_datasets.items():
        output_path = Path("data") / filename

        dataset.to_csv(
            output_path,
            index=False,
        )

        print(
            f"Saved: {output_path.as_posix()} | "
            f"Rows: {len(dataset)} | "
            f"Columns: {len(dataset.columns)} | "
            f"Missing cells: {dataset.isna().sum().sum()}"
        )

    print("A4: All four split datasets saved.")
    # A4: Extend the existing cleaning audit log.
    audit_log.extend([
        audit_counts(train, "A4 - Outlier flagging (train)"),
        audit_counts(test, "A4 - Outlier flagging (test)"),
        audit_counts(train_imputed, "A4 - Imputation (train)"),
        audit_counts(test_imputed, "A4 - Imputation (test)"),
    ])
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
    # Add detailed A4 results to the audit report.
    lines.extend([
        "",
        "## A4 - Train-Test Split, Outliers and Imputation",
        "",
        "### Stratified train-test split",
        "",
        "| Parameter | Result |",
        "|---|---:|",
        f"| Training rows | {len(train)} |",
        f"| Testing rows | {len(test)} |",
        "| Training percentage | 80% |",
        "| Testing percentage | 20% |",
        "| Random seed | 42 |",
        "| Stratification | cancelled |",
        f"| Overlapping order IDs | {len(train_ids & test_ids)} |",
        "",
        "### IQR outlier analysis",
        "",
        "IQR fences are computed on training data only "
        "and applied to both datasets.",
        "",
        "| Parameter | Value |",
        "|---|---:|",
        f"| Q1 | {outlier_stats['q1']} |",
        f"| Q3 | {outlier_stats['q3']} |",
        f"| IQR | {outlier_stats['iqr']} |",
        f"| Lower fence | {outlier_stats['lower_fence']} |",
        f"| Upper fence | {outlier_stats['upper_fence']} |",
        f"| Training outliers | {outlier_stats['train_outliers']} |",
        f"| Testing outliers | {outlier_stats['test_outliers']} |",
        "",
        "All outlier rows are retained without removal or capping.",
        "",
        "### Missing value imputation",
        "",
        "Medians and weather mode are computed on training "
        "data only and applied to both datasets.",
        "",
        "| Column | Method | Filling value |",
        "|---|---|---:|",
    ])

    for column, value in imputation_stats.items():
        method = "Mode" if column == "weather" else "Median"
        lines.append(f"| {column} | {method} | {value} |")

    lines.extend([
        "",
        "### Saved datasets",
        "",
        "| File | Rows | Columns | Missing cells |",
        "|---|---:|---:|---:|",
    ])

    for filename, dataset in split_datasets.items():
        lines.append(
            f"| data/{filename} | {len(dataset)} | "
            f"{len(dataset.columns)} | "
            f"{dataset.isna().sum().sum()} |"
        )

    lines.extend([
        "",
        "The original train and test datasets retain missing "
        "values for Part B cross-validation pipelines.",
        "",
        "Both imputed datasets passed zero-missing-value assertions.",
        "",
        "### Data leakage prevention",
        "",
        "The split is performed before outlier calculation, "
        "imputation and feature engineering.",
        "",
        "No test-set values are used to calculate IQR fences, "
        "medians or mode.",
        "",
    ])

    # A5: Merge and analyse the imputed training dataset.
    merged, city_weather, delayed_by_city = (
        build_training_analysis()
    )

    restaurant_unmatched = (
        merged["_merge_restaurant"].eq("left_only").sum()
    )
    customer_unmatched = (
        merged["_merge_customer"].eq("left_only").sum()
    )

    print("\nA5: Merge verification")
    print("Merged shape:", merged.shape)
    print("Unmatched restaurants:", restaurant_unmatched)
    print("Unmatched customers:", customer_unmatched)

    print("\nA5: City and weather aggregation")
    print(city_weather.to_string(index=False))

    print("\nA5: Delayed delivery percentages")
    print(delayed_by_city.to_string(index=False))

    # Add A5 results to the generated Markdown report.
    lines.extend([
        "",
        "## A5 - Pandas Merging and Aggregation",
        "",
        "Only data/train_imputed.csv is used for this analysis.",
        "Restaurant and customer details are added using left joins.",
        "The customer city column is dropped before merging "
        "to preserve the original order city.",
        "",
        "### Merge verification",
        "",
        "| Parameter | Result |",
        "|---|---:|",
        f"| Merged rows | {len(merged)} |",
        f"| Merged columns | {len(merged.columns)} |",
        f"| Unmatched restaurant rows | {restaurant_unmatched} |",
        f"| Unmatched customer rows | {customer_unmatched} |",
        "| Original training values preserved | PASS |",
        "",
        "### City and weather aggregation",
        "",
        "Cancellation rate is expressed as a proportion from 0 to 1.",
        "",
        "| City | Weather | Mean delivery time (min) | Order count | Cancellation rate |",
        "|---|---|---:|---:|---:|",
    ])

    for row in city_weather.itertuples(index=False):
        lines.append(
            f"| {row.city} | {row.weather} | "
            f"{row.mean_delivery_time_min:.6f} | "
            f"{row.order_count} | "
            f"{row.cancellation_rate:.6f} |"
        )

    lines.extend([
        "",
        "### Orders taking more than 60 minutes",
        "",
        "| City | Total orders | Delayed orders | Delayed percentage (%) |",
        "|---|---:|---:|---:|",
    ])

    for row in delayed_by_city.itertuples(index=False):
        lines.append(
            f"| {row.city} | "
            f"{row.total_orders} | "
            f"{row.delayed_orders} | "
            f"{row.delayed_percentage:.6f} |"
        )

    lines.extend([
        "",
        "All merge and aggregation assertions passed.",
        "No test-set data is used for A5 statistics.",
        "",
    ])

    print("A5: All merge and aggregation checks passed.")


    # A6: Verify pandas results using vectorized NumPy.
    numpy_result = verify_numpy_analysis(
        merged, city_weather, delayed_by_city
    )

    print("\nA6: NumPy delayed delivery percentages")
    print(numpy_result["percentages"])

    print("\nA6: NumPy city-weather mean matrix")
    print("Cities:", numpy_result["cities"])
    print("Weather:", numpy_result["weathers"])
    print(numpy_result["means"])

    print(
        "Maximum delayed percentage difference:",
        numpy_result["pct_diff"],
    )
    print(
        "Maximum mean delivery difference:",
        numpy_result["mean_diff"],
    )
    print("Absolute tolerance:", numpy_result["tolerance"])

    # Add A6 results to the generated Markdown report.
    lines.extend([
        "",
        "## A6 - NumPy Operations",
        "",
        "The same imputed merged training dataset from A5 "
        "is used for all calculations.",
        "",
        "Boolean masks, broadcasting and axis operations "
        "are used without Python loops over data rows.",
        "",
        "### Delayed delivery percentage comparison",
        "",
        "| City | Pandas (%) | NumPy (%) |",
        "|---|---:|---:|",
    ])

    for city_name, pandas_value, numpy_value in zip(
        numpy_result["cities"],
        numpy_result["pandas_pct"],
        numpy_result["percentages"],
    ):
        lines.append(
            f"| {city_name} | {pandas_value:.6f} | "
            f"{numpy_value:.6f} |"
        )

    lines.extend([
        "",
        "### NumPy city-weather mean delivery matrix (minutes)",
        "",
        "| City | "
        + " | ".join(numpy_result["weathers"]) + " |",
        "|---|---:|---:|---:|",
    ])

    for city_name, values in zip(
        numpy_result["cities"],
        numpy_result["means"],
    ):
        formatted_values = " | ".join(
            f"{value:.6f}" for value in values
        )
        lines.append(
            f"| {city_name} | {formatted_values} |"
        )

    lines.extend([
        "",
        "### Numerical agreement verification",
        "",
        "| Parameter | Result |",
        "|---|---:|",
        f"| Maximum delayed percentage difference | {numpy_result['pct_diff']:.16e} |",
        f"| Maximum mean delivery difference | {numpy_result['mean_diff']:.16e} |",
        f"| Absolute tolerance | {numpy_result['tolerance']:.1e} |",
        "| Relative tolerance | 0 |",
        "| Delayed percentage agreement | PASS |",
        "| Mean delivery matrix agreement | PASS |",
        "",
        "Both NumPy results agree with the A5 pandas results "
        "within the required absolute tolerance of 1e-6.",
        "",
        "Comparisons use full-precision values before rounding.",
        "No test-set data is used for A6 statistics.",
        "",
    ])

    print("A6: All NumPy agreement checks passed.")

    # A7: Exploratory analysis and data-quality audit.
    skewness, ranked, quality = build_eda_analysis(
        train_imputed, df
    )

    print("\nA7: Skewness comparison")
    print(skewness.to_string())

    print("\nA7: Top three feature correlations")
    print(ranked.head(3).to_string())

    print("\nA7: Data-quality audit")
    print(quality.to_string(index=False))

    # Add A7 results to the generated Markdown report.
    lines.extend([
        "",
        "## A7 - Exploratory Data Analysis",
        "",
        "Skewness and correlation are calculated using "
        "the imputed training set only.",
        "",
        "### Skewness and log transformation",
        "",
        "The transformation uses log1p(x), "
        "which calculates the natural logarithm of 1 + x.",
        "",
        "| Column | Original skewness | Log-transformed skewness |",
        "|---|---:|---:|",
    ])

    for column, row in skewness.iterrows():
        lines.append(
            f"| {column} | "
            f"{row['original_skewness']:.6f} | "
            f"{row['log_skewness']:.6f} |"
        )

    lines.extend([
        "",
        "Log transformation reduces absolute skewness "
        "for both variables. This does not establish normality.",
        "Original values are preserved for subsequent tasks.",
        "",
        "### Top three correlations with delivery time",
        "",
        "Pearson correlations are ranked by absolute magnitude.",
        "Identifiers, the target itself, cancellation and "
        "refund outcomes are excluded from feature candidates.",
        "",
        "| Rank | Feature | Pearson correlation |",
        "|---:|---|---:|",
    ])

    for rank, (feature, coefficient) in enumerate(
        ranked.head(3).items(), start=1
    ):
        lines.append(
            f"| {rank} | {feature} | {coefficient:.6f} |"
        )

    lines.extend([
        "",
        "Distance has the strongest positive correlation "
        "with delivery time among the evaluated features.",
        "Correlation does not establish causation.",
        "Model feature eligibility is assessed separately in Part B.",
        "",
        "### Data-quality audit",
        "",
        f"Counting basis: {len(df.drop_duplicates())} "
        "deduplicated raw order rows.",
        "",
        "Affected rows are counted once within each dimension. "
        "The same row may be affected in multiple dimensions.",
        "Missing cells and affected rows are different counts.",
        "",
        "The raw-data audit documents original cleaning defects. "
        "It is separate from training-only exploratory statistics.",
        "",
        "The timestamp audit uses the stated January-April 2026 "
        "window and a fixed reference date of 2026-12-06.",
        "",
        "| Dimension | Concrete defect | Affected rows | Cleaning step |",
        "|---|---|---:|---|",
    ])

    for row in quality.itertuples(index=False):
        lines.append(
            f"| {row.dimension} | {row.defect} | "
            f"{row.affected_rows} | {row.cleaning_step} |"
        )

    lines.extend([
        "",
        "All A7 analysis assertions passed.",
        "No test-set data is used for skewness or correlation.",
        "",
    ])

    print("A7: All exploratory analysis checks passed.")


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