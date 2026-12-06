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
    build_hypothesis_analysis,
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


    # A8: Statistical hypothesis testing.
    hypothesis = build_hypothesis_analysis(train_imputed)

    alpha = hypothesis["alpha"]
    weather_result = hypothesis["weather_result"]
    city_result = hypothesis["city_result"]
    chi_result = hypothesis["chi_result"]
    ci = hypothesis["confidence_interval"]

    def decision(pvalue):
        return (
            "Reject H0"
            if pvalue <= alpha
            else "Fail to reject H0"
        )

    print("\nA8: Statistical hypothesis tests")

    print("Clear normality:", hypothesis["clear_normality"])
    print("Rain normality:", hypothesis["rain_normality"])
    print(hypothesis["weather_test_name"], weather_result)
    print(hypothesis["city_test_name"], city_result)
    print("Chi-square:", chi_result.statistic)
    print("Chi-square p-value:", chi_result.pvalue)
    print("95% confidence interval:", ci["lower"], ci["upper"])

    lines.extend([
        "",
        "## A8 - Hypothesis Tests and Statistical Inference",
        "",
        "All statistical tests use the imputed training set only. "
        "The significance level is 0.05.",
        "",
        "### A8.1 - Weather and delivery time",
        "",
        "#### Shapiro-Wilk normality tests",
        "",
        "- H0: Delivery times follow a normal distribution "
        "within the weather group.",
        "- H1: Delivery times do not follow a normal distribution.",
        "",
        "Random samples of 500 orders per weather group "
        "are selected without replacement using seed 42.",
        "",
        "| Weather | Sample size | W statistic | p-value | Alpha | Decision |",
        "|---|---:|---:|---:|---:|---|",
    ])

    for name, key in (
        ("clear", "clear_normality"),
        ("rain", "rain_normality"),
    ):
        normality = hypothesis[key]

        lines.append(
            f"| {name} | "
            f"{hypothesis['normality_sample_size']} | "
            f"{normality.statistic:.8f} | "
            f"{normality.pvalue:.8e} | "
            f"{alpha} | "
            f"{decision(normality.pvalue)} |"
        )

    lines.extend([
        "",
        f"Selected test: {hypothesis['weather_test_name']}.",
        "",
        f"Justification: {hypothesis['weather_reason']}",
        "",
        "Only clear and rain groups are compared; "
        "heavy_rain is excluded from this comparison.",
        "",
        "| Weather | Orders | Mean delivery (min) | Median (min) |",
        "|---|---:|---:|---:|",
    ])

    for row in hypothesis["weather_summary"].itertuples(index=False):
        lines.append(
            f"| {row.weather} | {row.count} | "
            f"{row.mean:.6f} | {row.median:.6f} |"
        )

    if hypothesis["both_normal"]:
        weather_h0 = "Mean delivery times are equal."
        weather_h1 = "Mean delivery times differ."
        weather_statistic = "t"
    else:
        weather_h0 = (
            "Clear and rain delivery-time distributions are equal."
        )
        weather_h1 = (
            "Clear and rain delivery-time distributions differ."
        )
        weather_statistic = "U"

    weather_summary = hypothesis["weather_summary"].set_index(
        "weather"
    )

    mean_difference = (
        weather_summary.loc["rain", "mean"]
        - weather_summary.loc["clear", "mean"]
    )

    if weather_result.pvalue <= alpha:
        weather_business = (
            "Delivery times differ significantly between clear "
            "and rain conditions, supporting weather-aware "
            "delivery planning."
        )
    else:
        weather_business = (
            "There is insufficient statistical evidence "
            "to justify different delivery planning for "
            "clear and rain conditions from this test alone."
        )

    lines.extend([
        "",
        f"- H0: {weather_h0}",
        f"- H1: {weather_h1}",
        "",
        "| Parameter | Result |",
        "|---|---|",
        f"| Test | {hypothesis['weather_test_name']} |",
        f"| {weather_statistic} statistic | "
        f"{weather_result.statistic:.8f} |",
        f"| p-value | {weather_result.pvalue:.8e} |",
        f"| Significance level | {alpha} |",
        f"| Decision | {decision(weather_result.pvalue)} |",
        f"| Mean difference (rain minus clear, min) | "
        f"{mean_difference:.6f} |",
        "",
        f"Business decision: {weather_business}",
        "",
        "The Mann-Whitney U test compares distributions, "
        "not means directly; the observed mean difference "
        "is reported descriptively.",
        "",
        "### A8.2 - Delivery time across five cities",
        "",
        "The city test is selected using the normality "
        "decision from A8.1, as specified in the assignment.",
        "",
        f"Selected test: {hypothesis['city_test_name']}.",
        "",
        "| City | Orders | Mean delivery (min) | Median (min) |",
        "|---|---:|---:|---:|",
    ])

    for city, row in hypothesis["city_summary"].iterrows():
        lines.append(
            f"| {city} | {int(row['count'])} | "
            f"{row['mean']:.6f} | {row['median']:.6f} |"
        )

    if hypothesis["both_normal"]:
        city_h0 = "All five cities have equal mean delivery times."
        city_h1 = "At least one city has a different mean."
        city_statistic = "F"
    else:
        city_h0 = (
            "Delivery-time distributions are equal "
            "across all five cities."
        )
        city_h1 = (
            "At least one city has a different "
            "delivery-time distribution."
        )
        city_statistic = "H"

    if city_result.pvalue <= alpha:
        city_business = (
            "At least one city differs statistically, "
            "so city-specific delivery investigation is warranted."
        )
    else:
        city_business = (
            "There is insufficient statistical evidence of "
            "a city-level difference to justify different "
            "delivery targets solely from this test."
        )

    lines.extend([
        "",
        f"- H0: {city_h0}",
        f"- H1: {city_h1}",
        "",
        "| Parameter | Result |",
        "|---|---|",
        f"| Test | {hypothesis['city_test_name']} |",
        f"| {city_statistic} statistic | "
        f"{city_result.statistic:.8f} |",
        f"| p-value | {city_result.pvalue:.8e} |",
        f"| Significance level | {alpha} |",
        f"| Decision | {decision(city_result.pvalue)} |",
        "",
        f"Business decision: {city_business}",
        "",
        "A non-significant result does not prove that "
        "all cities have identical delivery times.",
        "",
        "### A8.3 - Payment mode and cancellation",
        "",
        "- H0: Payment mode and cancellation are independent.",
        "- H1: Payment mode and cancellation are associated.",
        "",
        "#### Observed frequency table",
        "",
        "| Payment mode | Not cancelled (0) | Cancelled (1) |",
        "|---|---:|---:|",
    ])

    for mode, row in hypothesis["observed"].iterrows():
        lines.append(
            f"| {mode} | {int(row[0])} | {int(row[1])} |"
        )

    lines.extend([
        "",
        "#### Expected frequency table",
        "",
        "| Payment mode | Not cancelled (0) | Cancelled (1) |",
        "|---|---:|---:|",
    ])

    for mode, row in hypothesis["expected"].iterrows():
        lines.append(
            f"| {mode} | {row[0]:.6f} | {row[1]:.6f} |"
        )

    minimum_expected = (
        hypothesis["expected"].to_numpy().min()
    )

    if chi_result.pvalue <= alpha:
        chi_business = (
            "Payment mode is statistically associated with "
            "cancellation and merits further risk analysis."
        )
    else:
        chi_business = (
            "There is insufficient statistical evidence "
            "of an association between payment mode and cancellation."
        )

    lines.extend([
        "",
        "| Parameter | Result |",
        "|---|---|",
        "| Test | Chi-square test of independence |",
        f"| Chi-square statistic | {chi_result.statistic:.8f} |",
        f"| Degrees of freedom | {chi_result.dof} |",
        f"| p-value | {chi_result.pvalue:.8e} |",
        f"| Minimum expected frequency | {minimum_expected:.6f} |",
        f"| Significance level | {alpha} |",
        f"| Decision | {decision(chi_result.pvalue)} |",
        "",
        f"Business decision: {chi_business}",
        "",
        "All expected cell frequencies are at least five.",
        "",
        "Association does not prove causation because other "
        "variables may influence both payment mode and cancellation.",
        "",
        "### A8.4 - 95% confidence interval",
        "",
        "Formula: mean +/- 1.96 * sample standard deviation / sqrt(n).",
        "",
        "| Parameter | Result |",
        "|---|---:|",
        f"| Sample size | {ci['n']} |",
        f"| Sample mean (min) | {ci['mean']:.8f} |",
        f"| Sample standard deviation | {ci['sd']:.8f} |",
        f"| Standard error | {ci['se']:.8f} |",
        f"| Margin of error | {ci['margin']:.8f} |",
        "| Critical value | 1.96 |",
        "| Confidence level | 95% |",
        f"| Alpha | {alpha} |",
        f"| Lower bound (min) | {ci['lower']:.8f} |",
        f"| Upper bound (min) | {ci['upper']:.8f} |",
        "",
        "Interpretation: If sampling and interval construction "
        "were repeated under the same assumptions, approximately "
        "95% of the resulting intervals would contain the "
        "true population mean delivery time.",
        "",
        "This is an estimation procedure, not a separate "
        "hypothesis test; H0, H1, test statistic, p-value "
        "and rejection decision are not applicable.",
        "",
        "### Type I and Type II errors for the weather test",
        "",
        "- Type I error: Concluding that clear and rain "
        "delivery-time distributions differ when they do not, "
        "potentially triggering unnecessary weather-specific changes.",
        "",
        "- Type II error: Failing to detect a real difference "
        "between clear and rain delivery-time distributions, "
        "potentially missing useful delivery-planning improvements.",
        "",
        "Statistical inference assumes independent observations; "
        "repeated customers or restaurants may introduce dependence.",
        "",
        "All A8 statistical assertions passed. "
        "No test-set data is used for A8 statistics.",
        "",
    ])

    print("A8: All statistical hypothesis checks passed.")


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