"""Training-only analysis for Part A."""
import numpy as np
import pandas as pd
from scipy import stats


def build_training_analysis():
    """Merge training data and calculate A5 statistics."""

    # Load only the imputed training data and reference tables.
    train = pd.read_csv("data/train_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    assert train["order_id"].is_unique
    assert train.isna().sum().sum() == 0
    assert train["cancelled"].isin([0, 1]).all()

    # A5: Restaurant left join.
    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    )

    # A5: Customer left join.
    merged = merged.merge(
        customers.drop(columns=["city"]),
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one",
    )

    # Verify both merges.
    assert not merged["_merge_restaurant"].eq("left_only").any()
    assert not merged["_merge_customer"].eq("left_only").any()
    assert len(merged) == len(train)
    assert merged["order_id"].is_unique

    # Verify that all original training values are preserved.
    pd.testing.assert_frame_equal(
        merged[train.columns],
        train.reset_index(drop=True),
    )

    # A5(a): City and weather aggregation.
    city_weather = (
        merged.groupby(["city", "weather"])
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
    )

    assert len(city_weather) == 15
    assert city_weather["order_count"].sum() == len(train)
    assert city_weather["cancellation_rate"].between(0, 1).all()

    # A5(b): Percentage of orders taking above 60 minutes.
    delayed = merged.assign(
        is_delayed=merged["delivery_time_min"].gt(60)
    )

    delayed_by_city = (
        delayed.groupby("city")
        .agg(
            total_orders=("order_id", "count"),
            delayed_orders=("is_delayed", "sum"),
            delayed_percentage=("is_delayed", "mean"),
        )
        .reset_index()
    )

    delayed_by_city["delayed_percentage"] *= 100

    # Verify delayed delivery statistics.
    assert len(delayed_by_city) == 5
    assert delayed_by_city["total_orders"].sum() == len(train)
    assert delayed_by_city["delayed_percentage"].between(0, 100).all()

    assert (
        delayed_by_city["delayed_orders"].sum()
        == merged["delivery_time_min"].gt(60).sum()
    )

    return merged, city_weather, delayed_by_city


def verify_numpy_analysis(merged, city_weather, delayed_by_city):
    """Recompute A5 statistics using vectorized NumPy operations."""

    # Convert the same merged training columns to NumPy arrays.
    delivery = merged["delivery_time_min"].to_numpy()
    city = merged["city"].to_numpy()
    weather = merged["weather"].to_numpy()

    assert delivery.shape == city.shape == weather.shape
    assert np.isfinite(delivery).all()

    cities = np.unique(city)
    weathers = np.unique(weather)

    assert len(cities) == 5
    assert len(weathers) == 3

    # Create Boolean masks using broadcasting.
    city_mask = city[:, None] == cities[None, :]
    weather_mask = weather[:, None] == weathers[None, :]

    # A6(a): Vectorized delayed delivery percentages.
    delayed_mask = delivery > 60

    total_counts = city_mask.sum(axis=0)
    delayed_counts = (
        city_mask & delayed_mask[:, None]
    ).sum(axis=0)

    assert (total_counts > 0).all()
    assert total_counts.sum() == len(delivery)
    assert delayed_counts.sum() == delayed_mask.sum()

    percentages = delayed_counts / total_counts * 100

    # A6(b): Vectorized city-weather mean matrix.
    combined_mask = (
        city_mask[:, :, None] & weather_mask[:, None, :]
    )

    counts = combined_mask.sum(axis=0)

    assert (counts > 0).all()
    assert counts.sum() == len(delivery)

    totals = (
        combined_mask * delivery[:, None, None]
    ).sum(axis=0)

    means = totals / counts

    assert means.shape == (5, 3)
    assert np.isfinite(means).all()

    # Align the A5 Pandas results with NumPy category order.
    pandas_pct = (
        delayed_by_city.set_index("city")
        .reindex(cities)["delayed_percentage"]
        .to_numpy()
    )

    pandas_means = (
        city_weather.pivot(
            index="city",
            columns="weather",
            values="mean_delivery_time_min",
        )
        .reindex(index=cities, columns=weathers)
        .to_numpy()
    )

    # Calculate maximum absolute differences.
    pct_diff = np.max(np.abs(percentages - pandas_pct))
    mean_diff = np.max(np.abs(means - pandas_means))

    # Verify strict absolute tolerance.
    tolerance = 1e-6

    assert np.allclose(
        percentages, pandas_pct,
        atol=tolerance, rtol=0,
    )

    assert np.allclose(
        means, pandas_means,
        atol=tolerance, rtol=0,
    )

    return {
        "cities": cities,
        "weathers": weathers,
        "percentages": percentages,
        "means": means,
        "pandas_pct": pandas_pct,
        "pandas_means": pandas_means,
        "pct_diff": pct_diff,
        "mean_diff": mean_diff,
        "tolerance": tolerance,
    }


def build_eda_analysis(train, raw):
    """Calculate A7 training statistics and raw data quality."""

    # Verify the imputed training dataset.
    assert train["order_id"].is_unique
    assert train.isna().sum().sum() == 0

    # A7(a): Skewness before and after log transformation.
    values = train[
        ["delivery_time_min", "order_value_inr"]
    ]

    assert values.ge(0).all().all()

    transformed = np.log1p(values)

    skewness = pd.DataFrame({
        "original_skewness": values.skew(),
        "log_skewness": transformed.skew(),
    })

    assert np.isfinite(skewness.to_numpy()).all()

    # A7(b): Pearson correlation with delivery time.
    features = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "is_value_outlier",
    ]

    correlation = (
        train[features + ["delivery_time_min"]]
        .corr(method="pearson")["delivery_time_min"]
        .drop("delivery_time_min")
    )

    ranked = correlation.reindex(
        correlation.abs().sort_values(
            ascending=False
        ).index
    )

    assert np.isfinite(ranked.to_numpy()).all()
    assert ranked.between(-1, 1).all()

    # A7(c): Audit original defects after deduplication.
    df = raw.drop_duplicates().copy()

    # Accuracy.
    zero_items = df["items"].eq(0)
    negative_distance = df["distance_km"].lt(0)

    accuracy_rows = (
        zero_items | negative_distance
    ).sum()

    # Completeness.
    missing_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    ]

    missing = df[missing_columns].isna()
    text_na = df["weather"].eq("NA")

    completeness_rows = (
        missing.any(axis=1) | text_na
    ).sum()

    # Consistency.
    city = df["city"]

    standard_city = (
        city.str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )

    city_defect = city.ne(standard_city)

    ts = df["order_ts"]

    day_first = ts.str.contains("/", regex=False)
    year_first = ~day_first

    amount_defect = (
        df["order_value_inr"].astype(str)
        .str.contains("INR|,", regex=True)
    )

    consistency_rows = (
        city_defect | day_first | amount_defect
    ).sum()

    # Timeliness: parse both original timestamp formats.
    parsed = pd.concat([
        pd.to_datetime(
            ts[year_first],
            format="%Y-%m-%d %H:%M",
            errors="raise",
        ),
        pd.to_datetime(
            ts[day_first],
            format="%d/%m/%Y %H:%M",
            errors="raise",
        ),
    ]).reindex(df.index)

    assert parsed.notna().all()

    outside = ~parsed.between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59"),
    )

    # Fixed audit date for reproducibility.
    future = parsed.gt(
        pd.Timestamp("2026-12-06 00:00")
    )

    timeliness_rows = (outside | future).sum()

    # Build the required four-dimension quality table.
    quality = pd.DataFrame([
        {
            "dimension": "Accuracy",
            "defect": (
                f"{zero_items.sum()} zero-item rows; "
                f"{negative_distance.sum()} negative distances"
            ),
            "affected_rows": int(accuracy_rows),
            "cleaning_step": (
                "A2 Step 4: Remove impossible values"
            ),
        },
        {
            "dimension": "Completeness",
            "defect": (
                f"{missing.sum().sum()} genuine missing cells; "
                f"{text_na.sum()} weather text NA values"
            ),
            "affected_rows": int(completeness_rows),
            "cleaning_step": (
                "A2 Step 2: Standardize NA; "
                "A4: Impute missing values"
            ),
        },
        {
            "dimension": "Consistency",
            "defect": (
                f"{city_defect.sum()} inconsistent cities; "
                f"{day_first.sum()} day-first timestamps; "
                f"{amount_defect.sum()} formatted amounts"
            ),
            "affected_rows": int(consistency_rows),
            "cleaning_step": (
                "A2 Steps 2 and 3: "
                "Standardize strings and correct types"
            ),
        },
        {
            "dimension": "Timeliness",
            "defect": (
                f"{outside.sum()} outside date range; "
                f"{future.sum()} future timestamps"
            ),
            "affected_rows": int(timeliness_rows),
            "cleaning_step": (
                "A2 Step 3: Parse timestamps; "
                "A3: Validate date range"
            ),
        },
    ])

    assert len(quality) == 4
    assert quality["dimension"].is_unique
    assert quality["affected_rows"].between(
        0, len(df)
    ).all()

    return skewness, ranked, quality


def build_hypothesis_analysis(train):
    """Perform A8 statistical tests on imputed training data."""

    alpha = 0.05

    # Verify the training dataset.
    assert train["order_id"].is_unique
    assert train.isna().sum().sum() == 0
    assert train["cancelled"].isin([0, 1]).all()

    delivery = train["delivery_time_min"]

    assert np.isfinite(delivery.to_numpy()).all()

    # A8(1): Clear and rain delivery-time groups.
    clear = train.loc[
        train["weather"].eq("clear"),
        "delivery_time_min",
    ]

    rain = train.loc[
        train["weather"].eq("rain"),
        "delivery_time_min",
    ]

    assert len(clear) >= 500
    assert len(rain) >= 500

    # Reproducible random samples for normality testing.
    clear_sample = clear.sample(
        n=500,
        random_state=42,
        replace=False,
    )

    rain_sample = rain.sample(
        n=500,
        random_state=42,
        replace=False,
    )

    clear_normality = stats.shapiro(clear_sample)
    rain_normality = stats.shapiro(rain_sample)

    both_normal = (
        clear_normality.pvalue > alpha
        and rain_normality.pvalue > alpha
    )

    # Select the weather comparison test.
    if both_normal:
        weather_test_name = "Independent two-sample Welch t-test"

        weather_result = stats.ttest_ind(
            clear,
            rain,
            equal_var=False,
            alternative="two-sided",
        )

        weather_reason = (
            "Neither Shapiro-Wilk test rejects normality."
        )

    else:
        weather_test_name = "Mann-Whitney U test"

        weather_result = stats.mannwhitneyu(
            clear,
            rain,
            alternative="two-sided",
            method="asymptotic",
        )

        weather_reason = (
            "At least one Shapiro-Wilk test rejects normality."
        )

    weather_summary = pd.DataFrame({
        "weather": ["clear", "rain"],
        "count": [len(clear), len(rain)],
        "mean": [clear.mean(), rain.mean()],
        "median": [clear.median(), rain.median()],
    })

    # A8(2): Delivery-time comparison across five cities.
    cities = sorted(train["city"].unique())

    city_groups = [
        train.loc[
            train["city"].eq(city),
            "delivery_time_min",
        ].to_numpy()
        for city in cities
    ]

    assert len(city_groups) == 5
    assert sum(map(len, city_groups)) == len(train)

    city_summary = (
        train.groupby("city")["delivery_time_min"]
        .agg(["count", "mean", "median"])
    )

    if both_normal:
        city_test_name = "One-way ANOVA"
        city_result = stats.f_oneway(*city_groups)

    else:
        city_test_name = "Kruskal-Wallis test"
        city_result = stats.kruskal(*city_groups)

    # A8(3): Payment mode and cancellation independence.
    observed = pd.crosstab(
        train["payment_mode"],
        train["cancelled"],
    )

    chi_result = stats.chi2_contingency(observed)

    expected = pd.DataFrame(
        chi_result.expected_freq,
        index=observed.index,
        columns=observed.columns,
    )

    assert observed.shape == (4, 2)
    assert observed.to_numpy().sum() == len(train)
    assert np.isclose(
        expected.to_numpy().sum(),
        len(train),
    )
    assert (expected.to_numpy() >= 5).all()
    assert chi_result.dof == 3

    # A8(4): 95% confidence interval of the mean.
    n = len(delivery)
    mean = float(delivery.mean())
    sd = float(delivery.std(ddof=1))
    se = sd / np.sqrt(n)
    margin = 1.96 * se

    lower = mean - margin
    upper = mean + margin

    assert lower < mean < upper
    assert np.isfinite([
        mean, sd, se, margin, lower, upper,
    ]).all()

    # Validate all statistical test outputs.
    for result in (
        clear_normality,
        rain_normality,
        weather_result,
        city_result,
        chi_result,
    ):
        assert np.isfinite([
            result.statistic,
            result.pvalue,
        ]).all()

        assert 0 <= result.pvalue <= 1

    # Return full-precision results for report generation.
    return {
        "alpha": alpha,
        "clear_normality": clear_normality,
        "rain_normality": rain_normality,
        "normality_sample_size": 500,
        "both_normal": both_normal,
        "weather_test_name": weather_test_name,
        "weather_reason": weather_reason,
        "weather_result": weather_result,
        "weather_summary": weather_summary,
        "city_test_name": city_test_name,
        "city_result": city_result,
        "city_summary": city_summary,
        "observed": observed,
        "expected": expected,
        "chi_result": chi_result,
        "confidence_interval": {
            "n": n,
            "mean": mean,
            "sd": sd,
            "se": se,
            "margin": margin,
            "lower": lower,
            "upper": upper,
        },
    }
