"""Data drift detection using KS tests and PSI."""

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

REFERENCE_BINS = 10
PSI_EPSILON = 1e-4


def clean_numeric(values):
    """Remove missing values and validate numeric input."""

    array = (
        pd.Series(values)
        .dropna()
        .to_numpy(dtype=float)
    )

    if len(array) == 0:
        raise ValueError(
            "Numeric drift input must not be empty."
        )

    if not np.isfinite(array).all():
        raise ValueError(
            "Numeric input contains infinite values."
        )

    return array


def reference_bin_edges(reference, n_bins=REFERENCE_BINS):
    """Create unique reference-quantile bin boundaries."""

    if (
        not isinstance(n_bins, int)
        or n_bins < 1
    ):
        raise ValueError(
            "Number of bins must be a positive integer."
        )

    reference = clean_numeric(reference)

    quantiles = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    edges = np.quantile(
        reference,
        quantiles,
    )

    # Remove duplicate quantile boundaries
    edges = np.unique(edges)

    # A constant reference uses one bin
    if len(edges) < 2:
        return np.array(
            [-np.inf, np.inf],
            dtype=float,
        )

    # Include values outside the reference range
    edges[0] = -np.inf
    edges[-1] = np.inf

    return edges


def psi_from_counts(expected_counts, actual_counts):
    """Calculate PSI from aligned bin or category counts."""

    expected = np.asarray(
        expected_counts,
        dtype=float,
    )

    actual = np.asarray(
        actual_counts,
        dtype=float,
    )

    if (
        expected.ndim != 1
        or actual.ndim != 1
        or expected.shape != actual.shape
        or len(expected) == 0
    ):
        raise ValueError(
            "Count arrays must have matching nonempty shapes."
        )

    if (
        not np.isfinite(expected).all()
        or not np.isfinite(actual).all()
        or (expected < 0).any()
        or (actual < 0).any()
        or expected.sum() <= 0
        or actual.sum() <= 0
    ):
        raise ValueError(
            "Counts must be finite, non-negative and nonempty."
        )

    # Convert counts into population proportions
    expected_share = expected / expected.sum()
    actual_share = actual / actual.sum()

    # Apply smoothing only to empty bins
    expected_share = np.where(
        expected_share == 0,
        PSI_EPSILON,
        expected_share,
    )

    actual_share = np.where(
        actual_share == 0,
        PSI_EPSILON,
        actual_share,
    )

    contributions = (
        actual_share - expected_share
    ) * np.log(
        actual_share / expected_share
    )

    return float(contributions.sum())


def classify_drift(psi):
    """Apply the assignment's PSI thresholds."""

    psi = float(psi)

    if not np.isfinite(psi) or psi < 0:
        raise ValueError("Invalid PSI value.")

    if psi < 0.1:
        return "No drift"

    if psi <= 0.2:
        return "Monitor"

    return "Significant drift"


def numeric_drift(reference, current):
    """Calculate two-sample KS and numeric PSI."""

    reference = clean_numeric(reference)
    current = clean_numeric(current)

    # KS compares the nonmissing numeric observations
    ks_result = ks_2samp(
        reference,
        current,
        alternative="two-sided",
        method="auto",
    )

    # PSI bins are derived only from reference data
    edges = reference_bin_edges(reference)

    expected_counts, _ = np.histogram(
        reference,
        bins=edges,
    )

    actual_counts, _ = np.histogram(
        current,
        bins=edges,
    )

    # Every nonmissing observation must be counted
    assert expected_counts.sum() == len(reference)
    assert actual_counts.sum() == len(current)

    actual_bins = len(edges) - 1

    psi = psi_from_counts(
        expected_counts,
        actual_counts,
    )

    return {
        "reference_count": len(reference),
        "current_count": len(current),
        "bins": actual_bins,
        "ks_statistic": float(ks_result.statistic),
        "ks_p_value": float(ks_result.pvalue),
        "psi": psi,
        "drift": classify_drift(psi),
    }

WEATHER_CATEGORIES = [
    "clear",
    "rain",
    "heavy_rain",
    "missing",
]


def weather_counts(values):
    """Count weather values using four fixed categories."""

    weather = pd.Series(
        values,
        dtype="object",
    ).fillna("missing")

    if len(weather) == 0:
        raise ValueError(
            "Weather drift input must not be empty."
        )

    unexpected = (
        set(weather.unique())
        - set(WEATHER_CATEGORIES)
    )

    if unexpected:
        raise ValueError(
            "Unexpected weather categories."
        )

    counts = weather.value_counts().reindex(
        WEATHER_CATEGORIES,
        fill_value=0,
    )

    # Every observation must belong to one category
    assert counts.sum() == len(weather)

    return counts


def categorical_weather_drift(reference, current):
    """Calculate weather PSI over four fixed categories."""

    expected_counts = weather_counts(reference)

    actual_counts = weather_counts(current)

    psi = psi_from_counts(
        expected_counts.to_numpy(),
        actual_counts.to_numpy(),
    )

    expected_total = int(
        expected_counts.sum()
    )

    actual_total = int(
        actual_counts.sum()
    )

    return {
        "reference_count": expected_total,
        "current_count": actual_total,
        "bins": len(WEATHER_CATEGORIES),
        "ks_statistic": None,
        "ks_p_value": None,
        "psi": psi,
        "drift": classify_drift(psi),

        "reference_category_counts": {
            category: int(expected_counts[category])
            for category in WEATHER_CATEGORIES
        },

        "current_category_counts": {
            category: int(actual_counts[category])
            for category in WEATHER_CATEGORIES
        },

        "reference_category_shares": {
            category: float(
                expected_counts[category]
                / expected_total
            )
            for category in WEATHER_CATEGORIES
        },

        "current_category_shares": {
            category: float(
                actual_counts[category]
                / actual_total
            )
            for category in WEATHER_CATEGORIES
        },
    }

RANDOM_SEED = 42
DISTANCE_SHIFT_KM = 4.0
TARGET_HEAVY_RAIN_SHARE = 0.25


def create_shifted_test(
    test,
    random_seed=RANDOM_SEED,
):
    """Create a controlled drift simulation without changing input."""

    required_columns = [
        "distance_km",
        "weather",
    ]

    if not all(
        column in test.columns
        for column in required_columns
    ):
        raise ValueError(
            "Required drift simulation columns missing."
        )

    if len(test) == 0:
        raise ValueError(
            "Test dataset must not be empty."
        )

    # Validate existing weather categories
    original_counts = weather_counts(
        test["weather"]
    )

    # Preserve the original dataset
    shifted = test.copy(deep=True)

    # Increase nonmissing delivery distances by 4 km
    shifted["distance_km"] = (
        shifted["distance_km"] + DISTANCE_SHIFT_KM
    )

    # Calculate the exact target number of heavy-rain orders
    current_heavy_rain = int(
        original_counts["heavy_rain"]
    )

    target_heavy_rain = round(
        len(shifted) * TARGET_HEAVY_RAIN_SHARE
    )

    required_relabels = (
        target_heavy_rain - current_heavy_rain
    )

    if required_relabels < 0:
        raise ValueError(
            "Heavy-rain share already exceeds target."
        )

    # Missing weather must also be eligible for selection
    normalized_weather = (
        shifted["weather"]
        .astype("object")
        .fillna("missing")
    )

    eligible_positions = np.flatnonzero(
        normalized_weather.ne(
            "heavy_rain"
        ).to_numpy()
    )

    if required_relabels > len(eligible_positions):
        raise ValueError(
            "Insufficient eligible weather rows."
        )

    # Reproducible random selection without replacement
    rng = np.random.default_rng(
        random_seed
    )

    selected_positions = rng.choice(
        eligible_positions,
        size=required_relabels,
        replace=False,
    )

    # Record original categories selected for relabelling
    relabelled_counts = weather_counts(
        normalized_weather.iloc[selected_positions]
    ) if required_relabels else pd.Series(
        0,
        index=WEATHER_CATEGORIES,
        dtype=int,
    )

    weather_column = shifted.columns.get_loc(
        "weather"
    )

    shifted.iloc[
        selected_positions,
        weather_column,
    ] = "heavy_rain"

    final_counts = weather_counts(
        shifted["weather"]
    )

    # Verify the exact target
    assert int(
        final_counts["heavy_rain"]
    ) == target_heavy_rain

    assert shifted.shape == test.shape

    summary = {
        "random_seed": random_seed,
        "total_rows": len(shifted),
        "distance_shift_km": DISTANCE_SHIFT_KM,
        "original_heavy_rain": current_heavy_rain,
        "target_heavy_rain": target_heavy_rain,
        "relabelled_rows": required_relabels,
        "eligible_rows": len(eligible_positions),
        "final_heavy_rain": int(
            final_counts["heavy_rain"]
        ),
        "final_heavy_rain_share": float(
            final_counts["heavy_rain"]
            / len(shifted)
        ),
        "relabelled_from": {
            category: int(relabelled_counts[category])
            for category in WEATHER_CATEGORIES
        },
        "original_weather_counts": {
            category: int(original_counts[category])
            for category in WEATHER_CATEGORIES
        },
        "shifted_weather_counts": {
            category: int(final_counts[category])
            for category in WEATHER_CATEGORIES
        },
    }

    return shifted, summary

def build_drift_table(reference, current):
    """Build a complete drift comparison for seven inputs."""

    from src.features import RAW_INPUT_COLUMNS

    required_columns = NUMERIC_FEATURES + ["weather"]

    for column in required_columns:

        if (
            column not in reference.columns
            or column not in current.columns
        ):
            raise ValueError(
                f"Required monitoring column missing: {column}"
            )

    rows = []

    # Six numeric inputs
    for feature in NUMERIC_FEATURES:

        result = numeric_drift(
            reference[feature],
            current[feature],
        )

        rows.append({
            "feature": feature,
            "feature_status": (
                "Model feature"
                if feature in RAW_INPUT_COLUMNS
                else "Not a model feature"
            ),
            "reference_count": result["reference_count"],
            "current_count": result["current_count"],
            "bins": result["bins"],
            "ks_statistic": result["ks_statistic"],
            "ks_p_value": result["ks_p_value"],
            "psi": result["psi"],
            "drift": result["drift"],
        })

    # Four-category weather PSI
    weather = categorical_weather_drift(
        reference["weather"],
        current["weather"],
    )

    rows.append({
        "feature": "weather",
        "feature_status": (
            "Model feature"
            if "weather" in RAW_INPUT_COLUMNS
            else "Not a model feature"
        ),
        "reference_count": weather["reference_count"],
        "current_count": weather["current_count"],
        "bins": weather["bins"],
        "ks_statistic": weather["ks_statistic"],
        "ks_p_value": weather["ks_p_value"],
        "psi": weather["psi"],
        "drift": weather["drift"],
    })

    table = pd.DataFrame(rows)

    assert len(table) == 7
    assert table["feature"].is_unique

    assert np.isfinite(
        table["psi"].to_numpy()
    ).all()

    return table


def print_drift_table(table, title):
    """Print a drift table with readable numerical precision."""

    print(f"\n=== {title} ===")

    display = table.copy()

    display["ks_statistic"] = (
        display["ks_statistic"].map(
            lambda value: (
                "N/A"
                if pd.isna(value)
                else f"{value:.9f}"
            )
        )
    )

    display["ks_p_value"] = (
        display["ks_p_value"].map(
            lambda value: (
                "N/A"
                if pd.isna(value)
                else f"{value:.9e}"
            )
        )
    )

    display["psi"] = display["psi"].map(
        lambda value: f"{value:.9f}"
    )

    print(display.to_string(index=False))


def main():
    """Run original and shifted drift comparisons."""

    import json

    print("=== E5 DATA DRIFT ANALYSIS ===")

    reference = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    print("Reference rows:", len(reference))
    print("Original test rows:", len(test))

    original_table = build_drift_table(
        reference,
        test,
    )

    shifted, summary = create_shifted_test(
        test,
        random_seed=RANDOM_SEED,
    )

    shifted_table = build_drift_table(
        reference,
        shifted,
    )

    print("\n=== SHIFT SIMULATION SUMMARY ===")

    print(json.dumps(summary, indent=2))

    print_drift_table(
        original_table,
        "TABLE A: TRAIN VS ORIGINAL TEST",
    )

    print_drift_table(
        shifted_table,
        "TABLE B: TRAIN VS SHIFTED TEST",
    )

    print("\n=== WEATHER CATEGORY COUNTS ===")

    weather_table = pd.DataFrame({
        "reference": weather_counts(
            reference["weather"]
        ),
        "original_test": weather_counts(
            test["weather"]
        ),
        "shifted_test": weather_counts(
            shifted["weather"]
        ),
    })

    print(weather_table.to_string())

    # Check official acceptance thresholds
    assert len(original_table) == 7
    assert len(shifted_table) == 7

    assert (
        original_table["psi"] <= 0.2
    ).all(), "Unexpected significant original-data drift."

    shifted_distance = shifted_table.loc[
        shifted_table["feature"] == "distance_km",
        "psi",
    ].iloc[0]

    assert shifted_distance > 0.2, (
        "Expected significant shifted distance drift."
    )

    original_significant = original_table.loc[
        original_table["psi"] > 0.2,
        "feature",
    ].tolist()

    shifted_significant = shifted_table.loc[
        shifted_table["psi"] > 0.2,
        "feature",
    ].tolist()

    print("\n=== DRIFT ACCEPTANCE SUMMARY ===")

    print(
        "Original significant drift features:",
        original_significant,
    )

    print(
        "Shifted significant drift features:",
        shifted_significant,
    )

    print("All six numeric inputs monitored: PASS")
    print("Four-category weather PSI: PASS")
    print("Actual bin counts reported: PASS")
    print("Excluded model feature identified: PASS")
    print("Original comparison has no significant drift: PASS")
    print("Shifted distance shows significant drift: PASS")

    print("\nAll E5 drift comparison checks passed.")


if __name__ == "__main__":
    main()