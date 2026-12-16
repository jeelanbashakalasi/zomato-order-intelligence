"""Responsible AI evaluation for the saved cancellation model."""

import json

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix
from src.features import RAW_INPUT_COLUMNS


CITY_NAMES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai",
    "Pune",
]

SELECTION_RATIO_LIMIT = 0.80


def safe_rate(numerator, denominator):
    """Return a rate, or NaN when the denominator is zero."""

    if denominator == 0:
        return float("nan")

    return float(numerator / denominator)


def classification_counts(y_true, flags):
    """Calculate confusion counts and classification rates."""

    y_true = np.asarray(y_true)
    flags = np.asarray(flags)

    assert y_true.ndim == 1
    assert y_true.shape == flags.shape
    assert len(y_true) > 0

    assert np.isin(y_true, [0, 1]).all()
    assert np.isin(flags, [0, 1]).all()

    tn = int(
        ((y_true == 0) & (flags == 0)).sum()
    )

    fp = int(
        ((y_true == 0) & (flags == 1)).sum()
    )

    fn = int(
        ((y_true == 1) & (flags == 0)).sum()
    )

    tp = int(
        ((y_true == 1) & (flags == 1)).sum()
    )

    total = len(y_true)

    assert tn + fp + fn + tp == total

    # Independent library confusion-matrix verification
    expected = confusion_matrix(
        y_true,
        flags,
        labels=[0, 1],
    ).ravel()

    np.testing.assert_array_equal(
        [tn, fp, fn, tp],
        expected,
    )

    return {
        "total_orders": total,
        "actual_cancelled": tp + fn,
        "actual_not_cancelled": tn + fp,
        "flagged_orders": tp + fp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "actual_cancel_rate": safe_rate(tp + fn, total),
        "selection_rate": safe_rate(tp + fp, total),
        "tpr": safe_rate(tp, tp + fn),
        "fpr": safe_rate(fp, fp + tn),
        "precision": safe_rate(tp, tp + fp),
    }


def fairness_by_city(
    y_true,
    probabilities,
    cities,
    threshold,
):
    """Evaluate city-wise fairness at a fixed threshold."""

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    cities = np.asarray(cities)

    if not (
        y_true.ndim == 1
        and y_true.shape == probabilities.shape
        and y_true.shape == cities.shape
        and len(y_true) > 0
    ):
        raise ValueError(
            "Fairness inputs must have matching nonempty shapes."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Expected binary labels.")

    if not (
        np.isfinite(probabilities).all()
        and ((probabilities >= 0) &
             (probabilities <= 1)).all()
    ):
        raise ValueError("Invalid probabilities.")

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold.")

    if pd.isna(cities).any():
        raise ValueError("Missing city labels.")

    if set(cities) != set(CITY_NAMES):
        raise ValueError("Expected all five cities.")

    # Preserve the original B14 decision convention
    flags = (
        probabilities > threshold
    ).astype(int)

    rows = []

    for city in CITY_NAMES:

        mask = cities == city

        metrics = classification_counts(
            y_true[mask],
            flags[mask],
        )

        rows.append({
            "city": city,
            **metrics,
        })

    table = pd.DataFrame(rows)

    overall = classification_counts(
        y_true,
        flags,
    )

    # Verify that the five groups reconstruct the total
    count_columns = [
        "total_orders",
        "actual_cancelled",
        "actual_not_cancelled",
        "flagged_orders",
        "tn",
        "fp",
        "fn",
        "tp",
    ]

    for column in count_columns:

        assert int(
            table[column].sum()
        ) == overall[column]

    selections = table["selection_rate"]

    min_selection = float(
        selections.min()
    )

    max_selection = float(
        selections.max()
    )

    selection_ratio = safe_rate(
        min_selection,
        max_selection,
    )

    tpr = table["tpr"]

    # Do not hide undefined TPRs from empty positive groups
    if tpr.isna().any():

        equal_opportunity_difference = float("nan")

    else:

        equal_opportunity_difference = float(
            tpr.max() - tpr.min()
        )

    summary = {
        "threshold": float(threshold),

        "demographic_parity_difference": (
            max_selection - min_selection
        ),

        "equal_opportunity_difference": (
            equal_opportunity_difference
        ),

        "selection_ratio": selection_ratio,

        "selection_ratio_flagged": (
            None
            if np.isnan(selection_ratio)
            else bool(
                selection_ratio < SELECTION_RATIO_LIMIT
            )
        ),

        "lowest_selection_city": (
            table.loc[
                selections.idxmin(),
                "city",
            ]
        ),

        "highest_selection_city": (
            table.loc[
                selections.idxmax(),
                "city",
            ]
        ),

        "minimum_positive_count": int(
            table["actual_cancelled"].min()
        ),

        "maximum_positive_count": int(
            table["actual_cancelled"].max()
        ),

        "threshold_ties": int(
            (probabilities == threshold).sum()
        ),
    }

    return table, summary, overall


def evaluate_saved_cancel_model():
    """Run fairness analysis without refitting or tuning."""

    test = pd.read_csv("data/test.csv")

    pipeline = joblib.load(
        "models/cancel_pipeline.joblib"
    )

    threshold_data = json.loads(
        Path(
            "models/cancel_threshold.json"
        ).read_text(encoding="utf-8")
    )

    threshold = float(
        threshold_data["threshold"]
    )

    assert pipeline.classes_.tolist() == [0, 1]

    probabilities = pipeline.predict_proba(
        test[RAW_INPUT_COLUMNS]
    )[:, 1]

    table, summary, overall = fairness_by_city(
        test["cancelled"].to_numpy(),
        probabilities,
        test["city"].to_numpy(),
        threshold,
    )

    return table, summary, overall


def main():
    """Print the complete city fairness evaluation."""

    table, summary, overall = (
        evaluate_saved_cancel_model()
    )

    print("=== E6 CITY FAIRNESS ANALYSIS ===")

    print(
        "Saved threshold:",
        summary["threshold"],
    )

    print(
        "Decision rule: probability > threshold"
    )

    print("\n=== CITY CONFUSION COUNTS ===")

    count_columns = [
        "city",
        "total_orders",
        "actual_cancelled",
        "actual_not_cancelled",
        "flagged_orders",
        "tn",
        "fp",
        "fn",
        "tp",
    ]

    print(
        table[count_columns].to_string(
            index=False
        )
    )

    print("\n=== CITY FAIRNESS METRICS ===")

    rate_columns = [
        "city",
        "actual_cancel_rate",
        "selection_rate",
        "tpr",
        "fpr",
        "precision",
    ]

    print(
        table[rate_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.9f}",
            na_rep="N/A",
        )
    )

    print("\n=== OVERALL CLASSIFICATION RESULTS ===")

    print(
        json.dumps(
            overall,
            indent=2,
        )
    )

    print("\n=== FAIRNESS SUMMARY ===")

    print(
        "Demographic parity difference:",
        f"{summary['demographic_parity_difference']:.9f}",
    )

    print(
        "Equal opportunity difference:",
        f"{summary['equal_opportunity_difference']:.9f}",
    )

    print(
        "Selection ratio:",
        f"{summary['selection_ratio']:.9f}",
    )

    print(
        "Selection ratio below 0.80:",
        summary["selection_ratio_flagged"],
    )

    print(
        "Lowest selection city:",
        summary["lowest_selection_city"],
    )

    print(
        "Highest selection city:",
        summary["highest_selection_city"],
    )

    print(
        "Positive counts per city:",
        summary["minimum_positive_count"],
        "to",
        summary["maximum_positive_count"],
    )

    print(
        "Exact threshold ties:",
        summary["threshold_ties"],
    )

    print("\nFairness analysis completed successfully.")


if __name__ == "__main__":
    main()