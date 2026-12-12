"""Reusable abnormal-basket detection utilities for Part C."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)


RANDOM_STATE = 42
ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]


def prepare_anomaly_orders(train, test):
    """Combine cleaned splits and impute missing numeric values."""
    assert train.columns.equals(test.columns)
    assert len(train) > 0 and len(test) > 0
    required = ["order_id"] + ANOMALY_FEATURES
    assert set(required).issubset(train.columns)

    combined = pd.concat([train, test], ignore_index=True)
    assert combined["order_id"].notna().all()
    assert combined["order_id"].is_unique
    assert len(combined) == len(train) + len(test)

    numeric = combined.select_dtypes(include="number").columns
    assert set(ANOMALY_FEATURES).issubset(numeric)
    missing_before = combined[numeric].isna().sum()
    columns = missing_before[missing_before > 0].index.tolist()

    # Learn medians from combined cleaned orders, for Part C only.
    medians = combined[columns].median()
    assert np.isfinite(medians.to_numpy(dtype=float)).all()

    imputed = combined.copy(deep=True)
    imputed[columns] = imputed[columns].fillna(medians)
    missing_after = imputed[numeric].isna().sum()
    assert missing_after.sum() == 0
    assert np.isfinite(imputed[ANOMALY_FEATURES].to_numpy(dtype=float)).all()

    summary = pd.DataFrame({
        "Missing_Before": missing_before[columns],
        "Combined_Median": medians,
        "Missing_After": missing_after[columns],
    })
    return imputed, summary


def detect_zscore(orders):
    """Flag absolute population Z-scores strictly above three."""
    values = orders["order_value_inr"].to_numpy(dtype=float)
    assert values.size > 0 and np.isfinite(values).all()
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=0))
    assert std > 0, "Z-score requires nonzero standard deviation."

    scores = (values - mean) / std
    flags = np.abs(scores) > 3.0
    stats = {
        "mean": mean,
        "std": std,
        "lower_threshold": mean - 3 * std,
        "upper_threshold": mean + 3 * std,
    }
    return flags, scores, stats


def detect_iqr(orders):
    """Flag order values strictly outside the 1.5-IQR fences."""
    values = orders["order_value_inr"].to_numpy(dtype=float)
    assert values.size > 0 and np.isfinite(values).all()
    q1, median, q3 = np.percentile(values, [25, 50, 75], method="linear")
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    flags = (values < lower) | (values > upper)
    stats = {
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower_fence": float(lower),
        "upper_fence": float(upper),
    }
    return flags, stats


def detect_isolation_forest(orders, contamination=0.01):
    """Fit an unsupervised detector using only the five required features."""
    X = orders[ANOMALY_FEATURES].copy()
    assert len(X) > 0
    assert np.isfinite(X.to_numpy(dtype=float)).all()

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    flags = model.fit_predict(X) == -1
    scores = model.score_samples(X)
    return flags, scores, model


def score_anomaly_detectors(orders, predictions, truth):
    """Score fixed Boolean predictions against injected anomaly IDs."""
    assert orders["order_id"].notna().all()
    assert orders["order_id"].is_unique
    assert list(truth.columns) == ["order_id"]
    assert truth["order_id"].notna().all()
    assert truth["order_id"].is_unique
    assert predictions

    all_ids = set(orders["order_id"])
    truth_ids = set(truth["order_id"])
    assert truth_ids and truth_ids.issubset(all_ids)
    y_true = orders["order_id"].isin(truth_ids).to_numpy(dtype=int)
    rows = []

    for name, flags in predictions.items():
        flags = np.asarray(flags)
        assert flags.shape == (len(orders),)
        assert flags.dtype == bool
        flagged_ids = set(orders.loc[flags, "order_id"])

        tp = len(flagged_ids & truth_ids)
        fp = len(flagged_ids - truth_ids)
        fn = len(truth_ids - flagged_ids)
        tn = len(all_ids - (flagged_ids | truth_ids))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        # Verify manual evaluation against scikit-learn.
        y_pred = flags.astype(int)
        np.testing.assert_array_equal(
            confusion_matrix(y_true, y_pred, labels=[0, 1]),
            [[tn, fp], [fn, tp]],
        )
        np.testing.assert_allclose(
            [precision, recall, f1],
            [
                precision_score(y_true, y_pred, zero_division=0),
                recall_score(y_true, y_pred, zero_division=0),
                f1_score(y_true, y_pred, zero_division=0),
            ],
            atol=1e-12,
            rtol=0,
        )
        assert tp + fp == int(flags.sum())
        assert tp + fn == len(truth_ids)
        assert tp + fp + fn + tn == len(orders)

        rows.append({
            "Method": name,
            "Flagged_Count": len(flagged_ids),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
        })

    return pd.DataFrame(rows)