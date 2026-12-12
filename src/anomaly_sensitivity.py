"""Reusable contamination sensitivity and masking diagnostics for Part C."""

import numpy as np
import pandas as pd

from src.anomaly_detection import (
    ANOMALY_FEATURES,
    RANDOM_STATE,
    detect_isolation_forest,
    detect_zscore,
    score_anomaly_detectors,
)


CONTAMINATIONS = (0.005, 0.01, 0.02)


def fit_contamination_sweep(orders):
    """Fit each configuration independently, without ground truth."""
    X = orders[ANOMALY_FEATURES]
    runs = {}
    for contamination in CONTAMINATIONS:
        flags, scores, model = detect_isolation_forest(orders, contamination)
        assert model.random_state == RANDOM_STATE
        assert model.contamination == contamination
        assert list(model.feature_names_in_) == ANOMALY_FEATURES
        assert flags.shape == scores.shape == (len(orders),)
        assert flags.dtype == bool and np.isfinite(scores).all()
        np.testing.assert_allclose(
            model.offset_, np.percentile(scores, contamination * 100),
            atol=1e-10, rtol=0,
        )
        np.testing.assert_array_equal(flags, scores < model.offset_)
        np.testing.assert_array_equal(flags, model.decision_function(X) < 0)
        runs[contamination] = {
            "flags": flags.copy(),
            "scores": scores.copy(),
            "offset": float(model.offset_),
        }

    baseline = runs[0.01]["scores"]
    for run in runs.values():
        np.testing.assert_allclose(run["scores"], baseline, atol=1e-10, rtol=0)
    for low, high in zip(CONTAMINATIONS, CONTAMINATIONS[1:]):
        assert runs[low]["offset"] <= runs[high]["offset"]
        assert np.all(~runs[low]["flags"] | runs[high]["flags"])
    return runs


def evaluate_contamination_sweep(orders, runs, truth):
    """Score frozen predictions and calculate incremental review outcomes."""
    assert tuple(runs) == CONTAMINATIONS
    predictions = {f"{c:g}": runs[c]["flags"] for c in CONTAMINATIONS}
    comparison = score_anomaly_detectors(orders, predictions, truth)
    comparison = comparison.rename(columns={"Method": "Contamination"})
    comparison["Contamination"] = comparison["Contamination"].astype(float)
    comparison["Offset"] = [runs[c]["offset"] for c in CONTAMINATIONS]
    comparison["Flagged_Pct"] = comparison["Flagged_Count"] / len(orders) * 100

    transitions = []
    for low, high in zip(CONTAMINATIONS, CONTAMINATIONS[1:]):
        old = comparison.loc[comparison["Contamination"] == low].iloc[0]
        new = comparison.loc[comparison["Contamination"] == high].iloc[0]
        added = int(new["Flagged_Count"] - old["Flagged_Count"])
        added_tp = int(new["TP"] - old["TP"])
        added_fp = int(new["FP"] - old["FP"])
        assert added_tp >= 0 and added_fp >= 0
        assert added == added_tp + added_fp
        transitions.append({
            "From": low, "To": high, "Additional_Flags": added,
            "Additional_TP": added_tp, "Additional_FP": added_fp,
        })
    return comparison, pd.DataFrame(transitions)


def summarize_values(label, values):
    """Calculate descriptive statistics using population standard deviation."""
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=0))
    return {
        "Dataset": label, "Orders": len(values), "Mean": mean,
        "Median": float(np.median(values)), "Population_Std": std,
        "Skewness": float(pd.Series(values).skew()),
        "Upper_3Sigma": mean + 3 * std,
        "Minimum": float(np.min(values)), "Maximum": float(np.max(values)),
    }


def analyze_masking(orders, training_values):
    """Compare descriptive subsets; never change the operational detector."""
    training_values = pd.Series(training_values, dtype=float)
    assert np.isfinite(training_values.to_numpy()).all()
    assert (training_values >= 0).all()
    values = orders["order_value_inr"].to_numpy(dtype=float)
    flags, scores, stats = detect_zscore(orders)
    assert flags.any() and (~flags).any(), "Both diagnostic subsets must be nonempty."

    full = summarize_values("All combined orders", values)
    unflagged = summarize_values("Without Z-score flags", values[~flags])
    flagged = summarize_values("Z-score flagged orders", values[flags])
    np.testing.assert_allclose(full["Mean"], stats["mean"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(full["Population_Std"], stats["std"], atol=1e-10, rtol=0)
    assert unflagged["Population_Std"] > 0

    return {
        "training_skew": float(training_values.skew()),
        "training_log_skew": float(np.log1p(training_values).skew()),
        "distribution": pd.DataFrame([full, unflagged, flagged]),
        "mean_ratio": full["Mean"] / unflagged["Mean"],
        "std_ratio": full["Population_Std"] / unflagged["Population_Std"],
        "threshold_increase": full["Upper_3Sigma"] - unflagged["Upper_3Sigma"],
        "min_flagged_abs_z": float(np.abs(scores[flags]).min()),
        "max_unflagged_abs_z": float(np.abs(scores[~flags]).max()),
        "min_flagged_value": flagged["Minimum"],
        "max_unflagged_value": unflagged["Maximum"],
    }


def demonstrate_masking():
    """Controlled two-value example, separate from project data."""
    rows = []
    for count in [1, 5, 10, 20]:
        values = np.array([500.0] * (100 - count) + [20000.0] * count)
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        z = (20000.0 - mean) / std
        rows.append({
            "Extreme_Count": count, "Mean": mean, "Population_Std": std,
            "Extreme_Z": z, "Flagged": bool(abs(z) > 3),
        })
    return pd.DataFrame(rows)
