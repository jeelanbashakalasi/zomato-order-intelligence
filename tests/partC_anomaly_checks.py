"""Regression checks for Part C abnormal-basket detection."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import zscore
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.anomaly_detection import (
    ANOMALY_FEATURES,
    prepare_anomaly_orders,
    detect_zscore,
    detect_iqr,
    detect_isolation_forest,
    score_anomaly_detectors,
)
from scripts.partC_customer_intelligence import (
    REPORT_PATH,
    run_c3,
    build_c3_report,
)


def main():
    protected = [
        Path("data/train.csv"), Path("data/test.csv"),
        Path("data/anomaly_truth.csv"), Path("src/customer_segmentation.py"),
        Path("src/anomaly_detection.py"), Path("scripts/partC_customer_intelligence.py"),
        Path("tests/partC_segmentation_checks.py"), Path(__file__), REPORT_PATH,
    ]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    train = pd.read_csv(protected[0])
    test = pd.read_csv(protected[1])
    original_train, original_test = train.copy(deep=True), test.copy(deep=True)
    orders, summary = prepare_anomaly_orders(train, test)
    combined = pd.concat([train, test], ignore_index=True)

    assert train.shape == (9568, 17) and test.shape == (2392, 17)
    assert orders.shape == (11960, 17) and orders["order_id"].is_unique
    pd.testing.assert_series_equal(orders["order_id"], combined["order_id"])
    assert summary.index.tolist() == ["distance_km", "prep_time_min", "rider_load"]
    np.testing.assert_array_equal(summary["Missing_Before"], [479, 360, 359])
    np.testing.assert_allclose(summary["Combined_Median"], [3.55, 18.2, 2.0], atol=1e-10, rtol=0)
    assert summary["Missing_After"].sum() == 0
    print("1. Combined orders and historical medians: PASS")

    reference = combined.copy(deep=True)
    for column in combined.select_dtypes(include="number").columns:
        reference[column] = combined[column].fillna(np.median(combined[column].dropna()))
    pd.testing.assert_frame_equal(orders, reference)
    assert orders["weather"].isna().sum() == 239
    print("2. Independent imputation and observed-value preservation: PASS")

    original_orders = orders.copy(deep=True)
    values = orders["order_value_inr"].to_numpy(dtype=float)
    z_flags, z_scores, z_stats = detect_zscore(orders)
    np.testing.assert_allclose(z_scores, zscore(values, ddof=0), atol=1e-10, rtol=0)
    np.testing.assert_array_equal(z_flags, np.abs(z_scores) > 3)
    np.testing.assert_allclose(
        [z_stats[k] for k in ["mean", "std", "lower_threshold", "upper_threshold"]],
        [1019.2277591973, 2721.3713237516, -7144.8862120576, 9183.3417304523],
        atol=1e-8, rtol=0,
    )
    assert z_flags.sum() == 120
    print("3. Z-score statistics and independent flags: PASS")

    # Mean 0, population standard deviation 1; exactly +/-3 are not flagged.
    boundary = pd.DataFrame({"order_value_inr": [-3.0, 3.0] + [0.0] * 16})
    boundary_flags, boundary_scores, _ = detect_zscore(boundary)
    np.testing.assert_array_equal(boundary_scores[:2], [-3., 3.])
    assert not boundary_flags.any()
    print("4. Strict Z-score boundary: PASS")

    iqr_flags, iqr_stats = detect_iqr(orders)
    q1, q3 = orders["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    np.testing.assert_array_equal(iqr_flags, (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr))
    np.testing.assert_allclose(
        [iqr_stats[k] for k in ["q1", "median", "q3", "iqr", "lower_fence", "upper_fence"]],
        [405., 710., 1064., 659., -583.5, 2052.5], atol=1e-10, rtol=0,
    )
    assert iqr_flags.sum() == 156
    print("5. IQR statistics and independent flags: PASS")

    boundary = pd.DataFrame({"order_value_inr": [-5, -4, 2, 2, 2, 2, 4, 6, 6, 6, 6, 12, 13]})
    boundary_flags, stats = detect_iqr(boundary)
    assert stats["lower_fence"] == -4 and stats["upper_fence"] == 12
    np.testing.assert_array_equal(boundary_flags, [True] + [False] * 11 + [True])
    print("6. Strict IQR boundary: PASS")

    features = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    assert ANOMALY_FEATURES == features
    X = orders[features].copy()
    assert X.shape == (11960, 5) and np.isfinite(X.to_numpy()).all()
    if_flags, if_scores, model = detect_isolation_forest(orders)
    assert list(model.feature_names_in_) == features
    assert model.contamination == 0.01 and model.random_state == 42
    assert len(model.estimators_) == model.n_estimators == 100 and model.max_samples_ == 256
    print("7. Isolation Forest feature contract and configuration: PASS")

    np.testing.assert_allclose(model.offset_, np.percentile(if_scores, 1), atol=1e-10, rtol=0)
    np.testing.assert_array_equal(if_flags, model.decision_function(X) < 0)
    np.testing.assert_array_equal(if_flags, if_scores < model.offset_)
    np.testing.assert_allclose(
        [model.offset_, if_scores.min(), if_scores.max()],
        [-0.6573502265512327, -0.7547391208974358, -0.37601439026649064],
        atol=1e-10, rtol=0,
    )
    assert if_flags.sum() == 120
    print("8. Isolation Forest threshold and historical scores: PASS")

    fresh_model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42, n_jobs=1)
    np.testing.assert_array_equal(if_flags, fresh_model.fit_predict(X) == -1)
    np.testing.assert_allclose(if_scores, fresh_model.score_samples(X), atol=1e-10, rtol=0)
    print("9. Independent same-seed Isolation Forest reproduction: PASS")

    predictions = {"Z-score": z_flags, "IQR": iqr_flags, "Isolation Forest": if_flags}
    original_predictions = {name: flags.copy() for name, flags in predictions.items()}
    truth = pd.read_csv(protected[2])
    original_truth = truth.copy(deep=True)
    assert truth.shape == (120, 1) and truth["order_id"].is_unique
    y_true = orders["order_id"].isin(truth["order_id"]).to_numpy(dtype=int)
    assert y_true.sum() == 120
    result = score_anomaly_detectors(orders, predictions, truth)
    assert result["Method"].tolist() == list(predictions)
    count_cols = ["Flagged_Count", "TP", "FP", "FN", "TN"]
    metric_cols = ["Precision", "Recall", "F1"]
    np.testing.assert_array_equal(result[count_cols], [
        [120, 120, 0, 0, 11840], [156, 120, 36, 0, 11804], [120, 117, 3, 3, 11837],
    ])
    np.testing.assert_allclose(result[metric_cols], [
        [1., 1., 1.], [120 / 156, 1., 240 / 276], [0.975, 0.975, 0.975],
    ], atol=1e-12, rtol=0)
    print("10. Historical truth coverage and evaluation results: PASS")

    for row, flags in zip(result.itertuples(index=False), predictions.values()):
        tn, fp, fn, tp = confusion_matrix(y_true, flags.astype(int), labels=[0, 1]).ravel()
        assert (row.TN, row.FP, row.FN, row.TP) == (tn, fp, fn, tp)
        p, r, f, _ = precision_recall_fscore_support(y_true, flags.astype(int), average="binary", zero_division=0)
        np.testing.assert_allclose([row.Precision, row.Recall, row.F1], [p, r, f], atol=1e-12, rtol=0)
    print("11. Independent confusion counts and metrics: PASS")

    assert (z_flags & iqr_flags).sum() == 120
    assert (z_flags & if_flags).sum() == 117
    assert (iqr_flags & if_flags).sum() == 117
    shuffled = truth.sample(frac=1, random_state=42).reset_index(drop=True)
    pd.testing.assert_frame_equal(result, score_anomaly_detectors(orders, predictions, shuffled))
    print("12. Detector overlaps and truth row-order independence: PASS")

    empty = score_anomaly_detectors(orders, {"None": np.zeros(len(orders), dtype=bool)}, truth)
    np.testing.assert_array_equal(empty[count_cols], [[0, 0, 0, 120, 11840]])
    np.testing.assert_array_equal(empty[metric_cols], [[0., 0., 0.]])
    print("13. Zero flagged orders handled correctly: PASS")

    fresh = run_c3()
    pd.testing.assert_frame_equal(fresh["comparison"], result)
    report = REPORT_PATH.read_text(encoding="utf-8")
    marker = "\n## C3 "
    assert report.count(marker) == 1
    c4_marker = "\n## C4 "
    assert report.count(c4_marker) == 1
    c3 = "## C3 " + report.split(marker, 1)[1].split(c4_marker, 1)[0]
    assert c3 == build_c3_report(fresh)
    print("14. Exact C3 report reproduction: PASS")

    pd.testing.assert_frame_equal(train, original_train)
    pd.testing.assert_frame_equal(test, original_test)
    pd.testing.assert_frame_equal(orders, original_orders)
    pd.testing.assert_frame_equal(truth, original_truth)
    for name, flags in predictions.items():
        np.testing.assert_array_equal(flags, original_predictions[name])
    print("15. Original inputs and predictions unchanged: PASS")

    for path in protected:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before[path], str(path)
    print("16. All nine protected file hashes unchanged: PASS")
    print("\nAll 16 C3 anomaly verification checks passed.")


if __name__ == "__main__":
    main()
