"""Regression checks for Part C contamination sensitivity and masking."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew, zscore
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.anomaly_detection import ANOMALY_FEATURES, prepare_anomaly_orders
from src.anomaly_sensitivity import (
    CONTAMINATIONS,
    fit_contamination_sweep,
    evaluate_contamination_sweep,
    analyze_masking,
    demonstrate_masking,
)
from scripts.partC_customer_intelligence import (
    REPORT_PATH,
    run_c3,
    run_c4,
    build_c4_report,
    build_c4_recommendation,
)


def main():
    protected = [
        Path("data/train.csv"), Path("data/test.csv"),
        Path("data/anomaly_truth.csv"), Path("data/train_imputed.csv"),
        Path("data/customers.csv"), Path("reports/partA_data_audit.md"),
        REPORT_PATH, Path("scripts/partC_customer_intelligence.py"),
        Path("src/customer_segmentation.py"), Path("src/anomaly_detection.py"),
        Path("src/anomaly_sensitivity.py"), Path("tests/partC_segmentation_checks.py"),
        Path("tests/partC_anomaly_checks.py"), Path(__file__),
    ]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    train, test = pd.read_csv(protected[0]), pd.read_csv(protected[1])
    original_train, original_test = train.copy(deep=True), test.copy(deep=True)
    orders, imputation = prepare_anomaly_orders(train, test)
    original_orders = orders.copy(deep=True)
    X = orders[ANOMALY_FEATURES].copy()
    assert orders.shape == (11960, 17) and orders["order_id"].is_unique
    assert imputation["Missing_Before"].sum() == 1198
    assert imputation["Missing_After"].sum() == 0
    assert X.shape == (11960, 5) and np.isfinite(X.to_numpy()).all()
    assert CONTAMINATIONS == (0.005, 0.01, 0.02)
    assert ANOMALY_FEATURES == ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    print("1. Combined orders and sensitivity configuration: PASS")

    # Fit all predictions before loading ground truth for evaluation.
    runs = fit_contamination_sweep(orders)
    assert tuple(runs) == CONTAMINATIONS
    frozen = {c: {"flags": r["flags"].copy(), "scores": r["scores"].copy(),
                  "offset": r["offset"]} for c, r in runs.items()}
    for c, count, offset in zip(CONTAMINATIONS, [60, 120, 240],
                               [-0.7080908386901702, -0.6573502265512327, -0.5842179922778212]):
        r = runs[c]
        assert r["flags"].dtype == bool and r["flags"].sum() == count
        np.testing.assert_allclose(r["offset"], offset, atol=1e-10, rtol=0)
        np.testing.assert_allclose(r["offset"], np.percentile(r["scores"], c * 100), atol=1e-10, rtol=0)
        np.testing.assert_array_equal(r["flags"], r["scores"] < r["offset"])
    print("2. Historical counts, offsets and strict thresholds: PASS")

    for c in CONTAMINATIONS:
        reference = IsolationForest(n_estimators=100, contamination=c, random_state=42, n_jobs=1)
        np.testing.assert_array_equal(runs[c]["flags"], reference.fit_predict(X) == -1)
        np.testing.assert_allclose(runs[c]["scores"], reference.score_samples(X), atol=1e-10, rtol=0)
        np.testing.assert_allclose(runs[c]["offset"], reference.offset_, atol=1e-10, rtol=0)
    print("3. Three independent same-seed Isolation Forest fits: PASS")

    for c in CONTAMINATIONS:
        np.testing.assert_allclose(runs[c]["scores"], runs[0.01]["scores"], atol=1e-10, rtol=0)
    for low, high in zip(CONTAMINATIONS, CONTAMINATIONS[1:]):
        assert runs[low]["offset"] <= runs[high]["offset"]
        assert np.all(~runs[low]["flags"] | runs[high]["flags"])
    print("4. Score invariance and nested flag sets: PASS")

    truth = pd.read_csv(protected[2])
    original_truth = truth.copy(deep=True)
    assert truth.shape == (120, 1) and truth["order_id"].is_unique
    y_true = orders["order_id"].isin(truth["order_id"]).to_numpy(dtype=int)
    assert y_true.sum() == 120
    comparison, transitions = evaluate_contamination_sweep(orders, runs, truth)
    counts = ["Flagged_Count", "TP", "FP", "FN", "TN"]
    metrics = ["Precision", "Recall", "F1"]
    assert comparison["Contamination"].tolist() == list(CONTAMINATIONS)
    np.testing.assert_array_equal(comparison[counts], [
        [60, 60, 0, 60, 11840], [120, 117, 3, 3, 11837], [240, 120, 120, 0, 11720],
    ])
    np.testing.assert_allclose(comparison[metrics], [
        [1., .5, 2 / 3], [.975, .975, .975], [.5, 1., 2 / 3],
    ], atol=1e-12, rtol=0)
    print("5. Historical truth-based sensitivity results: PASS")

    for row in comparison.itertuples(index=False):
        flags = runs[row.Contamination]["flags"]
        tn, fp, fn, tp = confusion_matrix(y_true, flags.astype(int), labels=[0, 1]).ravel()
        assert (row.TN, row.FP, row.FN, row.TP) == (tn, fp, fn, tp)
        p, r, f, _ = precision_recall_fscore_support(y_true, flags.astype(int), average="binary", zero_division=0)
        np.testing.assert_allclose([row.Precision, row.Recall, row.F1], [p, r, f], atol=1e-12, rtol=0)
        np.testing.assert_allclose(row.Flagged_Pct, flags.mean() * 100, atol=1e-12, rtol=0)
    shuffled = truth.sample(frac=1, random_state=42).reset_index(drop=True)
    shuffled_comparison, shuffled_transitions = evaluate_contamination_sweep(orders, runs, shuffled)
    pd.testing.assert_frame_equal(comparison, shuffled_comparison)
    pd.testing.assert_frame_equal(transitions, shuffled_transitions)
    print("6. Independent metrics and truth row-order invariance: PASS")

    np.testing.assert_array_equal(transitions[["Additional_Flags", "Additional_TP", "Additional_FP"]], [[60, 57, 3], [120, 3, 117]])
    for row in transitions.to_dict("records"):
        added = runs[row["To"]]["flags"] & ~runs[row["From"]]["flags"]
        assert row["Additional_Flags"] == added.sum()
        assert row["Additional_TP"] == (added & (y_true == 1)).sum()
        assert row["Additional_FP"] == (added & (y_true == 0)).sum()
    print("7. Independent incremental detection outcomes: PASS")

    c3 = run_c3()
    baseline = c3["comparison"].set_index("Method").loc["Isolation Forest"]
    current = comparison.set_index("Contamination").loc[0.01]
    np.testing.assert_allclose(current[counts + metrics].to_numpy(dtype=float), baseline[counts + metrics].to_numpy(dtype=float), atol=1e-12, rtol=0)
    np.testing.assert_allclose(current["Offset"], c3["offset"], atol=1e-10, rtol=0)
    assert comparison.loc[comparison["F1"].idxmax(), "Contamination"] == 0.01
    print("8. C3 baseline consistency and best Isolation Forest setting: PASS")

    training = pd.read_csv(protected[3])["order_value_inr"]
    original_training = training.copy(deep=True)
    assert len(training) == 9568
    masking = analyze_masking(orders, training)
    np.testing.assert_allclose([masking["training_skew"], masking["training_log_skew"]], [10.577800763130497, .6740517240349297], atol=1e-10, rtol=0)
    np.testing.assert_allclose([masking["training_skew"], masking["training_log_skew"]], [skew(training, bias=False), skew(np.log1p(training), bias=False)], atol=1e-10, rtol=0)
    print("9. Independent Part A training skewness reproduction: PASS")

    values = orders["order_value_inr"].to_numpy(dtype=float)
    scores = zscore(values, ddof=0)
    flags = np.abs(scores) > 3
    distribution = masking["distribution"]
    assert distribution["Orders"].tolist() == [11960, 11840, 120]
    columns = ["Mean", "Median", "Population_Std", "Skewness", "Upper_3Sigma", "Minimum", "Maximum"]
    for row, sample in zip(distribution.to_dict("records"), [values, values[~flags], values[flags]]):
        mean, std = sample.mean(), sample.std(ddof=0)
        np.testing.assert_allclose([row[k] for k in columns], [mean, np.median(sample), std, skew(sample, bias=False), mean + 3 * std, sample.min(), sample.max()], atol=1e-8, rtol=0)
    print("10. Independent distribution statistics: PASS")

    expected = {"mean_ratio": 1.343492345493575, "std_ratio": 6.292500012654018,
                "threshold_increase": 7127.265519695249, "min_flagged_abs_z": 4.866947823402359,
                "max_unflagged_abs_z": .6315831381779973, "min_flagged_value": 14264., "max_unflagged_value": 2738.}
    for key, value in expected.items():
        np.testing.assert_allclose(masking[key], value, atol=1e-8, rtol=0)
    assert np.array_equal(flags, y_true.astype(bool))
    assert masking["min_flagged_abs_z"] > 3 and masking["max_unflagged_abs_z"] <= 3
    print("11. Masking influence and injected-anomaly separation: PASS")

    example = demonstrate_masking()
    assert example["Extreme_Count"].tolist() == [1, 5, 10, 20]
    assert example["Flagged"].tolist() == [True, True, False, False]
    p = example["Extreme_Count"].to_numpy() / 100
    np.testing.assert_allclose(example["Mean"], 500 + 19500 * p, atol=1e-10, rtol=0)
    np.testing.assert_allclose(example["Population_Std"], 19500 * np.sqrt(p * (1 - p)), atol=1e-10, rtol=0)
    np.testing.assert_allclose(example["Extreme_Z"], np.sqrt((1 - p) / p), atol=1e-10, rtol=0)
    print("12. Controlled masking and strict boundary: PASS")

    fresh = run_c4(c3)
    pd.testing.assert_frame_equal(fresh["comparison"], comparison)
    pd.testing.assert_frame_equal(fresh["transitions"], transitions)
    pd.testing.assert_frame_equal(fresh["masking"]["distribution"], distribution)
    pd.testing.assert_frame_equal(fresh["example"], example)
    report = REPORT_PATH.read_text(encoding="utf-8")
    marker = "\n## C4 "
    assert report.count(marker) == 1
    c5_marker = "\n## C5 "
    assert report.count(c5_marker) == 1
    section = "## C4 " + report.split(marker, 1)[1].split(c5_marker, 1)[0]
    assert section == build_c4_report(fresh)
    header = "| Contamination | Flagged count | True positives | Precision | Recall | F1 |"
    lines = section.splitlines()
    assert lines.count(header) == 1
    start = lines.index(header) + 2
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append([float(cell.strip()) for cell in line.strip("|").split("|")])
    assert len(rows) == 3
    np.testing.assert_allclose(rows, comparison[["Contamination", "Flagged_Count", "TP"] + metrics], atol=1e-10, rtol=0)
    print("13. Exact C4 report reproduction and official sensitivity table: PASS")

    paragraph = section.split("### Deployment recommendation and limitations\n\n", 1)[1].split("\n\n", 1)[0]
    assert paragraph == build_c4_recommendation(fresh)
    assert 0 < len(paragraph.split()) <= 120
    assert f"Recommendation word count: {len(paragraph.split())} (maximum 120)." in section
    for evidence in ["Z-score", "0.975", "10.577801", "mean and standard deviation", "masking anomalies", "no injected anomalies were missed"]:
        assert evidence in paragraph
    print("14. Deployment evidence and 120-word limit: PASS")

    pd.testing.assert_frame_equal(train, original_train)
    pd.testing.assert_frame_equal(test, original_test)
    pd.testing.assert_frame_equal(orders, original_orders)
    pd.testing.assert_frame_equal(truth, original_truth)
    pd.testing.assert_series_equal(training, original_training)
    for c in CONTAMINATIONS:
        np.testing.assert_array_equal(runs[c]["flags"], frozen[c]["flags"])
        np.testing.assert_array_equal(runs[c]["scores"], frozen[c]["scores"])
        assert runs[c]["offset"] == frozen[c]["offset"]
    for path in protected:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before[path], str(path)
    print(f"15. Original inputs, predictions and all {len(protected)} protected files unchanged: PASS")
    print("\nAll 15 C4 sensitivity verification checks passed.")


if __name__ == "__main__":
    main()
