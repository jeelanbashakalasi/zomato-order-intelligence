"""Part C: Customer Intelligence."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.customer_segmentation import (
    CUSTOMER_FEATURES,
    prepare_customer_features,
    fit_kmeans_models,
    compare_kmeans_models,
    build_segment_profiles,
    analyze_customer_pca,
)

from src.anomaly_detection import (
    ANOMALY_FEATURES,
    prepare_anomaly_orders,
    detect_zscore,
    detect_iqr,
    detect_isolation_forest,
    score_anomaly_detectors,
)


from src.anomaly_sensitivity import (
    fit_contamination_sweep,
    evaluate_contamination_sweep,
    analyze_masking,
    demonstrate_masking,
)


from src.restaurant_recommender import (
    RANDOM_STATE as RECOMMENDER_SEED,
    MAX_NEIGHBORS,
    summarize_sparsity,
    split_ratings,
    fit_recommender,
    evaluate_recommender,
    recommend_restaurants,
)


CUSTOMERS_PATH = Path("data/customers.csv")

REPORT_PATH = Path(
    "reports/partC_customer_intelligence.md"
)


def select_k(comparison):
    """Select K using the observed WCSS and Dunn evidence."""

    elbow_row = comparison.loc[
        comparison["WCSS_reduction_pct"].idxmax()
    ]

    dunn_row = comparison.loc[
        comparison["Dunn_Index"].idxmax()
    ]

    elbow_k = int(elbow_row["K"])
    dunn_k = int(dunn_row["K"])

    # Require agreement for this dataset.
    if elbow_k != dunn_k:
        raise ValueError(
            "WCSS and Dunn evidence disagree. "
            "Review the comparison before selecting K."
        )

    return elbow_k


def run_c1():
    """Execute the complete C1 segmentation workflow."""

    customers = pd.read_csv(CUSTOMERS_PATH)

    assert customers["customer_id"].is_unique

    scaled, scaler = prepare_customer_features(
        customers
    )

    models = fit_kmeans_models(scaled)

    comparison = compare_kmeans_models(
        scaled,
        models,
    )

    selected_k = select_k(comparison)

    return (
        customers,
        scaled,
        scaler,
        models,
        comparison,
        selected_k,
    )


def build_c1_report(comparison, selected_k, customer_count):
    """Generate the C1 Markdown report from computed results."""

    lines = [
        "# Part C — Customer Intelligence",
        "",
        "## C1 — Customer Segmentation",
        "",
        "### Dataset and preprocessing",
        "",
        f"- Source: `data/customers.csv`",
        f"- Total customers: {customer_count}",
        "- Learning type: Unsupervised learning",
        "- Selected behavioural features:",
    ]

    for feature in CUSTOMER_FEATURES:
        lines.append(f"  - `{feature}`")

    lines.extend([
        "",
        "Customer ID and city were excluded from clustering.",
        "The four behavioural features were standardised "
        "using StandardScaler before fitting K-Means.",
        "",
        "### Model configuration",
        "",
        "- Algorithm: K-Means",
        "- K values: 2, 3, 4, 5, 6, 7",
        "- Initialisations: 10",
        "- Random seed: 42",
        "- Distance metric: Euclidean",
        "",
        "### WCSS and Dunn index comparison",
        "",
        "WCSS measures the sum of squared distances "
        "from customers to their assigned cluster centroids.",
        "",
        "The Dunn index is calculated directly from its "
        "definition: the minimum distance between points "
        "in different clusters divided by the maximum "
        "distance between two points in the same cluster.",
        "",
        "| K | WCSS | WCSS reduction (%) | Dunn index |",
        "|---:|---:|---:|---:|",
    ])

    for row in comparison.itertuples(index=False):
        reduction = (
            "-"
            if pd.isna(row.WCSS_reduction_pct)
            else f"{row.WCSS_reduction_pct:.6f}"
        )

        lines.append(
            f"| {row.K} | {row.WCSS:.6f} | "
            f"{reduction} | {row.Dunn_Index:.6f} |"
        )

    chosen = comparison.loc[
        comparison["K"] == selected_k
    ].iloc[0]

    lines.extend([
        "",
        "### Final K selection",
        "",
        f"Selected K: **{selected_k}**",
        "",
        f"The WCSS results indicate an elbow at K={selected_k}. "
        f"The largest observed percentage reduction is "
        f"{chosen['WCSS_reduction_pct']:.2f}%, "
        f"with smaller improvements at subsequent K values. "
        f"K={selected_k} also has the highest Dunn index "
        f"({chosen['Dunn_Index']:.6f}) among the evaluated "
        "models. Together, these results support the "
        "selected number of clusters rather than choosing "
        "the model solely by its lowest WCSS.",
        "",
        "The selection uses the observed elbow and Dunn "
        "index evidence for this dataset. The largest "
        "percentage reduction is not a universal "
        "elbow-selection rule.",
        "",
        "### Own-analysis review",
        "",
        "Pending student interpretation and "
        "code-understanding review before final submission.",
        "",
    ])

    return "\n".join(lines)


def run_c2(customers, scaled, selected_model):
    """Run segment profiling and dimensionality reduction."""

    profiles = build_segment_profiles(
        customers,
        selected_model.labels_,
    )

    (
        variance_table,
        centroid_table,
        components_95,
    ) = analyze_customer_pca(
        scaled,
        selected_model,
    )

    return (
        profiles,
        variance_table,
        centroid_table,
        components_95,
    )


def build_c2_report(
    profiles,
    variance_table,
    centroid_table,
    components_95,
):
    """Generate the C2 Markdown report from computed results."""

    lines = [
        "## C2 — Segment Profiles and Dimensionality Reduction",
        "",
        "### Customer segment profiles",
        "",
        "Profiles use the original unscaled behavioural "
        "features and the selected C1 cluster assignments.",
        "",
        "| Cluster | Segment | Customers | Customer share (%) | "
        "Monthly orders | Average order value (INR) | "
        "Promo share | Late-night share | Recommended action |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for row in profiles.itertuples(index=False):
        lines.append(
            f"| {row.cluster} | {row.segment_name} | "
            f"{row.customer_count} | "
            f"{row.customer_share_pct:.6f} | "
            f"{row.monthly_orders:.6f} | "
            f"{row.avg_order_value_inr:.6f} | "
            f"{row.promo_share:.6f} | "
            f"{row.late_night_share:.6f} | {row.recommended_action} |"
        )

    lines.extend([
        "",
        "Promo share and late-night share are proportions "
        "between zero and one.",
        "",
        "### Recommended business actions",
        "",
        "The action in each profile row is a proposed business intervention.",
        "These recommendations are based on observed segment "
        "behaviour; their commercial effectiveness has not "
        "been tested.",
        "",
        "### Principal Component Analysis",
        "",
        "PCA was fitted on all four standardized behavioural "
        "features using full SVD and random seed 42.",
        "The existing K-Means assignments were preserved.",
        "",
        "| Component | Explained variance ratio | "
        "Explained variance (%) | Cumulative variance (%) |",
        "|---|---:|---:|---:|",
    ])

    for row in variance_table.itertuples(index=False):
        lines.append(
            f"| {row.Component} | "
            f"{row.Explained_Variance_Ratio:.10f} | "
            f"{row.Explained_Variance_Pct:.6f} | "
            f"{row.Cumulative_Variance_Pct:.6f} |"
        )

    ratio_sum = variance_table[
        "Explained_Variance_Ratio"
    ].sum()

    variance_95 = variance_table.iloc[
        components_95 - 1
    ]["Cumulative_Variance_Pct"]

    variance_2d = variance_table.iloc[
        1
    ]["Cumulative_Variance_Pct"]

    lines.extend([
        "",
        f"- Sum of explained variance ratios: {ratio_sum:.12f}",
        f"- Components required for 95% variance: {components_95}",
        f"- Variance retained by those components: {variance_95:.6f}%",
        f"- Variance retained by PC1 and PC2: {variance_2d:.6f}%",
        "",
        "### Two-dimensional PCA centroid coordinates",
        "",
        "| Cluster | Segment | PC1 | PC2 |",
        "|---:|---|---:|---:|",
    ])

    names = profiles.set_index("cluster")[
        "segment_name"
    ].to_dict()

    for row in centroid_table.itertuples(index=False):
        lines.append(
            f"| {row.Cluster} | {names[row.Cluster]} | "
            f"{row.PC1:.6f} | {row.PC2:.6f} |"
        )

    lines.extend([
        "",
        "### PCA limitations",
        "",
        f"The first two principal components retain "
        f"{variance_2d:.2f}% of total variance, so the "
        "two-dimensional centroid representation loses "
        "some behavioural information.",
        "Because PCA combines original features linearly, "
        "its components are less directly interpretable "
        "than the original customer behaviour variables.",
        "",
        "### Own-analysis review",
        "",
        "Pending student interpretation and code-understanding "
        "review before final submission.",
        "",
    ])

    return "\n".join(lines)


def run_c3():
    """Fit three detectors before loading ground truth for scoring."""
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    orders, imputation = prepare_anomaly_orders(train, test)
    z_flags, _, z_stats = detect_zscore(orders)
    iqr_flags, iqr_stats = detect_iqr(orders)
    isolation_flags, _, model = detect_isolation_forest(orders)
    predictions = {
        "Z-score": z_flags,
        "IQR": iqr_flags,
        "Isolation Forest": isolation_flags,
    }
    # Ground truth is loaded only after all predictions are fixed.
    truth = pd.read_csv("data/anomaly_truth.csv")
    comparison = score_anomaly_detectors(orders, predictions, truth)
    return {
        "order_count": len(orders),
        "train_count": len(train),
        "test_count": len(test),
        "truth_count": len(truth),
        "imputation": imputation,
        "z_stats": z_stats,
        "iqr_stats": iqr_stats,
        "contamination": model.contamination,
        "seed": model.random_state,
        "trees": model.n_estimators,
        "samples_per_tree": model.max_samples_,
        "offset": model.offset_,
        "comparison": comparison,
    }


def build_c3_report(result):
    """Generate the C3 Markdown section using actual computed results."""
    lines = [
        "## C3 — Anomaly Detection using Three Methods",
        "",
        "### Combined cleaned orders and median imputation",
        "",
        f"- Training rows: {result['train_count']}",
        f"- Test rows: {result['test_count']}",
        f"- Combined cleaned orders: {result['order_count']}",
        "- Input files: `data/train.csv` and `data/test.csv`.",
        "- Numeric medians are learned from the combined cleaned orders "
        "for Part C only; the Part A and B files and models are unchanged.",
        "- Existing basket values and item counts are preserved; "
        "the previous training-only outlier flag is not used.",
        "- Non-numeric missing values are left unchanged.",
        "",
        "| Numeric feature | Missing before | Combined median | Missing after |",
        "|---|---:|---:|---:|",
    ]
    imputation = result["imputation"]
    for feature, row in imputation.iterrows():
        lines.append(
            f"| {feature} | {int(row['Missing_Before'])} | "
            f"{row['Combined_Median']:.10f} | {int(row['Missing_After'])} |"
        )
    lines.extend([
        "",
        f"Total numeric cells imputed: {int(imputation['Missing_Before'].sum())}.",
        f"Remaining numeric missing cells: {int(imputation['Missing_After'].sum())}.",
        "",
        "### Detector configuration and thresholds",
        "",
        "Z-score uses the population standard deviation (ddof=0) on "
        "`order_value_inr`; the strict rule is absolute z > 3.",
        "IQR uses linear percentiles on the same column and flags values "
        "strictly outside Q1 - 1.5*IQR and Q3 + 1.5*IQR.",
        "",
        "| Z-score statistic | Value (INR) |",
        "|---|---:|",
    ])
    for key, label in [("mean", "Mean"), ("std", "Population standard deviation"),
                       ("lower_threshold", "Lower threshold"), ("upper_threshold", "Upper threshold")]:
        lines.append(f"| {label} | {result['z_stats'][key]:.10f} |")
    lines.extend(["", "| IQR statistic | Value (INR) |", "|---|---:|"])
    for key, label in [("q1", "Q1"), ("median", "Median"), ("q3", "Q3"),
                       ("iqr", "IQR"), ("lower_fence", "Lower fence"), ("upper_fence", "Upper fence")]:
        lines.append(f"| {label} | {result['iqr_stats'][key]:.10f} |")
    lines.extend([
        "",
        "Isolation Forest uses exactly these features: "
        + ", ".join(f"`{feature}`" for feature in ANOMALY_FEATURES) + ".",
        f"Contamination: {result['contamination']}; seed: {result['seed']}; "
        f"trees: {result['trees']}; samples per tree: {result['samples_per_tree']}.",
        f"Fitted score offset: {result['offset']:.10f}.",
        "An observation is flagged when its decision score is negative.",
        "",
        "### Truth-based anomaly detection comparison",
        "",
        f"All {result['truth_count']} injected anomaly IDs are present in the "
        f"{result['order_count']} cleaned orders.",
        "`data/anomaly_truth.csv` is loaded only for scoring after all three "
        "detectors have generated predictions. Evaluation joins by order ID, "
        "not row position; manual counts and metrics are asserted against scikit-learn.",
        "",
        "| Method | Flagged count | True positives | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    comparison = result["comparison"]
    for row in comparison.itertuples(index=False):
        lines.append(
            f"| {row.Method} | {row.Flagged_Count} | {row.TP} | "
            f"{row.Precision:.10f} | {row.Recall:.10f} | {row.F1:.10f} |"
        )
    lines.extend([
        "", "### Confusion matrix counts", "",
        "| Method | TP | FP | FN | TN |", "|---|---:|---:|---:|---:|",
    ])
    for row in comparison.itertuples(index=False):
        lines.append(f"| {row.Method} | {row.TP} | {row.FP} | {row.FN} | {row.TN} |")
    best_f1 = comparison["F1"].max()
    winners = comparison.loc[np.isclose(comparison["F1"], best_f1, atol=1e-12, rtol=0), "Method"]
    lines.extend([
        "",
        "### Observed results",
        "",
        f"Highest observed F1: {', '.join(winners)} ({best_f1:.10f}).",
        "These metrics measure recovery of the synthetic injected anomalies "
        "on the combined cleaned orders; they do not establish real-world fraud "
        "detection performance or out-of-sample generalisation.",
        "",
        "### Own-analysis review",
        "",
        "Pending student interpretation and code-understanding review before final submission.",
        "",
    ])
    return "\n".join(lines)


def run_c4(c3_result):
    """Fit sensitivity configurations before loading truth for scoring."""
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    orders, _ = prepare_anomaly_orders(train, test)
    runs = fit_contamination_sweep(orders)
    truth = pd.read_csv("data/anomaly_truth.csv")
    comparison, transitions = evaluate_contamination_sweep(orders, runs, truth)

    # Check the C4 0.01 row against the existing C3 result.
    baseline = c3_result["comparison"].set_index("Method").loc["Isolation Forest"]
    current = comparison.set_index("Contamination").loc[0.01]
    columns = ["Flagged_Count", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1"]
    np.testing.assert_allclose(
        current[columns].to_numpy(dtype=float),
        baseline[columns].to_numpy(dtype=float), atol=1e-12, rtol=0,
    )
    np.testing.assert_allclose(current["Offset"], c3_result["offset"], atol=1e-10, rtol=0)

    training = pd.read_csv("data/train_imputed.csv")
    masking = analyze_masking(orders, training["order_value_inr"])
    example = demonstrate_masking()
    return {
        "comparison": comparison,
        "transitions": transitions,
        "masking": masking,
        "example": example,
        "c3_comparison": c3_result["comparison"],
    }


def build_c4_recommendation(result):
    """Draft a dataset-specific interpretation from computed evidence."""
    comparison = result["comparison"]
    best_if = comparison.loc[comparison["F1"].idxmax()]
    c3 = result["c3_comparison"].set_index("Method")
    z = c3.loc["Z-score"]
    masking = result["masking"]
    # Reassess this interpretation if a different dataset changes the evidence.
    assert z["F1"] >= max(c3["F1"].max(), comparison["F1"].max())
    assert z["FN"] == 0 and z["FP"] == 0
    assert masking["training_skew"] > 1 and masking["std_ratio"] > 1
    assert masking["min_flagged_abs_z"] > 3
    paragraph = (
        "I would deploy Z-score as a first-pass basket alert on this synthetic "
        f"dataset because it achieved precision {z['Precision']:.2f}, recall "
        f"{z['Recall']:.2f} and F1 {z['F1']:.2f}. Isolation Forest performed "
        f"best at contamination {best_if['Contamination']:g} (F1 {best_if['F1']:.3f}). "
        f"Strong right skew is present (Part A order-value skewness {masking['training_skew']:.6f}). "
        "Z-score can fail on skewed data because many extreme values inflate the mean "
        "and standard deviation, masking anomalies. Here, the standard deviation is "
        f"{masking['std_ratio']:.2f} times that of the unflagged subset, but no injected "
        f"anomalies were missed: the minimum flagged absolute Z-score is {masking['min_flagged_abs_z']:.2f}. "
        "I would validate on new data before production use."
    )
    assert len(paragraph.split()) <= 120
    return paragraph


def build_c4_report(result):
    """Generate the C4 Markdown section from computed results."""
    comparison = result["comparison"]
    masking = result["masking"]
    lines = [
        "## C4 — Sensitivity and Limits", "",
        "### Isolation Forest contamination sensitivity", "",
        "Three independent fits use the same combined cleaned orders, median imputation, "
        "five features, seed 42 and tree configuration as C3. Only contamination changes.",
        "Truth is used only to score fixed predictions. Raw scores agree across runs "
        "within 1e-10; increasing contamination changes the offset and yields nested flags.", "",
        "| Contamination | Flagged count | True positives | Precision | Recall | F1 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.itertuples(index=False):
        lines.append(
            f"| {row.Contamination:g} | {row.Flagged_Count} | {row.TP} | "
            f"{row.Precision:.10f} | {row.Recall:.10f} | {row.F1:.10f} |"
        )
    lines.extend([
        "", "### Thresholds and confusion matrix counts", "",
        "| Contamination | Offset | Flagged (%) | TP | FP | FN | TN |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in comparison.itertuples(index=False):
        lines.append(
            f"| {row.Contamination:g} | {row.Offset:.10f} | {row.Flagged_Pct:.10f} | "
            f"{row.TP} | {row.FP} | {row.FN} | {row.TN} |"
        )
    lines.extend([
        "", "### Incremental detection outcomes", "",
        "| From | To | Additional flags | Additional TP | Additional FP |",
        "|---:|---:|---:|---:|---:|",
    ])
    for row in result["transitions"].to_dict("records"):
        lines.append(
            f"| {row['From']:g} | {row['To']:g} | {row['Additional_Flags']} | "
            f"{row['Additional_TP']} | {row['Additional_FP']} |"
        )
    lines.extend([
        "", "### Skewness and masking diagnostics", "",
        f"Part A training-only order-value skewness: {masking['training_skew']:.6f}; "
        f"after log1p: {masking['training_log_skew']:.6f}.",
        "The following subsets are descriptive diagnostics only; no rows are removed "
        "from the operational detector or saved datasets.", "",
        "| Dataset | Orders | Mean | Median | Population std | Skewness | Upper 3-sigma | Min | Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in masking["distribution"].itertuples(index=False):
        lines.append(
            f"| {row.Dataset} | {row.Orders} | {row.Mean:.10f} | {row.Median:.10f} | "
            f"{row.Population_Std:.10f} | {row.Skewness:.10f} | {row.Upper_3Sigma:.10f} | "
            f"{row.Minimum:.10f} | {row.Maximum:.10f} |"
        )
    lines.extend([
        "", f"- Mean ratio: {masking['mean_ratio']:.10f}",
        f"- Standard deviation ratio: {masking['std_ratio']:.10f}",
        f"- Upper threshold increase (INR): {masking['threshold_increase']:.10f}",
        f"- Minimum flagged absolute Z-score: {masking['min_flagged_abs_z']:.10f}",
        f"- Maximum unflagged absolute Z-score: {masking['max_unflagged_abs_z']:.10f}",
        "", "### Controlled masking example", "",
        "Hypothetical 100 baskets, ordinary value INR 500 and extreme value INR 20000; "
        "the strict absolute Z-score > 3 rule is unchanged.", "",
        "| Extreme count | Mean | Population std | Extreme Z-score | Flagged |",
        "|---:|---:|---:|---:|---|",
    ])
    for row in result["example"].itertuples(index=False):
        lines.append(
            f"| {row.Extreme_Count} | {row.Mean:.10f} | {row.Population_Std:.10f} | "
            f"{row.Extreme_Z:.10f} | {row.Flagged} |"
        )
    paragraph = build_c4_recommendation(result)
    lines.extend([
        "", "### Deployment recommendation and limitations", "",
        paragraph, "", f"Recommendation word count: {len(paragraph.split())} (maximum 120).",
        "", "### Own-analysis review", "",
        "Provisional interpretation; pending student own-words and code-understanding review before submission.", "",
    ])
    return "\n".join(lines)


def run_c5():
    """Evaluate on training-only ratings, then refit for recommendations."""
    ratings = pd.read_csv("data/interactions.csv")
    sparsity = summarize_sparsity(ratings)
    train, test = split_ratings(ratings)
    evaluation_fit = fit_recommender(train)
    evaluation = evaluate_recommender(evaluation_fit, test)

    # The full-data fit is created only after held-out scoring is finished.
    full_fit = fit_recommender(ratings)
    candidates, recommendations = recommend_restaurants(full_fit)
    return {
        "sparsity": sparsity,
        "rating_count": len(ratings),
        "train_count": len(train),
        "test_count": len(test),
        "training_sparsity": 1 - len(train) / evaluation_fit["matrix"].size,
        "training_mean": evaluation_fit["global_mean"],
        "full_mean": full_fit["global_mean"],
        "user_means": full_fit["means"].loc[[1, 2, 3]],
        "evaluation": evaluation,
        "candidates": candidates,
        "recommendations": recommendations,
    }


def build_c5_report(result):
    """Generate the C5 Markdown section from actual computed results."""
    evaluation = result["evaluation"]
    groups = evaluation["group_summary"]
    full_sparsity = result["sparsity"].loc[
        result["sparsity"]["Matrix"] == "Full generator panel", "Sparsity_Pct"
    ].iloc[0]
    lines = [
        "## C5 — Item-based Collaborative Filtering", "",
        "### Rating matrix and sparsity", "",
        "Source: `data/interactions.csv`. This rating panel uses user IDs, "
        "not the customer IDs from `customers.csv`. Missing cells are unrated entries, "
        "not zero-star ratings. The full generator panel includes users without ratings.", "",
        "| Matrix | Users | Restaurants | Total cells | Rated cells | Missing cells | Sparsity | Sparsity (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["sparsity"].itertuples(index=False):
        lines.append(
            f"| {row.Matrix} | {row.Users} | {row.Restaurants} | {row.Total_Cells} | "
            f"{row.Rated_Cells} | {row.Missing_Cells} | {row.Sparsity:.10f} | {row.Sparsity_Pct:.6f} |"
        )
    lines.extend([
        "", "Sparsity is the number of unrated cells divided by all possible cells. "
        "The full generator panel is the primary denominator.",
        "", "### Evaluation protocol and neighbour rule", "",
        f"- Total ratings: {result['rating_count']}",
        f"- Training ratings: {result['train_count']}",
        f"- Held-out ratings: {result['test_count']}",
        f"- Random rating-level holdout: 20%, seed {RECOMMENDER_SEED}, no stratification.",
        f"- Training matrix sparsity: {result['training_sparsity'] * 100:.6f}%",
        f"- Global training mean: {result['training_mean']:.12f}", "",
        "User means and item-item cosine similarities are fitted on training ratings only. "
        "Subtract each user's training mean from observed ratings and replace missing "
        "centred entries with zero for cosine similarity. Preserve the observed-rating mask.",
        f"For each target restaurant, use at most {MAX_NEIGHBORS} other restaurants actually rated "
        "by the user, with strictly positive similarity. Sort by descending similarity and "
        "break equal-similarity ties by smaller restaurant ID. Predict the user mean plus "
        "sum(similarity * centred rating) / sum(abs(similarity)). An observed zero deviation "
        "remains eligible. If there are no positive neighbours, use the user mean; if the "
        "user has no training ratings, use the global training mean. No clipping or rounding "
        "is applied during evaluation.",
        "Held-out rating values are used only for scoring; both methods use the same test pairs.",
        "", "### Held-out RMSE comparison", "",
        "| Method | Test ratings | RMSE |", "|---|---:|---:|",
        f"| Global-mean baseline | {result['test_count']} | {evaluation['baseline_rmse']:.12f} |",
        f"| Item-based collaborative filtering | {result['test_count']} | {evaluation['item_rmse']:.12f} |",
        "", f"Absolute RMSE reduction: {evaluation['absolute_reduction']:.12f}.",
    ])
    if evaluation["relative_reduction_pct"] is not None:
        lines.append(f"Relative RMSE reduction: {evaluation['relative_reduction_pct']:.8f}%.")
    lines.extend([
        "", "### Prediction coverage and limitations", "",
        "| Prediction method | Ratings | Share (%) | Baseline RMSE | Item RMSE | Mean neighbours |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in groups.itertuples(index=False):
        lines.append(
            f"| {row.Prediction_Method} | {row.Ratings} | {row.Share_Pct:.10f} | "
            f"{row.Baseline_RMSE:.10f} | {row.Item_RMSE:.10f} | {row.Mean_Neighbors:.10f} |"
        )
    weighted_share = groups.loc[
        groups["Prediction_Method"] == "weighted_neighbors", "Share_Pct"
    ].sum()
    if evaluation["item_rmse"] < evaluation["baseline_rmse"]:
        comparison = "Item-based collaborative filtering achieved the lower RMSE."
    else:
        comparison = "Item-based collaborative filtering did not improve on the global mean."
    lines.extend([
        "", comparison,
        f"Although the full panel is {full_sparsity:.2f}% sparse, positive neighbours "
        f"were available for {weighted_share:.2f}% of test predictions, allowing the "
        "model to use personalised restaurant rating patterns. "
        f"The remaining {100 - weighted_share:.2f}% required fallback predictions; "
        "sparse histories limit the available evidence.",
    ])
    fallback = groups.loc[groups["Prediction_Method"] == "user_mean_fallback"]
    if not fallback.empty and fallback.iloc[0]["Item_RMSE"] > fallback.iloc[0]["Baseline_RMSE"]:
        lines.append("In this evaluation, the user-mean fallback group performed worse than its global-mean baseline.")
    lines.extend([
        "", "### Full-data refit and top-five recommendations", "",
        f"After evaluation, refit user means and similarities on all {result['rating_count']} ratings "
        f"(global mean {result['full_mean']:.12f}). This fit is used only for recommendations, "
        "not for either test RMSE. All previously rated restaurants are excluded, including "
        "those held out during evaluation. Rank by predicted rating rounded to six decimals "
        "in descending order, then by smaller restaurant ID.", "",
        "| User | Full-data user mean | Eligible candidates |",
        "|---:|---:|---:|",
    ])
    for user, mean in result["user_means"].items():
        count = int(result["candidates"]["User_ID"].eq(user).sum())
        lines.append(f"| {user} | {mean:.12f} | {count} |")
    lines.extend([
        "", "| User | Rank | Restaurant ID | Predicted rating | Neighbours |",
        "|---:|---:|---:|---:|---|",
    ])
    for row in result["recommendations"].itertuples(index=False):
        neighbors = ", ".join(map(str, row.Neighbors)) or "None"
        lines.append(
            f"| {row.User_ID} | {row.Rank} | {row.Restaurant_ID} | "
            f"{row.Rounded_Prediction:.6f} | {neighbors} |"
        )
    user3 = result["recommendations"].loc[result["recommendations"]["User_ID"] == 3]
    if user3["Rounded_Prediction"].eq(4.0).all() and all(ids == [28] for ids in user3["Neighbors"]):
        tied = int(result["candidates"].loc[result["candidates"]["User_ID"] == 3,
                                           "Rounded_Prediction"].eq(4.0).sum())
        lines.extend([
            "", f"User 3's actual mean is {result['user_means'].loc[3]:.6f}, not the reference "
            "example's stated mean of 4.0. Each selected item has restaurant 28 as its only "
            "positive neighbour, yielding a weighted prediction of 4.000000. "
            f"There are {tied} candidates tied at that score; the smaller-ID tie rule selects the five shown.",
        ])
    lines.extend([
        "", "### Own-analysis review", "",
        "Provisional interpretation; pending student own-words and code-understanding review before submission.", "",
    ])
    return "\n".join(lines)


def main():
    (
        customers,
        scaled,
        scaler,
        models,
        comparison,
        selected_k,
    ) = run_c1()

    print("PART C — CUSTOMER INTELLIGENCE")
    print("\nC1 — CUSTOMER SEGMENTATION")
    print("Customers:", len(customers))
    print("Standardized shape:", scaled.shape)
    print("\nWCSS AND DUNN INDEX COMPARISON:")
    print(comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    ))

    cluster_sizes = np.bincount(
        models[selected_k].labels_,
        minlength=selected_k,
    )
    print("\nSelected K:", selected_k)
    print("Cluster sizes:", cluster_sizes.tolist())

    report = build_c1_report(
        comparison,
        selected_k,
        len(customers),
    )

    # C2: Segment profiles and PCA.
    c2_results = run_c2(
        customers,
        scaled,
        models[selected_k],
    )
    (
        profiles,
        variance_table,
        centroid_table,
        components_95,
    ) = c2_results

    print("\nC2 - CUSTOMER SEGMENT PROFILES")
    print(profiles.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    ))
    print("\nC2 - PCA EXPLAINED VARIANCE")
    print(variance_table.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    ))
    print(
        "\nSum of explained variance ratios:",
        variance_table["Explained_Variance_Ratio"].sum(),
    )
    print(
        "Components required for 95% variance:",
        components_95,
    )
    print("\nPCA CENTROID COORDINATES")
    print(centroid_table.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    ))

    report += "\n" + build_c2_report(*c2_results)

    # C3: Anomaly detection and truth-based scoring.
    c3_results = run_c3()
    c3_report = build_c3_report(c3_results)
    print("\nC3 - ANOMALY DETECTION")
    print(c3_report)
    report += "\n" + c3_report

    # C4: Contamination sensitivity and masking diagnostics.
    c4_results = run_c4(c3_results)
    c4_report = build_c4_report(c4_results)
    print("\nC4 - SENSITIVITY AND LIMITS")
    print(c4_report)
    report += "\n" + c4_report

    # C5: Evaluate first, then refit on all ratings for recommendations.
    c5_results = run_c5()
    c5_report = build_c5_report(c5_results)
    print("\nC5 - ITEM-BASED COLLABORATIVE FILTERING")
    print(c5_report)
    report += "\n" + c5_report

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")

    print("\nReport saved:", REPORT_PATH)
    print("C1 workflow completed successfully.")
    print("C2 workflow completed successfully.")
    print("C3 workflow completed successfully.")
    print("C4 workflow completed successfully.")
    print("C5 workflow completed successfully.")


if __name__ == "__main__":
    main()
