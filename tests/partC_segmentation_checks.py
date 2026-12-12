"""Verification checks for Part C customer segmentation and PCA."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.customer_segmentation import (
    CUSTOMER_FEATURES,
    calculate_dunn_index,
    build_segment_profiles,
)
from scripts.partC_customer_intelligence import (
    CUSTOMERS_PATH,
    REPORT_PATH,
    run_c1,
    build_c1_report,
    run_c2,
    build_c2_report,
    run_c3,
    build_c3_report,
    run_c4,
    build_c4_report,
    run_c5,
    build_c5_report,
)


def check_c2_report_tables(report, profiles, variance_table):
    """Check the actual displayed C2 tables, not only in-memory values."""
    section = report.split("\n## C2 ", 1)[1].split("\n## C3 ", 1)[0]
    lines = section.splitlines()

    def read_table(header):
        assert lines.count(header) == 1, header
        start = lines.index(header) + 2
        rows = []
        for line in lines[start:]:
            if not line.startswith("|"):
                break
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
        return rows

    profile_header = (
        "| Cluster | Segment | Customers | Customer share (%) | "
        "Monthly orders | Average order value (INR) | "
        "Promo share | Late-night share | Recommended action |"
    )
    rows = read_table(profile_header)
    assert len(rows) == len(profiles)
    for cells, row in zip(rows, profiles.itertuples(index=False)):
        assert len(cells) == 9
        assert int(cells[0]) == row.cluster
        assert cells[1] == row.segment_name
        assert int(cells[2]) == row.customer_count
        np.testing.assert_allclose(
            [float(cell) for cell in cells[3:8]],
            [row.customer_share_pct, row.monthly_orders, row.avg_order_value_inr,
             row.promo_share, row.late_night_share], atol=5.1e-7, rtol=0,
        )
        assert cells[8] == row.recommended_action and cells[8].strip()
    print("24. Saved profile table contains all four unscaled means and actions: PASS")

    pca_header = (
        "| Component | Explained variance ratio | "
        "Explained variance (%) | Cumulative variance (%) |"
    )
    rows = read_table(pca_header)
    assert len(rows) == 4 and all(len(cells) == 4 for cells in rows)
    assert [cells[0] for cells in rows] == variance_table.Component.tolist()
    displayed = np.array([float(cells[1]) for cells in rows])
    assert all(len(cells[1].partition(".")[2]) == 10 for cells in rows)
    assert np.isfinite(displayed).all() and (displayed >= 0).all()
    np.testing.assert_allclose(
        displayed, variance_table.Explained_Variance_Ratio, atol=5.1e-11, rtol=0,
    )
    assert np.isclose(displayed.sum(), 1.0, atol=1e-6, rtol=0)
    print("Displayed PCA ratio sum:", f"{displayed.sum():.10f}")
    print("25. Saved PCA ratios have sufficient precision and sum to one: PASS")


def main():
    customers, scaled, scaler, models, comparison, selected_k = run_c1()

    # C1: Preserve the original ten verification checks.
    assert list(scaler.feature_names_in_) == CUSTOMER_FEATURES
    assert scaled.shape == (len(customers), 4)
    print("1. Required feature selection: PASS")

    raw = customers[CUSTOMER_FEATURES].to_numpy()
    manual_scaled = (raw - raw.mean(axis=0)) / raw.std(axis=0, ddof=0)
    np.testing.assert_allclose(scaled, manual_scaled, atol=1e-10, rtol=0)
    print("2. Independent standardization: PASS")

    assert sorted(models) == list(range(2, 8))
    for k, model in models.items():
        assert model.n_clusters == k
        assert model.n_init == 10
        assert model.random_state == 42
        assert len(np.unique(model.labels_)) == k
        assert len(model.labels_) == len(customers)
    print("3. All six K-Means configurations: PASS")

    for k, model in models.items():
        centers = model.cluster_centers_[model.labels_]
        manual_wcss = np.sum((scaled - centers) ** 2)
        reported_wcss = comparison.loc[comparison["K"] == k, "WCSS"].iloc[0]
        assert np.isclose(manual_wcss, reported_wcss, atol=1e-8, rtol=1e-10)
    print("4. Independent WCSS calculations: PASS")

    points = np.array([[0., 0.], [0., 2.], [4., 0.], [4., 2.]])
    assert np.isclose(calculate_dunn_index(points, np.array([0, 0, 1, 1])), 2.0)
    print("5. Known Dunn index example: PASS")

    distances = np.sqrt(np.sum((scaled[:, None, :] - scaled[None, :, :]) ** 2, axis=2))
    for k, model in models.items():
        labels = model.labels_
        same_cluster = labels[:, None] == labels[None, :]
        manual_dunn = distances[~same_cluster].min() / distances[same_cluster].max()
        reported_dunn = comparison.loc[comparison["K"] == k, "Dunn_Index"].iloc[0]
        assert np.isclose(manual_dunn, reported_dunn, atol=1e-10, rtol=0)
    del distances, same_cluster
    print("6. Independent Dunn calculations: PASS")

    assert comparison["K"].tolist() == list(range(2, 8))
    wcss = comparison["WCSS"].to_numpy()
    manual_reductions = (wcss[:-1] - wcss[1:]) / wcss[:-1] * 100
    np.testing.assert_allclose(
        comparison["WCSS_reduction_pct"].iloc[1:].to_numpy(),
        manual_reductions, atol=1e-10, rtol=0,
    )
    assert selected_k == int(comparison.loc[comparison["WCSS_reduction_pct"].idxmax(), "K"])
    assert selected_k == int(comparison.loc[comparison["Dunn_Index"].idxmax(), "K"])
    print("7. Comparison and selection evidence: PASS")

    selected_model = models[selected_k]
    labels = selected_model.labels_
    sizes = np.bincount(labels, minlength=selected_k)
    assert sizes.sum() == len(customers)
    assert (sizes > 0).all()
    print("8. Customer membership: PASS")

    pd.testing.assert_frame_equal(customers, pd.read_csv(CUSTOMERS_PATH))
    print("9. Original customer data integrity: PASS")

    # Run C2 once, preserving inputs for later checks.
    original_customers = customers.copy(deep=True)
    original_scaled = scaled.copy()
    original_labels = labels.copy()
    original_centers = selected_model.cluster_centers_.copy()
    c2_results = run_c2(customers, scaled, selected_model)
    profiles, variance_table, centroid_table, components_95 = c2_results

    # Check 10 compares the complete C1+C2+C3+C4+C5 report.
    expected_report = build_c1_report(comparison, selected_k, len(customers))
    expected_report += "\n" + build_c2_report(*c2_results)
    c3_result = run_c3()
    expected_report += "\n" + build_c3_report(c3_result)
    expected_report += "\n" + build_c4_report(run_c4(c3_result))
    expected_report += "\n" + build_c5_report(run_c5())
    actual_report = REPORT_PATH.read_text(encoding="utf-8")
    assert actual_report == expected_report
    print("10. Combined C1+C2+C3+C4+C5 report reproducibility: PASS")
    print("All 10 C1 verification checks passed.")

    # C2: Independent segment profile checks.
    assert selected_k == 3
    assert profiles["cluster"].tolist() == list(range(selected_k))
    np.testing.assert_array_equal(profiles["customer_count"].to_numpy(), sizes)
    print("11. Independent segment counts: PASS")

    manual_means = np.vstack([raw[labels == k].mean(axis=0) for k in range(selected_k)])
    np.testing.assert_allclose(
        profiles[CUSTOMER_FEATURES].to_numpy(), manual_means, atol=1e-10, rtol=0,
    )
    print("12. Independent unscaled segment means: PASS")

    weighted_means = np.average(manual_means, axis=0, weights=sizes)
    np.testing.assert_allclose(weighted_means, raw.mean(axis=0), atol=1e-10, rtol=0)
    print("13. Weighted mean consistency: PASS")

    assert profiles["customer_count"].sum() == len(customers)
    assert (profiles["customer_count"] > 0).all()
    np.testing.assert_allclose(
        profiles["customer_share_pct"].to_numpy(), sizes / len(customers) * 100,
        atol=1e-10, rtol=0,
    )
    assert np.isclose(profiles["customer_share_pct"].sum(), 100., atol=1e-10, rtol=0)
    print("14. Complete coverage and customer shares: PASS")

    names = profiles["segment_name"].tolist()
    premium = int(manual_means[:, 1].argmax())
    frequent = int(manual_means[:, 0].argmax())
    casual = int(manual_means[:, 0].argmin())
    assert len({premium, frequent, casual}) == 3
    assert premium == manual_means[:, 3].argmax()
    assert frequent == manual_means[:, 2].argmax()
    assert np.all(manual_means.argmin(axis=0) == casual)
    assert names[premium] == "Premium Night Owls"
    assert names[casual] == "Casual Low-Spend Customers"
    assert names[frequent] == "Frequent Promo Users"
    assert profiles["recommended_action"].str.strip().str.len().gt(0).all()
    assert profiles["recommended_action"].nunique() == 3

    # Rename cluster IDs and verify that business names follow behaviour.
    relabelled = build_segment_profiles(customers, (labels + 1) % selected_k)
    for k, name in enumerate(names):
        row = relabelled.loc[relabelled["cluster"] == (k + 1) % selected_k].iloc[0]
        assert row["segment_name"] == name
        assert row["recommended_action"] == profiles.iloc[k]["recommended_action"]
    print("15. Business naming, actions and label invariance: PASS")

    # Independent PCA reference and mathematical verification.
    reference_pca = PCA(n_components=4, svd_solver="full", random_state=42)
    transformed = reference_pca.fit_transform(scaled)
    ratios = variance_table["Explained_Variance_Ratio"].to_numpy()
    cumulative = np.cumsum(ratios)
    assert transformed.shape == scaled.shape
    assert variance_table["Component"].tolist() == ["PC1", "PC2", "PC3", "PC4"]
    assert centroid_table["Cluster"].tolist() == list(range(selected_k))
    assert centroid_table[["PC1", "PC2"]].shape == (selected_k, 2)
    assert np.isfinite(transformed).all()
    assert np.isfinite(centroid_table[["PC1", "PC2"]].to_numpy()).all()
    print("16. PCA output dimensions: PASS")

    assert np.isfinite(ratios).all() and (ratios >= 0).all()
    assert np.isclose(ratios.sum(), 1., atol=1e-6, rtol=0)
    np.testing.assert_allclose(variance_table["Explained_Variance_Pct"], ratios * 100, atol=1e-10, rtol=0)
    np.testing.assert_allclose(variance_table["Cumulative_Variance_Pct"], cumulative * 100, atol=1e-10, rtol=0)
    print("17. Explained variance sum and percentages: PASS")

    eigenvalues = np.linalg.eigvalsh(np.cov(scaled, rowvar=False))[::-1]
    manual_ratios = eigenvalues / eigenvalues.sum()
    np.testing.assert_allclose(ratios, manual_ratios, atol=1e-10, rtol=0)
    print("18. Independent eigenvalue variance calculation: PASS")

    assert 1 <= components_95 <= 4
    assert cumulative[components_95 - 1] >= 0.95
    if components_95 > 1:
        assert cumulative[components_95 - 2] < 0.95
    print("19. Minimum components for 95% variance: PASS")

    manual_centroids = np.vstack([
        transformed[labels == k].mean(axis=0) for k in range(selected_k)
    ])
    np.testing.assert_allclose(
        centroid_table[["PC1", "PC2"]].to_numpy(), manual_centroids[:, :2],
        atol=1e-8, rtol=0,
    )
    print("20. Independent centroid coordinate calculation: PASS")

    np.testing.assert_allclose(reference_pca.inverse_transform(transformed), scaled, atol=1e-10, rtol=0)
    print("21. Full PCA reference reconstruction: PASS")

    pd.testing.assert_frame_equal(customers, original_customers)
    pd.testing.assert_frame_equal(customers, pd.read_csv(CUSTOMERS_PATH))
    np.testing.assert_array_equal(scaled, original_scaled)
    np.testing.assert_array_equal(selected_model.labels_, original_labels)
    np.testing.assert_array_equal(selected_model.cluster_centers_, original_centers)
    print("22. Customer data and C1 model unchanged: PASS")

    # C2: Required report sections exist exactly once.
    for heading in [
        "## C1 — Customer Segmentation",
        "## C2 — Segment Profiles and Dimensionality Reduction",
        "### Customer segment profiles",
        "### Recommended business actions",
        "### Principal Component Analysis",
        "### Two-dimensional PCA centroid coordinates",
        "### PCA limitations",
    ]:
        assert actual_report.splitlines().count(heading) == 1
    print("23. Required C1+C2 report sections: PASS")
    check_c2_report_tables(actual_report, profiles, variance_table)
    print("\nAll 15 additional C2 verification checks passed.")
    print("All 25 C1+C2 verification checks passed.")


if __name__ == "__main__":
    main()
