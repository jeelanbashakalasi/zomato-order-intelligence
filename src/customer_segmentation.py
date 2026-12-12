"""Customer segmentation utilities for Part C."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, cdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42

CUSTOMER_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]


def prepare_customer_features(customers):
    """Select and standardize the four behavioural features."""

    # Verify required columns.
    missing_columns = [
        column
        for column in CUSTOMER_FEATURES
        if column not in customers.columns
    ]

    assert not missing_columns, (
        f"Missing required columns: {missing_columns}"
    )

    # Select only behavioural features.
    features = customers[CUSTOMER_FEATURES].copy()

    # Validate input data.
    assert len(features) > 0, "Customer dataset is empty."

    assert all(
        pd.api.types.is_numeric_dtype(features[column])
        for column in CUSTOMER_FEATURES
    ), "All behavioural features must be numeric."

    assert not features.isna().any().any(), (
        "Missing customer feature values detected."
    )

    assert np.isfinite(features.to_numpy()).all(), (
        "Non-finite customer feature values detected."
    )

    assert (features["monthly_orders"] > 0).all()
    assert (features["avg_order_value_inr"] > 0).all()
    assert features["promo_share"].between(0, 1).all()
    assert features["late_night_share"].between(0, 1).all()

    assert (features.std(ddof=0) > 0).all(), (
        "A behavioural feature has zero variance."
    )

    # Standardize the selected features.
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    # Verify standardized output.
    assert scaled_features.shape == (len(customers), 4)

    assert np.isfinite(scaled_features).all()

    assert np.allclose(
        scaled_features.mean(axis=0),
        0.0,
        atol=1e-10,
        rtol=0,
    ), "Standardized means are not approximately zero."

    assert np.allclose(
        scaled_features.std(axis=0, ddof=0),
        1.0,
        atol=1e-10,
        rtol=0,
    ), "Standardized standard deviations are not one."

    return scaled_features, scaler
def fit_kmeans_models(scaled_features):
    """Fit K-Means models for K=2 through K=7."""

    assert scaled_features.ndim == 2
    assert scaled_features.shape[1] == 4
    assert scaled_features.shape[0] >= 7
    assert np.isfinite(scaled_features).all()

    models = {}

    for k in range(2, 8):
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=RANDOM_STATE,
        )

        model.fit(scaled_features)

        # Verify fitted model.
        assert len(np.unique(model.labels_)) == k
        assert len(model.labels_) == len(scaled_features)
        assert model.cluster_centers_.shape == (k, 4)
        assert np.isfinite(model.inertia_)
        assert model.inertia_ >= 0

        models[k] = model

    assert list(models.keys()) == list(range(2, 8))

    return models
def calculate_dunn_index(scaled_features, labels):
    """Calculate Dunn index from its mathematical definition."""

    scaled_features = np.asarray(
        scaled_features, dtype=float
    )
    labels = np.asarray(labels)

    # Validate inputs.
    assert scaled_features.ndim == 2
    assert labels.ndim == 1
    assert len(scaled_features) == len(labels)
    assert np.isfinite(scaled_features).all()

    unique_labels = np.unique(labels)

    assert len(unique_labels) >= 2, (
        "Dunn index requires at least two clusters."
    )

    # Separate points by cluster membership.
    clusters = [
        scaled_features[labels == label]
        for label in unique_labels
    ]

    # Maximum distance between points
    # belonging to the same cluster.
    max_intra_distance = 0.0

    for cluster in clusters:
        if len(cluster) > 1:
            distances = pdist(
                cluster,
                metric="euclidean",
            )

            max_intra_distance = max(
                max_intra_distance,
                float(distances.max()),
            )

    # Minimum distance between points
    # belonging to different clusters.
    min_inter_distance = float("inf")

    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            distances = cdist(
                clusters[i],
                clusters[j],
                metric="euclidean",
            )

            min_inter_distance = min(
                min_inter_distance,
                float(distances.min()),
            )

    # Prevent division by zero.
    assert max_intra_distance > 0, (
        "Dunn index undefined: zero maximum cluster diameter."
    )

    assert np.isfinite(min_inter_distance)

    dunn_index = (
        min_inter_distance / max_intra_distance
    )

    assert np.isfinite(dunn_index)
    assert dunn_index >= 0

    return dunn_index

def compare_kmeans_models(scaled_features, models):
    """Compare WCSS and Dunn index for every required K."""

    assert sorted(models.keys()) == list(range(2, 8))

    results = []
    previous_wcss = None

    for k in range(2, 8):
        model = models[k]

        wcss = float(model.inertia_)

        dunn_index = calculate_dunn_index(
            scaled_features,
            model.labels_,
        )

        if previous_wcss is None:
            reduction = np.nan
        else:
            reduction = (
                (previous_wcss - wcss)
                / previous_wcss
            ) * 100

        results.append({
            "K": k,
            "WCSS": wcss,
            "WCSS_reduction_pct": reduction,
            "Dunn_Index": dunn_index,
        })

        previous_wcss = wcss

    comparison = pd.DataFrame(results)

    assert comparison["K"].tolist() == list(range(2, 8))

    assert np.isfinite(
        comparison[["WCSS", "Dunn_Index"]].to_numpy()
    ).all()

    return comparison


def build_segment_profiles(customers, labels):
    """Build business profiles using original unscaled features."""

    assert len(customers) == len(labels)

    profile_data = customers.copy()
    profile_data["cluster"] = labels

    profiles = (
        profile_data.groupby("cluster")
        .agg(
            customer_count=("customer_id", "size"),
            monthly_orders=("monthly_orders", "mean"),
            avg_order_value_inr=(
                "avg_order_value_inr", "mean"
            ),
            promo_share=("promo_share", "mean"),
            late_night_share=("late_night_share", "mean"),
        )
        .reset_index()
    )

    profiles["customer_share_pct"] = (
        profiles["customer_count"] / len(customers)
    ) * 100

    assert len(profiles) == 3
    assert profiles["customer_count"].sum() == len(customers)
    assert (profiles["customer_count"] > 0).all()

    # Identify segments from actual behavioural means.
    premium_cluster = int(
        profiles.loc[
            profiles["avg_order_value_inr"].idxmax(),
            "cluster",
        ]
    )

    night_cluster = int(
        profiles.loc[
            profiles["late_night_share"].idxmax(),
            "cluster",
        ]
    )

    frequent_cluster = int(
        profiles.loc[
            profiles["monthly_orders"].idxmax(),
            "cluster",
        ]
    )

    promo_cluster = int(
        profiles.loc[
            profiles["promo_share"].idxmax(),
            "cluster",
        ]
    )

    assert premium_cluster == night_cluster
    assert frequent_cluster == promo_cluster
    assert premium_cluster != frequent_cluster

    remaining = set(profiles["cluster"]) - {
        premium_cluster,
        frequent_cluster,
    }

    assert len(remaining) == 1

    casual_cluster = int(remaining.pop())

    for feature in CUSTOMER_FEATURES:
        lowest_cluster = int(
            profiles.loc[
                profiles[feature].idxmin(),
                "cluster",
            ]
        )
        assert lowest_cluster == casual_cluster

    segment_names = {
        premium_cluster: "Premium Night Owls",
        casual_cluster: "Casual Low-Spend Customers",
        frequent_cluster: "Frequent Promo Users",
    }

    actions = {
        premium_cluster: (
            "Run personalised recommendations for premium "
            "restaurants available during late-night hours."
        ),
        casual_cluster: (
            "Recommend affordable meal combos to encourage "
            "repeat ordering."
        ),
        frequent_cluster: (
            "Run a loyalty campaign that rewards customers "
            "with a coupon after a fixed number of orders."
        ),
    }

    profiles["segment_name"] = (
        profiles["cluster"].map(segment_names)
    )

    profiles["recommended_action"] = (
        profiles["cluster"].map(actions)
    )

    assert profiles["segment_name"].notna().all()
    assert profiles["recommended_action"].notna().all()

    return profiles


def analyze_customer_pca(scaled_features, model):
    """Calculate PCA variance and projected cluster centroids."""

    pca = PCA(
        n_components=4,
        svd_solver="full",
        random_state=RANDOM_STATE,
    )

    transformed = pca.fit_transform(scaled_features)

    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)

    components_95 = int(
        np.searchsorted(cumulative, 0.95) + 1
    )

    variance_table = pd.DataFrame({
        "Component": ["PC1", "PC2", "PC3", "PC4"],
        "Explained_Variance_Ratio": ratios,
        "Explained_Variance_Pct": ratios * 100,
        "Cumulative_Variance_Pct": cumulative * 100,
    })

    projected_centroids = pca.transform(
        model.cluster_centers_
    )

    centroid_table = pd.DataFrame({
        "Cluster": np.arange(model.n_clusters),
        "PC1": projected_centroids[:, 0],
        "PC2": projected_centroids[:, 1],
    })

    assert transformed.shape == scaled_features.shape
    assert np.isfinite(transformed).all()
    assert np.isfinite(projected_centroids).all()
    assert (ratios >= 0).all()

    assert np.isclose(
        ratios.sum(),
        1.0,
        atol=1e-6,
        rtol=0,
    )

    assert 1 <= components_95 <= 4
    assert cumulative[components_95 - 1] >= 0.95

    if components_95 > 1:
        assert cumulative[components_95 - 2] < 0.95

    return (
        variance_table,
        centroid_table,
        components_95,
    )
