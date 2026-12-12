"""Part C5: item-based collaborative filtering for the synthetic rating panel."""

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
PANEL_USERS = 3000
PANEL_RESTAURANTS = 80
MAX_NEIGHBORS = 10
RATING_COLUMNS = ["user_id", "restaurant_id", "rating"]


def build_rating_matrix(ratings):
    """Validate observed ratings and preserve missing cells as NaN."""
    assert ratings.columns.tolist() == RATING_COLUMNS
    assert len(ratings) > 0
    assert not ratings.isna().any().any()
    assert not ratings.duplicated(["user_id", "restaurant_id"]).any()
    assert all(pd.api.types.is_integer_dtype(ratings[c]) for c in RATING_COLUMNS)
    assert ratings["user_id"].between(1, PANEL_USERS).all()
    assert ratings["restaurant_id"].between(1, PANEL_RESTAURANTS).all()
    assert ratings["rating"].between(1, 5).all()

    matrix = ratings.pivot(
        index="user_id", columns="restaurant_id", values="rating"
    ).reindex(index=range(1, PANEL_USERS + 1), columns=range(1, PANEL_RESTAURANTS + 1))
    assert int(matrix.notna().sum().sum()) == len(ratings)
    return matrix


def summarize_sparsity(ratings):
    """Report observed-user matrix and complete generator panel sparsity."""
    full = build_rating_matrix(ratings)
    observed = full.dropna(how="all").dropna(axis=1, how="all")
    rows = []
    for label, matrix in [("Observed-user matrix", observed), ("Full generator panel", full)]:
        total = int(matrix.size)
        rated = int(matrix.notna().sum().sum())
        missing = total - rated
        rows.append({
            "Matrix": label, "Users": matrix.shape[0],
            "Restaurants": matrix.shape[1], "Total_Cells": total,
            "Rated_Cells": rated, "Missing_Cells": missing,
            "Density": rated / total, "Sparsity": missing / total,
            "Sparsity_Pct": 100 * missing / total,
        })
    return pd.DataFrame(rows)


def split_ratings(ratings):
    """Hold out individual ratings, not users, with the official seed."""
    return train_test_split(ratings, test_size=0.2, random_state=RANDOM_STATE, shuffle=True)


def fit_recommender(input_ratings):
    """Fit only on supplied ratings; preserve the observed-rating mask."""
    matrix = build_rating_matrix(input_ratings)
    means = matrix.mean(axis=1)
    global_mean = float(input_ratings["rating"].mean())
    centered = matrix.sub(means, axis=0).fillna(0.0)
    similarity = pd.DataFrame(
        cosine_similarity(centered.to_numpy(dtype=float).T),
        index=matrix.columns, columns=matrix.columns,
    )
    return {"matrix": matrix, "means": means, "global_mean": global_mean,
            "centered": centered, "similarity": similarity}


def predict_rating(user, item, fitted):
    """Return (unrounded prediction, neighbor IDs, prediction reason)."""
    matrix = fitted["matrix"]
    means = fitted["means"]
    similarity = fitted["similarity"]
    if item not in matrix.columns:
        raise ValueError("Restaurant is outside the rating panel.")
    if user not in means.index or pd.isna(means.loc[user]):
        return fitted["global_mean"], [], "global_mean_fallback"

    mean = float(means.loc[user])
    known = matrix.loc[user].dropna().drop(index=item, errors="ignore")
    ids = known.index.to_numpy(dtype=int)
    weights = similarity.loc[item, known.index].to_numpy(dtype=float)
    deviations = known.to_numpy(dtype=float) - mean
    positive = weights > 0
    ids, weights, deviations = ids[positive], weights[positive], deviations[positive]

    if len(ids) == 0:
        return mean, [], "user_mean_fallback"

    order = np.lexsort((ids, -weights))[:MAX_NEIGHBORS]
    ids, weights, deviations = ids[order], weights[order], deviations[order]
    denominator = np.sum(np.abs(weights))
    assert denominator > 0
    prediction = mean + np.sum(weights * deviations) / denominator
    return float(prediction), ids.tolist(), "weighted_neighbors"


def evaluate_recommender(fitted, heldout):
    """Score a training-only fit on disjoint held-out rating pairs."""
    assert len(heldout) > 0 and heldout.index.is_unique
    assert not heldout.duplicated(["user_id", "restaurant_id"]).any()
    matrix = fitted["matrix"]
    rows = []
    for user, item in heldout[["user_id", "restaurant_id"]].itertuples(index=False, name=None):
        assert pd.isna(matrix.loc[user, item]), "Held-out rating leaked into fit."
        prediction, neighbors, reason = predict_rating(user, item, fitted)
        rows.append({"user_id": user, "restaurant_id": item,
                     "Item_Prediction": prediction, "Neighbor_Count": len(neighbors),
                     "Reason": reason})
    evaluation = pd.DataFrame(rows, index=heldout.index)
    evaluation["Baseline_Prediction"] = fitted["global_mean"]
    # The held-out labels are accessed only for scoring.
    evaluation["Actual_Rating"] = heldout["rating"]
    actual = evaluation["Actual_Rating"]
    assert actual.between(1, 5).all()
    assert evaluation["Item_Prediction"].between(1 - 1e-12, 5 + 1e-12).all()
    baseline = float(root_mean_squared_error(actual, evaluation["Baseline_Prediction"]))
    item_rmse = float(root_mean_squared_error(actual, evaluation["Item_Prediction"]))

    groups = []
    for reason, group in evaluation.groupby("Reason"):
        groups.append({
            "Prediction_Method": reason, "Ratings": len(group),
            "Share_Pct": len(group) / len(evaluation) * 100,
            "Baseline_RMSE": root_mean_squared_error(group["Actual_Rating"], group["Baseline_Prediction"]),
            "Item_RMSE": root_mean_squared_error(group["Actual_Rating"], group["Item_Prediction"]),
            "Mean_Neighbors": group["Neighbor_Count"].mean(),
        })
    return {"evaluation": evaluation, "baseline_rmse": baseline, "item_rmse": item_rmse,
            "absolute_reduction": baseline - item_rmse,
            "relative_reduction_pct": (baseline - item_rmse) / baseline * 100 if baseline > 0 else None,
            "group_summary": pd.DataFrame(groups),
            "neighbor_counts": evaluation["Neighbor_Count"].value_counts().sort_index()}


def rank_candidates(frame):
    """Compare scores rounded to six decimals, then smaller restaurant IDs."""
    ranked = frame.copy(deep=True)
    ranked["Rounded_Prediction"] = ranked["Prediction"].map(lambda value: round(float(value), 6))
    return ranked.sort_values(["Rounded_Prediction", "Restaurant_ID"], ascending=[False, True]).reset_index(drop=True)


def recommend_restaurants(full_fit, users=(1, 2, 3)):
    """Use the full-data fit to rank only unrated restaurants per user."""
    matrix = full_fit["matrix"]
    candidates, recommendations = [], []
    for user in users:
        rows = []
        for item in matrix.columns[matrix.loc[user].isna()]:
            prediction, neighbors, reason = predict_rating(user, int(item), full_fit)
            rows.append({"User_ID": user, "Restaurant_ID": int(item),
                         "Prediction": prediction, "Neighbor_Count": len(neighbors),
                         "Neighbors": neighbors, "Reason": reason})
        assert len(rows) >= 5, "Fewer than five unrated restaurants."
        ranked = rank_candidates(pd.DataFrame(rows))
        top = ranked.head(5).copy()
        top.insert(1, "Rank", range(1, 6))
        candidates.append(ranked)
        recommendations.append(top)
    return (pd.concat(candidates, ignore_index=True),
            pd.concat(recommendations, ignore_index=True))
