"""Regression checks for Part C5 item-based collaborative filtering."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src import restaurant_recommender as rec
from scripts.partC_customer_intelligence import REPORT_PATH, run_c5, build_c5_report


RATINGS_PATH = Path("data/interactions.csv")


def reference_fit(frame):
    """Independent dense matrix and cosine calculation using NumPy."""
    values = np.full((3000, 80), np.nan)
    values[frame.user_id.to_numpy() - 1, frame.restaurant_id.to_numpy() - 1] = frame.rating
    means = frame.groupby("user_id").rating.mean().reindex(range(1, 3001))
    centered = np.nan_to_num(values - means.to_numpy()[:, None], nan=0.0)
    vectors = centered.T
    norms = np.linalg.norm(vectors, axis=1)
    denominator = np.outer(norms, norms)
    similarity = np.divide(vectors @ vectors.T, denominator,
                           out=np.zeros((80, 80)), where=denominator > 0)
    return values, means, centered, similarity


def check_fit(frame, fitted):
    values, means, centered, similarity = reference_fit(frame)
    for key, expected in [("matrix", values), ("means", means),
                          ("centered", centered), ("similarity", similarity)]:
        np.testing.assert_allclose(fitted[key], expected, atol=1e-12, rtol=0, equal_nan=True)
    np.testing.assert_allclose(fitted["global_mean"], frame.rating.sum() / len(frame), atol=1e-12, rtol=0)


def reference_prediction(user, item, fitted):
    """Independent Python sorting and weighted sum, using verified cosine."""
    known = fitted["matrix"].loc[user].dropna()
    if known.empty:
        return fitted["global_mean"], [], "global_mean_fallback"
    mean = float(known.mean())
    sim = fitted["similarity"]
    neighbors = [(int(j), float(sim.loc[item, j]), float(r))
                 for j, r in known.items() if j != item and sim.loc[item, j] > 0]
    neighbors.sort(key=lambda x: (-x[1], x[0]))
    neighbors = neighbors[:10]
    if not neighbors:
        return mean, [], "user_mean_fallback"
    score = mean + sum(w * (r - mean) for _, w, r in neighbors) / sum(abs(w) for _, w, _ in neighbors)
    return score, [j for j, _, _ in neighbors], "weighted_neighbors"


def main():
    protected = [RATINGS_PATH, REPORT_PATH, Path("scripts/partC_customer_intelligence.py"),
                 Path("src/restaurant_recommender.py"), Path("src/customer_segmentation.py"),
                 Path("src/anomaly_detection.py"), Path("src/anomaly_sensitivity.py"),
                 Path("tests/partC_segmentation_checks.py"), Path("tests/partC_anomaly_checks.py"),
                 Path("tests/partC_sensitivity_checks.py"), Path(__file__)]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    ratings = pd.read_csv(RATINGS_PATH)
    original = ratings.copy(deep=True)
    assert ratings.shape == (19694, 3)
    assert ratings.columns.tolist() == ["user_id", "restaurant_id", "rating"]
    assert not ratings.isna().any().any()
    assert not ratings.duplicated(["user_id", "restaurant_id"]).any()
    assert ratings.rating.between(1, 5).all()
    assert (rec.RANDOM_STATE, rec.PANEL_USERS, rec.PANEL_RESTAURANTS, rec.MAX_NEIGHBORS) == (42, 3000, 80, 10)
    print("1. Rating schema and official configuration: PASS")

    matrix = rec.build_rating_matrix(ratings)
    sparsity = rec.summarize_sparsity(ratings)
    assert matrix.shape == (3000, 80)
    assert matrix.notna().sum().sum() == 19694
    np.testing.assert_array_equal(sparsity[["Users", "Restaurants", "Total_Cells", "Rated_Cells", "Missing_Cells"]],
                                  [[2996, 80, 239680, 19694, 219986], [3000, 80, 240000, 19694, 220306]])
    expected_sparse = np.array([219986 / 239680, 220306 / 240000])
    np.testing.assert_allclose(sparsity.Sparsity, expected_sparse, atol=1e-12, rtol=0)
    np.testing.assert_allclose(sparsity.Sparsity_Pct, 100 * expected_sparse, atol=1e-10, rtol=0)
    print("2. Both matrix sparsity calculations: PASS")

    train, test = rec.split_ratings(ratings)
    original_train, original_test = train.copy(deep=True), test.copy(deep=True)
    assert (len(train), len(test)) == (15755, 3939)
    permutation = np.random.RandomState(42).permutation(len(ratings))
    np.testing.assert_array_equal(test.index, permutation[:3939])
    np.testing.assert_array_equal(train.index, permutation[3939:])
    assert set(train.index).isdisjoint(test.index)
    pd.testing.assert_frame_equal(pd.concat([train, test]).sort_index(), ratings)
    print("3. Exact seed-42 rating-level holdout: PASS")

    fit = rec.fit_recommender(train)
    check_fit(train, fit)
    assert fit["matrix"].notna().sum().sum() == 15755
    assert fit["means"].notna().sum() == 2991
    heldout_cells = fit["matrix"].to_numpy()[test.user_id.to_numpy() - 1, test.restaurant_id.to_numpy() - 1]
    assert np.isnan(heldout_cells).all()
    snapshot = {k: v.copy(deep=True) if isinstance(v, (pd.DataFrame, pd.Series)) else v for k, v in fit.items()}
    print("4. Independent training-only means and cosine similarity: PASS")

    # Artificial similarities test positive selection, zero deviations and both fallbacks.
    toy = pd.DataFrame([[5., 3., 1., 3., np.nan, np.nan]], index=[100], columns=[1, 2, 3, 4, 98, 99])
    sim = pd.DataFrame(0., index=toy.columns, columns=toy.columns)
    sim.loc[99, [1, 2, 3, 4, 98]] = [.8, .4, .2, -.9, .99]
    fixture = {"matrix": toy, "means": toy.mean(axis=1), "global_mean": 2.5, "similarity": sim}
    prediction, ids, reason = rec.predict_rating(100, 99, fixture)
    assert ids == [1, 2, 3] and reason == "weighted_neighbors"
    np.testing.assert_allclose(prediction, 3 + 1.2 / 1.4, atol=1e-12, rtol=0)
    assert rec.predict_rating(100, 98, fixture) == (3., [], "user_mean_fallback")
    assert rec.predict_rating(999, 99, fixture) == (2.5, [], "global_mean_fallback")
    print("5. Controlled positive weighting and fallback rules: PASS")

    items = list(range(12, 0, -1)) + [99]
    toy = pd.DataFrame([[float(1 + j % 5) for j in items[:-1]] + [np.nan]], index=[200], columns=items)
    sim = pd.DataFrame(0., index=items, columns=items)
    sim.loc[99, list(range(1, 13))] = .5
    fixture = {"matrix": toy, "means": toy.mean(axis=1), "global_mean": 2.5, "similarity": sim}
    assert rec.predict_rating(200, 99, fixture)[1] == list(range(1, 11))
    sim.loc[99, 12] = .9
    assert rec.predict_rating(200, 99, fixture)[1] == [12] + list(range(1, 10))
    ranking = pd.DataFrame({"Restaurant_ID": [19, 3, 25, 8], "Prediction": [4.0000004, 3.9, 4.5000001, 4.0000001]})
    assert rec.rank_candidates(ranking).Restaurant_ID.tolist() == [25, 8, 19, 3]
    print("6. Top-10 cap, similarity ties and six-decimal ranking: PASS")

    result = rec.evaluate_recommender(fit, test)
    evaluated = result["evaluation"]
    assert evaluated.index.equals(test.index)
    pd.testing.assert_frame_equal(evaluated[["user_id", "restaurant_id"]], test[["user_id", "restaurant_id"]])
    pd.testing.assert_series_equal(evaluated.Actual_Rating, test.rating, check_names=False)
    refs = [reference_prediction(u, i, fit) for u, i in test[["user_id", "restaurant_id"]].itertuples(index=False, name=None)]
    predictions = np.array([row[0] for row in refs])
    np.testing.assert_allclose(evaluated.Item_Prediction, predictions, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(evaluated.Neighbor_Count, [len(row[1]) for row in refs])
    assert evaluated.Reason.tolist() == [row[2] for row in refs]
    print("7. All 3939 independent held-out predictions: PASS")

    actual = test.rating.to_numpy()
    baseline = np.sqrt(np.mean((actual - fit["global_mean"]) ** 2))
    rmse = np.sqrt(np.mean((actual - predictions) ** 2))
    np.testing.assert_allclose([result["baseline_rmse"], result["item_rmse"]], [baseline, rmse], atol=1e-12, rtol=0)
    np.testing.assert_allclose([baseline, rmse], [1.175104761817, 1.005450194171], atol=1e-12, rtol=0)
    assert .85 <= rmse <= 1.05 and rmse < baseline
    np.testing.assert_allclose(result["relative_reduction_pct"], 14.43739938, atol=1e-8, rtol=0)
    print("8. Independent RMSE and official performance expectations: PASS")

    counts = result["group_summary"].set_index("Prediction_Method").Ratings.to_dict()
    assert counts == {"weighted_neighbors": 3356, "user_mean_fallback": 573, "global_mean_fallback": 10}
    assert result["neighbor_counts"].to_dict() == {0: 583, 1: 1236, 2: 1040, 3: 633, 4: 291, 5: 111, 6: 35, 7: 9, 8: 1}
    for row in result["group_summary"].itertuples(index=False):
        g = evaluated[evaluated.Reason == row.Prediction_Method]
        np.testing.assert_allclose([row.Baseline_RMSE, row.Item_RMSE, row.Mean_Neighbors, row.Share_Pct],
            [np.sqrt(np.mean((g.Actual_Rating - g.Baseline_Prediction) ** 2)),
             np.sqrt(np.mean((g.Actual_Rating - g.Item_Prediction) ** 2)), g.Neighbor_Count.mean(), 100 * len(g) / len(test)], atol=1e-12, rtol=0)
    print("9. Prediction coverage and fallback diagnostics: PASS")

    perturbed = ratings.copy(deep=True)
    perturbed.loc[test.index, "rating"] = 6 - perturbed.loc[test.index, "rating"]
    assert (perturbed.rating != ratings.rating).sum() == 3170
    new_train, new_test = rec.split_ratings(perturbed)
    pd.testing.assert_frame_equal(new_train, train)
    changed_fit = rec.fit_recommender(new_train)
    changed = rec.evaluate_recommender(changed_fit, new_test)["evaluation"]
    pd.testing.assert_frame_equal(changed.drop(columns="Actual_Rating"), evaluated.drop(columns="Actual_Rating"))
    for key in fit:
        np.testing.assert_allclose(changed_fit[key], fit[key], atol=1e-12, rtol=0, equal_nan=True)
    print("10. Held-out label perturbation cannot affect predictions: PASS")

    full = rec.fit_recommender(ratings)
    check_fit(ratings, full)
    assert full["matrix"].notna().sum().sum() == 19694
    np.testing.assert_array_equal(full["matrix"].to_numpy()[test.user_id.to_numpy() - 1, test.restaurant_id.to_numpy() - 1], test.rating)
    np.testing.assert_allclose(full["means"].loc[[1, 2, 3]], [15 / 7, 3., 8 / 3], atol=1e-12, rtol=0)
    try:
        rec.evaluate_recommender(full, test)
    except AssertionError as error:
        assert str(error) == "Held-out rating leaked into fit."
    else:
        raise AssertionError("Full-data evaluation was accepted.")
    print("11. Full-data refit and leaked evaluation rejection: PASS")

    candidates, top = rec.recommend_restaurants(full)
    assert len(candidates) == 224 and len(top) == 15
    assert not candidates.duplicated(["User_ID", "Restaurant_ID"]).any()
    for user, count in [(1, 73), (2, 74), (3, 77)]:
        known = set(ratings.loc[ratings.user_id == user, "restaurant_id"])
        eligible = set(range(1, 81)) - known
        group = candidates[candidates.User_ID == user]
        assert len(group) == count and set(group.Restaurant_ID) == eligible
        refs = {i: reference_prediction(user, i, full) for i in eligible}
        for row in group.itertuples(index=False):
            value, neighbors, reason = refs[row.Restaurant_ID]
            np.testing.assert_allclose(row.Prediction, value, atol=1e-12, rtol=0)
            assert row.Neighbors == neighbors and row.Reason == reason and row.Neighbor_Count == len(neighbors)
            assert set(neighbors).issubset(known)
        order = sorted(eligible, key=lambda i: (-round(refs[i][0], 6), i))
        assert group.Restaurant_ID.tolist() == order
        assert top.loc[top.User_ID == user, "Restaurant_ID"].tolist() == order[:5]
    print("12. All 224 candidates, independent ranking and rated-item exclusion: PASS")

    expected = {1: ([71, 58, 56, 46, 6], [2.469076, 2.343936, 2.288605, 2.282392, 2.278685]),
                2: ([42, 68, 10, 8, 59], [4.781524, 4.723649, 4.698831, 4.680101, 4.644614]),
                3: ([1, 11, 12, 13, 14], [4., 4., 4., 4., 4.])}
    for user, (ids, scores) in expected.items():
        group = top[top.User_ID == user]
        assert group.Rank.tolist() == [1, 2, 3, 4, 5]
        assert group.Restaurant_ID.tolist() == ids
        np.testing.assert_allclose(group.Rounded_Prediction, scores, atol=1e-12, rtol=0)
    assert candidates.loc[candidates.User_ID == 3, "Rounded_Prediction"].eq(4.).sum() == 21
    assert all(ids == [28] for ids in top.loc[top.User_ID == 3, "Neighbors"])
    print("13. Historical top-five lists and User 3 tie evidence: PASS")

    fresh = run_c5()
    pd.testing.assert_frame_equal(fresh["recommendations"], top)
    pd.testing.assert_frame_equal(fresh["candidates"], candidates)
    pd.testing.assert_frame_equal(fresh["evaluation"]["evaluation"], evaluated)
    text = REPORT_PATH.read_text(encoding="utf-8")
    marker = "\n## C5 "
    assert text.count(marker) == 1
    section = "## C5 " + text.split(marker, 1)[1]
    assert section == build_c5_report(fresh)
    for phrase in ["91.794167", "1.175104761817", "1.005450194171", "strictly positive similarity", "at most 10", "not for either test RMSE"]:
        assert phrase in section
    print("14. Integrated C5 results and exact saved report reproduction: PASS")

    pd.testing.assert_frame_equal(ratings, original)
    pd.testing.assert_frame_equal(train, original_train)
    pd.testing.assert_frame_equal(test, original_test)
    for key, value in snapshot.items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(fit[key], value)
        elif isinstance(value, pd.Series):
            pd.testing.assert_series_equal(fit[key], value)
        else:
            assert fit[key] == value
    for path, digest in before.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, str(path)
    print(f"15. Original inputs, evaluation fit and {len(protected)} protected files unchanged: PASS")
    print("\nAll 15 C5 recommender verification checks passed.")


if __name__ == "__main__":
    main()
