"""Training-only hyperparameter search for ETA regression."""

import numpy as np

from sklearn.base import clone
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import (
    KFold,
    ParameterSampler,
    RandomizedSearchCV,
)

from xgboost import XGBRegressor

from src.features import build_preprocessing_pipeline


XGB_SEARCH_SPACE = {
    "model__n_estimators": [100, 200, 300, 400],
    "model__max_depth": [2, 3, 4],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__subsample": [0.8, 1.0],
    "model__colsample_bytree": [0.8, 1.0],
    "model__reg_lambda": [1.0, 5.0],
}

XGB_SEARCH_ITERATIONS = 20


def search_eta_xgboost(
    train,
    fit_data,
    val_data,
    target="delivery_time_min",
    random_state=42,
):
    """Search XGBoost configurations using training data only."""

    np.random.seed(random_state)

    # Validate the supplied training and validation partitions.
    assert random_state == 42
    assert len(train) == 9568
    assert len(fit_data) == 7654
    assert len(val_data) == 1914

    assert train["order_id"].is_unique
    assert fit_data["order_id"].is_unique
    assert val_data["order_id"].is_unique

    fit_ids = set(fit_data["order_id"])
    val_ids = set(val_data["order_id"])

    assert fit_ids.isdisjoint(val_ids)
    assert fit_ids | val_ids == set(train["order_id"])

    assert np.isfinite(train[target]).all()

    # Target-independent frequency counts.
    counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    fixed_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cpu",
        "random_state": random_state,
        "n_jobs": 1,
    }

    model = XGBRegressor(**fixed_params)

    assert model.get_params()[
        "early_stopping_rounds"
    ] is None

    pipeline = build_preprocessing_pipeline(
        counts,
        drop_first=False,
    )

    pipeline.steps.append(("model", model))

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state,
    )

    # Reproduce the previously verified sampling design.
    expected_params = list(ParameterSampler(
        XGB_SEARCH_SPACE,
        n_iter=XGB_SEARCH_ITERATIONS,
        random_state=random_state,
    ))

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=XGB_SEARCH_SPACE,
        n_iter=XGB_SEARCH_ITERATIONS,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=random_state,
        n_jobs=1,
        refit=False,
        error_score="raise",
        return_train_score=False,
        verbose=1,
    )

    print("=== B6: XGBoost Randomized Search ===")
    print("Training rows:", len(train))
    print("Search configurations:", XGB_SEARCH_ITERATIONS)
    print("Early stopping: Disabled")
    print("Running randomized cross-validation...")

    X = train.drop(columns=[target])
    y = train[target]

    search.fit(X, y)

    cv_results = search.cv_results_

    assert len(cv_results["params"]) == 20
    assert cv_results["params"] == expected_params

    cv_means = -np.asarray(
        cv_results["mean_test_score"],
        dtype=float,
    )

    cv_stds = np.asarray(
        cv_results["std_test_score"],
        dtype=float,
    )

    assert np.isfinite(cv_means).all()
    assert np.isfinite(cv_stds).all()
    assert (cv_means >= 0).all()
    assert (cv_stds >= 0).all()

    print("Cross-validation results: PASS")

    # Evaluate every configuration on the shared ETA split.
    X_fit = fit_data.drop(columns=[target])
    y_fit = fit_data[target]

    X_val = val_data.drop(columns=[target])
    y_val = val_data[target]

    results = []

    print("\n=== Fixed ETA Validation Fits ===")

    for i, params in enumerate(
        cv_results["params"]
    ):
        candidate = clone(pipeline)
        candidate.set_params(**params)

        assert candidate.named_steps[
            "model"
        ].get_params()["early_stopping_rounds"] is None

        candidate.fit(X_fit, y_fit)

        predictions = candidate.predict(X_val)

        assert len(predictions) == len(val_data)
        assert np.isfinite(predictions).all()

        val_rmse = float(
            root_mean_squared_error(
                y_val,
                predictions,
            )
        )

        assert np.isfinite(val_rmse)
        assert val_rmse >= 0

        # Remove sklearn pipeline prefixes for logging.
        tuned_params = {
            key.removeprefix("model__"): value
            for key, value in params.items()
        }

        run_id = f"ETA_XGB_RS_{i + 1:02d}"

        row = {
            "run_id": run_id,
            "model": "XGBRegressor",
            "params": {
                **fixed_params,
                **tuned_params,
                "drop_first": False,
            },
            "cv_rmse_mean": float(cv_means[i]),
            "cv_rmse_std": float(cv_stds[i]),
            "val_rmse": val_rmse,
            "notes": (
                "RandomizedSearchCV; "
                "20 sampled configurations; "
                "shuffled 5-fold CV, seed 42; "
                "shared fixed ETA validation split; "
                "fixed boosting rounds in CV and validation; "
                "early stopping disabled; "
                "test data not used"
            ),
        }

        results.append(row)

        print(
            f"{run_id} | "
            f"CV RMSE={cv_means[i]:.6f} | "
            f"CV std={cv_stds[i]:.6f} | "
            f"Validation RMSE={val_rmse:.6f}",
            flush=True,
        )

    assert len(results) == 20

    assert len({
        row["run_id"] for row in results
    }) == 20

    best = min(
        results,
        key=lambda row: row["cv_rmse_mean"],
    )

    np.testing.assert_allclose(
        best["cv_rmse_mean"],
        -float(search.best_score_),
        rtol=0,
        atol=1e-12,
    )

    print("\n=== Best Randomized XGBoost Configuration ===")
    print("Run ID:", best["run_id"])
    print("Parameters:", best["params"])
    print(f"Mean CV RMSE: {best['cv_rmse_mean']:.6f}")
    print(f"CV RMSE std: {best['cv_rmse_std']:.6f}")
    print(f"Validation RMSE: {best['val_rmse']:.6f}")

    print("\nAll 20 configurations evaluated.")
    print("Randomized search checks: PASS")

    return results
