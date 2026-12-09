
"""Part B Stage 1: Delivery-time regression."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.linear_model import ElasticNet
from sklearn.exceptions import ConvergenceWarning
import warnings
from sklearn.model_selection import GridSearchCV
from sklearn.base import clone

from src.features import (
    build_preprocessing_pipeline,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

RANDOM_STATE = 42
TARGET = "delivery_time_min"

TRAIN_PATH = Path("data/train.csv")
EXPERIMENT_LOG_PATH = Path("experiments/experiment_log.csv")

EXPERIMENT_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]


def make_eta_validation_split(train):
    """Create the shared fixed ETA validation split."""

    fit_data, val_data = train_test_split(
        train,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    return fit_data, val_data


def get_training_data_version():
    """Return the SHA-256 hash of the training CSV."""

    return hashlib.sha256(
        TRAIN_PATH.read_bytes()
    ).hexdigest()


def record_eta_experiment(
    run_id,
    model,
    params,
    cv_rmse_mean,
    cv_rmse_std,
    val_rmse,
    notes="",
):
    """Record a development experiment without test metrics."""

    assert run_id != "FINAL", (
        "FINAL must be recorded by final evaluation."
    )

    metrics = [
        cv_rmse_mean,
        cv_rmse_std,
        val_rmse,
    ]

    assert np.isfinite(metrics).all()
    assert all(value >= 0 for value in metrics)

    data_version = get_training_data_version()

    row = {
        "run_id": run_id,
        "model": model,
        "data_version": data_version,
        "params_json": json.dumps(
            params, sort_keys=True
        ),
        "cv_rmse_mean": float(cv_rmse_mean),
        "cv_rmse_std": float(cv_rmse_std),
        "val_rmse": float(val_rmse),
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": notes,
    }

    rows = []

    if EXPERIMENT_LOG_PATH.exists():
        with EXPERIMENT_LOG_PATH.open(
            "r", newline="", encoding="utf-8"
        ) as file:
            reader = csv.DictReader(file)

            assert reader.fieldnames == EXPERIMENT_COLUMNS

            rows = list(reader)

        assert all(
            existing["data_version"] == data_version
            for existing in rows
        ), "Training dataset version mismatch"

        ids = [existing["run_id"] for existing in rows]

        assert len(ids) == len(set(ids))
        assert "FINAL" not in ids, (
            "Development logging is closed after FINAL."
        )

        assert all(
            existing[column] == ""
            for existing in rows
            for column in [
                "test_rmse", "test_mae", "test_r2"
            ]
        )

        for existing in rows:
            if existing["run_id"] == run_id:
                assert existing["model"] == model
                assert existing["params_json"] == row["params_json"]

        # Keep one row per reproducible configuration.
        rows = [
            existing for existing in rows
            if existing["run_id"] != run_id
        ]

    rows.append(row)

    EXPERIMENT_LOG_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary_path = EXPERIMENT_LOG_PATH.with_suffix(
        ".tmp"
    )

    with temporary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=EXPERIMENT_COLUMNS
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(EXPERIMENT_LOG_PATH)

    print("Experiment recorded:", run_id)

def evaluate_eta_candidate(
    train, estimator, drop_first=True
):
    """Evaluate a candidate using training data only."""

    # Officially permitted training frequency counts
    counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    # Construct the complete model pipeline
    pipeline = build_preprocessing_pipeline(
        counts, drop_first=drop_first
    )

    pipeline.steps.append(("model", estimator))

    # Five-fold cross-validation
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scores = -cross_val_score(
        pipeline,
        train.drop(columns=[TARGET]),
        train[TARGET],
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        error_score="raise",
    )

    assert len(scores) == 5
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()

    # Reuse the fixed ETA validation split
    fit_data, val_data = make_eta_validation_split(
        train
    )

    pipeline.fit(
        fit_data.drop(columns=[TARGET]),
        fit_data[TARGET],
    )

    predictions = pipeline.predict(
        val_data.drop(columns=[TARGET])
    )

    assert len(predictions) == len(val_data)
    assert np.isfinite(predictions).all()

    val_rmse = root_mean_squared_error(
        val_data[TARGET], predictions
    )

    return pipeline, scores, float(val_rmse)

def run_linear_regression():
    """Train and evaluate the Linear Regression model."""

    np.random.seed(RANDOM_STATE)

    train = pd.read_csv(TRAIN_PATH)

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert np.isfinite(train[TARGET]).all()

    model = LinearRegression(fit_intercept=True)

    pipeline, scores, val_rmse = (
        evaluate_eta_candidate(
            train,
            model,
            drop_first=True,
        )
    )

    cv_mean = float(scores.mean())
    cv_std = float(scores.std(ddof=0))

    print("=== B3: Linear Regression ===")
    print("Training rows:", len(train))
    print("Pipeline steps:", list(pipeline.named_steps))

    print("\nCross-validation RMSE (minutes):")

    for fold, score in enumerate(scores, start=1):
        print(f"Fold {fold}: {score:.6f}")

    print(f"\nMean CV RMSE: {cv_mean:.6f}")
    print(f"CV RMSE standard deviation: {cv_std:.6f}")
    print(f"Validation RMSE: {val_rmse:.6f}")

    # Inspect the fitted model
    preprocessor = pipeline.named_steps["preprocessor"]
    fitted_model = pipeline.named_steps["model"]

    names = preprocessor.get_feature_names_out()
    coefficients = fitted_model.coef_

    assert len(names) == len(coefficients)
    assert np.isfinite(coefficients).all()

    coefficient_table = pd.DataFrame({
        "feature": names,
        "coefficient": coefficients,
    })

    coefficient_table["absolute_coefficient"] = (
        coefficient_table["coefficient"].abs()
    )

    top_three = coefficient_table.sort_values(
        "absolute_coefficient",
        ascending=False,
    ).head(3)

    print("\nProcessed features:", len(names))
    print(f"Intercept: {fitted_model.intercept_:.6f}")

    print("\nTop 3 coefficients by absolute magnitude:")
    print(top_three.to_string(index=False))

    # Identify the dropped categorical baselines
    encoder = preprocessor.named_transformers_[
        "cat"
    ].named_steps["encoder"]

    print("\nCategorical baseline categories:")

    for column, categories, dropped in zip(
        CATEGORICAL_FEATURES,
        encoder.categories_,
        encoder.drop_idx_,
    ):
        print(f"{column}: {categories[dropped]}")

    # Obtain original-unit scaling factors
    scaler = preprocessor.named_transformers_[
        "num"
    ].named_steps["scaler"]

    print("\nNumerical feature scaling factors:")

    for column, scale in zip(
        NUMERIC_FEATURES, scaler.scale_
    ):
        print(f"{column}: {scale:.6f}")

    # Record the genuine experiment
    record_eta_experiment(
        run_id="ETA_LINEAR",
        model="LinearRegression",
        params={
            "fit_intercept": True,
            "drop_first": True,
        },
        cv_rmse_mean=cv_mean,
        cv_rmse_std=cv_std,
        val_rmse=val_rmse,
        notes=(
            "Shuffled 5-fold CV, seed 42; "
            "fixed 80/20 ETA validation split; "
            "coefficients from validation-split fit; "
            "test data not used"
        ),
    )

    print("\nLinear Regression evaluation completed.")


def run_knn_regression():
    """Evaluate all required KNN configurations."""

    np.random.seed(RANDOM_STATE)

    train = pd.read_csv(TRAIN_PATH)

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert np.isfinite(train[TARGET]).all()

    k_values = list(range(3, 32, 2))

    assert len(k_values) == 15

    results = []

    print("=== B3: KNN Regression ===")
    print("Training rows:", len(train))
    print("K values:", k_values)
    print("Total configurations:", len(k_values))

    for k in k_values:

        print(f"\nEvaluating k={k}...")

        model = KNeighborsRegressor(
            n_neighbors=k,
            weights="uniform",
            metric="euclidean",
            n_jobs=1,
        )

        pipeline, scores, val_rmse = (
            evaluate_eta_candidate(
                train,
                model,
                drop_first=False,
            )
        )

        cv_mean = float(scores.mean())
        cv_std = float(scores.std(ddof=0))

        processed_features = len(
            pipeline.named_steps[
                "preprocessor"
            ].get_feature_names_out()
        )

        assert processed_features == 35

        result = {
            "k": k,
            "cv_rmse_mean": cv_mean,
            "cv_rmse_std": cv_std,
            "val_rmse": val_rmse,
        }

        results.append(result)

        print(f"Mean CV RMSE: {cv_mean:.6f}")
        print(f"CV RMSE std: {cv_std:.6f}")
        print(f"Validation RMSE: {val_rmse:.6f}")

        record_eta_experiment(
            run_id=f"ETA_KNN_{k:02d}",
            model="KNeighborsRegressor",
            params={
                "n_neighbors": k,
                "weights": "uniform",
                "metric": "euclidean",
                "n_jobs": 1,
                "drop_first": False,
            },
            cv_rmse_mean=cv_mean,
            cv_rmse_std=cv_std,
            val_rmse=val_rmse,
            notes=(
                "Shuffled 5-fold CV, seed 42; "
                "fixed 80/20 ETA validation split; "
                "scaled numerical features; "
                "full one-hot encoding; "
                "test data not used"
            ),
        )

    results_table = pd.DataFrame(results)

    assert len(results_table) == 15
    assert results_table["k"].tolist() == k_values

    assert np.isfinite(
        results_table[
            [
                "cv_rmse_mean",
                "cv_rmse_std",
                "val_rmse",
            ]
        ].to_numpy()
    ).all()

    # Select k using mean CV RMSE only.
    # Prefer smaller k if scores are exactly tied.
    best = results_table.sort_values(
        ["cv_rmse_mean", "k"]
    ).iloc[0]

    print("\n=== Complete KNN Results ===")

    print(
        results_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== Selected KNN Configuration ===")
    print("Best k:", int(best["k"]))
    print(
        f"Best mean CV RMSE: "
        f"{best['cv_rmse_mean']:.6f}"
    )
    print(
        f"Best CV RMSE std: "
        f"{best['cv_rmse_std']:.6f}"
    )
    print(
        f"Validation RMSE: "
        f"{best['val_rmse']:.6f}"
    )

    print("Processed features:", processed_features)
    print("Selection criterion: minimum mean CV RMSE")
    print("All 15 KNN configurations evaluated.")
    print("KNN evaluation completed successfully.")



def run_ridge_regression():
    """Tune and evaluate Ridge Regression."""

    np.random.seed(RANDOM_STATE)

    train = pd.read_csv(TRAIN_PATH)

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert np.isfinite(train[TARGET]).all()

    alphas = np.logspace(-3, 5, 9).tolist()

    counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    pipeline = build_preprocessing_pipeline(
        counts, drop_first=True
    )

    pipeline.steps.append((
        "model",
        Ridge(fit_intercept=True, solver="svd"),
    ))

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"model__alpha": alphas},
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        refit=False,
        error_score="raise",
    )

    print("=== B4: Ridge Regression ===")
    print("Training rows:", len(train))
    print("Alpha grid:", alphas)
    print("Total configurations:", len(alphas))
    print("Running exhaustive GridSearchCV...")

    search.fit(
        train.drop(columns=[TARGET]),
        train[TARGET],
    )

    cv_results = search.cv_results_

    assert len(cv_results["params"]) == 9

    fit_data, val_data = make_eta_validation_split(
        train
    )

    results = []

    for i, params in enumerate(
        cv_results["params"], start=1
    ):
        alpha = float(params["model__alpha"])

        cv_mean = float(
            -cv_results["mean_test_score"][i - 1]
        )

        cv_std = float(
            cv_results["std_test_score"][i - 1]
        )

        candidate = clone(pipeline).set_params(
            model__alpha=alpha
        )

        candidate.fit(
            fit_data.drop(columns=[TARGET]),
            fit_data[TARGET],
        )

        predictions = candidate.predict(
            val_data.drop(columns=[TARGET])
        )

        assert len(predictions) == len(val_data)
        assert np.isfinite(predictions).all()

        val_rmse = float(
            root_mean_squared_error(
                val_data[TARGET], predictions
            )
        )

        assert np.isfinite(
            [cv_mean, cv_std, val_rmse]
        ).all()

        assert min(cv_mean, cv_std, val_rmse) >= 0

        names = candidate.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        coefficients = candidate.named_steps[
            "model"
        ].coef_

        assert len(names) == len(coefficients) == 30
        assert np.isfinite(coefficients).all()

        zero_count = int(
            np.count_nonzero(coefficients == 0)
        )

        results.append({
            "alpha": alpha,
            "cv_rmse_mean": cv_mean,
            "cv_rmse_std": cv_std,
            "val_rmse": val_rmse,
            "zero_coefficients": zero_count,
        })

        print(f"\nAlpha: {alpha:g}")
        print(f"Mean CV RMSE: {cv_mean:.6f}")
        print(f"CV RMSE std: {cv_std:.6f}")
        print(f"Validation RMSE: {val_rmse:.6f}")
        print("Exactly zero coefficients:", zero_count)

        record_eta_experiment(
            run_id=f"ETA_RIDGE_{i:02d}",
            model="Ridge",
            params={
                "alpha": alpha,
                "fit_intercept": True,
                "solver": "svd",
                "drop_first": True,
            },
            cv_rmse_mean=cv_mean,
            cv_rmse_std=cv_std,
            val_rmse=val_rmse,
            notes=(
                "Exhaustive GridSearchCV; "
                "shuffled 5-fold CV, seed 42; "
                "fixed 80/20 ETA validation split; "
                "test data not used"
            ),
        )

    results_table = pd.DataFrame(results)

    best = results_table.sort_values(
        ["cv_rmse_mean", "alpha"]
    ).iloc[0]

    assert np.isclose(
        best["cv_rmse_mean"],
        -search.best_score_,
        atol=1e-10,
        rtol=0,
    )

    print("\n=== Complete Ridge Results ===")

    print(
        results_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== Selected Ridge Configuration ===")
    print("Best alpha:", float(best["alpha"]))
    print(
        f"Best mean CV RMSE: "
        f"{best['cv_rmse_mean']:.6f}"
    )
    print(
        f"Best CV RMSE std: "
        f"{best['cv_rmse_std']:.6f}"
    )
    print(
        f"Validation RMSE: "
        f"{best['val_rmse']:.6f}"
    )
    print(
        "Exactly zero coefficients:",
        int(best["zero_coefficients"]),
    )

    print("Processed features: 30")
    print("GridSearchCV selection verification: PASS")
    print("All 9 Ridge configurations evaluated.")
    print("Ridge evaluation completed successfully.")



def run_lasso_regression():
    """Tune Lasso and inspect exactly zero coefficients."""

    np.random.seed(RANDOM_STATE)

    train = pd.read_csv(TRAIN_PATH)

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert np.isfinite(train[TARGET]).all()

    alphas = np.logspace(-4, 0, 9).tolist()

    results = []
    fitted_pipelines = {}

    print("=== B4: Lasso Regression ===")
    print("Training rows:", len(train))
    print("Alpha grid:", alphas)
    print("Total configurations:", len(alphas))

    for i, alpha in enumerate(alphas, start=1):

        print(f"\nEvaluating alpha={alpha:.10g}...")

        model = Lasso(
            alpha=alpha,
            fit_intercept=True,
            max_iter=100000,
            tol=1e-6,
            selection="cyclic",
            random_state=RANDOM_STATE,
        )

        # Reject unconverged model configurations.
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error", ConvergenceWarning
            )

            pipeline, scores, val_rmse = (
                evaluate_eta_candidate(
                    train,
                    model,
                    drop_first=True,
                )
            )

        cv_mean = float(scores.mean())
        cv_std = float(scores.std(ddof=0))

        preprocessor = pipeline.named_steps[
            "preprocessor"
        ]

        fitted_model = pipeline.named_steps["model"]

        names = preprocessor.get_feature_names_out()
        coefficients = fitted_model.coef_

        assert len(names) == len(coefficients) == 30
        assert np.isfinite(coefficients).all()

        zero_mask = coefficients == 0

        zero_count = int(
            np.count_nonzero(zero_mask)
        )

        assert 0 <= zero_count <= len(coefficients)

        results.append({
            "alpha": alpha,
            "cv_rmse_mean": cv_mean,
            "cv_rmse_std": cv_std,
            "val_rmse": val_rmse,
            "zero_coefficients": zero_count,
        })

        fitted_pipelines[alpha] = pipeline

        print(f"Mean CV RMSE: {cv_mean:.6f}")
        print(f"CV RMSE std: {cv_std:.6f}")
        print(f"Validation RMSE: {val_rmse:.6f}")
        print("Exactly zero coefficients:", zero_count)
        print("Convergence verification: PASS")

        record_eta_experiment(
            run_id=f"ETA_LASSO_{i:02d}",
            model="Lasso",
            params={
                "alpha": alpha,
                "fit_intercept": True,
                "max_iter": 100000,
                "tol": 1e-6,
                "selection": "cyclic",
                "random_state": RANDOM_STATE,
                "drop_first": True,
            },
            cv_rmse_mean=cv_mean,
            cv_rmse_std=cv_std,
            val_rmse=val_rmse,
            notes=(
                "Shuffled 5-fold CV, seed 42; "
                "fixed 80/20 ETA validation split; "
                f"exactly zero coefficients: {zero_count}; "
                "test data not used"
            ),
        )

    results_table = pd.DataFrame(results)

    assert len(results_table) == 9

    best = results_table.sort_values(
        ["cv_rmse_mean", "alpha"]
    ).iloc[0]

    best_alpha = float(best["alpha"])

    best_pipeline = fitted_pipelines[best_alpha]

    preprocessor = best_pipeline.named_steps[
        "preprocessor"
    ]

    fitted_model = best_pipeline.named_steps[
        "model"
    ]

    names = preprocessor.get_feature_names_out()
    coefficients = fitted_model.coef_

    zero_features = names[
        coefficients == 0
    ].tolist()

    assert len(zero_features) == int(
        best["zero_coefficients"]
    )

    print("\n=== Complete Lasso Results ===")

    print(
        results_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}",
        )
    )

    print("\n=== Selected Lasso Configuration ===")
    print("Best alpha:", best_alpha)

    print(
        f"Best mean CV RMSE: "
        f"{best['cv_rmse_mean']:.6f}"
    )

    print(
        f"Best CV RMSE std: "
        f"{best['cv_rmse_std']:.6f}"
    )

    print(
        f"Validation RMSE: "
        f"{best['val_rmse']:.6f}"
    )

    print("Total coefficients:", len(coefficients))
    print("Exactly zero coefficients:", len(zero_features))
    print(
        "Non-zero coefficients:",
        len(coefficients) - len(zero_features),
    )

    print("\n=== Exactly Zero Feature Names ===")

    if zero_features:
        for name in zero_features:
            print(name)
    else:
        print("None")

    print("\n=== Selected Lasso Coefficients ===")

    coefficient_table = pd.DataFrame({
        "feature": names,
        "coefficient": coefficients,
    })

    print(
        coefficient_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}",
        )
    )

    encoder = preprocessor.named_transformers_[
        "cat"
    ].named_steps["encoder"]

    print("\nCategorical baseline categories:")

    for column, categories, dropped in zip(
        CATEGORICAL_FEATURES,
        encoder.categories_,
        encoder.drop_idx_,
    ):
        print(f"{column}: {categories[dropped]}")

    print("\nAll 9 Lasso configurations evaluated.")
    print("All convergence checks passed.")
    print("Lasso evaluation completed successfully.")



def run_elasticnet_regression():
    """Tune and evaluate ElasticNet Regression."""

    np.random.seed(RANDOM_STATE)

    train = pd.read_csv(TRAIN_PATH)

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert np.isfinite(train[TARGET]).all()

    alphas = np.logspace(-4, 0, 9).tolist()

    results = []

    print("=== B4: ElasticNet Regression ===")
    print("Training rows:", len(train))
    print("Alpha grid:", alphas)
    print("Total configurations:", len(alphas))
    print("L1 ratio:", 0.5)

    for i, alpha in enumerate(alphas, start=1):

        print(f"\nEvaluating alpha={alpha:.10g}...")

        model = ElasticNet(
            alpha=alpha,
            l1_ratio=0.5,
            fit_intercept=True,
            max_iter=100000,
            tol=1e-6,
            selection="cyclic",
            random_state=RANDOM_STATE,
        )

        # Reject unconverged configurations.
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error", ConvergenceWarning
            )

            pipeline, scores, val_rmse = (
                evaluate_eta_candidate(
                    train,
                    model,
                    drop_first=True,
                )
            )

        cv_mean = float(scores.mean())
        cv_std = float(scores.std(ddof=0))

        names = pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        coefficients = pipeline.named_steps[
            "model"
        ].coef_

        assert len(names) == len(coefficients) == 30
        assert np.isfinite(coefficients).all()

        assert np.isfinite(
            [cv_mean, cv_std, val_rmse]
        ).all()

        zero_features = names[
            coefficients == 0
        ].tolist()

        zero_count = len(zero_features)

        results.append({
            "alpha": alpha,
            "cv_rmse_mean": cv_mean,
            "cv_rmse_std": cv_std,
            "val_rmse": val_rmse,
            "zero_coefficients": zero_count,
            "zero_features": zero_features,
        })

        print(f"Mean CV RMSE: {cv_mean:.6f}")
        print(f"CV RMSE std: {cv_std:.6f}")
        print(f"Validation RMSE: {val_rmse:.6f}")
        print("Exactly zero coefficients:", zero_count)
        print("Convergence verification: PASS")

        record_eta_experiment(
            run_id=f"ETA_ELASTICNET_{i:02d}",
            model="ElasticNet",
            params={
                "alpha": alpha,
                "l1_ratio": 0.5,
                "fit_intercept": True,
                "max_iter": 100000,
                "tol": 1e-6,
                "selection": "cyclic",
                "random_state": RANDOM_STATE,
                "drop_first": True,
            },
            cv_rmse_mean=cv_mean,
            cv_rmse_std=cv_std,
            val_rmse=val_rmse,
            notes=(
                "Shuffled 5-fold CV, seed 42; "
                "fixed 80/20 ETA validation split; "
                f"exactly zero coefficients: {zero_count}; "
                "test data not used"
            ),
        )

    results_table = pd.DataFrame(results)

    assert len(results_table) == 9
    assert results_table["alpha"].is_unique

    best = results_table.sort_values(
        ["cv_rmse_mean", "alpha"]
    ).iloc[0]

    print("\n=== Complete ElasticNet Results ===")

    print(
        results_table.drop(
            columns=["zero_features"]
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}",
        )
    )

    print("\n=== Selected ElasticNet Configuration ===")

    print("Best alpha:", float(best["alpha"]))
    print("L1 ratio:", 0.5)

    print(
        f"Best mean CV RMSE: "
        f"{best['cv_rmse_mean']:.6f}"
    )

    print(
        f"Best CV RMSE std: "
        f"{best['cv_rmse_std']:.6f}"
    )

    print(
        f"Validation RMSE: "
        f"{best['val_rmse']:.6f}"
    )

    print("Total coefficients: 30")

    print(
        "Exactly zero coefficients:",
        int(best["zero_coefficients"]),
    )

    print(
        "Non-zero coefficients:",
        30 - int(best["zero_coefficients"]),
    )

    print("\n=== Exactly Zero Feature Names ===")

    if best["zero_features"]:
        for name in best["zero_features"]:
            print(name)
    else:
        print("None")

    print("\nAll 9 ElasticNet configurations evaluated.")
    print("All convergence checks passed.")
    print("ElasticNet evaluation completed successfully.")


def run_random_forest_regression():
    """Evaluate Random Forest and feature importance."""

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import r2_score

    np.random.seed(RANDOM_STATE)

    train = pd.read_csv(TRAIN_PATH)

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert np.isfinite(train[TARGET]).all()

    params = {
        "n_estimators": 200,
        "min_samples_leaf": 10,
        "bootstrap": True,
        "oob_score": True,
        "random_state": RANDOM_STATE,
        "n_jobs": 1,
    }

    model = RandomForestRegressor(**params)

    print("=== B5: Random Forest Regression ===")
    print("Training rows:", len(train))
    print("Model parameters:", params)
    print("Running five-fold cross-validation...")

    pipeline, scores, val_rmse = (
        evaluate_eta_candidate(
            train,
            model,
            drop_first=False,
        )
    )

    cv_mean = float(scores.mean())
    cv_std = float(scores.std(ddof=0))

    fit_data, val_data = make_eta_validation_split(
        train
    )

    X_val = val_data.drop(columns=[TARGET])
    y_val = val_data[TARGET]

    predictions = pipeline.predict(X_val)

    fitted_model = pipeline.named_steps["model"]

    oob_r2 = float(fitted_model.oob_score_)
    val_r2 = float(r2_score(y_val, predictions))

    assert np.isfinite(
        [cv_mean, cv_std, val_rmse, oob_r2, val_r2]
    ).all()

    assert len(fitted_model.estimators_) == 200
    assert len(fitted_model.oob_prediction_) == len(
        fit_data
    )

    print("\nCross-validation RMSE:")

    for fold, score in enumerate(scores, start=1):
        print(f"Fold {fold}: {score:.6f}")

    print(f"\nMean CV RMSE: {cv_mean:.6f}")
    print(f"CV RMSE std: {cv_std:.6f}")
    print(f"Validation RMSE: {val_rmse:.6f}")

    print("\n=== OOB and Validation Comparison ===")
    print("Fitting rows:", len(fit_data))
    print("Validation rows:", len(val_data))
    print(f"OOB R2: {oob_r2:.6f}")
    print(f"Validation R2: {val_r2:.6f}")
    print(f"R2 difference: {val_r2 - oob_r2:.6f}")

    # Names of transformed model features
    feature_names = pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    impurity = fitted_model.feature_importances_

    assert len(feature_names) == len(impurity) == 35
    assert np.isfinite(impurity).all()
    assert np.isclose(impurity.sum(), 1.0)

    impurity_table = pd.DataFrame({
        "feature": feature_names,
        "importance": impurity,
    }).sort_values(
        "importance",
        ascending=False,
    )

    print("\n=== Top 5 Impurity-Based Features ===")
    print(
        impurity_table.head(5).to_string(
            index=False
        )
    )

    # Transform validation data without refitting
    X_val_processed = pipeline[:-1].transform(
        X_val
    )

    assert X_val_processed.shape == (1914, 35)
    assert np.isfinite(X_val_processed).all()

    np.testing.assert_allclose(
        fitted_model.predict(X_val_processed),
        predictions,
        rtol=1e-9,
        atol=1e-9,
    )

    print("\nCalculating permutation importance...")

    permutation = permutation_importance(
        fitted_model,
        X_val_processed,
        y_val,
        scoring="r2",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    assert np.isfinite(
        permutation.importances
    ).all()

    permutation_table = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": permutation.importances_mean,
        "importance_std": permutation.importances_std,
    }).sort_values(
        "importance_mean",
        ascending=False,
    )

    print("\n=== Top 5 Permutation Features ===")
    print(
        permutation_table.head(5).to_string(
            index=False
        )
    )

    record_eta_experiment(
        run_id="ETA_RF_BASE",
        model="RandomForestRegressor",
        params={
            **params,
            "drop_first": False,
        },
        cv_rmse_mean=cv_mean,
        cv_rmse_std=cv_std,
        val_rmse=val_rmse,
        notes=(
            "Shuffled 5-fold CV, seed 42; "
            "fixed 80/20 ETA validation split; "
            f"OOB R2={oob_r2:.8f}; "
            f"validation R2={val_r2:.8f}; "
            "permutation importance on transformed "
            "validation features, R2 scoring, "
            "10 repeats; test data not used"
        ),
    )

    print("\nRandom Forest checks: PASS")
    print("Random Forest evaluation completed successfully.")

def run_xgboost_regression():
    """Evaluate XGBoost with separate CV and early stopping."""

    from xgboost import XGBRegressor

    np.random.seed(RANDOM_STATE)

    train = pd.read_csv(TRAIN_PATH)

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert np.isfinite(train[TARGET]).all()

    params = {
        "n_estimators": 600,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cpu",
        "random_state": RANDOM_STATE,
        "n_jobs": 1,
    }

    patience = 30

    counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    print("=== B5: XGBoost Regression ===")
    print("Training rows:", len(train))
    print("Model parameters:", params)

    # -------------------------------------------------
    # 1. Cross-validation WITHOUT early stopping
    # -------------------------------------------------

    cv_model = XGBRegressor(**params)

    assert cv_model.get_params()[
        "early_stopping_rounds"
    ] is None

    cv_pipeline = build_preprocessing_pipeline(
        counts,
        drop_first=False,
    )

    cv_pipeline.steps.append(
        ("model", cv_model)
    )

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    print("\nRunning five-fold cross-validation...")
    print("Early stopping in CV: Disabled")

    scores = -cross_val_score(
        cv_pipeline,
        train.drop(columns=[TARGET]),
        train[TARGET],
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        error_score="raise",
    )

    assert len(scores) == 5
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()

    cv_mean = float(scores.mean())
    cv_std = float(scores.std(ddof=0))

    print("\nCross-validation RMSE:")

    for fold, score in enumerate(scores, start=1):
        print(f"Fold {fold}: {score:.6f}")

    print(f"Mean CV RMSE: {cv_mean:.6f}")
    print(f"CV RMSE std: {cv_std:.6f}")

    # -------------------------------------------------
    # 2. Shared fixed ETA validation split
    # -------------------------------------------------

    fit_data, val_data = make_eta_validation_split(
        train
    )

    assert len(fit_data) == 7654
    assert len(val_data) == 1914

    assert set(fit_data["order_id"]).isdisjoint(
        val_data["order_id"]
    )

    X_fit = fit_data.drop(columns=[TARGET])
    y_fit = fit_data[TARGET]

    X_val = val_data.drop(columns=[TARGET])
    y_val = val_data[TARGET]

    validation_pipeline = (
        build_preprocessing_pipeline(
            counts,
            drop_first=False,
        )
    )

    # Fit preprocessing only on fitting partition
    X_fit_processed = (
        validation_pipeline.fit_transform(X_fit)
    )

    # Transform validation without refitting
    X_val_processed = (
        validation_pipeline.transform(X_val)
    )

    assert X_fit_processed.shape == (7654, 35)
    assert X_val_processed.shape == (1914, 35)

    assert np.isfinite(X_fit_processed).all()
    assert np.isfinite(X_val_processed).all()

    print("\n=== Fixed ETA Validation Fit ===")
    print("Fitting rows:", len(X_fit))
    print("Validation rows:", len(X_val))
    print("Processed features:", 35)
    print("Preprocessing integrity: PASS")

    # -------------------------------------------------
    # 3. Separate XGBoost fit WITH early stopping
    # -------------------------------------------------

    early_model = XGBRegressor(
        **params,
        early_stopping_rounds=patience,
    )

    print("\nTraining with early stopping...")
    print("Early stopping patience:", patience)

    early_model.fit(
        X_fit_processed,
        y_fit,
        eval_set=[
            (X_val_processed, y_val)
        ],
        verbose=False,
    )

    history = np.asarray(
        early_model.evals_result()[
            "validation_0"
        ]["rmse"],
        dtype=float,
    )

    best_iteration = int(
        early_model.best_iteration
    )

    best_tree_count = best_iteration + 1

    executed_rounds = len(history)

    stopped_early = (
        executed_rounds < params["n_estimators"]
    )

    assert np.isfinite(history).all()

    assert (
        0 <= best_iteration
        < executed_rounds
        <= params["n_estimators"]
    )

    np.testing.assert_allclose(
        history[best_iteration],
        history.min(),
        rtol=1e-7,
        atol=1e-7,
    )

    np.testing.assert_allclose(
        float(early_model.best_score),
        history[best_iteration],
        rtol=1e-7,
        atol=1e-7,
    )

    # -------------------------------------------------
    # 4. Verify best-iteration predictions
    # -------------------------------------------------

    predictions = early_model.predict(
        X_val_processed
    )

    explicit_predictions = early_model.predict(
        X_val_processed,
        iteration_range=(0, best_tree_count),
    )

    np.testing.assert_allclose(
        predictions,
        explicit_predictions,
        rtol=1e-6,
        atol=1e-6,
    )

    validation_pipeline.steps.append(
        ("model", early_model)
    )

    pipeline_predictions = (
        validation_pipeline.predict(X_val)
    )

    np.testing.assert_allclose(
        predictions,
        pipeline_predictions,
        rtol=1e-6,
        atol=1e-6,
    )

    val_rmse = float(
        root_mean_squared_error(
            y_val,
            pipeline_predictions,
        )
    )

    assert np.isfinite(predictions).all()
    assert np.isfinite(val_rmse)

    np.testing.assert_allclose(
        val_rmse,
        float(early_model.best_score),
        rtol=1e-5,
        atol=1e-5,
    )

    print("\n=== Early Stopping Results ===")

    print(
        "Maximum boosting rounds:",
        params["n_estimators"],
    )

    print("Executed boosting rounds:", executed_rounds)
    print("Stopped before round cap:", stopped_early)
    print("Best iteration (zero-based):", best_iteration)
    print("Best number of trees:", best_tree_count)

    print(
        f"Best XGBoost score: "
        f"{float(early_model.best_score):.6f}"
    )

    print(f"Validation RMSE: {val_rmse:.6f}")

    print("Best iteration verification: PASS")
    print("Best-iteration predictions: PASS")
    print("Pipeline prediction agreement: PASS")
    print("Validation RMSE agreement: PASS")

    # -------------------------------------------------
    # 5. Record actual development experiment
    # -------------------------------------------------

    record_eta_experiment(
        run_id="ETA_XGB_BASE",
        model="XGBRegressor",
        params={
            **params,
            "drop_first": False,
            "early_stopping_rounds": patience,
        },
        cv_rmse_mean=cv_mean,
        cv_rmse_std=cv_std,
        val_rmse=val_rmse,
        notes=(
            "Shuffled 5-fold CV, seed 42; "
            "CV uses fixed 600 rounds without "
            "early stopping; "
            "early_stopping_rounds applies only "
            "to the fixed ETA validation fit; "
            f"best_iteration={best_iteration}; "
            f"best_tree_count={best_tree_count}; "
            f"executed_rounds={executed_rounds}; "
            f"stopped_early={stopped_early}; "
            "validation RMSE uses best iteration; "
            "test data not used"
        ),
    )

    print("\nXGBoost checks: PASS")
    print("XGBoost evaluation completed successfully.")

def run_xgboost_randomized_search():
    """Run B6 search and record all sampled configurations."""

    from src.eta_tuning import (
        search_eta_xgboost,
        XGB_SEARCH_ITERATIONS,
    )

    print("=== B6: Randomized Search Integration ===")

    # 1. Protect the existing experiment records.
    original_bytes = EXPERIMENT_LOG_PATH.read_bytes()

    with EXPERIMENT_LOG_PATH.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        assert reader.fieldnames == EXPERIMENT_COLUMNS

        previous_rows = list(reader)

    assert len(previous_rows) == 45

    previous_ids = {
        row["run_id"] for row in previous_rows
    }

    assert len(previous_ids) == 45
    assert "FINAL" not in previous_ids

    test_columns = [
        "test_rmse",
        "test_mae",
        "test_r2",
    ]

    assert all(
        row[column] == ""
        for row in previous_rows
        for column in test_columns
    )

    version = get_training_data_version()

    assert all(
        row["data_version"] == version
        for row in previous_rows
    )

    print("Existing experiment integrity: PASS")

    # 2. Load only the original training dataset.
    train = pd.read_csv(TRAIN_PATH)

    fit_data, val_data = make_eta_validation_split(
        train
    )

    assert len(train) == 9568
    assert len(fit_data) == 7654
    assert len(val_data) == 1914

    # 3. Run the reusable tuning module.
    results = search_eta_xgboost(
        train=train,
        fit_data=fit_data,
        val_data=val_data,
        target=TARGET,
        random_state=RANDOM_STATE,
    )

    assert len(results) == XGB_SEARCH_ITERATIONS

    new_ids = {
        row["run_id"] for row in results
    }

    expected_ids = {
        f"ETA_XGB_RS_{i:02d}"
        for i in range(
            1, XGB_SEARCH_ITERATIONS + 1
        )
    }

    assert new_ids == expected_ids
    assert previous_ids.isdisjoint(new_ids)

    assert all(
        row["model"] == "XGBRegressor"
        for row in results
    )

    assert all(
        row["params"].get(
            "early_stopping_rounds"
        ) is None
        for row in results
    )

    # Verify that the search changed neither
    # the training dataset nor the experiment log.
    assert get_training_data_version() == version

    assert (
        EXPERIMENT_LOG_PATH.read_bytes()
        == original_bytes
    )

    print("Pre-logging integrity: PASS")

    # 4. Record all 20 actual search results.
    print("\n=== Recording Search Experiments ===")

    for result in results:
        record_eta_experiment(**result)

    # 5. Read back the updated experiment log.
    with EXPERIMENT_LOG_PATH.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        assert reader.fieldnames == EXPERIMENT_COLUMNS

        updated_rows = list(reader)

    assert len(updated_rows) == 65

    updated_ids = {
        row["run_id"] for row in updated_rows
    }

    assert len(updated_ids) == 65

    assert updated_ids == (
        previous_ids | new_ids
    )

    # Exact field-by-field comparison of old records.
    preserved_rows = [
        row for row in updated_rows
        if row["run_id"] in previous_ids
    ]

    assert preserved_rows == previous_rows

    print("Previous 45 experiments unchanged: PASS")

    assert all(
        row["data_version"] == version
        for row in updated_rows
    )

    assert all(
        row[column] == ""
        for row in updated_rows
        for column in test_columns
    )

    assert "FINAL" not in updated_ids

    print("Dataset version integrity: PASS")
    print("Development test metrics empty: PASS")

    # 6. Verify that recorded metrics match
    # the actual returned search results.
    rows_by_id = {
        row["run_id"]: row
        for row in updated_rows
    }

    for result in results:
        saved = rows_by_id[result["run_id"]]

        assert saved["model"] == result["model"]

        assert (
            json.loads(saved["params_json"])
            == result["params"]
        )

        assert saved["notes"] == result["notes"]

        for metric in [
            "cv_rmse_mean",
            "cv_rmse_std",
            "val_rmse",
        ]:
            np.testing.assert_allclose(
                float(saved[metric]),
                result[metric],
                rtol=0,
                atol=1e-12,
            )

    print("All 20 recorded search results: PASS")

    print("\nPrevious experiments:", len(previous_rows))
    print("New experiments:", len(results))
    print("Total experiments:", len(updated_rows))

    print("B6 randomized search integration: PASS")
    print("No final model selected.")
    print("No test data loaded.")


def refit_selected_eta_model():
    """Verify and refit the selected ETA configuration."""

    np.random.seed(RANDOM_STATE)

    print("=== B6: Final ETA Model Refit ===")

    # 1. Read verified development experiments.
    original_log = EXPERIMENT_LOG_PATH.read_bytes()

    with EXPERIMENT_LOG_PATH.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        assert reader.fieldnames == EXPERIMENT_COLUMNS

        rows = list(reader)

    assert len(rows) == 65
    assert len({row["run_id"] for row in rows}) == 65

    assert all(
        row["run_id"] != "FINAL"
        for row in rows
    )

    assert all(
        row[column] == ""
        for row in rows
        for column in [
            "test_rmse", "test_mae", "test_r2"
        ]
    )

    version = get_training_data_version()

    assert all(
        row["data_version"] == version
        for row in rows
    )

    # Reproduce the previously verified selection rule.
    winner = min(
        rows,
        key=lambda row: (
            float(row["cv_rmse_mean"]),
            float(row["cv_rmse_std"]),
            row["run_id"],
        ),
    )

    assert winner["run_id"] == "ETA_LASSO_05"
    assert winner["model"] == "Lasso"

    params = json.loads(winner["params_json"])

    assert params == {
        "alpha": 0.01,
        "drop_first": True,
        "fit_intercept": True,
        "max_iter": 100000,
        "random_state": 42,
        "selection": "cyclic",
        "tol": 1e-6,
    }

    print("Selected configuration: PASS")
    print("Selected run ID:", winner["run_id"])
    print("Model parameters:", params)

    # 2. Load only the original training dataset.
    train = pd.read_csv(TRAIN_PATH)

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert np.isfinite(train[TARGET]).all()

    counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    assert sum(counts.values()) == len(train)

    model_params = params.copy()

    drop_first = model_params.pop("drop_first")

    assert drop_first is True

    pipeline = build_preprocessing_pipeline(
        counts,
        drop_first=drop_first,
    )

    pipeline.steps.append(
        ("model", Lasso(**model_params))
    )

    assert list(pipeline.named_steps) == [
        "features",
        "preprocessor",
        "model",
    ]

    # 3. Reproduce the pre-refit validation score.
    fit_data, val_data = make_eta_validation_split(
        train
    )

    assert len(fit_data) == 7654
    assert len(val_data) == 1914

    assert set(fit_data["order_id"]).isdisjoint(
        val_data["order_id"]
    )

    X_fit = fit_data.drop(columns=[TARGET])
    y_fit = fit_data[TARGET]

    X_val = val_data.drop(columns=[TARGET])
    y_val = val_data[TARGET]

    validation_pipeline = clone(pipeline)

    with warnings.catch_warnings():
        warnings.simplefilter(
            "error", ConvergenceWarning
        )

        validation_pipeline.fit(X_fit, y_fit)

    validation_predictions = (
        validation_pipeline.predict(X_val)
    )

    assert np.isfinite(
        validation_predictions
    ).all()

    reproduced_val_rmse = float(
        root_mean_squared_error(
            y_val,
            validation_predictions,
        )
    )

    original_val_rmse = float(winner["val_rmse"])

    np.testing.assert_allclose(
        reproduced_val_rmse,
        original_val_rmse,
        rtol=0,
        atol=1e-6,
    )

    print("\n=== Pre-refit Validation Verification ===")
    print("Fitting rows:", len(fit_data))
    print("Validation rows:", len(val_data))

    print(
        f"Logged validation RMSE: "
        f"{original_val_rmse:.6f}"
    )

    print(
        f"Reproduced validation RMSE: "
        f"{reproduced_val_rmse:.6f}"
    )

    print("Validation RMSE reproduction: PASS")

    # 4. Refit a fresh pipeline on all training rows.
    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]

    final_pipeline = clone(pipeline)

    with warnings.catch_warnings():
        warnings.simplefilter(
            "error", ConvergenceWarning
        )

        final_pipeline.fit(X_train, y_train)

    print("\n=== Complete Training Refit ===")
    print("Full training rows:", len(X_train))
    print("Model convergence: PASS")

    # 5. Verify the fitted preprocessing and model.
    X_processed = final_pipeline[:-1].transform(
        X_train
    )

    assert X_processed.shape == (9568, 30)
    assert np.isfinite(X_processed).all()

    rank = np.linalg.matrix_rank(
        np.column_stack([
            np.ones(len(X_processed)),
            X_processed,
        ])
    )

    required_rank = X_processed.shape[1] + 1

    assert rank == required_rank

    fitted_model = final_pipeline.named_steps[
        "model"
    ]

    assert len(fitted_model.coef_) == 30
    assert np.isfinite(fitted_model.coef_).all()
    assert np.isfinite(fitted_model.intercept_)

    assert fitted_model.n_iter_ < (
        fitted_model.max_iter
    )

    print("Processed features:", X_processed.shape[1])
    print("Matrix rank:", rank)
    print("Required rank:", required_rank)
    print("Full-rank verification: PASS")

    # Check fitted training frequency counts.
    stored_counts = (
        final_pipeline.named_steps["features"]
        .kw_args["freq_counts"]
    )

    assert stored_counts == counts

    print("Training frequency counts: PASS")

    # 6. Verify training predictions.
    predictions = final_pipeline.predict(X_train)

    assert len(predictions) == len(train)
    assert np.isfinite(predictions).all()

    training_rmse = float(
        root_mean_squared_error(
            y_train,
            predictions,
        )
    )

    assert np.isfinite(training_rmse)

    print(f"Training RMSE: {training_rmse:.6f}")

    print(
        "Zero coefficients:",
        np.count_nonzero(fitted_model.coef_ == 0),
    )

    print("Training prediction integrity: PASS")

    # 7. Confirm the original records remain unchanged.
    assert get_training_data_version() == version

    assert (
        EXPERIMENT_LOG_PATH.read_bytes()
        == original_log
    )

    print("Training dataset integrity: PASS")
    print("All 65 experiment records unchanged: PASS")

    print("\nFinal full-training refit: PASS")
    print("No test data loaded.")
    print("No FINAL row written.")
    print("No model artifact saved.")

    return final_pipeline, winner

def run_final_eta_evaluation(cache_path):
    """Evaluate the selected model once and record FINAL."""

    import joblib

    from sklearn.metrics import (
        mean_absolute_error,
        r2_score,
    )

    print("=== B6: Final ETA Test Evaluation ===")

    # 1. Protect existing experiments and prevent
    # accidental duplicate final evaluations.
    cache_path = Path(cache_path).resolve()

    assert Path.cwd().resolve() not in cache_path.parents

    assert not cache_path.exists(), (
        "Final evaluation cache already exists. "
        "Inspect existing evidence before rerunning."
    )

    cache_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    original_bytes = EXPERIMENT_LOG_PATH.read_bytes()

    with EXPERIMENT_LOG_PATH.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        assert reader.fieldnames == EXPERIMENT_COLUMNS
        previous_rows = list(reader)

    assert len(previous_rows) == 65

    assert all(
        row["run_id"] != "FINAL"
        for row in previous_rows
    )

    temporary_log = EXPERIMENT_LOG_PATH.with_suffix(
        ".final.tmp"
    )

    assert not temporary_log.exists()

    print("Final evaluation guard: PASS")

    # 2. Refit only the previously selected model.
    final_pipeline, winner = refit_selected_eta_model()

    assert winner["run_id"] == "ETA_LASSO_05"
    assert winner["model"] == "Lasso"

    version = get_training_data_version()

    assert winner["data_version"] == version

    # 3. Load the original held-out test dataset.
    test_path = Path("data/test.csv")

    test_hash = hashlib.sha256(
        test_path.read_bytes()
    ).hexdigest()

    test = pd.read_csv(test_path)

    train_reference = pd.read_csv(
        TRAIN_PATH,
        usecols=["order_id", TARGET],
    )

    assert len(test) == 2392
    assert test["order_id"].is_unique
    assert np.isfinite(test[TARGET]).all()

    assert set(test["order_id"]).isdisjoint(
        train_reference["order_id"]
    )

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].to_numpy(dtype=float)

    print("\n=== Held-out Test Dataset ===")
    print("Test orders:", len(test))
    print("Train-test overlap: 0")
    print("Test dataset integrity: PASS")

    # 4. Reproduce the original reporting-only baseline.
    baseline_mean = float(
        train_reference[TARGET].mean()
    )

    baseline_rmse = float(
        np.sqrt(
            np.mean((y_test - baseline_mean) ** 2)
        )
    )

    np.testing.assert_allclose(
        baseline_rmse,
        14.749624,
        rtol=0,
        atol=1e-6,
    )

    target_rmse = baseline_rmse * 0.70

    # 5. Generate the selected model's final predictions.
    predictions = final_pipeline.predict(X_test)

    assert len(predictions) == 2392
    assert np.isfinite(predictions).all()

    test_rmse = float(
        root_mean_squared_error(
            y_test, predictions
        )
    )

    test_mae = float(
        mean_absolute_error(
            y_test, predictions
        )
    )

    test_r2 = float(
        r2_score(y_test, predictions)
    )

    residuals = y_test - predictions

    # Independently verify all three metrics.
    manual_rmse = float(
        np.sqrt(np.mean(residuals ** 2))
    )

    manual_mae = float(
        np.mean(np.abs(residuals))
    )

    manual_r2 = float(
        1 - np.sum(residuals ** 2)
        / np.sum((y_test - y_test.mean()) ** 2)
    )

    np.testing.assert_allclose(
        [test_rmse, test_mae, test_r2],
        [manual_rmse, manual_mae, manual_r2],
        rtol=0,
        atol=1e-9,
    )

    assert np.isfinite(
        [test_rmse, test_mae, test_r2]
    ).all()

    print("Independent metric verification: PASS")

    # 6. Compare with the predefined business target.
    improvement_pct = (
        1 - test_rmse / baseline_rmse
    ) * 100

    target_met = improvement_pct >= 30.0

    # 7. Prepare exactly one FINAL experiment row.
    final_row = winner.copy()

    final_row.update({
        "run_id": "FINAL",
        "test_rmse": repr(test_rmse),
        "test_mae": repr(test_mae),
        "test_r2": repr(test_r2),
        "notes": (
            "Selected ETA_LASSO_05 by minimum "
            "mean CV RMSE among 65 development runs; "
            "pre-refit validation RMSE preserved; "
            "refitted on all 9568 training orders; "
            "final evaluation on 2392 test orders; "
            "test data not used for model selection"
        ),
    })

    assert final_row["val_rmse"] == winner["val_rmse"]

    # 8. Preserve predictions and the exact fitted model
    # for subsequent residual and artifact verification.
    prediction_table = test[
        ["order_id", "city", "distance_km"]
    ].copy()

    prediction_table["actual"] = y_test
    prediction_table["predicted"] = predictions

    bundle = {
        "selected_run": winner,
        "final_row": final_row,
        "pipeline": final_pipeline,
        "predictions": prediction_table,
        "five_test_inputs": X_test.iloc[:5].copy(),
        "train_sha256": version,
        "test_sha256": test_hash,
        "baseline_rmse": baseline_rmse,
        "target_rmse": target_rmse,
        "improvement_pct": improvement_pct,
        "target_met": target_met,
    }

    assert get_training_data_version() == version

    assert hashlib.sha256(
        test_path.read_bytes()
    ).hexdigest() == test_hash

    assert (
        EXPERIMENT_LOG_PATH.read_bytes()
        == original_bytes
    )

    joblib.dump(
        bundle,
        cache_path,
        compress=3,
    )

    assert cache_path.is_file()
    assert cache_path.stat().st_size > 0

    print("Local evaluation cache saved:", cache_path)

    # 9. Write the updated log using a temporary file.
    # The original log is replaced only after validation.
    with temporary_log.open(
        "x", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=EXPERIMENT_COLUMNS,
        )

        writer.writeheader()
        writer.writerows(previous_rows)
        writer.writerow(final_row)

    with temporary_log.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        updated_rows = list(csv.DictReader(file))

    assert len(updated_rows) == 66
    assert updated_rows[:-1] == previous_rows
    assert updated_rows[-1] == final_row

    assert sum(
        row["run_id"] == "FINAL"
        for row in updated_rows
    ) == 1

    temporary_log.replace(EXPERIMENT_LOG_PATH)

    with EXPERIMENT_LOG_PATH.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        saved_rows = list(csv.DictReader(file))

    assert saved_rows == updated_rows

    print("Previous 65 experiments unchanged: PASS")
    print("Exactly one FINAL row: PASS")
    print("Pre-refit validation RMSE preserved: PASS")
    print("Final experiment CSV readback: PASS")

    # 10. Report actual final performance.
    print("\n=== FINAL ETA PERFORMANCE ===")
    print("Selected model: Lasso")
    print("Selected run: ETA_LASSO_05")

    print(f"Baseline test RMSE: {baseline_rmse:.6f}")
    print(f"Maximum target RMSE: {target_rmse:.6f}")
    print(f"Final test RMSE: {test_rmse:.6f}")
    print(f"Final test MAE: {test_mae:.6f}")
    print(f"Final test R2: {test_r2:.6f}")

    print(
        f"RMSE improvement: "
        f"{improvement_pct:.6f}%"
    )

    print("30 percent improvement target met:", target_met)

    print("Total experiment records:", len(saved_rows))
    print("Test dataset SHA-256:", test_hash)

    print("\nFinal ETA evaluation: PASS")
    print("Official model artifact pending under B8.")

    return bundle


def run_eta_residual_analysis(bundle):
    """Analyze the verified final ETA predictions."""

    from src.eta_residuals import analyze_eta_residuals

    print("=== B7: Residual and Segment Analysis ===")

    # 1. Read the existing experiment records.
    original_log = EXPERIMENT_LOG_PATH.read_bytes()

    with EXPERIMENT_LOG_PATH.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        assert reader.fieldnames == EXPERIMENT_COLUMNS

        rows = list(reader)

    assert len(rows) == 66
    assert len({r["run_id"] for r in rows}) == 66

    final_rows = [
        row for row in rows
        if row["run_id"] == "FINAL"
    ]

    assert len(final_rows) == 1

    final = final_rows[0]

    assert final["model"] == "Lasso"
    assert bundle["final_row"] == final

    print("FINAL experiment integrity: PASS")

    # 2. Verify the original dataset versions.
    assert (
        get_training_data_version()
        == bundle["train_sha256"]
        == final["data_version"]
    )

    test_path = Path("data/test.csv")

    test_hash = hashlib.sha256(
        test_path.read_bytes()
    ).hexdigest()

    assert test_hash == bundle["test_sha256"]

    print("Dataset version integrity: PASS")

    # 3. Verify cached prediction alignment.
    predictions = bundle["predictions"]

    assert len(predictions) == 2392

    original_predictions = predictions.copy(
        deep=True
    )

    reference = pd.read_csv(
        test_path,
        usecols=[
            "order_id",
            "city",
            "distance_km",
            TARGET,
        ],
    )

    alignment_columns = [
        "order_id",
        "city",
        "distance_km",
    ]

    pd.testing.assert_frame_equal(
        predictions[alignment_columns]
        .reset_index(drop=True),
        reference[alignment_columns]
        .reset_index(drop=True),
    )

    np.testing.assert_array_equal(
        predictions["actual"].to_numpy(),
        reference[TARGET].to_numpy(),
    )

    print("Test prediction alignment: PASS")

    # 4. Reuse the residual analysis module.
    result = analyze_eta_residuals(predictions)

    overall = result["overall"]

    np.testing.assert_allclose(
        [overall["rmse"], overall["mae"]],
        [
            float(final["test_rmse"]),
            float(final["test_mae"]),
        ],
        rtol=0,
        atol=1e-9,
    )

    print("FINAL metric agreement: PASS")

    # 5. Display the overall results.
    print("\n=== Overall Residual Statistics ===")

    for key, value in overall.items():
        if key == "orders":
            print(f"{key}: {value}")
        else:
            print(f"{key}: {value:.6f}")

    # 6. Display the city and distance results.
    city_table = result["city_table"]
    distance_table = result["distance_table"]

    print("\n=== Error Analysis by City ===")

    print(
        city_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n=== Error Analysis by Distance ===")

    print(
        distance_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # 7. Identify business findings.
    worst_city = city_table.loc[
        city_table["rmse"].idxmax(), "city"
    ]

    worst_distance = distance_table.loc[
        distance_table["rmse"].idxmax(),
        "distance_segment",
    ]

    spread = distance_table.set_index(
        "distance_segment"
    )["residual_std"]

    widening = bool(
        spread["short"]
        < spread["medium"]
        < spread["long"]
    )

    missing_count = result[
        "missing_distance_count"
    ]

    print("\n=== Business Findings ===")

    print("Worst city by RMSE:", worst_city)

    print(
        "Worst distance segment by RMSE:",
        worst_distance,
    )

    print(
        "Error spread increases with distance:",
        widening,
    )

    print("Missing-distance orders:", missing_count)

    print(
        "Missing-distance percentage:",
        f"{100 * missing_count / len(predictions):.6f}%",
    )

    # 8. Confirm that existing evidence is unchanged.
    pd.testing.assert_frame_equal(
        predictions,
        original_predictions,
    )

    assert (
        EXPERIMENT_LOG_PATH.read_bytes()
        == original_log
    )

    print("\nOriginal predictions unchanged: PASS")
    print("Experiment log unchanged: PASS")

    print("\nB7 reusable execution integration: PASS")
    print("No model retraining performed.")
    print("No new test predictions generated.")

    return result


def save_eta_pipeline(bundle):
    """Save the exact final fitted ETA pipeline."""

    import joblib

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    from sklearn.utils.validation import check_is_fitted
    from src.features import build_features

    print("=== B8: Save Final ETA Pipeline ===")

    artifact_path = Path("models/eta_pipeline.joblib")

    original_log = EXPERIMENT_LOG_PATH.read_bytes()

    # 1. Verify the FINAL experiment record.
    with EXPERIMENT_LOG_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    final_rows = [
        row for row in rows
        if row["run_id"] == "FINAL"
    ]

    assert len(rows) == 66
    assert len(final_rows) == 1

    final = final_rows[0]

    assert final == bundle["final_row"]
    assert final["model"] == "Lasso"

    assert (
        bundle["selected_run"]["run_id"]
        == "ETA_LASSO_05"
    )

    print("FINAL experiment integrity: PASS")

    # 2. Confirm original dataset versions.
    assert (
        get_training_data_version()
        == bundle["train_sha256"]
        == final["data_version"]
    )

    test_hash = hashlib.sha256(
        Path("data/test.csv").read_bytes()
    ).hexdigest()

    assert test_hash == bundle["test_sha256"]

    print("Dataset integrity: PASS")

    # 3. Extract the fitted pipeline only.
    pipeline = bundle["pipeline"]

    assert isinstance(pipeline, Pipeline)

    assert list(pipeline.named_steps) == [
        "features", "preprocessor", "model"
    ]

    features = pipeline.named_steps["features"]

    assert isinstance(features, FunctionTransformer)
    assert features.func is build_features

    model = pipeline.named_steps["model"]

    assert isinstance(model, Lasso)
    check_is_fitted(model)

    assert model.alpha == 0.01
    assert len(model.coef_) == 30
    assert np.isfinite(model.coef_).all()

    print("Final fitted pipeline integrity: PASS")

    # 4. Create the destination directory if needed.
    artifact_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    # Refuse to overwrite an existing artifact.
    assert not artifact_path.exists(), (
        "ETA model artifact already exists."
    )

    # Save the pipeline, not the evaluation bundle.
    with artifact_path.open("xb") as file:
        joblib.dump(
            pipeline,
            file,
            compress=3,
        )

    assert artifact_path.is_file()

    print("Pipeline serialization: PASS")

    # 5. Verify the official file size requirement.
    size_bytes = artifact_path.stat().st_size
    size_mb = size_bytes / 1_000_000

    assert 0 < size_bytes < 25_000_000

    print("Artifact size limit: PASS")

    # 6. Calculate the artifact checksum.
    artifact_hash = hashlib.sha256(
        artifact_path.read_bytes()
    ).hexdigest()

    assert len(artifact_hash) == 64

    print("SHA-256 calculation: PASS")

    # 7. Confirm the experiment log is unchanged.
    assert (
        EXPERIMENT_LOG_PATH.read_bytes()
        == original_log
    )

    print("Experiment log unchanged: PASS")

    print("\n=== Saved ETA Artifact ===")
    print("Path:", artifact_path.as_posix())
    print("Model:", type(model).__name__)
    print("Alpha:", model.alpha)
    print("Compression level: 3")
    print("File size in bytes:", size_bytes)
    print(f"File size in MB: {size_mb:.6f}")
    print("SHA-256:", artifact_hash)

    print("\nFinal ETA pipeline saved successfully.")
    print("No model retraining performed.")
    print("No new test predictions generated.")
    print("Never load model files from untrusted sources.")

    return {
        "path": artifact_path.as_posix(),
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "sha256": artifact_hash,
    }





def main():
    np.random.seed(RANDOM_STATE)

    # Load the original Part A splits
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    # Verify dataset integrity
    assert len(train) == 9568
    assert len(test) == 2392
    assert train["order_id"].is_unique
    assert test["order_id"].is_unique
    assert set(train["order_id"]).isdisjoint(test["order_id"])

    # Extract the target variable
    y_train = train[TARGET]
    y_test = test[TARGET]

    assert np.isfinite(y_train).all()
    assert np.isfinite(y_test).all()

    # Calculate baseline using training data only
    baseline_mean = float(y_train.mean())

    # Predict the same value for every test order
    baseline_predictions = np.full(
        len(y_test), baseline_mean
    )

    # Calculate baseline test RMSE
    baseline_rmse = root_mean_squared_error(
        y_test, baseline_predictions
    )

    # Independently verify the RMSE calculation
    manual_rmse = np.sqrt(
        np.mean((y_test - baseline_predictions) ** 2)
    )

    assert np.isclose(
        baseline_rmse, manual_rmse, atol=1e-9, rtol=0
    )

    # Required 30 percent RMSE reduction
    target_rmse = baseline_rmse * 0.70

    # Display actual results
    print("=== B1: Delivery Time Regression Baseline ===")
    print(f"Training orders: {len(train)}")
    print(f"Test orders: {len(test)}")
    print("Dataset integrity checks: PASSED")
    print(f"Target column: {TARGET}")
    print(f"Training mean: {baseline_mean:.6f} minutes")
    print(f"Baseline test RMSE: {baseline_rmse:.6f} minutes")
    print(f"Manual RMSE: {manual_rmse:.6f} minutes")
    print("RMSE verification: PASSED")
    print("Required RMSE reduction: 30%")
    print(f"Maximum target RMSE: {target_rmse:.6f} minutes")
    print("Baseline calculation completed successfully.")


if __name__ == "__main__":
    main()
