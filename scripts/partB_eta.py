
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
