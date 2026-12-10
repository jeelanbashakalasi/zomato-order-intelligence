"""Part B Stage 2: Cancellation risk classification."""

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, average_precision_score


RANDOM_STATE = 42


def run_b9():
    """Calculate class imbalance and dummy baseline metrics."""

    # Load target labels from the original Part A split
    y_train = pd.read_csv(
        "data/train.csv", usecols=["cancelled"]
    )["cancelled"]

    y_test = pd.read_csv(
        "data/test.csv", usecols=["cancelled"]
    )["cancelled"]

    # Validate binary target labels
    assert not y_train.isna().any()
    assert not y_test.isna().any()
    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}

    # Dummy inputs: no actual order features are needed
    X_train = np.zeros((len(y_train), 1))
    X_test = np.zeros((len(y_test), 1))

    # Always predict class 0: not cancelled
    dummy = DummyClassifier(
        strategy="constant",
        constant=0,
        random_state=RANDOM_STATE
    )

    # Fit using training data only
    dummy.fit(X_train, y_train)

    print("=== B9: Framing and Imbalance Diagnostics ===")
    print("Target: cancelled")
    print("Positive class: 1 (Cancelled)")
    print("Negative class: 0 (Not cancelled)")

    for name, X, y in [
        ("Training", X_train, y_train),
        ("Test", X_test, y_test)
    ]:
        counts = y.value_counts().sort_index()
        positive_rate = float(y.mean())

        predictions = dummy.predict(X)
        probabilities = dummy.predict_proba(X)[:, 1]

        accuracy = accuracy_score(y, predictions)

        no_skill_ap = average_precision_score(
            y, probabilities
        )

        # Independently verify baseline calculations
        assert np.all(predictions == 0)

        assert np.isclose(
            accuracy, counts[0] / len(y)
        )

        assert np.isclose(
            no_skill_ap, positive_rate
        )

        print(f"\n--- {name} dataset ---")
        print(f"Total orders: {len(y)}")
        print(f"Not cancelled: {counts[0]}")
        print(f"Cancelled: {counts[1]}")
        print(f"Positive rate: {positive_rate:.6f}")
        print(f"Cancellation rate: {positive_rate:.4%}")
        print(f"Dummy accuracy: {accuracy:.6f}")
        print(f"Dummy accuracy percentage: {accuracy:.4%}")
        print(f"No-skill PR-AUC (AP): {no_skill_ap:.6f}")

    print("\nAll B9 baseline assertions passed.")


# B10: Intentionally leaky demonstration only.
# Never use this transformer for subsequent models.
def build_b10_leaky_features(df, freq_counts):
    """Add the two forbidden outcomes only for the B10 audit."""
    from src.features import build_features

    features = build_features(df, freq_counts)
    for column in ("refund_issued", "delivery_time_min"):
        features[column] = pd.to_numeric(df[column], errors="raise")
    return features


def run_b10():
    """Fit one deliberately leaky logistic model for reporting only."""
    import warnings
    from scipy.stats import rankdata
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from src.features import (
        RAW_INPUT_COLUMNS, NUMERIC_FEATURES, CATEGORICAL_FEATURES,
        build_preprocessing_pipeline,
    )

    leaky = ["refund_issued", "delivery_time_min"]
    inputs = RAW_INPUT_COLUMNS + leaky
    train = pd.read_csv("data/train.csv")
    y_train = train["cancelled"]
    assert len(train) == 9568 and train["order_id"].is_unique
    assert not y_train.isna().any() and set(y_train.unique()) == {0, 1}
    counts = train["restaurant_id"].value_counts().to_dict()

    # Modify only a fresh, local pipeline; shared code is unchanged.
    pipeline = build_preprocessing_pipeline(counts, drop_first=True)
    preprocessor = pipeline.named_steps["preprocessor"]
    numeric = preprocessor.transformers[0][1]
    categorical = preprocessor.transformers[1][1]
    pipeline.set_params(
        features__func=build_b10_leaky_features,
        preprocessor__transformers=[
            ("num", numeric, NUMERIC_FEATURES + leaky),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
    )
    pipeline.steps.append(("model", LogisticRegression(
        solver="lbfgs", class_weight=None, max_iter=1000,
        random_state=RANDOM_STATE,
    )))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(train[inputs], y_train)

    # Confirm both forbidden columns really reached the fitted model.
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    assert len(names) == model.coef_.shape[1] == 32
    assert all(f"num__{c}" in names for c in leaky)
    assert "cancelled" not in inputs
    assert np.isfinite(model.coef_).all()
    print("=== B10: INTENTIONALLY LEAKY MODEL (NOT FOR DEPLOYMENT) ===")
    print("Training orders:", len(train))
    print("Processed features:", len(names))
    print("Included leaky features:", leaky)
    print("Feature inclusion and convergence: PASS")

    # Test is read only after fitting. No test-based selection.
    test = pd.read_csv("data/test.csv")
    y_test = test["cancelled"].to_numpy()
    assert len(test) == 2392 and test["order_id"].is_unique
    assert set(train["order_id"]).isdisjoint(test["order_id"])
    assert set(np.unique(y_test)) == {0, 1}
    assert model.classes_.tolist() == [0, 1]
    scores = pipeline.predict_proba(test[inputs])[:, 1]
    assert scores.shape == (2392,) and np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    auc = roc_auc_score(y_test, scores)

    # Independent rank-based ROC-AUC check, including tied scores.
    ranks = rankdata(scores, method="average")
    n_pos = int((y_test == 1).sum())
    n_neg = int((y_test == 0).sum())
    manual_auc = (ranks[y_test == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    np.testing.assert_allclose(auc, manual_auc, rtol=0, atol=1e-12)
    print("Test orders:", len(test))
    print(f"Leaky test ROC-AUC (reporting only): {auc:.6f}")
    print(f"Independent rank ROC-AUC: {manual_auc:.6f}")
    print("Independent ROC-AUC verification: PASS")
    print("No model artifact or experiment log written.")
    print("B10 leakage demonstration checks passed.")


def run_b11():
    """Compare default and class-weighted leak-free logistic models."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        confusion_matrix, precision_score, recall_score, f1_score,
    )
    from src.features import (
        RAW_INPUT_COLUMNS, build_features, build_preprocessing_pipeline,
    )

    # Load original training data
    train = pd.read_csv("data/train.csv")
    X_train = train[RAW_INPUT_COLUMNS]
    y_train = train["cancelled"]

    assert len(train) == 9568 and train["order_id"].is_unique
    assert y_train.value_counts().to_dict() == {0: 8942, 1: 626}

    counts = train["restaurant_id"].value_counts().to_dict()

    print("=== B11: Leak-Free Logistic Regression ===")
    print("Training orders:", len(train))
    print("Evaluation threshold: 0.5")

    # Calculate inverse-frequency class weights
    for label in (0, 1):
        weight = len(y_train) / (2 * int((y_train == label).sum()))
        print(f"Balanced class {label} weight: {weight:.6f}")

    # Train both models before loading test data
    models = {}

    for name, classifier in [
        ("Default", LogisticRegression()),
        ("Class-weighted", LogisticRegression(class_weight="balanced")),
    ]:
        pipeline = build_preprocessing_pipeline(
            counts, drop_first=True
        )

        assert pipeline.named_steps["features"].func is build_features

        pipeline.steps.append(("model", classifier))

        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(X_train, y_train)

        # Verify fitted model and feature count
        names = pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        assert len(names) == classifier.coef_.shape[1] == 30
        assert classifier.classes_.tolist() == [0, 1]
        assert np.isfinite(classifier.coef_).all()

        models[name] = pipeline

        print(f"{name}: training and convergence PASS")
        print("Processed features:", len(names))
        print("Iterations:", classifier.n_iter_.tolist())

    # Load test data only after both models are fitted
    test = pd.read_csv("data/test.csv")
    X_test = test[RAW_INPUT_COLUMNS]
    y_test = test["cancelled"].to_numpy()

    assert len(test) == 2392 and test["order_id"].is_unique
    assert set(train["order_id"]).isdisjoint(test["order_id"])
    assert int((y_test == 0).sum()) == 2235
    assert int((y_test == 1).sum()) == 157

    print("Test orders:", len(test))

    # Evaluate each model at the default threshold
    for name, pipeline in models.items():
        predicted = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        assert probabilities.shape == (len(test),)
        assert np.isfinite(probabilities).all()
        assert ((probabilities >= 0) & (probabilities <= 1)).all()

        np.testing.assert_array_equal(
            predicted,
            (probabilities > 0.5).astype(int),
        )

        # Confusion matrix
        matrix = confusion_matrix(
            y_test, predicted, labels=[0, 1]
        )

        tn, fp, fn, tp = map(int, matrix.ravel())

        assert tn + fp == 2235
        assert fn + tp == 157
        assert matrix.sum() == len(test)

        # Library metrics
        precision = precision_score(
            y_test, predicted, zero_division=0
        )
        recall = recall_score(
            y_test, predicted, zero_division=0
        )
        f1 = f1_score(
            y_test, predicted, zero_division=0
        )

        # Independent manual calculations
        manual_precision = tp / (tp + fp) if tp + fp else 0.0
        manual_recall = tp / (tp + fn) if tp + fn else 0.0
        manual_f1 = (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0.0
        )

        np.testing.assert_allclose(
            [precision, recall, f1],
            [manual_precision, manual_recall, manual_f1],
            rtol=0,
            atol=1e-12,
        )

        # Print verified evaluation results
        print(f"\n--- {name} Logistic Regression ---")
        print("Confusion matrix (rows=actual, columns=predicted):")
        print(matrix)

        print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        print(f"Precision: {precision:.9f} | Manual: {manual_precision:.9f}")
        print(f"Recall:    {recall:.9f} | Manual: {manual_recall:.9f}")
        print(f"F1:        {f1:.9f} | Manual: {manual_f1:.9f}")
        print("Manual metric agreement: PASS")

        # Show classes and probabilities for the same five orders
        examples = pd.DataFrame({
            "order_id": test["order_id"].iloc[:5].to_numpy(),
            "actual": y_test[:5],
            "predicted": predicted[:5],
            "cancel_probability": probabilities[:5],
        })

        print("First five test orders:")
        print(
            examples.to_string(
                index=False,
                float_format=lambda x: f"{x:.9f}",
            )
        )

    print("\nAll B11 verification assertions passed.")
    print("Test results are reporting only; no model selection performed.")
    print("No model artifact or experiment log written.")


def build_b12_candidates(counts, y):
    """Create the five unfitted cancellation pipelines."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from xgboost import XGBClassifier
    from src.features import build_preprocessing_pipeline

    ratio = float((y == 0).sum() / (y == 1).sum())

    candidates = {}

    for name, model, drop_first in [
        ("Default LR", LogisticRegression(), True),
        ("Weighted LR", LogisticRegression(
            class_weight="balanced"
        ), True),
        ("SMOTE LR", LogisticRegression(
            max_iter=1000
        ), True),
        ("Weighted RF", RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=2,
        ), False),
        ("Weighted XGB", XGBClassifier(
            n_estimators=100,
            scale_pos_weight=ratio,
            random_state=RANDOM_STATE,
            n_jobs=2,
            eval_metric="logloss",
        ), False),
    ]:
        pipeline = build_preprocessing_pipeline(
            counts, drop_first=drop_first
        )

        if name == "SMOTE LR":
            pipeline = ImbPipeline(pipeline.steps + [
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("model", model),
            ])
        else:
            pipeline.steps.append(("model", model))

        candidates[name] = pipeline

    return candidates


def run_b12():
    """Compare five models using identical training-only CV folds."""
    import warnings

    from sklearn.base import clone
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import (
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold
    from src.features import RAW_INPUT_COLUMNS, build_features

    # Load original training data only
    train = pd.read_csv("data/train.csv")

    X = train[RAW_INPUT_COLUMNS]
    y = train["cancelled"]

    assert train["order_id"].is_unique
    assert y.value_counts().to_dict() == {0: 8942, 1: 626}

    counts = train["restaurant_id"].value_counts().to_dict()

    # Create shared stratified folds once
    folds = list(StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    ).split(X, y))

    print("=== B12: Training-only stratified cross-validation ===")
    print("XGBoost scale_pos_weight:", 8942 / 626)

    for number, (fit_idx, val_idx) in enumerate(folds, 1):
        assert not np.intersect1d(fit_idx, val_idx).size
        assert len(fit_idx) + len(val_idx) == len(y)
        assert set(y.iloc[fit_idx]) == set(y.iloc[val_idx]) == {0, 1}

        print(
            f"Fold {number}: train={len(fit_idx)}, "
            f"validation={len(val_idx)}"
        )

    rows = []
    oof = {}

    # Evaluate all five approaches on the same folds
    for name, template in build_b12_candidates(counts, y).items():
        scores = []
        probabilities = np.full(len(y), np.nan)
        seen = np.zeros(len(y), dtype=int)

        for number, (fit_idx, val_idx) in enumerate(folds, 1):
            pipeline = clone(template)

            X_fit = X.iloc[fit_idx]
            y_fit = y.iloc[fit_idx]

            X_val = X.iloc[val_idx]
            y_val = y.iloc[val_idx]

            assert pipeline.named_steps["features"].func is build_features

            # Fit preprocessing, sampler and model on training fold only
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                pipeline.fit(X_fit, y_fit)

            # Verify preprocessing saw only training-fold samples
            scaler = pipeline.named_steps[
                "preprocessor"
            ].named_transformers_[
                "num"
            ].named_steps["scaler"]

            assert np.all(
                np.asarray(scaler.n_samples_seen_) == len(fit_idx)
            )

            # Verify the number of synthetic minority samples
            if name == "SMOTE LR":
                added = pipeline.named_steps[
                    "smote"
                ].sampling_strategy_[1]

                assert added == int(
                    (y_fit == 0).sum() - (y_fit == 1).sum()
                )

                print(
                    f"SMOTE fold {number}: "
                    f"added={added}; training only"
                )

            # Evaluate on original validation samples
            predicted = pipeline.predict(X_val)
            p = pipeline.predict_proba(X_val)[:, 1]

            assert pipeline.classes_.tolist() == [0, 1]
            assert len(predicted) == len(p) == len(val_idx)
            assert np.isfinite(p).all()
            assert ((p >= 0) & (p <= 1)).all()

            # Store out-of-fold probabilities for B14
            probabilities[val_idx] = p
            seen[val_idx] += 1

            scores.append([
                precision_score(
                    y_val, predicted, zero_division=0
                ),
                recall_score(
                    y_val, predicted, zero_division=0
                ),
                f1_score(
                    y_val, predicted, zero_division=0
                ),
                average_precision_score(y_val, p),
                roc_auc_score(y_val, p),
            ])

        # Every training order must receive one OOF prediction
        assert np.all(seen == 1)
        assert np.isfinite(probabilities).all()

        oof[name] = probabilities

        values = np.asarray(scores)

        assert values.shape == (5, 5)
        assert np.isfinite(values).all()

        rows.append([
            name,
            *values.mean(axis=0),
            values[:, 3].std(ddof=0),
        ])

        print(f"{name}: all five folds PASS")

    # Rank models by mean cross-validated PR-AUC
    summary = pd.DataFrame(rows, columns=[
        "Model",
        "Precision",
        "Recall",
        "F1",
        "PR_AUC",
        "ROC_AUC",
        "PR_AUC_std",
    ]).sort_values(
        "PR_AUC",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)

    assert len(summary) == 5

    print(
        "\n",
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.9f}",
        ),
    )

    # Select winner using training CV results only
    best = summary.iloc[0]
    second = summary.iloc[1]

    gap = best["PR_AUC"] - second["PR_AUC"]

    print("Selected model:", best["Model"])
    print("Runner-up:", second["Model"])
    print(f"PR-AUC gap: {gap:.9f}")

    print(
        "Near tie (gap < winner SD):",
        gap < best["PR_AUC_std"],
    )

    print(
        "Near tie (gap < runner-up SD):",
        gap < second["PR_AUC_std"],
    )

    print("All B12 verification assertions passed.")
    print("No test data loaded; no model artifact or experiment log written.")

    return summary, oof

def run_b13():
    """Compare unrestricted and pruned decision trees."""
    from sklearn.tree import DecisionTreeClassifier, export_text
    from src.features import (
        RAW_INPUT_COLUMNS,
        build_features,
        build_preprocessing_pipeline,
    )

    print("=== B13: Interpretable Tree and Pruning ===")

    # Load original training dataset
    train = pd.read_csv("data/train.csv")
    X_train = train[RAW_INPUT_COLUMNS]
    y_train = train["cancelled"]

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert y_train.value_counts().to_dict() == {
        0: 8942, 1: 626
    }

    counts = train["restaurant_id"].value_counts().to_dict()

    # Calculate root Gini independently
    p0 = float((y_train == 0).mean())
    p1 = float((y_train == 1).mean())
    manual_gini = 1.0 - (p0 ** 2 + p1 ** 2)

    print("Training orders:", len(train))
    print(f"Class 0 proportion: {p0:.12f}")
    print(f"Class 1 proportion: {p1:.12f}")
    print(f"Manual root Gini: {manual_gini:.12f}")

    # Fix both configurations before reading test data
    configurations = [
        (
            "Unrestricted",
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=None,
                min_samples_leaf=1,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Pruned",
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=4,
                min_samples_leaf=20,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    models = {}

    # Fit both models using training data only
    for name, classifier in configurations:
        pipeline = build_preprocessing_pipeline(
            counts, drop_first=False
        )

        assert (
            pipeline.named_steps["features"].func
            is build_features
        )

        pipeline.steps.append(("model", classifier))
        pipeline.fit(X_train, y_train)

        feature_names = pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        assert len(feature_names) == 35
        assert classifier.n_features_in_ == 35
        assert classifier.classes_.tolist() == [0, 1]

        # Verify root impurity against manual calculation
        library_gini = float(classifier.tree_.impurity[0])

        np.testing.assert_allclose(
            library_gini,
            manual_gini,
            atol=1e-9,
            rtol=0,
        )

        if name == "Pruned":
            assert classifier.get_depth() <= 4

        models[name] = pipeline

        print(f"\n{name} tree fitted successfully")
        print("Processed features:", len(feature_names))
        print("Tree depth:", classifier.get_depth())
        print("Number of leaves:", classifier.get_n_leaves())
        print(f"Library root Gini: {library_gini:.12f}")
        print(
            f"Gini absolute difference: "
            f"{abs(library_gini - manual_gini):.12e}"
        )
        print("Manual root Gini assertion: PASS")

    # Load test data only after both trees are fitted
    test = pd.read_csv("data/test.csv")
    X_test = test[RAW_INPUT_COLUMNS]
    y_test = test["cancelled"]

    assert len(test) == 2392
    assert test["order_id"].is_unique
    assert set(train["order_id"]).isdisjoint(
        test["order_id"]
    )
    assert y_test.value_counts().to_dict() == {
        0: 2235, 1: 157
    }

    print("\nTest orders:", len(test))

    results = []

    # Evaluate training and test Average Precision
    for name, pipeline in models.items():
        train_p = pipeline.predict_proba(X_train)[:, 1]
        test_p = pipeline.predict_proba(X_test)[:, 1]

        for probabilities, expected_size in [
            (train_p, len(train)),
            (test_p, len(test)),
        ]:
            assert probabilities.shape == (expected_size,)
            assert np.isfinite(probabilities).all()
            assert (
                (probabilities >= 0)
                & (probabilities <= 1)
            ).all()

        train_ap = average_precision_score(
            y_train, train_p
        )
        test_ap = average_precision_score(
            y_test, test_p
        )

        classifier = pipeline.named_steps["model"]

        results.append([
            name,
            classifier.get_depth(),
            classifier.get_n_leaves(),
            train_ap,
            test_ap,
            train_ap - test_ap,
        ])

    summary = pd.DataFrame(
        results,
        columns=[
            "Model",
            "Depth",
            "Leaves",
            "Train_PR_AUC",
            "Test_PR_AUC",
            "Train_Test_Gap",
        ],
    )

    print("\n--- Decision Tree Comparison ---")
    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.9f}",
        )
    )

    gap_reduction = (
        summary.iloc[0]["Train_Test_Gap"]
        - summary.iloc[1]["Train_Test_Gap"]
    )

    print(f"\nTrain-test gap reduction: {gap_reduction:.9f}")

    # Export the complete pruned tree as text
    pruned_pipeline = models["Pruned"]
    pruned_tree = pruned_pipeline.named_steps["model"]

    feature_names = pruned_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out().tolist()

    rules = export_text(
        pruned_tree,
        feature_names=feature_names,
        max_depth=4,
        decimals=6,
    )

    assert pruned_tree.get_depth() <= 4
    assert len(rules.strip()) > 0

    print("\n--- Pruned Decision Tree Rules ---")
    print(rules)
    print(
        "Numeric thresholds refer to standardized "
        "preprocessed features."
    )

    print("\nAll B13 verification assertions passed.")
    print("Test results are reporting only.")
    print("B12 selected Default LR remains unchanged.")
    print("No model artifact or experiment log written.")


def calculate_cancel_cost(y, probabilities, threshold):
    """Calculate classification metrics and business cost."""
    from sklearn.metrics import confusion_matrix

    y = np.asarray(y)
    probabilities = np.asarray(probabilities)

    assert y.shape == probabilities.shape
    assert y.ndim == 1
    assert len(y) > 0
    assert set(np.unique(y)) == {0, 1}
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert 0 <= threshold <= 1

    # Maintain the binary decision convention used in B11
    predicted = (probabilities > threshold).astype(int)

    matrix = confusion_matrix(
        y, predicted, labels=[0, 1]
    )

    tn, fp, fn, tp = map(int, matrix.ravel())

    assert tn + fp + fn + tp == len(y)
    assert fn + tp == int((y == 1).sum())
    assert tn + fp == int((y == 0).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    # Official business costs
    total_cost = 120 * fn + 15 * fp
    cost_per_1000 = total_cost / len(y) * 1000

    return {
        "Threshold": float(threshold),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": precision,
        "Recall": recall,
        "Total_Cost_INR": total_cost,
        "Cost_per_1000": cost_per_1000,
    }


def select_b14_threshold():
    """Select the minimum-cost threshold using training OOF only."""
    import warnings

    from sklearn.base import clone
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import StratifiedKFold
    from src.features import RAW_INPUT_COLUMNS, build_features

    print("=== B14: Training-only Business Cost Threshold ===")

    # Load original training data only
    train = pd.read_csv("data/train.csv")
    X = train[RAW_INPUT_COLUMNS]
    y = train["cancelled"]

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert y.value_counts().to_dict() == {
        0: 8942, 1: 626
    }

    counts = train["restaurant_id"].value_counts().to_dict()

    # Reuse the selected B12 model configuration
    template = build_b12_candidates(counts, y)["Default LR"]

    assert template.named_steps["features"].func is build_features

    # Reproduce the same deterministic B12 folds
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    probabilities = np.full(len(y), np.nan)
    seen = np.zeros(len(y), dtype=int)
    fold_ap = []

    print("Selected model: Default LR")
    print("Training orders:", len(train))

    for number, (fit_idx, val_idx) in enumerate(
        cv.split(X, y), 1
    ):
        assert not np.intersect1d(fit_idx, val_idx).size
        assert len(fit_idx) + len(val_idx) == len(y)

        pipeline = clone(template)

        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)

            pipeline.fit(
                X.iloc[fit_idx],
                y.iloc[fit_idx],
            )

        scaler = pipeline.named_steps[
            "preprocessor"
        ].named_transformers_[
            "num"
        ].named_steps["scaler"]

        assert np.all(
            np.asarray(scaler.n_samples_seen_) == len(fit_idx)
        )

        assert pipeline.classes_.tolist() == [0, 1]

        p = pipeline.predict_proba(
            X.iloc[val_idx]
        )[:, 1]

        assert p.shape == (len(val_idx),)
        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()

        probabilities[val_idx] = p
        seen[val_idx] += 1

        ap = average_precision_score(
            y.iloc[val_idx], p
        )

        fold_ap.append(ap)

        print(
            f"Fold {number}: "
            f"train={len(fit_idx)}, "
            f"validation={len(val_idx)}, "
            f"PR-AUC={ap:.9f} — PASS"
        )

    # Verify complete OOF coverage
    assert np.all(seen == 1)
    assert np.isfinite(probabilities).all()

    mean_ap = float(np.mean(fold_ap))
    std_ap = float(np.std(fold_ap, ddof=0))

    # Reproduce the verified B12 results
    np.testing.assert_allclose(
        mean_ap, 0.263460702,
        atol=1e-8, rtol=0,
    )

    np.testing.assert_allclose(
        std_ap, 0.034372134,
        atol=1e-8, rtol=0,
    )

    print("\nOOF predictions:", len(probabilities))
    print("Every training order predicted once: PASS")
    print(f"Reproduced B12 mean PR-AUC: {mean_ap:.9f}")
    print(f"Reproduced B12 PR-AUC SD: {std_ap:.9f}")
    print("B12 numerical reproduction: PASS")

    # Sweep all 91 thresholds using integer grid points
    thresholds = [
        value / 100 for value in range(5, 96)
    ]

    assert len(thresholds) == 91
    assert thresholds[0] == 0.05
    assert thresholds[-1] == 0.95
    assert 0.5 in thresholds

    np.testing.assert_allclose(
        np.diff(thresholds),
        0.01,
        atol=1e-12,
        rtol=0,
    )

    sweep = pd.DataFrame([
        calculate_cancel_cost(y, probabilities, threshold)
        for threshold in thresholds
    ])

    assert len(sweep) == 91
    assert sweep["Threshold"].is_unique

    # Independent verification of the cost formula
    manual_cost = (
        120 * sweep["FN"] + 15 * sweep["FP"]
    ) / len(y) * 1000

    np.testing.assert_allclose(
        sweep["Cost_per_1000"],
        manual_cost,
        atol=1e-9,
        rtol=0,
    )

    # Lower threshold wins if total costs are identical
    ranked = sweep.sort_values(
        ["Total_Cost_INR", "Threshold"],
        ascending=[True, True],
    )

    best = ranked.iloc[0]
    selected_threshold = float(best["Threshold"])

    baseline = sweep.loc[
        sweep["Threshold"] == 0.5
    ].iloc[0]

    assert best["Total_Cost_INR"] == (
        sweep["Total_Cost_INR"].min()
    )

    assert best["Cost_per_1000"] <= baseline["Cost_per_1000"]

    print("\nThreshold range: 0.05 to 0.95")
    print("Threshold step: 0.01")
    print("Thresholds evaluated:", len(sweep))

    print("\n--- Ten Lowest-Cost Training OOF Thresholds ---")

    print(
        ranked.head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n--- Training OOF Selection ---")
    print(f"Selected threshold: {selected_threshold:.2f}")
    print(f"Minimum OOF cost per 1000: {best['Cost_per_1000']:.6f}")
    print(f"OOF cost at 0.50: {baseline['Cost_per_1000']:.6f}")

    savings = (
        baseline["Cost_per_1000"]
        - best["Cost_per_1000"]
    )

    print(f"OOF cost reduction per 1000: {savings:.6f}")

    tied = sweep.loc[
        sweep["Total_Cost_INR"] == best["Total_Cost_INR"],
        "Threshold",
    ].tolist()

    print("Minimum-cost thresholds:", tied)
    print("Tie-breaking rule: lower threshold")

    print("\nAll B14 training-only assertions passed.")
    print("No test data loaded.")
    print("No threshold JSON or model artifact written.")
    print("No experiment log modified.")

    return selected_threshold, sweep




def run_b14():
    """Evaluate the fixed training-selected threshold on test data."""
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import precision_score, recall_score
    from src.features import RAW_INPUT_COLUMNS, build_features

    # Reproduce threshold selection before accessing test data
    threshold, sweep = select_b14_threshold()

    assert threshold == 0.10

    best = sweep.loc[
        sweep["Threshold"] == threshold
    ].iloc[0]

    assert int(best["Total_Cost_INR"]) == 53970

    print("\n=== B14: Fixed-Threshold Test Evaluation ===")
    print(f"Locked threshold: {threshold:.2f}")
    print("Training-only selection reproduced: PASS")

    # Load complete original training dataset
    train = pd.read_csv("data/train.csv")

    X_train = train[RAW_INPUT_COLUMNS]
    y_train = train["cancelled"]

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert y_train.value_counts().to_dict() == {
        0: 8942, 1: 626
    }

    counts = train["restaurant_id"].value_counts().to_dict()

    # Reuse the exact B12 selected model configuration
    pipeline = build_b12_candidates(
        counts, y_train
    )["Default LR"]

    assert pipeline.named_steps["features"].func is build_features

    # Fit on complete training data before reading test data
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(X_train, y_train)

    names = pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    assert len(names) == 30
    assert pipeline.classes_.tolist() == [0, 1]

    print("Full training dataset fit: PASS")
    print("Training orders:", len(train))
    print("Processed features:", len(names))

    # Load test data only after threshold selection and fitting
    test = pd.read_csv("data/test.csv")

    X_test = test[RAW_INPUT_COLUMNS]
    y_test = test["cancelled"].to_numpy()

    assert len(test) == 2392
    assert test["order_id"].is_unique

    assert set(train["order_id"]).isdisjoint(
        test["order_id"]
    )

    assert int((y_test == 0).sum()) == 2235
    assert int((y_test == 1).sum()) == 157

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    assert probabilities.shape == (len(test),)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    print("Test orders:", len(test))
    print("Training-test isolation: PASS")

    rows = []

    # Evaluate both fixed thresholds
    for value in (0.50, threshold):

        result = calculate_cancel_cost(
            y_test, probabilities, value
        )

        predicted = (probabilities > value).astype(int)

        # Independently calculate per-order business cost
        order_cost = np.where(
            (y_test == 1) & (predicted == 0),
            120,
            np.where(
                (y_test == 0) & (predicted == 1),
                15,
                0,
            ),
        )

        manual_cost = order_cost.mean() * 1000

        assert int(order_cost.sum()) == result["Total_Cost_INR"]

        np.testing.assert_allclose(
            result["Cost_per_1000"],
            manual_cost,
            atol=1e-9,
            rtol=0,
        )

        # Verify precision and recall independently
        np.testing.assert_allclose(
            [
                result["Precision"],
                result["Recall"],
            ],
            [
                precision_score(
                    y_test, predicted, zero_division=0
                ),
                recall_score(
                    y_test, predicted, zero_division=0
                ),
            ],
            atol=1e-12,
            rtol=0,
        )

        if value == 0.50:

            # Reproduce the previously verified B11 baseline
            np.testing.assert_array_equal(
                predicted,
                pipeline.predict(X_test),
            )

            assert (
                result["TN"],
                result["FP"],
                result["FN"],
                result["TP"],
            ) == (2229, 6, 144, 13)

            print("\nB11 default-threshold reproduction: PASS")

        print(f"\n--- Test Threshold {value:.2f} ---")
        print("Confusion matrix (rows=actual, columns=predicted):")

        print(np.array([
            [result["TN"], result["FP"]],
            [result["FN"], result["TP"]],
        ]))

        print(f"Precision: {result['Precision']:.9f}")
        print(f"Recall: {result['Recall']:.9f}")
        print(f"Total cost INR: {result['Total_Cost_INR']}")
        print(f"Cost per 1000: {result['Cost_per_1000']:.6f}")
        print("Independent metric and cost checks: PASS")

        rows.append(result)

    comparison = pd.DataFrame(rows)

    print("\n--- Training OOF Comparison ---")

    print(
        sweep.loc[
            sweep["Threshold"].isin([0.50, threshold])
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n--- Fixed-Threshold Test Comparison ---")

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.9f}",
        )
    )

    baseline_cost = rows[0]["Cost_per_1000"]
    selected_cost = rows[1]["Cost_per_1000"]

    savings = baseline_cost - selected_cost

    print(f"\nTest cost at 0.50: {baseline_cost:.6f}")
    print(f"Test cost at {threshold:.2f}: {selected_cost:.6f}")
    print(f"Test cost reduction per 1000: {savings:.6f}")

    print(
        f"Test cost reduction percentage: "
        f"{100 * savings / baseline_cost:.6f}%"
    )

    assert threshold == 0.10

    print("\nAll B14 fixed-threshold assertions passed.")
    print("Threshold selected before test data loading.")
    print("No test-based threshold or model selection performed.")
    print("No threshold JSON or model artifact written.")
    print("No experiment log modified.")

    return threshold, sweep, comparison


def fit_b15_xgb():
    """Fit the separate XGBoost model for SHAP explanation."""

    from src.features import (
        RAW_INPUT_COLUMNS,
        build_features,
    )

    print("=== B15: XGBoost Model Fitting ===")

    # Load original training data only
    train = pd.read_csv("data/train.csv")

    X_train = train[RAW_INPUT_COLUMNS]
    y_train = train["cancelled"]

    # Verify training data integrity
    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert not y_train.isna().any()

    assert y_train.value_counts().to_dict() == {
        0: 8942,
        1: 626,
    }

    # Reuse the approved restaurant frequency encoding
    counts = train["restaurant_id"].value_counts().to_dict()

    # Reuse the existing B12 XGBoost configuration
    pipeline = build_b12_candidates(
        counts, y_train
    )["Weighted XGB"]

    assert pipeline.named_steps["features"].func is build_features

    # Fit preprocessing and XGBoost using training data only
    pipeline.fit(X_train, y_train)

    model = pipeline.named_steps["model"]

    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    # Verify the fitted model
    assert len(feature_names) == 35
    assert model.get_booster().num_features() == 35
    assert model.classes_.tolist() == [0, 1]

    assert model.get_params()["random_state"] == RANDOM_STATE

    np.testing.assert_allclose(
        model.get_params()["scale_pos_weight"],
        8942 / 626,
        atol=1e-12,
        rtol=0,
    )

    scaler = preprocessor.named_transformers_[
        "num"
    ].named_steps["scaler"]

    assert np.all(
        np.asarray(scaler.n_samples_seen_) == len(train)
    )

    # Check predictions using five training orders
    probabilities = pipeline.predict_proba(
        X_train.iloc[:5]
    )[:, 1]

    assert probabilities.shape == (5,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    print("Training orders:", len(train))
    print("Negative samples:", int((y_train == 0).sum()))
    print("Positive samples:", int((y_train == 1).sum()))
    print("Model:", type(model).__name__)
    print("Random state:", RANDOM_STATE)
    print("Number of estimators:", model.get_params()["n_estimators"])
    print("Scale positive weight:", model.get_params()["scale_pos_weight"])
    print("Processed features:", len(feature_names))

    print("\nApproved feature engineering: PASS")
    print("Training-only preprocessing: PASS")
    print("Model configuration verification: PASS")
    print("Probability prediction checks: PASS")

    print("\nAll B15 model fitting assertions passed.")
    print("No test data loaded.")
    print("No model artifact or experiment log written.")
    print("B12 selected Default LR remains unchanged.")

    return pipeline


def run_b15_global():
    """Calculate global SHAP importance using training data."""

    import shap
    from scipy.special import expit
    from src.features import RAW_INPUT_COLUMNS

    # Reuse the verified B15 XGBoost fitting function
    pipeline = fit_b15_xgb()

    print("\n=== B15: Global SHAP Importance ===")

    # Load original training orders
    train = pd.read_csv("data/train.csv")
    X_train = train[RAW_INPUT_COLUMNS]

    # Transform using already-fitted preprocessing
    X_processed = np.asarray(
        pipeline[:-1].transform(X_train),
        dtype=np.float64,
    )

    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    # Verify the processed feature matrix
    assert X_processed.shape == (9568, 35)
    assert len(feature_names) == 35
    assert len(set(feature_names)) == 35
    assert np.isfinite(X_processed).all()

    # Explain XGBoost raw log-odds output
    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )

    shap_values = np.asarray(
        explainer.shap_values(X_processed),
        dtype=np.float64,
    )

    # Verify SHAP dimensions and finite values
    assert shap_values.shape == X_processed.shape
    assert np.isfinite(shap_values).all()

    base_array = np.asarray(
        explainer.expected_value,
        dtype=np.float64,
    ).reshape(-1)

    assert base_array.size == 1
    assert np.isfinite(base_array).all()

    base_value = float(base_array[0])

    # Obtain raw XGBoost margins
    raw_margins = np.asarray(
        model.predict(
            X_processed,
            output_margin=True,
        ),
        dtype=np.float64,
    )

    # Independently verify SHAP additivity
    reconstructed = base_value + shap_values.sum(axis=1)

    max_error = float(
        np.max(np.abs(raw_margins - reconstructed))
    )

    np.testing.assert_allclose(
        reconstructed,
        raw_margins,
        atol=1e-4,
        rtol=0,
    )

    # Verify raw margin to probability conversion
    probabilities = pipeline.predict_proba(X_train)[:, 1]

    np.testing.assert_allclose(
        expit(raw_margins),
        probabilities,
        atol=1e-6,
        rtol=0,
    )

    # Calculate global feature importance
    importance = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": np.mean(
            np.abs(shap_values),
            axis=0,
        ),
    })

    importance = importance.sort_values(
        ["Mean_Absolute_SHAP", "Feature"],
        ascending=[False, True],
    ).reset_index(drop=True)

    top_five = importance.head(5).copy()

    top_five.insert(0, "Rank", range(1, 6))

    # Verify global importance ranking
    assert len(importance) == 35
    assert len(top_five) == 5
    assert top_five["Feature"].is_unique
    assert (importance["Mean_Absolute_SHAP"] >= 0).all()
    assert importance["Mean_Absolute_SHAP"].is_monotonic_decreasing

    print("Explanation dataset: Original training set")
    print("Explained orders:", len(X_processed))
    print("Processed matrix shape:", X_processed.shape)
    print("SHAP values shape:", shap_values.shape)
    print("SHAP output space: Raw log-odds margin")
    print(f"SHAP base value: {base_value:.12f}")
    print(f"Maximum additivity error: {max_error:.12e}")

    print("\n--- Global SHAP Top Five Features ---")

    print(
        top_five.to_string(
            index=False,
            float_format=lambda x: f"{x:.9f}",
        )
    )

    print("\nFeature matrix verification: PASS")
    print("SHAP dimensions verification: PASS")
    print("Global raw-margin additivity: PASS")
    print("Margin-to-probability verification: PASS")
    print("Global importance ranking: PASS")

    print("\nAll B15 global SHAP assertions passed.")
    print("No test data loaded.")
    print("No model artifact or experiment log written.")
    print("B12 selected Default LR remains unchanged.")

    return pipeline, explainer, importance


def run_b15_local():
    """Explain three representative test orders using SHAP."""

    from scipy.special import expit
    from src.features import (
        RAW_INPUT_COLUMNS,
        CATEGORICAL_FEATURES,
    )

    # Reuse the verified XGBoost model and SHAP explainer
    pipeline, explainer, _ = run_b15_global()

    print("\n=== B15: Local SHAP Explanations ===")

    # Load test data only after model fitting
    test = pd.read_csv("data/test.csv")
    X_test = test[RAW_INPUT_COLUMNS]

    order_ids = test["order_id"].to_numpy()

    assert len(test) == 2392
    assert test["order_id"].is_unique

    # Verify train-test isolation
    train_ids = pd.read_csv(
        "data/train.csv",
        usecols=["order_id"],
    )["order_id"]

    assert set(train_ids).isdisjoint(order_ids)

    # Apply fitted feature engineering and preprocessing
    X_processed = np.asarray(
        pipeline[:-1].transform(X_test),
        dtype=np.float64,
    )

    engineered = pipeline.named_steps[
        "features"
    ].transform(X_test)

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    feature_names = np.asarray(
        preprocessor.get_feature_names_out()
    )

    assert X_processed.shape == (2392, 35)
    assert len(feature_names) == 35
    assert np.isfinite(X_processed).all()

    # Predict cancellation probabilities
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    median_probability = float(np.median(probabilities))

    # Deterministic selection: smaller order ID breaks ties
    highest_idx = int(
        np.lexsort((order_ids, -probabilities))[0]
    )

    median_idx = int(
        np.lexsort((
            order_ids,
            np.abs(probabilities - median_probability),
        ))[0]
    )

    lowest_idx = int(
        np.lexsort((order_ids, probabilities))[0]
    )

    selected_indices = [
        highest_idx,
        median_idx,
        lowest_idx,
    ]

    labels = [
        "Highest predicted risk",
        "Near-median predicted risk",
        "Lowest predicted risk",
    ]

    assert len(set(selected_indices)) == 3

    assert probabilities[highest_idx] == probabilities.max()
    assert probabilities[lowest_idx] == probabilities.min()

    assert (
        abs(probabilities[median_idx] - median_probability)
        == np.min(np.abs(probabilities - median_probability))
    )

    print("Test orders:", len(test))
    print("Training-test isolation: PASS")
    print("Processed features:", len(feature_names))
    print(f"Median test probability: {median_probability:.12f}")
    print("Representative order selection: PASS")

    # Explain the three selected orders
    selected_X = X_processed[selected_indices]

    shap_values = np.asarray(
        explainer.shap_values(selected_X),
        dtype=np.float64,
    )

    assert shap_values.shape == (3, 35)
    assert np.isfinite(shap_values).all()

    base_array = np.asarray(
        explainer.expected_value,
        dtype=np.float64,
    ).reshape(-1)

    assert base_array.size == 1

    base_value = float(base_array[0])

    # Obtain actual XGBoost raw log-odds margins
    raw_margins = np.asarray(
        model.predict(
            selected_X,
            output_margin=True,
        ),
        dtype=np.float64,
    )

    reconstructed = base_value + shap_values.sum(axis=1)

    # Verify all three raw-margin explanations
    np.testing.assert_allclose(
        reconstructed,
        raw_margins,
        atol=1e-4,
        rtol=0,
    )

    np.testing.assert_allclose(
        expit(raw_margins),
        probabilities[selected_indices],
        atol=1e-6,
        rtol=0,
    )

    for i, (label, idx) in enumerate(
        zip(labels, selected_indices)
    ):

        values = shap_values[i]

        # Rank individual contributions by absolute magnitude
        top_indices = np.lexsort(
            (feature_names, -np.abs(values))
        )[:3]

        assert len(set(top_indices)) == 3

        error = float(
            abs(reconstructed[i] - raw_margins[i])
        )

        assert error <= 1e-4

        print(f"\n--- {label} ---")
        print("Order ID:", order_ids[idx])
        print("Actual cancelled:", test.iloc[idx]["cancelled"])

        print(
            f"Predicted probability: "
            f"{probabilities[idx]:.12f}"
        )

        print(f"SHAP base value: {base_value:.12f}")
        print(f"Sum of all 35 SHAP values: {values.sum():+.12f}")
        print(f"Reconstructed raw margin: {reconstructed[i]:.12f}")
        print(f"Actual XGBoost raw margin: {raw_margins[i]:.12f}")
        print(f"Absolute additivity error: {error:.12e}")

        print("\nTop three signed feature contributions:")

        for rank, j in enumerate(top_indices, start=1):

            name = str(feature_names[j])
            contribution = float(values[j])

            direction = (
                "Increases risk" if contribution > 0
                else "Decreases risk" if contribution < 0
                else "No contribution"
            )

            # Identify the original engineered feature
            source = name.removeprefix("num__")

            if name.startswith("cat__"):

                encoded_name = name.removeprefix("cat__")

                source = next(
                    column
                    for column in CATEGORICAL_FEATURES
                    if encoded_name.startswith(column + "_")
                )

            original_value = engineered.iloc[idx][source]

            print(f"\nRank {rank}: {name}")
            print("Original engineered value:", original_value)

            print(
                f"Processed feature value: "
                f"{selected_X[i, j]:.9f}"
            )

            print(f"Signed SHAP contribution: {contribution:+.12f}")
            print("Effect:", direction)

        print("\nIndividual raw-margin additivity: PASS")

    print("\nAll three local SHAP additivity assertions passed.")
    print("Margin-to-probability verification: PASS")
    print("All B15 local SHAP assertions passed.")
    print("Test orders used for explanation only.")
    print("No test-based model or threshold selection performed.")
    print("No model artifact or experiment log written.")
    print("B12 selected Default LR remains unchanged.")


def fit_b16_pipeline():
    """Fit the final selected cancellation-risk pipeline."""
    import json
    import warnings

    from pathlib import Path
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import FunctionTransformer
    from src.features import (
        RAW_INPUT_COLUMNS,
        build_features,
    )

    print("=== B16: Final Cancellation Pipeline Fitting ===")

    # Verify the previously selected business threshold
    threshold_data = json.loads(
        Path("models/cancel_threshold.json").read_text(
            encoding="utf-8-sig"
        )
    )

    threshold = float(threshold_data["threshold"])
    assert threshold == 0.10

    # Load original training data only
    train = pd.read_csv("data/train.csv")

    X_train = train[RAW_INPUT_COLUMNS]
    y_train = train["cancelled"]

    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert not y_train.isna().any()

    assert y_train.value_counts().to_dict() == {
        0: 8942,
        1: 626,
    }

    # Compute restaurant frequencies from training data
    counts = train["restaurant_id"].value_counts().to_dict()

    # Reuse the exact model configuration selected in B12
    pipeline = build_b12_candidates(
        counts, y_train
    )["Default LR"]

    # Verify pipeline structure
    assert list(pipeline.named_steps) == [
        "features",
        "preprocessor",
        "model",
    ]

    transformer = pipeline.steps[0][1]

    assert isinstance(transformer, FunctionTransformer)
    assert transformer.func is build_features
    assert transformer.kw_args["freq_counts"] == counts

    model = pipeline.named_steps["model"]

    assert isinstance(model, LogisticRegression)
    assert model.get_params() == LogisticRegression().get_params()

    # Fit the complete pipeline using training data only
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)

        pipeline.fit(X_train, y_train)

    # Verify fitted preprocessing and model
    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    assert len(feature_names) == 30
    assert model.n_features_in_ == 30
    assert model.classes_.tolist() == [0, 1]
    assert np.isfinite(model.coef_).all()
    assert np.isfinite(model.intercept_).all()

    scaler = preprocessor.named_transformers_[
        "num"
    ].named_steps["scaler"]

    assert np.all(
        np.asarray(scaler.n_samples_seen_) == len(train)
    )

    assert transformer.kw_args["freq_counts"] == counts

    # Check prediction compatibility using training orders
    probabilities = pipeline.predict_proba(
        X_train.iloc[:5]
    )

    assert probabilities.shape == (5, 2)
    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(5),
        atol=1e-12,
        rtol=0,
    )

    print("Selected model: Default Logistic Regression")
    print("Training orders:", len(train))
    print("Negative samples:", int((y_train == 0).sum()))
    print("Positive samples:", int((y_train == 1).sum()))
    print("Raw input columns:", len(RAW_INPUT_COLUMNS))
    print("Processed features:", len(feature_names))
    print("Model iterations:", model.n_iter_.tolist())
    print("Saved business threshold:", threshold)

    print("\nPipeline structure: PASS")
    print("First-step build_features verification: PASS")
    print("Embedded training frequency dictionary: PASS")
    print("B12 selected model configuration: PASS")
    print("Training-only preprocessing: PASS")
    print("Model fitting and convergence: PASS")
    print("Probability prediction verification: PASS")

    print("\nAll B16 pipeline fitting assertions passed.")
    print("No test data loaded.")
    print("No model artifact or experiment log written.")
    print("B14 saved threshold remains unchanged.")

    return pipeline


def save_b16_artifact():
    """Save and verify the final cancellation pipeline."""
    import hashlib
    import json
    import joblib

    from pathlib import Path
    from io import BytesIO
    from src.features import RAW_INPUT_COLUMNS, build_features

    artifact_path = Path("models/cancel_pipeline.joblib")
    threshold_path = Path("models/cancel_threshold.json")
    log_path = Path("experiments/experiment_log.csv")

    print("=== B16: Final Artifact Saving ===")

    # Protect existing project files
    assert not artifact_path.exists(), (
        "Cancellation artifact already exists. "
        "Do not overwrite it."
    )

    original_threshold = threshold_path.read_bytes()
    original_log = log_path.read_bytes()

    threshold = json.loads(
        original_threshold.decode("utf-8-sig")
    )["threshold"]

    assert threshold == 0.10

    # Reuse the verified training-only fitting function
    pipeline = fit_b16_pipeline()

    # Serialize the complete fitted pipeline
    buffer = BytesIO()

    joblib.dump(
        pipeline,
        buffer,
        compress=3,
    )

    artifact_bytes = buffer.getvalue()

    # Verify size before creating the permanent file
    assert 0 < len(artifact_bytes) < 25_000_000

    # Exclusive creation prevents accidental overwriting
    with artifact_path.open("xb") as file:
        file.write(artifact_bytes)

    assert artifact_path.is_file()
    assert artifact_path.read_bytes() == artifact_bytes

    size_bytes = artifact_path.stat().st_size
    size_mb = size_bytes / 1_000_000

    assert 0 < size_bytes < 25_000_000

    artifact_hash = hashlib.sha256(
        artifact_path.read_bytes()
    ).hexdigest()

    print("\n=== Saved Cancellation Artifact ===")
    print("File:", artifact_path)
    print("File size (bytes):", size_bytes)
    print(f"File size (MB): {size_mb:.9f}")
    print("SHA-256:", artifact_hash)
    print("Artifact serialization: PASS")
    print("Artifact size under 25 MB: PASS")

    # Reload only the trusted artifact created above
    loaded_pipeline = joblib.load(artifact_path)

    assert list(loaded_pipeline.named_steps) == [
        "features",
        "preprocessor",
        "model",
    ]

    assert (
        loaded_pipeline.steps[0][1].func
        is build_features
    )

    assert (
        loaded_pipeline.steps[0][1].kw_args["freq_counts"]
        == pipeline.steps[0][1].kw_args["freq_counts"]
    )

    assert loaded_pipeline.classes_.tolist() == [0, 1]

    print("\nTrusted artifact reload: PASS")
    print("Reloaded pipeline structure: PASS")
    print("Embedded frequency dictionary: PASS")

    # Load test data only after fitting and saving
    test = pd.read_csv("data/test.csv")

    assert len(test) == 2392

    X_test = test[RAW_INPUT_COLUMNS]
    y_test = test["cancelled"].to_numpy()

    before_save = pipeline.predict_proba(X_test)
    after_reload = loaded_pipeline.predict_proba(X_test)

    assert after_reload.shape == (2392, 2)
    assert np.isfinite(after_reload).all()

    np.testing.assert_allclose(
        before_save,
        after_reload,
        atol=1e-12,
        rtol=0,
    )

    max_difference = float(
        np.max(np.abs(before_save - after_reload))
    )

    probabilities = after_reload[:, 1]

    flags = (probabilities > threshold).astype(int)

    np.testing.assert_array_equal(
        flags,
        (before_save[:, 1] > threshold).astype(int),
    )

    print("\nTest orders:", len(test))
    print("Maximum probability difference:", max_difference)
    print("All test probabilities equivalent: PASS")
    print("Business threshold flags equivalent: PASS")

    # Reproduce previously verified B14 results
    print("\n=== B14 Result Reproduction ===")

    for value, expected, expected_cost in [
        (0.50, (2229, 6, 144, 13), 17370),
        (0.10, (1897, 338, 62, 95), 12510),
    ]:
        result = calculate_cancel_cost(
            y_test, probabilities, value
        )

        actual = (
            result["TN"],
            result["FP"],
            result["FN"],
            result["TP"],
        )

        assert actual == expected
        assert result["Total_Cost_INR"] == expected_cost

        print(f"\nThreshold: {value:.2f}")
        print("TN, FP, FN, TP:", actual)
        print("Total cost INR:", result["Total_Cost_INR"])

        print(
            f"Cost per 1000: "
            f"{result['Cost_per_1000']:.6f}"
        )

        print("B14 result reproduction: PASS")

    # Demonstrate predictions using the saved model
    examples = pd.DataFrame({
        "order_id": test["order_id"].iloc[:5].to_numpy(),
        "actual": y_test[:5],
        "cancel_probability": probabilities[:5],
        "flag": flags[:5],
    })

    print("\n=== First Five Test Predictions ===")

    print(
        examples.to_string(
            index=False,
            float_format=lambda x: f"{x:.9f}",
        )
    )

    # Ensure previous deliverables remain unchanged
    assert threshold_path.read_bytes() == original_threshold
    assert log_path.read_bytes() == original_log

    print("\nSaved threshold unchanged: PASS")
    print("Experiment log unchanged: PASS")
    print("All B16 artifact verification assertions passed.")
    print("No test-based model or threshold selection performed.")

    return loaded_pipeline


if __name__ == "__main__":
    run_b9()