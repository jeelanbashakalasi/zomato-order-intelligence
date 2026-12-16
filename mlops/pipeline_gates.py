"""Release gates for the order intelligence platform."""

import numpy as np
import pandas as pd

from src.features import (
    RAW_INPUT_COLUMNS,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


EXPECTED_ENGINEERED_FEATURES = 19
EXPECTED_TRANSFORMED_FEATURES = 30
MIN_MINORITY_SHARE = 0.05


def data_quality_gate(
    train,
    pipeline,
    min_minority_share=MIN_MINORITY_SHARE,
):
    """Check training data using fitted model preprocessing."""

    reasons = []
    passed = True

    def check(condition, message):
        nonlocal passed

        if condition:
            reasons.append(f"PASS: {message}")
        else:
            reasons.append(f"FAIL: {message}")
            passed = False

    # 1. Validate configurable minority threshold
    if not 0 <= min_minority_share <= 0.5:
        return False, ["FAIL: Invalid minority threshold"]

    # 2. Validate required dataset columns
    required = RAW_INPUT_COLUMNS + ["cancelled"]

    missing_columns = [
        col for col in required
        if col not in train.columns
    ]

    if missing_columns:
        return False, [
            f"FAIL: Missing columns: {missing_columns}"
        ]

    if train.empty:
        return False, ["FAIL: Training dataset is empty"]

    # 3. Validate binary target
    target = train["cancelled"]

    binary_target = (
        target.notna().all()
        and set(target.unique()) == {0, 1}
    )

    check(
        binary_target,
        "Cancellation target contains both binary classes",
    )

    # 4. Check minority-class proportion
    if binary_target:
        minority_share = float(
            target.value_counts(normalize=True).min()
        )

        check(
            minority_share >= min_minority_share,
            f"Minority share: {minority_share:.4%}; "
            f"minimum: {min_minority_share:.2%}",
        )
    else:
        check(False, "Cannot validate minority share")

    # 5. Check constant raw input features
    constant_raw = [
        col for col in RAW_INPUT_COLUMNS
        if train[col].nunique(dropna=True) <= 1
    ]

    check(
        not constant_raw,
        f"Constant raw features: {constant_raw}",
    )

    try:
        # Reuse fitted pipeline without refitting
        engineered = pipeline.named_steps[
            "features"
        ].transform(train)

        preprocessor = pipeline.named_steps[
            "preprocessor"
        ]

        # 6. Check engineered feature contract
        expected_columns = (
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        )

        check(
            engineered.shape[1]
            == EXPECTED_ENGINEERED_FEATURES
            and list(engineered.columns)
            == expected_columns,
            f"Engineered feature count: "
            f"{engineered.shape[1]}; "
            f"expected: {EXPECTED_ENGINEERED_FEATURES}",
        )

        # 7. Check missing values after fitted imputation
        numeric_imputed = (
            preprocessor.named_transformers_["num"]
            .named_steps["imputer"]
            .transform(engineered[NUMERIC_FEATURES])
        )

        categorical_imputed = (
            preprocessor.named_transformers_["cat"]
            .named_steps["imputer"]
            .transform(engineered[CATEGORICAL_FEATURES])
        )

        missing_after_imputation = int(
            pd.isna(numeric_imputed).sum()
            + pd.isna(categorical_imputed).sum()
        )

        check(
            missing_after_imputation == 0,
            f"Missing cells after imputation: "
            f"{missing_after_imputation}",
        )

        # 8. Check final transformed model inputs
        transformed = preprocessor.transform(engineered)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        transformed = np.asarray(transformed)

        check(
            transformed.shape[1]
            == EXPECTED_TRANSFORMED_FEATURES,
            f"Transformed feature count: "
            f"{transformed.shape[1]}; "
            f"expected: {EXPECTED_TRANSFORMED_FEATURES}",
        )

        finite = bool(np.isfinite(transformed).all())

        check(
            finite,
            "All transformed feature values are finite",
        )

        # 9. Detect constant transformed features
        if finite:
            constant_mask = np.all(
                transformed == transformed[0],
                axis=0,
            )

            feature_names = (
                preprocessor.get_feature_names_out()
            )

            constant_features = feature_names[
                constant_mask
            ].tolist()

            check(
                not constant_features,
                f"Constant transformed features: "
                f"{constant_features}",
            )

    except Exception as exc:
        check(
            False,
            f"Preprocessing failed: "
            f"{type(exc).__name__}: {exc}",
        )

    return passed, reasons

def model_gate(
    train,
    test,
    eta_predictions,
    cancel_probabilities,
):
    """Check the performance of the saved predictive models."""

    from sklearn.metrics import (
        mean_squared_error,
        average_precision_score,
    )

    reasons = []
    passed = True

    def check(condition, message):
        nonlocal passed

        if condition:
            reasons.append(f"PASS: {message}")
        else:
            reasons.append(f"FAIL: {message}")
            passed = False

    # Convert predictions to numeric arrays
    eta_predictions = np.asarray(
        eta_predictions, dtype=float
    )

    cancel_probabilities = np.asarray(
        cancel_probabilities, dtype=float
    )

    # 1. Validate prediction shapes
    expected_shape = (len(test),)

    valid_shapes = (
        len(test) > 0
        and eta_predictions.shape == expected_shape
        and cancel_probabilities.shape == expected_shape
    )

    if not valid_shapes:
        return False, [
            "FAIL: Prediction count or shape mismatch"
        ]

    # 2. Validate ETA prediction values
    eta_finite = bool(
        np.isfinite(eta_predictions).all()
    )

    check(
        eta_finite,
        "ETA predictions contain no NaN or infinity",
    )

    # 3. Validate cancellation probabilities
    probabilities_finite = bool(
        np.isfinite(cancel_probabilities).all()
    )

    check(
        not np.isnan(cancel_probabilities).any(),
        "Cancellation probabilities contain no NaN",
    )

    valid_probabilities = (
        probabilities_finite
        and np.all(cancel_probabilities >= 0)
        and np.all(cancel_probabilities <= 1)
    )

    check(
        valid_probabilities,
        "All probabilities are finite and within [0, 1]",
    )

    # 4. Calculate ETA baseline and model RMSE
    if eta_finite:

        baseline_value = float(
            train["delivery_time_min"].mean()
        )

        y_eta = test["delivery_time_min"]

        baseline_predictions = np.full(
            len(test),
            baseline_value,
        )

        baseline_rmse = float(
            np.sqrt(
                mean_squared_error(
                    y_eta,
                    baseline_predictions,
                )
            )
        )

        model_rmse = float(
            np.sqrt(
                mean_squared_error(
                    y_eta,
                    eta_predictions,
                )
            )
        )

        reasons.append(
            f"INFO: ETA baseline RMSE: "
            f"{baseline_rmse:.6f} minutes"
        )

        reasons.append(
            f"INFO: ETA model RMSE: "
            f"{model_rmse:.6f} minutes"
        )

        if baseline_rmse > 0:

            reduction = (
                1 - model_rmse / baseline_rmse
            )

            check(
                reduction >= 0.30,
                f"ETA RMSE reduction: {reduction:.4%}; "
                "minimum: 30.00%",
            )

        else:
            check(
                False,
                "Cannot calculate reduction from zero baseline",
            )

    # 5. Calculate cancellation PR-AUC
    y_cancel = test["cancelled"]

    valid_target = (
        y_cancel.notna().all()
        and set(y_cancel.unique()) == {0, 1}
    )

    check(
        valid_target,
        "Test cancellation target contains both binary classes",
    )

    if valid_target and valid_probabilities:

        positive_rate = float(y_cancel.mean())

        pr_auc = float(
            average_precision_score(
                y_cancel,
                cancel_probabilities,
            )
        )

        required_pr_auc = 2 * positive_rate

        reasons.append(
            f"INFO: Test positive rate: "
            f"{positive_rate:.6f}"
        )

        check(
            pr_auc >= required_pr_auc,
            f"Cancellation PR-AUC: {pr_auc:.6f}; "
            f"minimum: {required_pr_auc:.6f}",
        )

    return passed, reasons

def output_gate(
    eta_predictions,
    cancel_labels,
):
    """Validate final predictions before release."""

    reasons = []
    passed = True

    def check(condition, message):
        nonlocal passed

        if condition:
            reasons.append(f"PASS: {message}")
        else:
            reasons.append(f"FAIL: {message}")
            passed = False

    eta_predictions = np.asarray(
        eta_predictions, dtype=float
    )

    cancel_labels = np.asarray(cancel_labels)

    # 1. Validate output shapes
    valid_shapes = (
        eta_predictions.ndim == 1
        and cancel_labels.ndim == 1
        and len(eta_predictions) > 0
        and len(eta_predictions) == len(cancel_labels)
    )

    if not valid_shapes:
        return False, [
            "FAIL: Empty or mismatched prediction outputs"
        ]

    # 2. Validate finite ETA predictions
    eta_finite = bool(
        np.isfinite(eta_predictions).all()
    )

    check(
        eta_finite,
        "All ETA predictions are finite",
    )

    # 3. Validate positive ETA predictions
    positive_eta = (
        eta_finite
        and np.all(eta_predictions > 0)
    )

    check(
        positive_eta,
        "All ETA predictions are strictly positive",
    )

    if eta_finite:
        reasons.append(
            f"INFO: Minimum ETA prediction: "
            f"{eta_predictions.min():.6f} minutes"
        )

        reasons.append(
            f"INFO: Maximum ETA prediction: "
            f"{eta_predictions.max():.6f} minutes"
        )

    # 4. Validate binary cancellation labels
    binary_labels = bool(
        np.isin(cancel_labels, [0, 1]).all()
    )

    check(
        binary_labels,
        "Cancellation labels contain only 0 or 1",
    )

    if binary_labels:
        reasons.append(
            f"INFO: Unflagged orders: "
            f"{int(np.sum(cancel_labels == 0))}"
        )

        reasons.append(
            f"INFO: Flagged orders: "
            f"{int(np.sum(cancel_labels == 1))}"
        )

    return passed, reasons

def print_gate_result(name, passed, reasons):
    """Print a gate decision and its supporting reasons."""

    print(f"\n=== {name} ===")

    for reason in reasons:
        print(reason)

    status = "PASS" if passed else "FAIL"

    print(f"{name}: {status}")


def main():
    """Run all release gates and return a process exit code."""

    import argparse
    import json
    from pathlib import Path

    import joblib

    parser = argparse.ArgumentParser(
        description="Run model release quality gates."
    )

    parser.add_argument(
        "--simulate-bad-data",
        action="store_true",
        help="Test rejection using an in-memory constant feature.",
    )

    parser.add_argument(
        "--min-minority-share",
        type=float,
        default=MIN_MINORITY_SHARE,
        help="Minimum acceptable training minority-class share.",
    )

    args = parser.parse_args()

    print("=== ZOMATO ORDER INTELLIGENCE RELEASE GATES ===")

    try:
        # Load existing data and trusted model artifacts
        train = pd.read_csv("data/train.csv")
        test = pd.read_csv("data/test.csv")

        eta_pipeline = joblib.load(
            "models/eta_pipeline.joblib"
        )

        cancel_pipeline = joblib.load(
            "models/cancel_pipeline.joblib"
        )

        print("Training orders:", len(train))
        print("Test orders:", len(test))

        # Optional controlled failure demonstration
        if args.simulate_bad_data:
            train = train.copy(deep=True)

            train["items"] = 1

            print(
                "SIMULATION: Training items feature "
                "set to a constant in memory."
            )

            print("Original dataset files are unchanged.")

        # Gate 1: Data quality for both pipelines
        data_results = []

        for name, pipeline in [
            ("ETA DATA-QUALITY GATE", eta_pipeline),
            (
                "CANCELLATION DATA-QUALITY GATE",
                cancel_pipeline,
            ),
        ]:
            passed, reasons = data_quality_gate(
                train,
                pipeline,
                min_minority_share=args.min_minority_share,
            )

            print_gate_result(name, passed, reasons)

            data_results.append(passed)

        if not all(data_results):
            print("\nModel and output gates: SKIPPED")
            print("RELEASE BLOCKED: Data-quality gate failed.")
            return 1

        # Generate predictions without retraining
        eta_predictions = eta_pipeline.predict(test)

        positive_index = list(
            cancel_pipeline.classes_
        ).index(1)

        cancel_probabilities = (
            cancel_pipeline.predict_proba(test)
            [:, positive_index]
        )

        # Gate 2: Model performance
        passed, reasons = model_gate(
            train,
            test,
            eta_predictions,
            cancel_probabilities,
        )

        print_gate_result(
            "MODEL PERFORMANCE GATE",
            passed,
            reasons,
        )

        if not passed:
            print("\nOutput gate: SKIPPED")
            print("RELEASE BLOCKED: Model gate failed.")
            return 1

        # Use the saved business-cost threshold
        threshold = float(
            json.loads(
                Path("models/cancel_threshold.json")
                .read_text(encoding="utf-8-sig")
            )["threshold"]
        )

        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            print("RELEASE BLOCKED: Invalid saved threshold.")
            return 1

        print("\nSaved cancellation threshold:", threshold)

        cancel_labels = (
            cancel_probabilities > threshold
        ).astype(int)

        # Gate 3: Output quality
        passed, reasons = output_gate(
            eta_predictions,
            cancel_labels,
        )

        print_gate_result(
            "OUTPUT QUALITY GATE",
            passed,
            reasons,
        )

        if not passed:
            print("\nRELEASE BLOCKED: Output gate failed.")
            return 1

        print("\n=== FINAL RELEASE DECISION ===")
        print("Data-quality gate: PASS")
        print("Model performance gate: PASS")
        print("Output quality gate: PASS")
        print("RELEASE APPROVED: All three gates passed.")

        return 0

    except Exception as exc:
        print(
            f"\nRELEASE BLOCKED: "
            f"{type(exc).__name__}: {exc}"
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())