
"""Verification checks for Part B preprocessing."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.features import (
    build_features,
    build_preprocessing_pipeline,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


def main():
    train = pd.read_csv("data/train.csv")

    counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    # Verify full-training design matrix
    full_pipeline = build_preprocessing_pipeline(
        counts, drop_first=True
    )

    X = full_pipeline.fit_transform(train)

    assert X.shape[0] == len(train)
    assert np.isfinite(X).all()

    rank = np.linalg.matrix_rank(
        np.column_stack([np.ones(len(X)), X])
    )

    required_rank = X.shape[1] + 1

    assert rank == required_rank

    print("Processed shape:", X.shape)
    print("Matrix rank:", rank)
    print("Required rank:", required_rank)
    print("1. Full-rank verification: PASS")

    # Use the first fold of shuffled five-fold CV
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    fit_idx, val_idx = next(cv.split(train))

    fit_data = train.iloc[fit_idx].copy()
    val_data = train.iloc[val_idx].copy()

    print("\nTraining fold rows:", len(fit_data))
    print("Validation fold rows:", len(val_data))

    # Fit preprocessing on the training fold only
    pipeline = build_preprocessing_pipeline(
        counts, drop_first=True
    )

    pipeline.fit(fit_data)

    preprocessor = pipeline.named_steps["preprocessor"]

    numeric = preprocessor.named_transformers_["num"]
    categorical = preprocessor.named_transformers_["cat"]

    fold_features = build_features(fit_data, counts)

    # Independently calculate training-fold medians
    expected_medians = (
        fold_features[NUMERIC_FEATURES]
        .median()
        .to_numpy()
    )

    learned_medians = (
        numeric.named_steps["imputer"].statistics_
    )

    np.testing.assert_allclose(
        learned_medians,
        expected_medians,
        atol=1e-9,
        rtol=0,
    )

    print("2. Training-fold medians: PASS")

    # Independently calculate training-fold modes
    expected_modes = [
        fold_features[column].mode().iloc[0]
        for column in CATEGORICAL_FEATURES
    ]

    learned_modes = (
        categorical.named_steps["imputer"].statistics_
    )

    assert learned_modes.tolist() == expected_modes

    print("3. Training-fold categorical modes: PASS")

    # Verify scaler statistics
    filled_numeric = (
        fold_features[NUMERIC_FEATURES]
        .fillna(
            fold_features[NUMERIC_FEATURES].median()
        )
        .to_numpy()
    )

    scaler = numeric.named_steps["scaler"]

    np.testing.assert_allclose(
        scaler.mean_,
        filled_numeric.mean(axis=0),
        atol=1e-9,
        rtol=0,
    )

    print("4. Training-fold scaling statistics: PASS")

    # Verify encoder categories
    encoder = categorical.named_steps["encoder"]

    for column, categories in zip(
        CATEGORICAL_FEATURES, encoder.categories_
    ):
        expected = sorted(
            fold_features[column].dropna().unique()
        )

        assert categories.tolist() == expected

    assert encoder.drop == "first"
    assert encoder.handle_unknown == "ignore"

    print("5. Training-fold encoder categories: PASS")

    # Preserve fitted statistics before validation
    medians_before = learned_medians.copy()
    modes_before = learned_modes.copy()
    means_before = scaler.mean_.copy()

    # Transform validation data without refitting
    X_val = pipeline.transform(val_data)

    assert len(X_val) == len(val_data)
    assert np.isfinite(X_val).all()

    print("6. Validation transformation: PASS")

    # Change validation data in memory only
    altered_val = val_data.copy()
    altered_val["distance_km"] = 1000.0

    pipeline.transform(altered_val)

    np.testing.assert_array_equal(
        medians_before,
        numeric.named_steps["imputer"].statistics_,
    )

    np.testing.assert_array_equal(
        modes_before,
        categorical.named_steps["imputer"].statistics_,
    )

    np.testing.assert_array_equal(
        means_before,
        scaler.mean_,
    )

    print("7. Validation statistics isolation: PASS")

    # Verify full one-hot encoding for tree models
    tree_pipeline = build_preprocessing_pipeline(
        counts, drop_first=False
    )

    X_tree = tree_pipeline.fit_transform(train)

    assert np.isfinite(X_tree).all()
    assert X_tree.shape[1] == X.shape[1] + len(
        CATEGORICAL_FEATURES
    )

    print("Tree preprocessing shape:", X_tree.shape)
    print("8. Tree preprocessing verification: PASS")

    print("\nAll 8 preprocessing checks passed.")


if __name__ == "__main__":
    main()
