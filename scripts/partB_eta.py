
"""Part B Stage 1: Delivery-time regression."""

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

RANDOM_STATE = 42
TARGET = "delivery_time_min"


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
