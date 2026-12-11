"""Read-only Stage 3 snapshot regression test for the verified project environment.

Run from repository root with python -m tests.partB_neural_reproduction_checks.
Fixed historical values are regression expectations, not training targets.
"""
import hashlib
import math
from pathlib import Path

from scripts.partB_neural import run_full_workflow


def main():
    protected_paths = [
        "data/train.csv",
        "data/test.csv",
        "data/restaurants.csv",
        "models/eta_pipeline.joblib",
        "models/cancel_pipeline.joblib",
        "models/cancel_threshold.json",
        "models/cancel_mlp.pt",
        "reports/partB_eta_model.md",
        "reports/partB_cancel_risk.md",
        "reports/partB_neural_challenger.md",
        "experiments/experiment_log.csv",
        "README.md",
        "docs/verification_log.md",
    ]

    def checksums():
        return {
            name: hashlib.sha256(
                Path(name).read_bytes()
            ).hexdigest()
            for name in protected_paths
        }

    before = checksums()
    assert before["models/cancel_mlp.pt"] == (
        "8faf86a36b5f124b239b9f0ffedf4e430"
        "4923c30ef7c430ab1359dcce6e5fbc8"
    )
    assert before["models/cancel_pipeline.joblib"] == (
        "b9dac7e546040f21726e966a7c0536f54"
        "d315f40071de9516f7ad4b8c92ecc92"
    )
    print("Frozen model integrity: PASS")

    early, training, comparison, sweep = (
        run_full_workflow(publish=False)
    )

    # B17-B19 historical numerical regression.
    assert early["parameters"] == 4289
    assert early["train_rows"] == 7654
    assert early["val_rows"] == 1914

    expected_early = {
        "weight": 14.27744510978044,
        "manual_bce": 5.294759002001817,
        "actual_bce": 5.2947587966918945,
        "train_loss": 1.3281522112102024,
        "val_loss": 1.1985012790501555,
        "val_ap": 0.1259394545671333,
    }

    for key, expected in expected_early.items():
        assert math.isclose(
            early[key], expected,
            rel_tol=0, abs_tol=1e-9
        ), key

    print("B17-B19 historical regression: PASS")

    # B20 historical training regression.
    assert len(training["history"]) == 15
    assert training["best_epoch"] == 7

    assert math.isclose(
        training["best_ap"],
        0.2713864280795885,
        rel_tol=0,
        abs_tol=1e-9,
    )

    assert training["lr_reductions"] == 2

    assert training["stop_reason"] == (
        "Early stopping patience reached"
    )

    assert training["max_logit_difference"] <= 1e-6

    assert 0 < training["model_size"] < 25_000_000

    reductions = [
        row["epoch"]
        for row in training["history"]
        if row["lr_next"] < row["lr_used"]
    ]

    assert reductions == [10, 13]

    # Compare the full printed epoch history, not only the best epoch.
    expected_history = [
        (1, 1.328152211, 1.198501279, 0.125939455, 0.001, 0.001, 0, True),
        (2, 1.174708348, 1.120378132, 0.201080455, 0.001, 0.001, 0, True),
        (3, 1.10675329, 1.09297136, 0.222713006, 0.001, 0.001, 0, True),
        (4, 1.068153124, 1.06808622, 0.238449998, 0.001, 0.001, 0, True),
        (5, 1.033946767, 1.058049744, 0.252374687, 0.001, 0.001, 0, True),
        (6, 1.011605524, 1.042781044, 0.267945992, 0.001, 0.001, 0, True),
        (7, 0.992530201, 1.039016344, 0.271386428, 0.001, 0.001, 0, True),
        (8, 0.970901314, 1.042268704, 0.268130868, 0.001, 0.001, 1, False),
        (9, 0.952450997, 1.044492107, 0.267927307, 0.001, 0.001, 2, False),
        (10, 0.938225901, 1.047914321, 0.26760457, 0.001, 0.0005, 3, False),
        (11, 0.930519384, 1.045572133, 0.267743585, 0.0005, 0.0005, 4, False),
        (12, 0.918510375, 1.054335848, 0.264859943, 0.0005, 0.0005, 5, False),
        (13, 0.908874794, 1.051349169, 0.262059904, 0.0005, 0.00025, 6, False),
        (14, 0.901439266, 1.053029271, 0.267076444, 0.00025, 0.00025, 7, False),
        (15, 0.898874712, 1.05358363, 0.267329662, 0.00025, 0.00025, 8, False),
    ]
    for row, expected in zip(training["history"], expected_history):
        epoch, train_loss, val_loss, ap, lr, next_lr, bad, improved = expected
        assert row["epoch"] == epoch
        for key, value in (("train_loss", train_loss), ("val_loss", val_loss), ("val_ap", ap), ("lr_used", lr), ("lr_next", next_lr)):
            assert math.isclose(row[key], value, abs_tol=1e-9, rel_tol=0), (epoch, key)
        assert row["bad_epochs"] == bad
        assert row["improved"] == improved
    print("All 15 epoch records: PASS")

    print("B20 historical regression: PASS")

    # B21 threshold and test metric regression.
    assert len(sweep) == 91

    assert comparison["Threshold"].tolist() == [
        0.10, 0.64
    ]

    assert comparison["TN"].tolist() == [1897, 1910]
    assert comparison["FP"].tolist() == [338, 325]
    assert comparison["FN"].tolist() == [62, 69]
    assert comparison["TP"].tolist() == [95, 88]

    assert comparison["Total_Cost_INR"].tolist() == [
        12510, 13155
    ]

    expected_metrics = {
        "PR_AUC": [0.337409437, 0.284494128],
        "Recall": [0.605095541, 0.560509554],
        "Precision": [0.219399538, 0.213075061],
        "Cost_per_1000": [
            5229.933110368,
            5499.581939799,
        ],
    }

    for metric, expected_values in expected_metrics.items():

        for actual, expected in zip(
            comparison[metric], expected_values
        ):
            assert math.isclose(
                actual, expected,
                rel_tol=0,
                abs_tol=1e-8,
            ), (metric, actual, expected)

    print("B21 historical regression: PASS")

    assert before == checksums()

    print("All 13 protected files unchanged: PASS")
    print("Complete neural workflow reproduction: PASS")
    print("All neural snapshot regression checks passed.")


if __name__ == "__main__":
    main()
