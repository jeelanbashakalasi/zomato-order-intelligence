"""Part B Stage 3: Neural-network cancellation challenger."""

import torch
from pathlib import Path

VERIFIED_NEURAL_SHA256 = "8faf86a36b5f124b239b9f0ffedf4e4304923c30ef7c430ab1359dcce6e5fbc8"
from src.neural_model import (
    CancelMLP,
    RANDOM_STATE,
    STAGE2_SHA256,
    verify_b17_b19,
    verify_parameter_count,
    build_training_components,
    prepare_training_data,
    train_one_epoch,
    evaluate_model,
)
from src.neural_reporting import (
    write_b17_b19_report, write_b20_report, write_b21_report,
)


def run_b20(pipeline_sha256=STAGE2_SHA256,
            report_path=Path("reports/partB_neural_challenger.md"),
            model_path=Path("models/cancel_mlp.pt")):
    """Train, restore, save and verify the best neural model."""

    import math
    from pathlib import Path

    report_path = Path(report_path)
    model_path = Path(model_path)

    report = report_path.read_text(
        encoding="utf-8-sig"
    )

    # Preserve previously verified report sections.
    for task in ("B17", "B18", "B19"):
        assert report.count(f"## {task}") == 1

    assert "## B21" not in report, (
        "B21 already exists. Review before retraining."
    )

    torch.manual_seed(RANDOM_STATE)
    torch.set_num_threads(2)

    max_epochs = 60
    early_stopping_patience = 8

    train_loader, val_loader, y_train, input_features = (
        prepare_training_data(pipeline_sha256)
    )

    model = CancelMLP(input_features)

    parameter_count = verify_parameter_count(
        model, input_features
    )

    criterion, optimizer, positive_weight = (
        build_training_components(model, y_train)
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        threshold=0.0,
        threshold_mode="abs",
    )

    best_ap = float("-inf")
    best_epoch = 0
    best_state = None
    best_logits = None

    bad_epochs = 0
    history = []

    stop_reason = "Maximum epoch limit reached"

    print("\n=== B20 FULL TRAINING ===")

    for epoch in range(1, max_epochs + 1):

        # Learning rate actually used during this epoch.
        lr_used = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        validation = evaluate_model(
            model,
            val_loader,
            criterion,
        )

        val_loss = validation["loss"]
        val_ap = validation["pr_auc"]

        assert math.isfinite(train_loss)
        assert math.isfinite(val_loss)
        assert 0 <= val_ap <= 1

        improved = val_ap > best_ap

        if improved:

            best_ap = val_ap
            best_epoch = epoch

            # Copy parameters and BatchNorm buffers.
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

            best_logits = (
                validation["logits"].detach().clone()
            )

            bad_epochs = 0

        else:
            bad_epochs += 1

        scheduler.step(val_ap)

        lr_next = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_ap": val_ap,
            "lr_used": lr_used,
            "lr_next": lr_next,
            "bad_epochs": bad_epochs,
            "improved": improved,
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Train loss: {train_loss:.9f} | "
            f"Val loss: {val_loss:.9f} | "
            f"Val PR-AUC: {val_ap:.9f} | "
            f"LR: {lr_used:.8g} | "
            f"Next LR: {lr_next:.8g} | "
            f"No improvement: {bad_epochs}"
        )

        if lr_next < lr_used:
            print(
                f"Learning rate reduced: "
                f"{lr_used:.8g} -> {lr_next:.8g}"
            )

        if bad_epochs >= early_stopping_patience:

            stop_reason = "Early stopping patience reached"

            print(
                f"Early stopping triggered at epoch {epoch}"
            )

            break

    assert best_state is not None
    assert best_logits is not None
    assert 1 <= len(history) <= max_epochs

    # Independently check the selected best epoch.
    expected_best = max(
        history,
        key=lambda row: row["val_ap"],
    )

    assert best_epoch == expected_best["epoch"]
    assert best_ap == expected_best["val_ap"]

    if stop_reason == "Early stopping patience reached":

        assert history[-1]["bad_epochs"] == 8
        assert len(history) - best_epoch == 8

    else:
        assert len(history) == 60

    print("\nBest epoch selection: PASS")
    print("Stopping rule verification: PASS")

    # Restore the best model, not the final epoch model.
    model.load_state_dict(best_state)
    model.eval()

    restored = evaluate_model(
        model, val_loader, criterion
    )

    assert torch.allclose(
        best_logits,
        restored["logits"],
        atol=1e-6,
        rtol=0,
    )

    assert math.isclose(
        best_ap,
        restored["pr_auc"],
        rel_tol=0,
        abs_tol=1e-12,
    )

    print("Best model restoration: PASS")

    # Official model artifact.
    torch.save(model.state_dict(), model_path)

    # Reload into a newly constructed network.
    reloaded_model = CancelMLP(input_features)

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    reloaded_model.load_state_dict(
        state_dict,
        strict=True,
    )

    reloaded_model.eval()

    reloaded = evaluate_model(
        reloaded_model,
        val_loader,
        criterion,
    )

    assert torch.equal(
        restored["targets"],
        reloaded["targets"],
    )

    max_logit_difference = (
        restored["logits"] - reloaded["logits"]
    ).abs().max().item()

    assert torch.allclose(
        best_logits,
        reloaded["logits"],
        atol=1e-6,
        rtol=0,
    )

    assert max_logit_difference <= 1e-6

    model_size = model_path.stat().st_size

    assert 0 < model_size < 25_000_000

    lr_reductions = sum(
        row["lr_next"] < row["lr_used"]
        for row in history
    )

    result = {
        "history": history,
        "best_epoch": best_epoch,
        "best_ap": best_ap,
        "stop_reason": stop_reason,
        "lr_reductions": lr_reductions,
        "max_logit_difference": max_logit_difference,
        "model_size": model_size,
    }

    print("\n=== B20 RESULTS ===")
    print("Epochs completed:", len(history))
    print("Best epoch:", best_epoch)
    print("Best validation PR-AUC:", best_ap)
    print("Stop reason:", stop_reason)
    print("Learning rate reductions:", lr_reductions)
    print("Maximum reload logit difference:", max_logit_difference)
    print("Model size (bytes):", model_size)
    print("Checkpoint reload assertion: PASS")
    print("Model size verification: PASS")

    write_b20_report(report_path, result)

    print("B20 technical verification: PASS")

    return result


def select_b21_threshold(pipeline_sha256=STAGE2_SHA256,
                         neural_path=Path("models/cancel_mlp.pt"),
                         neural_sha256=VERIFIED_NEURAL_SHA256):
    """Select the neural threshold using validation predictions only."""
    import hashlib
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from scripts.partB_cancel import calculate_cancel_cost

    torch.manual_seed(RANDOM_STATE)
    torch.set_num_threads(2)

    threshold_data = json.loads(
        Path("models/cancel_threshold.json").read_text(
            encoding="utf-8-sig"
        )
    )
    lr_threshold = float(threshold_data["threshold"])
    assert 0.05 <= lr_threshold <= 0.95
    assert abs(lr_threshold * 100 - round(lr_threshold * 100)) < 1e-9
    neural_path = Path(neural_path)
    assert hashlib.sha256(neural_path.read_bytes()).hexdigest() == neural_sha256

    _, val_loader, y_train, input_features = (
        prepare_training_data(pipeline_sha256)
    )

    model = CancelMLP(input_features)

    model.load_state_dict(
        torch.load(
            neural_path,
            map_location="cpu",
            weights_only=True,
        ),
        strict=True,
    )

    criterion, _, _ = build_training_components(
        model, y_train
    )

    validation = evaluate_model(
        model, val_loader, criterion
    )

    y = validation["targets"].numpy().astype(int)

    scores = validation["probabilities"].numpy().astype(
        np.float64
    )

    assert len(y) == 1914
    assert int(y.sum()) == 125

    thresholds = [i / 100 for i in range(5, 96)]

    sweep = pd.DataFrame([
        calculate_cancel_cost(y, scores, threshold)
        for threshold in thresholds
    ])

    assert len(sweep) == 91

    # Independently verify every threshold's business cost.
    flags = scores[:, None] > np.array(thresholds)[None, :]

    fn = ((y[:, None] == 1) & ~flags).sum(axis=0)
    fp = ((y[:, None] == 0) & flags).sum(axis=0)

    manual_cost = (120 * fn + 15 * fp) / len(y) * 1000

    np.testing.assert_allclose(
        sweep["Cost_per_1000"],
        manual_cost,
        atol=1e-9,
        rtol=0,
    )

    # Lower threshold wins equal-cost ties.
    ranked = sweep.sort_values(
        ["Total_Cost_INR", "Threshold"]
    )

    best = ranked.iloc[0]

    neural_threshold = float(best["Threshold"])

    baseline = sweep.loc[
        sweep["Threshold"] == 0.50
    ].iloc[0]

    assert best["Total_Cost_INR"] == (
        sweep["Total_Cost_INR"].min()
    )

    assert best["Cost_per_1000"] <= (
        baseline["Cost_per_1000"]
    )

    print("\n=== B21 VALIDATION-ONLY THRESHOLD SELECTION ===")
    print("Validation PR-AUC:", validation["pr_auc"])
    print("Thresholds evaluated:", len(sweep))

    print(ranked.head(10).to_string(index=False))

    print("Stage 2 fixed threshold:", lr_threshold)
    print("Neural selected threshold:", neural_threshold)

    print(
        "Neural validation cost per 1000:",
        best["Cost_per_1000"]
    )

    print(
        "Neural validation cost at 0.50:",
        baseline["Cost_per_1000"]
    )

    print("Independent cost sweep verification: PASS")
    print("B21 validation-only threshold selection: PASS")

    return neural_threshold, sweep, validation["pr_auc"]


def evaluate_b21_test(expected_neural_threshold=None, *,
                      pipeline_sha256=STAGE2_SHA256,
                      neural_path=Path("models/cancel_mlp.pt"),
                      neural_sha256=VERIFIED_NEURAL_SHA256,
                      expected_validation_ap=None):
    """Compare both saved models on the same held-out test set."""

    import hashlib
    import json
    import math
    from pathlib import Path

    import joblib
    import numpy as np
    import pandas as pd

    from sklearn.metrics import (
        average_precision_score,
        precision_score,
        recall_score,
    )

    from torch.utils.data import DataLoader, TensorDataset
    from src.features import RAW_INPUT_COLUMNS
    from scripts.partB_cancel import calculate_cancel_cost

    torch.manual_seed(RANDOM_STATE)
    torch.set_num_threads(2)

    # Verify provenance-bound digests before loading serialized artifacts.
    neural_path = Path(neural_path)
    assert hashlib.sha256(neural_path.read_bytes()).hexdigest() == neural_sha256

    # Select on validation only, before opening the test file.
    neural_threshold, sweep, validation_ap = select_b21_threshold(
        pipeline_sha256, neural_path, neural_sha256
    )
    if expected_neural_threshold is not None:
        assert neural_threshold == expected_neural_threshold
    if expected_validation_ap is not None:
        assert math.isclose(validation_ap, expected_validation_ap,
                            rel_tol=0, abs_tol=1e-12)

    threshold_data = json.loads(
        Path("models/cancel_threshold.json").read_text(
            encoding="utf-8-sig"
        )
    )

    lr_threshold = float(threshold_data["threshold"])

    assert 0.05 <= lr_threshold <= 0.95
    assert abs(lr_threshold * 100 - round(lr_threshold * 100)) < 1e-9

    print("\n=== B21 LOCKED MODEL CONFIGURATION ===")
    print("Logistic Regression threshold:", lr_threshold)
    print("Neural Network threshold:", neural_threshold)
    print("Threshold selection before test access: PASS")

    # Load the trusted, already fitted Stage 2 pipeline.
    pipeline_path = Path("models/cancel_pipeline.joblib")

    assert hashlib.sha256(
        pipeline_path.read_bytes()
    ).hexdigest() == pipeline_sha256

    pipeline = joblib.load(pipeline_path)

    assert pipeline.classes_.tolist() == [0, 1]

    assert type(
        pipeline.named_steps["model"]
    ).__name__ == "LogisticRegression"

    # Load the neural model without retraining.
    input_features = len(
        pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()
    )

    assert input_features == 30

    neural_model = CancelMLP(input_features)

    neural_model.load_state_dict(
        torch.load(
            neural_path,
            map_location="cpu",
            weights_only=True,
        ),
        strict=True,
    )

    neural_model.eval()

    # All model and threshold choices are now fixed.
    # Read the original held-out test data.
    train_ids = pd.read_csv(
        "data/train.csv",
        usecols=["order_id"],
    )["order_id"]

    test = pd.read_csv("data/test.csv")

    assert len(test) == 2392
    assert test["order_id"].is_unique

    assert set(train_ids).isdisjoint(
        test["order_id"]
    )

    X_test = test[RAW_INPUT_COLUMNS]

    y_test = test["cancelled"].to_numpy(dtype=int)

    assert int((y_test == 0).sum()) == 2235
    assert int((y_test == 1).sum()) == 157

    # Stage 2 predictions.
    lr_scores = pipeline.predict_proba(
        X_test
    )[:, 1]

    # Stage 3 uses exactly the same fitted preprocessing.
    X_neural = pipeline[:-1].transform(X_test)

    if hasattr(X_neural, "toarray"):
        X_neural = X_neural.toarray()

    X_neural = np.asarray(
        X_neural,
        dtype=np.float32,
    )

    assert X_neural.shape == (2392, 30)
    assert np.isfinite(X_neural).all()

    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_neural)),
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )

    neural_batches = []

    with torch.no_grad():

        for (features,) in test_loader:

            logits = neural_model(features)

            assert not logits.requires_grad
            assert torch.isfinite(logits).all().item()

            scores = torch.sigmoid(logits)

            neural_batches.append(
                scores.reshape(-1).cpu()
            )

    neural_scores = torch.cat(
        neural_batches
    ).numpy().astype(np.float64)

    # Both models use identical test targets and order.
    model_results = []

    for name, scores, threshold in [
        ("Default Logistic Regression", lr_scores, lr_threshold),
        ("Neural Network", neural_scores, neural_threshold),
    ]:

        assert scores.shape == y_test.shape
        assert np.isfinite(scores).all()
        assert ((scores >= 0) & (scores <= 1)).all()

        metrics = calculate_cancel_cost(
            y_test, scores, threshold
        )

        flags = (scores > threshold).astype(int)

        ap = float(
            average_precision_score(y_test, scores)
        )

        # Independent metric verification.
        assert math.isclose(
            metrics["Precision"],
            precision_score(
                y_test, flags, zero_division=0
            ),
            abs_tol=1e-12,
            rel_tol=0,
        )

        assert math.isclose(
            metrics["Recall"],
            recall_score(
                y_test, flags, zero_division=0
            ),
            abs_tol=1e-12,
            rel_tol=0,
        )

        per_order_cost = np.where(
            (y_test == 1) & (flags == 0),
            120,
            np.where(
                (y_test == 0) & (flags == 1),
                15,
                0,
            ),
        )

        assert metrics["Total_Cost_INR"] == (
            int(per_order_cost.sum())
        )

        assert math.isclose(
            metrics["Cost_per_1000"],
            per_order_cost.mean() * 1000,
            abs_tol=1e-9,
            rel_tol=0,
        )

        assert 0 <= ap <= 1

        model_results.append({
            "Model": name,
            "PR_AUC": ap,
            **metrics,
        })

    comparison = pd.DataFrame(model_results)

    print("\n=== B21 FINAL HELD-OUT TEST COMPARISON ===")

    print("Test orders:", len(y_test))
    print("Test cancellations:", int(y_test.sum()))
    print("Train-test order ID isolation: PASS")
    print("Same fitted preprocessing: PASS")
    print("Same test orders for both models: PASS")
    print("Stage 2 saved pipeline evaluation: PASS")

    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.9f}",
        )
    )

    print("Independent metric verification: PASS")
    print("Independent business cost verification: PASS")
    print("B21 test comparison verification: PASS")

    return comparison, sweep


def run_full_workflow(pipeline_sha256=STAGE2_SHA256, publish=False):
    """Reproduce B17-B21 in scratch outputs; publish only after all checks pass."""
    import hashlib
    import tempfile

    # Inputs must come from the trusted Stage 2 run. A checksum alone
    # is not proof of provenance; never use an untrusted joblib artifact.
    pipeline_path = Path("models/cancel_pipeline.joblib")
    assert hashlib.sha256(pipeline_path.read_bytes()).hexdigest() == pipeline_sha256
    with tempfile.TemporaryDirectory(prefix="neural_reproduce_") as folder:
        work = Path(folder)
        report_path = work / "reports/partB_neural_challenger.md"
        model_path = work / "models/cancel_mlp.pt"
        report_path.parent.mkdir()
        model_path.parent.mkdir()
        early = verify_b17_b19(pipeline_sha256)
        write_b17_b19_report(report_path, early)
        training = run_b20(pipeline_sha256, report_path, model_path)
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        comparison, sweep = evaluate_b21_test(
            pipeline_sha256=pipeline_sha256,
            neural_path=model_path, neural_sha256=digest,
            expected_validation_ap=training["best_ap"],
        )
        recommendation = write_b21_report(comparison, sweep, report_path)
        text = report_path.read_text(encoding="utf-8")
        assert all(text.count(f"## B{i}") == 1 for i in range(17, 22))
        assert 0 < len(recommendation.split()) <= 150
        assert 0 < model_path.stat().st_size < 25_000_000
        # Keep original outputs untouched in check-only mode. In publish
        # mode restore originals if either output write fails.
        if publish:
            outputs = {Path("reports/partB_neural_challenger.md"): report_path.read_bytes(),
                       Path("models/cancel_mlp.pt"): model_path.read_bytes()}
            originals = {p: p.read_bytes() if p.exists() else None for p in outputs}
            try:
                for path, data in outputs.items():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    assert path.read_bytes() == data
            except BaseException:
                for path, data in originals.items():
                    if data is None:
                        path.unlink(missing_ok=True)
                    else:
                        path.write_bytes(data)
                raise
            print("Verified report and model published locally: PASS")
        else:
            print("Check-only mode: repository outputs unchanged")
        print("Reproduced checkpoint SHA-256:", digest)
        print("Complete B17-B21 workflow: PASS")
        return early, training, comparison, sweep


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Reproduce the neural challenger.")
    parser.add_argument("--check-only", action="store_true", help="Do not replace repository outputs.")
    parser.add_argument("--pipeline-sha256", default=STAGE2_SHA256,
                        help="Expected digest of a trusted locally generated Stage 2 pipeline.")
    args = parser.parse_args()
    run_full_workflow(args.pipeline_sha256, publish=not args.check_only)


if __name__ == "__main__":
    main()
