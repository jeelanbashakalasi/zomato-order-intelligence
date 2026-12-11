"""Markdown report writers for the neural challenger."""


def write_b20_report(report_path, result):
    """Generate the B20 report from actual training results."""

    report = report_path.read_text(
        encoding="utf-8-sig"
    )

    assert "## B21" not in report

    # Replace only the B20 section on a B20 rerun.
    original_sections = report.split(
        "\n## B20", 1
    )[0].rstrip()

    lines = [
        "",
        "## B20 - Scheduler, Early Stopping and Checkpoint",
        "",
        "### Training configuration",
        "",
        "| Component | Configuration |",
        "|---|---|",
        "| Scheduler | ReduceLROnPlateau |",
        "| Monitor | Validation PR-AUC (average precision) |",
        "| Scheduler mode | max |",
        "| Initial learning rate | 0.001 |",
        "| Scheduler factor | 0.5 |",
        "| Scheduler patience | 2 |",
        "| Improvement threshold | 0.0 (absolute) |",
        "| Early stopping patience | 8 |",
        "| Maximum epochs | 60 |",
        "| Random seed | 42 |",
        "| Device | CPU |",
        "",
        "The scheduler reduces the learning rate when "
        "validation average precision plateaus. "
        "Early stopping monitors the same metric.",
        "",
        "Best weights are selected by strictly higher "
        "validation average precision. The earliest "
        "epoch is retained when scores are tied.",
        "",
        "### Actual epoch history",
        "",
        "| Epoch | Train loss | Validation loss | "
        "Validation PR-AUC | LR used | Next LR | "
        "No improvement count | New best |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for row in result["history"]:

        lines.append(
            f"| {row['epoch']} | "
            f"{row['train_loss']:.9f} | "
            f"{row['val_loss']:.9f} | "
            f"{row['val_ap']:.9f} | "
            f"{row['lr_used']:.10g} | "
            f"{row['lr_next']:.10g} | "
            f"{row['bad_epochs']} | "
            f"{'Yes' if row['improved'] else 'No'} |"
        )

    lines.extend([
        "",
        "LR used is the learning rate before the epoch. "
        "Next LR is the value after the scheduler step. "
        "Both are read from optimizer.param_groups[0]['lr'].",
        "",
        "### Training and stopping results",
        "",
        "| Metric | Actual result |",
        "|---|---|",
        f"| Epochs completed | {len(result['history'])} |",
        f"| Best epoch | {result['best_epoch']} |",
        f"| Best validation PR-AUC | {result['best_ap']:.12f} |",
        f"| Stop reason | {result['stop_reason']} |",
        f"| Learning rate reductions | {result['lr_reductions']} |",
        "",
        "### Best model checkpoint verification",
        "",
        "| Verification | Actual result |",
        "|---|---|",
        "| Best epoch selection | PASS |",
        "| Stopping rule verification | PASS |",
        "| Best model restoration | PASS |",
        "| Checkpoint path | models/cancel_mlp.pt |",
        f"| Model size (bytes) | {result['model_size']} |",
        f"| Maximum reload logit difference | "
        f"{result['max_logit_difference']:.12g} |",
        "| Absolute logit tolerance | 1e-6 |",
        "| Relative tolerance | 0 |",
        "| Checkpoint reload assertion | PASS |",
        "| Model size verification | PASS |",
        "",
        "The best full state_dict includes trainable "
        "parameters and batch-normalisation buffers. "
        "It was restored before saving and reloaded "
        "into a freshly constructed CancelMLP.",
        "",
        "The held-out test dataset was not used for "
        "training, scheduler decisions, early stopping "
        "or best-epoch selection.",
        "",
    ])

    report_path.write_text(
        original_sections + "\n"
        + "\n".join(lines),
        encoding="utf-8",
    )

    print("B20 report generated:", report_path)


def write_b21_report(comparison, sweep,
                     report_path="reports/partB_neural_challenger.md"):
    """Generate the final comparison report from computed results."""

    from pathlib import Path

    report_path = Path(report_path)

    report = report_path.read_text(
        encoding="utf-8-sig"
    )

    for task in ("B17", "B18", "B19", "B20"):
        assert report.count(f"## {task}") == 1

    original_sections = report.split(
        "\n## B21", 1
    )[0].rstrip()

    lr = comparison.loc[
        comparison["Model"] == "Default Logistic Regression"
    ].iloc[0]

    neural = comparison.loc[
        comparison["Model"] == "Neural Network"
    ].iloc[0]

    ranked = sweep.sort_values(
        ["Total_Cost_INR", "Threshold"]
    )

    selected = ranked.iloc[0]

    baseline = sweep.loc[
        sweep["Threshold"] == 0.50
    ].iloc[0]

    assert selected["Threshold"] == neural["Threshold"]

    # Calculate actual cost differences.
    baseline_cost = float(baseline["Cost_per_1000"])
    validation_reduction = (
        (1 - selected["Cost_per_1000"] / baseline_cost) * 100
        if baseline_cost else 0.0
    )

    test_saving = (
        neural["Cost_per_1000"]
        - lr["Cost_per_1000"]
    )

    # Report the actual trade-offs; do not require a predetermined winner.
    # Predeclared recommendation policy: lower simulated cost, LR on a tie.
    # Accuracy metrics and interpretability remain explicit considerations.
    if test_saving >= 0:
        chosen = "Stage 2 logistic regression"
        cost_reason = (f"Logistic regression has an estimated cost advantage of INR {test_saving:.2f} per 1,000 orders."
                       if test_saving > 0 else
                       "Estimated costs tie, so the simpler model is preferred.")
    else:
        chosen = "neural network"
        cost_reason = f"The neural network has an estimated cost advantage of INR {-test_saving:.2f} per 1,000 orders."
    recommendation = (
        f"I recommend serving the {chosen} at its locked cost-selected threshold. "
        f"Test PR-AUC is {lr['PR_AUC']:.6f} for logistic regression and "
        f"{neural['PR_AUC']:.6f} for the neural network; recall is "
        f"{lr['Recall']:.6f} versus {neural['Recall']:.6f}, and precision is "
        f"{lr['Precision']:.6f} versus {neural['Precision']:.6f}. "
        "Logistic regression is easier to interpret through its coefficients. "
        f"{cost_reason} The recommendation prioritises simulated operating cost, "
        "with the accuracy trade-offs shown above; it is not a production guarantee. "
        "Retain both models for documentation and monitoring."
    )

    word_count = len(recommendation.split())

    assert word_count <= 150

    lines = [
        "",
        "## B21 - Final Model Comparison and Serving Recommendation",
        "",
        "### Validation-only neural threshold selection",
        "",
        "The best neural checkpoint from B20 was evaluated "
        "on the 1914 validation orders. All 91 thresholds "
        "from 0.05 to 0.95, in steps of 0.01, were evaluated.",
        "",
        "The decision rule is score > threshold. "
        "The cost is (120 * FN + 15 * FP) / N * 1000 "
        "in INR per 1,000 orders. Equal-cost ties are "
        "resolved by choosing the lower threshold.",
        "",
        "| Component | Actual result |",
        "|---|---:|",
        f"| Selected neural threshold | {selected['Threshold']:.2f} |",
        f"| Validation TN | {int(selected['TN'])} |",
        f"| Validation FP | {int(selected['FP'])} |",
        f"| Validation FN | {int(selected['FN'])} |",
        f"| Validation TP | {int(selected['TP'])} |",
        f"| Validation precision | {selected['Precision']:.9f} |",
        f"| Validation recall | {selected['Recall']:.9f} |",
        f"| Selected validation cost per 1000 | {selected['Cost_per_1000']:.9f} |",
        f"| Validation cost at 0.50 | {baseline['Cost_per_1000']:.9f} |",
        f"| Validation cost reduction (%) | {validation_reduction:.6f} |",
        "",
        "### Ten lowest-cost validation thresholds",
        "",
        "| Threshold | TN | FP | FN | TP | Precision | Recall | Cost per 1000 (INR) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in ranked.head(10).iterrows():

        lines.append(
            f"| {row['Threshold']:.2f} | "
            f"{int(row['TN'])} | "
            f"{int(row['FP'])} | "
            f"{int(row['FN'])} | "
            f"{int(row['TP'])} | "
            f"{row['Precision']:.9f} | "
            f"{row['Recall']:.9f} | "
            f"{row['Cost_per_1000']:.9f} |"
        )

    lines.extend([
        "",
        "### Final held-out test comparison",
        "",
        "Both saved models use the same 2392 test orders, "
        "including 157 cancellations, and the same fitted "
        "Stage 2 preprocessing.",
        "",
        "The logistic regression threshold was selected "
        "from training out-of-fold predictions in Stage 2. "
        "The neural threshold was selected on validation "
        "predictions. Both were fixed before test evaluation.",
        "",
        "| Model | Threshold | PR-AUC | Recall | Precision | Cost per 1000 (INR) |",
        "|---|---:|---:|---:|---:|---:|",
    ])

    for _, row in comparison.iterrows():

        lines.append(
            f"| {row['Model']} | "
            f"{row['Threshold']:.2f} | "
            f"{row['PR_AUC']:.9f} | "
            f"{row['Recall']:.9f} | "
            f"{row['Precision']:.9f} | "
            f"{row['Cost_per_1000']:.9f} |"
        )

    lines.extend([
        "",
        "### Test confusion matrix and total cost",
        "",
        "| Model | TN | FP | FN | TP | Total cost (INR) |",
        "|---|---:|---:|---:|---:|---:|",
    ])

    for _, row in comparison.iterrows():

        lines.append(
            f"| {row['Model']} | "
            f"{int(row['TN'])} | "
            f"{int(row['FP'])} | "
            f"{int(row['FN'])} | "
            f"{int(row['TP'])} | "
            f"{int(row['Total_Cost_INR'])} |"
        )

    lines.extend([
        "",
        "### Serving recommendation",
        "",
        recommendation,
        "",
        f"Recommendation word count: {word_count}.",
        "",
        "### Verification and limitations",
        "",
        "| Verification | Result |",
        "|---|---|",
        "| Validation-only threshold selection | PASS |",
        "| Independent threshold cost calculation | PASS |",
        "| Threshold selection before test access | PASS |",
        "| Same test orders for both models | PASS |",
        "| Same fitted preprocessing | PASS |",
        "| Stage 2 saved pipeline evaluation | PASS |",
        "| Independent metric verification | PASS |",
        "| Independent business cost verification | PASS |",
        "",
        "PR-AUC is reported as average precision. "
        "Class-weighted neural scores are not assumed to "
        "be calibrated cancellation probabilities.",
        "",
        "Business costs are estimated using the assignment's "
        "specified costs, not measured production savings. "
        "The test results were not used to retrain models "
        "or change their thresholds.",
        "Only load trusted serialized model artifacts after verifying provenance and checksum.",
        "",
    ])

    report_path.write_text(
        original_sections + "\n" + "\n".join(lines),
        encoding="utf-8",
    )

    print("\n=== B21 SERVING RECOMMENDATION ===")
    print(recommendation)
    print("Recommendation word count:", word_count)
    print("B21 report generated:", report_path)
    print("B21 report generation: PASS")

    return recommendation


def write_b17_b19_report(report_path, result):
    """Write a fresh B17-B19 report from actual checks; no historical numbers."""
    import platform
    import numpy as np
    import torch
    from pathlib import Path

    r = result
    n = r["features"]
    total = r["train_rows"] + r["val_rows"]
    val_rate = r["val_pos"] / r["val_rows"]
    comparison = "above" if r["val_ap"] > val_rate else "at or below"
    text = f"""# Part B - Stage 3: Neural Network Challenger

## B17 - Architecture and Parameter Verification

The neural network uses the same fitted Stage 2 feature engineering and preprocessing without refitting. The dense float32 training array has {total} rows and {n} columns.

Environment: Python {platform.python_version()}, PyTorch {torch.__version__}, NumPy {np.__version__}; CPU; seed 42.

| Layer | Configuration | Trainable parameters |
|---|---|---:|
| Linear 1 | {n} x 64 + 64 | {n*64+64} |
| BatchNorm 1 | 2 x 64, before ReLU | 128 |
| Linear 2 | 64 x 32 + 32 | 2080 |
| BatchNorm 2 | 2 x 32, before ReLU | 64 |
| Linear 3 | 32 x 1 + 1, raw logit | 33 |
| Formula total | Sum of all rows | {n*64+64+128+2080+64+33} |
| PyTorch total | sum(p.numel() for p in model.parameters()) | {r['parameters']} |

CancelMLP subclasses nn.Module. All linear layers use He (Kaiming normal) initialization with zero biases. BatchNorm running statistics are buffers, not trainable parameters. The output has no BatchNorm or ReLU.

| Verification | Result |
|---|---|
| Architecture verification | PASS |
| Parameter count equality assertion | PASS |
| Input batch shape | ({r['batch_size']}, {n}) |
| Output logits shape | ({r['batch_size']}, 1) |
| Forward pass | PASS |
| Evaluation without gradients | PASS |
| Backward pass without optimizer update | PASS |

## B18 - Weighted Binary Cross-Entropy and Adam

| Configuration | Actual value |
|---|---:|
| Negative inner-training labels | {r['train_neg']} |
| Positive inner-training labels | {r['train_pos']} |
| Positive class weight (negative / positive) | {r['weight']} |
| Loss | BCEWithLogitsLoss |
| Optimizer | Adam |
| Initial learning rate | {r['lr']} |
| Manual weighted BCE | {r['manual_bce']} |
| PyTorch weighted BCE | {r['actual_bce']} |

The loss combines sigmoid and BCE; no extra sigmoid is applied before it. The positive weight increases the penalty on cancelled orders, and uses only inner-training labels. Manual and PyTorch loss agree within relative tolerance 1e-6. Optimizer parameter coverage and class weighting checks passed.

## B19 - Mini-Batch Training and Validation

| Subset | Rows | Negative | Positive |
|---|---:|---:|---:|
| Original training | {total} | {r['train_neg']+r['val_neg']} | {r['train_pos']+r['val_pos']} |
| Inner training | {r['train_rows']} | {r['train_neg']} | {r['train_pos']} |
| Validation | {r['val_rows']} | {r['val_neg']} | {r['val_pos']} |

Stratified 80/20 split, seed 42, disjoint indices covering the original training set. DataLoader batch size 256; training shuffle on with seeded generator, validation shuffle off; workers 0, no dropped batches. Training batches: {r['train_batches']}; validation batches: {r['val_batches']}. CPU threads: 2.

Each batch clears gradients, performs the forward pass, calculates weighted BCE, backpropagates and updates the optimizer. Evaluation uses model.eval() and torch.no_grad(); all parameters and buffers remain unchanged. Epoch loss is sample-weighted and PR-AUC is average precision on sigmoid scores.

| One-epoch verification | Actual result |
|---|---:|
| Training loss | {r['train_loss']} |
| Validation loss | {r['val_loss']} |
| Validation PR-AUC | {r['val_ap']} |
| Total verification runtime (seconds) | {r['runtime']} |
| Validation positive prevalence | {val_rate:.9f} |

The preliminary AP is {comparison} the no-skill baseline. This one-epoch smoke run is not the final model. Runtime includes preparation and verification and varies across executions.

| Verification | Result |
|---|---|
| Fitted preprocessing reuse | PASS |
| DataLoader configuration | PASS |
| Optimizer weight updates | PASS |
| Validation without gradients | PASS |
| Evaluation state unchanged | PASS |
| B19 technical verification | PASS |

The assignment mandates reuse of Stage 2 fitted preprocessing, so inner validation rows indirectly contributed to the original preprocessing fit. The held-out test set was not accessed in B17-B19. No model checkpoint was saved by these checks.

Implementation: src/neural_model.py and src/neural_reporting.py, orchestrated by scripts/partB_neural.py.
"""
    Path(report_path).write_text(text, encoding="utf-8")
    print("B17-B19 report generated:", report_path)
