# Part B - Stage 3: Neural Network Challenger

## B17 - Architecture and Parameter Verification

The neural network uses the same fitted Stage 2 feature engineering and preprocessing without refitting. The dense float32 training array has 9568 rows and 30 columns.

Environment: Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.5; CPU; seed 42.

| Layer | Configuration | Trainable parameters |
|---|---|---:|
| Linear 1 | 30 x 64 + 64 | 1984 |
| BatchNorm 1 | 2 x 64, before ReLU | 128 |
| Linear 2 | 64 x 32 + 32 | 2080 |
| BatchNorm 2 | 2 x 32, before ReLU | 64 |
| Linear 3 | 32 x 1 + 1, raw logit | 33 |
| Formula total | Sum of all rows | 4289 |
| PyTorch total | sum(p.numel() for p in model.parameters()) | 4289 |

CancelMLP subclasses nn.Module. All linear layers use He (Kaiming normal) initialization with zero biases. BatchNorm running statistics are buffers, not trainable parameters. The output has no BatchNorm or ReLU.

| Verification | Result |
|---|---|
| Architecture verification | PASS |
| Parameter count equality assertion | PASS |
| Input batch shape | (256, 30) |
| Output logits shape | (256, 1) |
| Forward pass | PASS |
| Evaluation without gradients | PASS |
| Backward pass without optimizer update | PASS |

## B18 - Weighted Binary Cross-Entropy and Adam

| Configuration | Actual value |
|---|---:|
| Negative inner-training labels | 7153 |
| Positive inner-training labels | 501 |
| Positive class weight (negative / positive) | 14.27744510978044 |
| Loss | BCEWithLogitsLoss |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Manual weighted BCE | 5.294759002001817 |
| PyTorch weighted BCE | 5.2947587966918945 |

The loss combines sigmoid and BCE; no extra sigmoid is applied before it. The positive weight increases the penalty on cancelled orders, and uses only inner-training labels. Manual and PyTorch loss agree within relative tolerance 1e-6. Optimizer parameter coverage and class weighting checks passed.

## B19 - Mini-Batch Training and Validation

| Subset | Rows | Negative | Positive |
|---|---:|---:|---:|
| Original training | 9568 | 8942 | 626 |
| Inner training | 7654 | 7153 | 501 |
| Validation | 1914 | 1789 | 125 |

Stratified 80/20 split, seed 42, disjoint indices covering the original training set. DataLoader batch size 256; training shuffle on with seeded generator, validation shuffle off; workers 0, no dropped batches. Training batches: 30; validation batches: 8. CPU threads: 2.

Each batch clears gradients, performs the forward pass, calculates weighted BCE, backpropagates and updates the optimizer. Evaluation uses model.eval() and torch.no_grad(); all parameters and buffers remain unchanged. Epoch loss is sample-weighted and PR-AUC is average precision on sigmoid scores.

| One-epoch verification | Actual result |
|---|---:|
| Training loss | 1.3281522112102024 |
| Validation loss | 1.1985012790501555 |
| Validation PR-AUC | 0.1259394545671333 |
| Total verification runtime (seconds) | 4.784723599999779 |
| Validation positive prevalence | 0.065308255 |

The preliminary AP is above the no-skill baseline. This one-epoch smoke run is not the final model. Runtime includes preparation and verification and varies across executions.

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

## B20 - Scheduler, Early Stopping and Checkpoint

### Training configuration

| Component | Configuration |
|---|---|
| Scheduler | ReduceLROnPlateau |
| Monitor | Validation PR-AUC (average precision) |
| Scheduler mode | max |
| Initial learning rate | 0.001 |
| Scheduler factor | 0.5 |
| Scheduler patience | 2 |
| Improvement threshold | 0.0 (absolute) |
| Early stopping patience | 8 |
| Maximum epochs | 60 |
| Random seed | 42 |
| Device | CPU |

The scheduler reduces the learning rate when validation average precision plateaus. Early stopping monitors the same metric.

Best weights are selected by strictly higher validation average precision. The earliest epoch is retained when scores are tied.

### Actual epoch history

| Epoch | Train loss | Validation loss | Validation PR-AUC | LR used | Next LR | No improvement count | New best |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1.328152211 | 1.198501279 | 0.125939455 | 0.001 | 0.001 | 0 | Yes |
| 2 | 1.174708348 | 1.120378132 | 0.201080455 | 0.001 | 0.001 | 0 | Yes |
| 3 | 1.106753290 | 1.092971360 | 0.222713006 | 0.001 | 0.001 | 0 | Yes |
| 4 | 1.068153124 | 1.068086220 | 0.238449998 | 0.001 | 0.001 | 0 | Yes |
| 5 | 1.033946767 | 1.058049744 | 0.252374687 | 0.001 | 0.001 | 0 | Yes |
| 6 | 1.011605524 | 1.042781044 | 0.267945992 | 0.001 | 0.001 | 0 | Yes |
| 7 | 0.992530201 | 1.039016344 | 0.271386428 | 0.001 | 0.001 | 0 | Yes |
| 8 | 0.970901314 | 1.042268704 | 0.268130868 | 0.001 | 0.001 | 1 | No |
| 9 | 0.952450997 | 1.044492107 | 0.267927307 | 0.001 | 0.001 | 2 | No |
| 10 | 0.938225901 | 1.047914321 | 0.267604570 | 0.001 | 0.0005 | 3 | No |
| 11 | 0.930519384 | 1.045572133 | 0.267743585 | 0.0005 | 0.0005 | 4 | No |
| 12 | 0.918510375 | 1.054335848 | 0.264859943 | 0.0005 | 0.0005 | 5 | No |
| 13 | 0.908874794 | 1.051349169 | 0.262059904 | 0.0005 | 0.00025 | 6 | No |
| 14 | 0.901439266 | 1.053029271 | 0.267076444 | 0.00025 | 0.00025 | 7 | No |
| 15 | 0.898874712 | 1.053583630 | 0.267329662 | 0.00025 | 0.00025 | 8 | No |

LR used is the learning rate before the epoch. Next LR is the value after the scheduler step. Both are read from optimizer.param_groups[0]['lr'].

### Training and stopping results

| Metric | Actual result |
|---|---|
| Epochs completed | 15 |
| Best epoch | 7 |
| Best validation PR-AUC | 0.271386428080 |
| Stop reason | Early stopping patience reached |
| Learning rate reductions | 2 |

### Best model checkpoint verification

| Verification | Actual result |
|---|---|
| Best epoch selection | PASS |
| Stopping rule verification | PASS |
| Best model restoration | PASS |
| Checkpoint path | models/cancel_mlp.pt |
| Model size (bytes) | 23797 |
| Maximum reload logit difference | 0 |
| Absolute logit tolerance | 1e-6 |
| Relative tolerance | 0 |
| Checkpoint reload assertion | PASS |
| Model size verification | PASS |

The best full state_dict includes trainable parameters and batch-normalisation buffers. It was restored before saving and reloaded into a freshly constructed CancelMLP.

The held-out test dataset was not used for training, scheduler decisions, early stopping or best-epoch selection.

## B21 - Final Model Comparison and Serving Recommendation

### Validation-only neural threshold selection

The best neural checkpoint from B20 was evaluated on the 1914 validation orders. All 91 thresholds from 0.05 to 0.95, in steps of 0.01, were evaluated.

The decision rule is score > threshold. The cost is (120 * FN + 15 * FP) / N * 1000 in INR per 1,000 orders. Equal-cost ties are resolved by choosing the lower threshold.

| Component | Actual result |
|---|---:|
| Selected neural threshold | 0.64 |
| Validation TN | 1564 |
| Validation FP | 225 |
| Validation FN | 58 |
| Validation TP | 67 |
| Validation precision | 0.229452055 |
| Validation recall | 0.536000000 |
| Selected validation cost per 1000 | 5399.686520376 |
| Validation cost at 0.50 | 6449.843260188 |
| Validation cost reduction (%) | 16.281896 |

### Ten lowest-cost validation thresholds

| Threshold | TN | FP | FN | TP | Precision | Recall | Cost per 1000 (INR) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.64 | 1564 | 225 | 58 | 67 | 0.229452055 | 0.536000000 | 5399.686520376 |
| 0.69 | 1631 | 158 | 67 | 58 | 0.268518519 | 0.464000000 | 5438.871473354 |
| 0.63 | 1542 | 247 | 56 | 69 | 0.218354430 | 0.552000000 | 5446.708463950 |
| 0.68 | 1620 | 169 | 66 | 59 | 0.258771930 | 0.472000000 | 5462.382445141 |
| 0.67 | 1608 | 181 | 65 | 60 | 0.248962656 | 0.480000000 | 5493.730407524 |
| 0.66 | 1589 | 200 | 63 | 62 | 0.236641221 | 0.496000000 | 5517.241379310 |
| 0.62 | 1521 | 268 | 55 | 70 | 0.207100592 | 0.560000000 | 5548.589341693 |
| 0.65 | 1575 | 214 | 62 | 63 | 0.227436823 | 0.504000000 | 5564.263322884 |
| 0.70 | 1652 | 137 | 72 | 53 | 0.278947368 | 0.424000000 | 5587.774294671 |
| 0.60 | 1491 | 298 | 52 | 73 | 0.196765499 | 0.584000000 | 5595.611285266 |

### Final held-out test comparison

Both saved models use the same 2392 test orders, including 157 cancellations, and the same fitted Stage 2 preprocessing.

The logistic regression threshold was selected from training out-of-fold predictions in Stage 2. The neural threshold was selected on validation predictions. Both were fixed before test evaluation.

| Model | Threshold | PR-AUC | Recall | Precision | Cost per 1000 (INR) |
|---|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.10 | 0.337409437 | 0.605095541 | 0.219399538 | 5229.933110368 |
| Neural Network | 0.64 | 0.284494128 | 0.560509554 | 0.213075061 | 5499.581939799 |

### Test confusion matrix and total cost

| Model | TN | FP | FN | TP | Total cost (INR) |
|---|---:|---:|---:|---:|---:|
| Default Logistic Regression | 1897 | 338 | 62 | 95 | 12510 |
| Neural Network | 1910 | 325 | 69 | 88 | 13155 |

### Serving recommendation

I recommend serving the Stage 2 logistic regression at its locked cost-selected threshold. Test PR-AUC is 0.337409 for logistic regression and 0.284494 for the neural network; recall is 0.605096 versus 0.560510, and precision is 0.219400 versus 0.213075. Logistic regression is easier to interpret through its coefficients. Logistic regression has an estimated cost advantage of INR 269.65 per 1,000 orders. The recommendation prioritises simulated operating cost, with the accuracy trade-offs shown above; it is not a production guarantee. Retain both models for documentation and monitoring.

Recommendation word count: 84.

### Verification and limitations

| Verification | Result |
|---|---|
| Validation-only threshold selection | PASS |
| Independent threshold cost calculation | PASS |
| Threshold selection before test access | PASS |
| Same test orders for both models | PASS |
| Same fitted preprocessing | PASS |
| Stage 2 saved pipeline evaluation | PASS |
| Independent metric verification | PASS |
| Independent business cost verification | PASS |

PR-AUC is reported as average precision. Class-weighted neural scores are not assumed to be calibrated cancellation probabilities.

Business costs are estimated using the assignment's specified costs, not measured production savings. The test results were not used to retrain models or change their thresholds.
Only load trusted serialized model artifacts after verifying provenance and checksum.

<!-- BEGIN STUDENT PERSONAL ANALYSIS -->
## Student Personal Analysis

**Original student observation (Roman Hindi):**

Main Zomato ke liye Logistic Regression model select karunga kyunki iska PR-AUC score zyada hai, estimated cost kam hai aur Neural Network ke comparison mein iske results ko samajhna aur explain karna bhi aasaan hai.

**English translation (AI-assisted language editing):**

I would select Logistic Regression for Zomato because it achieves a higher PR-AUC score, has a lower estimated operational cost, and is easier to understand and explain than the Neural Network.

<!-- END STUDENT PERSONAL ANALYSIS -->
