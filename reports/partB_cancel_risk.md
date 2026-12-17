# Part B — Stage 2: Cancellation Risk Classification

## B9 — Problem Framing and Imbalance Diagnostics

### Business Objective

The objective is to predict order cancellation risk at order time so that the operations team can proactively confirm high-risk orders and reduce wasted rider dispatch costs.

### Problem Definition

- Problem type: Binary classification.
- Target variable: `cancelled`.
- Positive class (1): Cancelled order.
- Negative class (0): Non-cancelled order.
- Primary evaluation metric: Precision-recall AUC, measured using Average Precision (AP).
- Random seed: 42.

### Dataset and Evaluation Protocol

The original stratified training and test datasets created in Part A are reused without modification.

The files `data/train.csv` and `data/test.csv` retain their missing values for pipeline-based imputation in subsequent modelling tasks.

The test set is used only for required reporting and final evaluation, never for model selection, hyperparameter tuning or threshold selection.

### Class Distribution

| Metric | Training set | Test set |
|---|---:|---:|
| Total orders | 9568 | 2392 |
| Negative class (0) | 8942 | 2235 |
| Positive class (1) | 626 | 157 |
| Cancellation rate | 6.5426% | 6.5635% |

Approximately 6.5% of orders are cancelled, indicating substantial class imbalance.

### Dummy Baseline and No-Skill PR-AUC

A scikit-learn `DummyClassifier` with `strategy="constant"` and `constant=0` is fitted on the training data. It predicts every order as non-cancelled without using order features.

| Metric | Training set | Test set |
|---|---:|---:|
| Dummy accuracy | 0.934574 | 0.934365 |
| Dummy accuracy (%) | 93.4574% | 93.4365% |
| No-skill PR-AUC (AP) | 0.065426 | 0.065635 |

The dummy accuracy equals the negative-class proportion, while no-skill Average Precision equals the positive-class proportion.

### Metric Selection

Accuracy is misleading because an always-negative classifier achieves 93.4365% test accuracy without identifying any cancelled orders, while ROC-AUC can appear favourable despite poor precision on the rare positive class because the false-positive rate is measured relative to all negatives.

Precision-recall AUC is preferred because it directly evaluates the precision-recall trade-off for cancelled orders and better reflects the ability to identify rare cancellations without generating excessive false alarms.

### Verification and Reproducibility

Run from the repository root:

`python -m scripts.partB_cancel`

The script verifies binary target labels, absence of missing target values, constant-zero dummy predictions, agreement between dummy accuracy and the negative-class proportion, and agreement between no-skill Average Precision and the positive-class proportion.

Actual verification result: `All B9 baseline assertions passed.`


---

## B10 — Leakage Audit with Evidence

### Objective

The objective is to demonstrate how features that are unavailable at order time can produce misleadingly optimistic cancellation-risk predictions.

### Intentionally Leaky Logistic Regression

A deliberately leaky logistic regression model was fitted using the original Part A training dataset.

The existing 19 approved engineered features were temporarily extended with two outcome-related features:

- `refund_issued`
- `delivery_time_min`

The model uses numerical median imputation, standard scaling and drop-first one-hot encoding, following the Stage 1 linear-family preprocessing design.

The logistic regression configuration uses the lbfgs solver, no class weighting, no oversampling, a maximum of 1000 iterations and random seed 42.

All fitted preprocessing statistics and model coefficients are learned from the training dataset only.

### Leakage Demonstration Results

| Metric | Actual result |
|---|---:|
| Training orders | 9568 |
| Test orders | 2392 |
| Engineered features including leakage | 21 |
| Processed features | 32 |
| Leaky test ROC-AUC | 0.997911 |
| Independent rank-based ROC-AUC | 0.997911 |
| Feature inclusion verification | PASS |
| Model convergence | PASS |
| Independent ROC-AUC assertion | PASS |

The ROC-AUC was independently verified using prediction ranks, with average ranks assigned to tied scores.

The two calculations agree within an absolute tolerance of 1e-12.

### Interpretation

The near-perfect test ROC-AUC of 0.997911 is misleading because the model has access to information about future order outcomes.

The `refund_issued` column records a refund outcome that is not known when the order is placed. The `delivery_time_min` column represents actual delivery duration, which is also unavailable at order time.

Neither variable is a valid input for an operational cancellation-risk model.

The leaky ROC-AUC is reported solely as evidence of the leakage demonstration. It is not used for model selection, feature selection, hyperparameter tuning or threshold selection.

No leaky model artifact was saved.

### Updated Leakage Register

| Column | Decision for subsequent models | Reason |
|---|---|---|
| order_id | Excluded | Unique order identifier; not a predictive input |
| customer_id | Excluded | Direct customer identifier; avoids identity-based memorisation |
| cancelled | Target only | Future cancellation outcome that the model must predict |
| refund_issued | Excluded | Refund outcome is unavailable at order time |
| delivery_time_min | Excluded | Actual delivery duration is unavailable at order time |
| prep_time_min | Excluded | Actual preparation duration is not known when the order is placed |
| rider_load | Included | Assumed to represent the current workload snapshot available at order time |
| restaurant_id | Transformed only | Used for restaurant lookup and training frequency encoding; raw identifier excluded |
| order_ts | Transformed only | Used for hour, peak-hour and cyclical features |
| is_value_outlier | Excluded | Uses full-training IQR statistics; excluded to avoid fold-level preprocessing leakage |
| avg_prep_min | Included | Historical restaurant preparation-time reference assumed available at order time |

The availability decisions for `prep_time_min` and `rider_load` remain consistent with the Stage 1 leakage register.

Historical restaurant average preparation time is used instead of the actual preparation duration.

The rider-load availability assumption must also be maintained in the Part E serving interface.

### Leak-Free Feature Set

All subsequent cancellation-risk models will reuse the existing approved feature engineering and preprocessing implementation in `src/features.py`.

| Feature configuration | Verified count |
|---|---:|
| Approved raw input columns | 10 |
| Numerical engineered features | 14 |
| Categorical engineered features | 5 |
| Total engineered features | 19 |
| Drop-first processed features | 30 |
| Full one-hot processed features | 35 |

The shared feature engineering implementation remains unchanged from Stage 1.

Preprocessing will be fitted inside the relevant training partition or cross-validation fold. The target-independent restaurant frequency dictionary is computed from the original training set, as permitted by the assignment.

### Permanent Leakage Verification

The following checks were executed successfully using the original training dataset:

| Verification | Actual result |
|---|---|
| Raw input leakage exclusions | PASS |
| Engineered feature exclusions | PASS |
| Feature availability decisions | PASS |
| Forbidden-column mutation isolation | PASS |
| Order-time input compatibility | PASS |
| Processed feature leakage checks | PASS |
| Original input integrity | PASS |

Total leak-free feature verification checks: 7/7 PASS.

Changing the forbidden columns in a temporary copy of the training data produced no changes in the approved engineered features or processed feature matrices.

No test data was loaded during the leak-free verification.

No classifier was trained or model artifact written during these checks.

### Reproduction Commands

Run from the repository root.

Intentionally leaky demonstration:

`python -c "from scripts.partB_cancel import run_b10; run_b10()"`

Permanent leak-free verification:

`python -m tests.partB_cancel_leakage_checks`

### Business Interpretation

A model with apparently excellent historical discrimination can be unsuitable for real-world operations if it uses information that becomes available only after an order is placed.

The subsequent cancellation-risk models will therefore use only the approved order-time feature set.

Verification date: 10 December 2026.

---

## B11 — Logistic Regression

### Objective

The objective is to establish a leak-free logistic regression baseline and investigate how inverse-frequency class weighting affects cancellation detection under substantial class imbalance.

### Experimental Configuration

Two logistic regression classifiers were fitted:

- Default: `LogisticRegression()`.
- Class-weighted: `LogisticRegression(class_weight="balanced")`.

Both models reuse the approved leak-free feature engineering and drop-first preprocessing pipeline from `src/features.py`.

All preprocessing and model fitting were performed using the original training dataset only.

| Configuration | Value |
|---|---|
| Training orders | 9568 |
| Test orders | 2392 |
| Engineered features | 19 |
| Processed features | 30 |
| Positive class | 1 (Cancelled) |
| Classification threshold | 0.5 |
| Oversampling | None |
| Default model iterations | 34 |
| Weighted model iterations | 35 |

Both classifiers converged successfully without changing the default solver or iteration limit.

### Inverse-Frequency Class Weighting

Balanced class weights are calculated using:

w(c) = N / (K * N(c))

where N is the total number of training samples, K is the number of classes and N(c) is the number of training samples belonging to class c.

| Class | Training count | Balanced weight |
|---|---:|---:|
| 0 — Not cancelled | 8942 | 0.535003 |
| 1 — Cancelled | 626 | 7.642173 |

A cancelled order receives approximately 14.28 times the weight of a non-cancelled order during training.

Class weighting changes the contribution of each class to the training loss without adding or removing training samples.

### Confusion Matrices

Rows represent actual classes and columns represent predicted classes.

#### Default Logistic Regression

| Actual / Predicted | Not cancelled (0) | Cancelled (1) |
|---|---:|---:|
| Not cancelled (0) | 2229 | 6 |
| Cancelled (1) | 144 | 13 |

TN = 2229, FP = 6, FN = 144, TP = 13.

#### Class-Weighted Logistic Regression

| Actual / Predicted | Not cancelled (0) | Cancelled (1) |
|---|---:|---:|
| Not cancelled (0) | 1656 | 579 |
| Cancelled (1) | 41 | 116 |

TN = 1656, FP = 579, FN = 41, TP = 116.

Both confusion matrices account for all 2392 test orders, including 2235 negative and 157 positive samples.

### Test Evaluation at Threshold 0.5

| Metric | Default | Class-weighted |
|---|---:|---:|
| Precision | 0.684210526 | 0.166906475 |
| Recall | 0.082802548 | 0.738853503 |
| F1 | 0.147727273 | 0.272300469 |

### Manual Metric Verification

The following formulas were implemented independently using the confusion-matrix cells:

- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 * TP / (2 * TP + FP + FN)

Zero-denominator cases are assigned a value of zero.

#### Default Model Manual Calculations

- Precision = 13 / (13 + 6) = 0.684210526
- Recall = 13 / (13 + 144) = 0.082802548
- F1 = 26 / (26 + 6 + 144) = 0.147727273

#### Class-Weighted Model Manual Calculations

- Precision = 116 / (116 + 579) = 0.166906475
- Recall = 116 / (116 + 41) = 0.738853503
- F1 = 232 / (232 + 579 + 41) = 0.272300469

| Verification | Library value | Manual value | Status |
|---|---:|---:|---|
| Default precision | 0.684210526 | 0.684210526 | PASS |
| Default recall | 0.082802548 | 0.082802548 | PASS |
| Default F1 | 0.147727273 | 0.147727273 | PASS |
| Weighted precision | 0.166906475 | 0.166906475 | PASS |
| Weighted recall | 0.738853503 | 0.738853503 | PASS |
| Weighted F1 | 0.272300469 | 0.272300469 | PASS |

All six metric comparisons passed the numerical assertion with an absolute tolerance of 1e-12.

### Class Predictions versus Predicted Probabilities

The same first five test orders are displayed for both classifiers.

#### Default Logistic Regression

| Order ID | Actual class | Predicted class | Cancellation probability |
|---|---:|---:|---:|
| 100376 | 0 | 0 | 0.019345795 |
| 105045 | 0 | 0 | 0.206257060 |
| 105272 | 0 | 0 | 0.011092385 |
| 104708 | 0 | 0 | 0.007455772 |
| 101619 | 1 | 1 | 0.529921173 |

#### Class-Weighted Logistic Regression

| Order ID | Actual class | Predicted class | Cancellation probability |
|---|---:|---:|---:|
| 100376 | 0 | 0 | 0.189399028 |
| 105045 | 0 | 1 | 0.787608769 |
| 105272 | 0 | 0 | 0.130489476 |
| 104708 | 0 | 0 | 0.096083440 |
| 101619 | 1 | 1 | 0.938831943 |

The predicted class is a discrete binary decision, whereas the predicted probability is a continuous model output.

At the default threshold, probabilities greater than 0.5 produce class 1, while probabilities at or below 0.5 produce class 0 under the binary logistic regression decision rule.

Order 105045 illustrates how class weighting can change a predicted class from 0 to 1, resulting in a false-positive cancellation alert for this order.

Order 101619 is correctly identified as cancelled by both models.

The weighted classifier's probability outputs should not automatically be interpreted as calibrated real-world cancellation probabilities.

### Business Interpretation

The default logistic regression detects only 13 of the 157 actual cancellations, giving high precision but very low recall.

Class weighting increases correctly detected cancellations from 13 to 116 and reduces missed cancellations from 144 to 41.

However, false-positive alerts increase from 6 to 579.

This demonstrates the operational trade-off between identifying more cancellation risks and generating additional unnecessary order-confirmation alerts.

Although the weighted classifier achieves higher recall and F1 at threshold 0.5, its test results are used for reporting only.

Final model selection will be based on mean training cross-validated precision-recall AUC in B12. Business-cost threshold selection will be performed separately in B14.

### Verification and Reproducibility

Run from the repository root:

`python -c "from scripts.partB_cancel import run_b11; run_b11()"`

Verified conditions:

- Both models use the approved leak-free features.
- Both models converge successfully.
- Both processed feature counts equal 30.
- Training and test order IDs do not overlap.
- All predicted probabilities are finite and within [0, 1].
- Predicted classes agree with the default threshold rule.
- Confusion matrices account for every test sample.
- Manual precision, recall and F1 equal the library values.

Actual execution result: `All B11 verification assertions passed.`

No model artifact or experiment log was written during B11.

Verification date: 10 December 2026.

---

## B12 — Resampling Inside the Validation Loop

### Objective

The objective is to compare five leak-free cancellation-risk
classification approaches under substantial class imbalance
and select the best approach using mean cross-validated
precision-recall AUC.

### Cross-Validation Protocol

The original Part A training dataset containing 9568 orders
was used exclusively for model comparison and selection.

The shared cross-validation configuration is:

- StratifiedKFold
- n_splits=5
- shuffle=True
- random_state=42
- Identical fold assignments for all five approaches
- Fresh unfitted pipeline for every model and fold
- Total cross-validation model fits: 25

Feature engineering reuses the approved leak-free implementation
in `src/features.py`.

Numerical imputation, scaling, categorical imputation and
one-hot encoding are fitted independently within each
training fold.

The restaurant frequency dictionary is computed from the
original training dataset, following the existing Stage 1
feature engineering design.

The validation folds retain their original class distribution.

The test dataset is not loaded or used for model selection.

### Classification Approaches

| Approach | Model configuration | Encoding |
|---|---|---|
| Default LR | LogisticRegression() | Drop-first |
| Weighted LR | class_weight="balanced" | Drop-first |
| SMOTE LR | SMOTE with seed 42; LogisticRegression(max_iter=1000) | Drop-first |
| Weighted RF | 100 trees, min_samples_leaf=10, class_weight="balanced", random_state=42, n_jobs=2 | Full one-hot |
| Weighted XGB | 100 estimators, scale_pos_weight=14.284345047923322, random_state=42, n_jobs=2, eval_metric="logloss" | Full one-hot |

The Random Forest and XGBoost configurations were fixed before
cross-validation and were not selected using test results.

The Random Forest minimum leaf size was chosen to control tree
growth, computational workload and potential artifact size.

The XGBoost positive-class weight is calculated using the
original training class counts:

scale_pos_weight = Number of negative samples /
Number of positive samples

scale_pos_weight = 8942 / 626 = 14.284345047923322

### SMOTE Inside the Training Pipeline

The SMOTE approach uses an `imblearn.pipeline.Pipeline` with
the following sequence:

1. Approved feature engineering.
2. Numerical and categorical preprocessing.
3. SMOTE oversampling with random_state=42.
4. Logistic Regression classifier.

SMOTE is executed only during pipeline fitting on the training
partition of each fold.

During validation prediction, the sampler is bypassed and the
original validation samples are evaluated without oversampling.

This prevents synthetic samples from contaminating validation
data.

| Fold | Original training rows | Validation rows | Synthetic minority samples added |
|---|---:|---:|---:|
| 1 | 7654 | 1914 | 6652 |
| 2 | 7654 | 1914 | 6652 |
| 3 | 7654 | 1914 | 6654 |
| 4 | 7655 | 1913 | 6653 |
| 5 | 7655 | 1913 | 6653 |

For every fold, the number of synthetic minority samples
equals the difference between the original majority and
minority class counts in that training fold.

All five SMOTE training-fold assertions passed.

A limitation of applying standard SMOTE after one-hot encoding
is that synthetic samples may contain fractional categorical
indicator values. These are used only for model training,
not as actual customer orders or validation observations.

### Cross-Validated Model Comparison

Precision, recall and F1 are calculated using each classifier's
default class prediction rule, corresponding to the default
0.5 probability threshold.

Precision-recall AUC is measured using Average Precision (AP).
ROC-AUC and AP are calculated from predicted probabilities.

Each reported mean is the arithmetic mean across the same
five validation folds.

PR-AUC standard deviation is calculated across the five
fold scores using ddof=0.

| Model | Mean Precision | Mean Recall | Mean F1 | Mean PR-AUC | Mean ROC-AUC | PR-AUC SD |
|---|---:|---:|---:|---:|---:|---:|
| Default LR | 0.499609601 | 0.047898413 | 0.086888296 | 0.263460702 | 0.779886455 | 0.034372134 |
| Weighted RF | 0.199218779 | 0.522323810 | 0.288076649 | 0.252094515 | 0.775271329 | 0.036653217 |
| SMOTE LR | 0.155788088 | 0.698158730 | 0.254661810 | 0.250147969 | 0.775498713 | 0.029964511 |
| Weighted LR | 0.153079804 | 0.686958730 | 0.250277482 | 0.249661259 | 0.777450094 | 0.029908563 |
| Weighted XGB | 0.268650846 | 0.222095238 | 0.241765820 | 0.189940099 | 0.702641221 | 0.032447295 |

All 25 model fits completed successfully.

### Best Model Selection

The official selection criterion is the highest mean
cross-validated precision-recall AUC.

| Selection metric | Actual result |
|---|---|
| Selected model | Default Logistic Regression |
| Selected model mean PR-AUC | 0.263460702 |
| Selected model fold SD | 0.034372134 |
| Runner-up | Weighted Random Forest |
| Runner-up mean PR-AUC | 0.252094515 |
| Runner-up fold SD | 0.036653217 |
| PR-AUC gap | 0.011366188 |
| Gap smaller than winner fold SD | True |
| Gap smaller than runner-up fold SD | True |

The gap is calculated using the unrounded mean scores.
A difference of one unit in the last displayed decimal
place may arise when subtracting the rounded table values.

The two leading approaches are a near-tie because the
difference between their mean PR-AUC scores is smaller
than one fold standard deviation of either approach.

This does not establish statistically significant superiority
of Default Logistic Regression over Weighted Random Forest.

Nevertheless, Default Logistic Regression is selected
according to the required highest mean PR-AUC criterion.

No test-set metrics were used for this decision.

### Business Interpretation

The default Logistic Regression achieves the highest mean
PR-AUC but has low recall at the default classification
threshold.

SMOTE Logistic Regression achieves the highest mean recall
among the five approaches, while Weighted Random Forest
achieves the highest mean F1 at the default threshold.

These differences demonstrate that performance at a fixed
classification threshold is distinct from ranking performance
across thresholds.

Class weighting and oversampling improve cancellation
detection at the default threshold in these experiments,
but they do not necessarily improve mean PR-AUC.

The selected Default Logistic Regression will be used for
business-cost threshold tuning in B14.

The separate decision tree and SHAP tasks remain required.
XGBoost will be fitted for the tree-based SHAP explanation
in B15 without replacing the selected cancellation model.

### Out-of-Fold Predictions

For each approach, the implementation generates one
out-of-fold predicted probability for every original
training order.

Each probability is generated by a pipeline fitted without
that order in its training fold.

All 9568 training orders receive exactly one out-of-fold
prediction per approach.

The `run_b12()` function returns the comparison summary
and out-of-fold probability arrays.

These arrays are not persisted by this execution command.
The selected model configuration and the same deterministic
fold assignments will be reused to reproduce the required
out-of-fold probabilities in B14.

### Verification and Reproducibility

Run from the repository root:

`python -c "from scripts.partB_cancel import run_b12; run_b12()"`

Verified conditions:

- All five approaches use the same stratified folds.
- Training and validation indices do not overlap.
- Both classes are present in each training and validation fold.
- Shared feature engineering uses the approved leak-free features.
- Fitted scaler sample counts match the training-fold sizes.
- SMOTE synthetic sample counts match the required fold balance.
- Validation prediction counts match original validation sizes.
- Predicted probabilities are finite and within [0, 1].
- Each training order receives exactly one OOF prediction.
- Each approach produces five sets of evaluation metrics.
- All five approaches are included in the final comparison.
- Model selection uses the highest mean cross-validated PR-AUC.

Actual execution result:
`All B12 verification assertions passed.`

No test dataset was loaded, model artifact saved or experiment
log modified during B12.

Verification date: 10 December 2026.

---

## B13 — Interpretable Tree and Pruning

### Objective

The objective is to demonstrate decision tree overfitting,
evaluate the effect of controlled tree growth, verify root
Gini impurity manually, and provide interpretable
cancellation-risk decision rules.

### Experimental Configuration

Two decision tree classifiers were fitted using the original
Part A training dataset and the approved leak-free feature
engineering and preprocessing pipeline from `src/features.py`.

| Parameter | Unrestricted Tree | Pruned Tree |
|---|---|---|
| Criterion | gini | gini |
| max_depth | None | 4 |
| min_samples_leaf | 1 | 20 |
| random_state | 42 | 42 |
| Class weighting | None | None |
| Oversampling | None | None |
| Encoding | Full one-hot | Full one-hot |
| Processed features | 35 | 35 |
| Training orders | 9568 | 9568 |
| Test orders | 2392 | 2392 |

The pruned tree uses pre-pruning through maximum depth
and minimum leaf size restrictions.

These parameters were fixed before test evaluation.
No test-based hyperparameter tuning was performed.

Both preprocessing pipelines and classifiers were fitted
using training data only.

### Manual Root Gini Impurity Calculation

Gini impurity measures the degree of class mixture within
a decision tree node.

The formula is:

Gini = 1 - sum of squared class proportions

For binary classification:

Gini = 1 - (p0^2 + p1^2)

The original training dataset contains:

| Class | Count | Proportion |
|---|---:|---:|
| 0 — Not cancelled | 8942 | 0.934573578595 |
| 1 — Cancelled | 626 | 0.065426421405 |
| Total | 9568 | 1.000000000000 |

Manual calculation:

p0 = 8942 / 9568

p1 = 626 / 9568

Gini = 1 - ((8942 / 9568)^2 + (626 / 9568)^2)

Gini = 0.122291609574

### Root Gini Verification

The manually calculated Gini impurity was independently
compared against the fitted classifier's root-node impurity
obtained from `classifier.tree_.impurity[0]`.

| Verification | Unrestricted Tree | Pruned Tree |
|---|---:|---:|
| Manual root Gini | 0.122291609574 | 0.122291609574 |
| Library root Gini | 0.122291609574 | 0.122291609574 |
| Absolute difference | 1.110223024625e-16 | 1.110223024625e-16 |
| Required absolute tolerance | 1e-9 | 1e-9 |
| Assertion result | PASS | PASS |

Both assertions passed using `numpy.testing.assert_allclose`
with `atol=1e-9` and `rtol=0`.

Both trees have the same root impurity because they use
the same unweighted training class distribution.

### Decision Tree Performance Comparison

Precision-recall AUC is measured using Average Precision (AP)
calculated from predicted cancellation probabilities.

The train-test gap is defined as:

Train-test gap = Training PR-AUC - Test PR-AUC

| Metric | Unrestricted Tree | Pruned Tree |
|---|---:|---:|
| Tree depth | 21 | 4 |
| Number of leaves | 747 | 15 |
| Training PR-AUC | 1.000000000 | 0.215654861 |
| Test PR-AUC | 0.083947432 | 0.222754518 |
| Train-test gap | 0.916052568 | -0.007099657 |

Signed train-test gap reduction:

0.916052568 - (-0.007099657) = 0.923152225

Absolute improvement in test PR-AUC:

0.222754518 - 0.083947432 = 0.138807086

The unrestricted tree achieves perfect training PR-AUC
but substantially lower test PR-AUC, demonstrating
severe overfitting.

Restricting tree growth reduces the depth from 21 to 4
and the number of leaves from 747 to 15.

The pruned tree achieves higher test PR-AUC and a much
smaller absolute train-test performance gap.

Its slightly negative signed train-test gap indicates
that test PR-AUC is marginally higher than training
PR-AUC on this particular dataset split.

This is not evidence that pruning guarantees improved
performance on every possible future dataset.

### Pruned Decision Tree Rules

The complete fitted pruned tree is exported using
`sklearn.tree.export_text` with `max_depth=4`
and `decimals=6`.

Actual tree depth: 4.

Actual number of leaves: 15.

```text
|--- num__distance_km <= 1.517166
|   |--- cat__payment_mode_cod <= 0.500000
|   |   |--- num__order_value_inr <= 0.020822
|   |   |   |--- num__rider_load <= 0.361186
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load > 0.361186
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr > 0.020822
|   |   |   |--- num__rider_load <= 1.072554
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load > 1.072554
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod > 0.500000
|   |   |--- num__rider_load <= 1.783922
|   |   |   |--- num__order_value_inr <= 0.049068
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr > 0.049068
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load > 1.783922
|   |   |   |--- num__order_value_inr <= -0.069270
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr > -0.069270
|   |   |   |   |--- class: 1
|--- num__distance_km > 1.517166
|   |--- num__rider_load <= 0.361186
|   |   |--- cat__payment_mode_cod <= 0.500000
|   |   |   |--- num__order_value_inr <= -0.001332
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr > -0.001332
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod > 0.500000
|   |   |   |--- num__order_value_inr <= -0.159177
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr > -0.159177
|   |   |   |   |--- class: 0
|   |--- num__rider_load > 0.361186
|   |   |--- cat__weather_heavy_rain <= 0.500000
|   |   |   |--- num__order_value_inr <= -0.268283
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr > -0.268283
|   |   |   |   |--- class: 0
|   |   |--- cat__weather_heavy_rain > 0.500000
|   |   |   |--- class: 1
```

### Interpretation of Decision Rules

The root split uses the standardized distance feature.

Other splitting features include payment mode,
rider load, order value and heavy-rain weather conditions.

Numerical thresholds refer to standardized preprocessed
features, not original kilometres, INR amounts or
unscaled rider-load values.

Categorical indicators are one-hot encoded.
For example, `cat__payment_mode_cod > 0.5`
represents cash-on-delivery payment.

Similarly, `cat__weather_heavy_rain > 0.5`
represents the heavy-rain weather category.

One learned cancellation rule combines a higher
standardized distance, higher standardized rider load
and heavy-rain conditions.

Another learned cancellation rule combines the lower
distance branch with cash-on-delivery payment, high
standardized rider load and an order value above
the relevant standardized threshold.

These are learned predictive associations,
not established causal relationships.

Although many leaves predict class 0, their cancellation
probabilities may differ. Therefore, probability-based
PR-AUC remains informative beyond the displayed classes.

### Business Interpretation

The unrestricted decision tree memorizes training patterns
and generalizes poorly to unseen orders.

The pruned decision tree provides simpler operational
rules and demonstrates better test ranking performance
in this experiment.

The results illustrate the trade-off between model
complexity, interpretability and generalization.

This is a separate interpretability experiment.
The selected Default Logistic Regression from B12 remains
unchanged because final model selection is based on
training cross-validated PR-AUC.

No B13 test result is used to replace the selected model
or tune the operational decision threshold.

### Verification and Reproducibility

Run from the repository root:

`python -c "from scripts.partB_cancel import run_b13; run_b13()"`

Verified conditions:

- Both classifiers use the approved leak-free features.
- Both classifiers use the Gini splitting criterion.
- Both pipelines process 35 features.
- Training and test order IDs do not overlap.
- Predicted probabilities are finite and within [0, 1].
- Manual and library root Gini agree within 1e-9.
- The pruned tree depth does not exceed 4.
- Complete pruned tree rules are exported as text.
- Training and test PR-AUC are reported for both models.
- The B12 selected model remains unchanged.

Actual execution result:

`All B13 verification assertions passed.`

No model artifact or experiment log was written during B13.

Verification date: 10 December 2026.

## B14 — Threshold Tuning by Business Cost

### Objective

The objective is to select an operational cancellation-risk
classification threshold that minimizes expected business cost
rather than maximizing classification accuracy.

The selected Default Logistic Regression model from B12
is retained without modification.

### Business Cost Definition

A false negative represents a missed cancellation,
while a false positive represents an unnecessary
order-confirmation alert.

| Prediction outcome | Business cost (INR) |
| :--- | ---: |
| True negative | 0 |
| False positive | 15 |
| False negative | 120 |
| True positive | 0 |

The cost per 1000 orders is calculated as:

Cost per 1000 = ((120 * FN + 15 * FP) / N) * 1000

where N is the total number of evaluated orders.

The cost of a missed cancellation is eight times
the cost of an unnecessary confirmation alert.

### Training-Only Threshold Selection

The original Part A training dataset containing 9568
orders is used for threshold selection.

The selected Default Logistic Regression configuration
from B12 is reproduced using the same deterministic
stratified cross-validation protocol.

| Configuration | Value |
| :--- | :--- |
| Selected model | Default Logistic Regression |
| Training orders | 9568 |
| Cross-validation | StratifiedKFold |
| Number of folds | 5 |
| Shuffle | True |
| Random state | 42 |
| Processed features | 30 |
| Minimum threshold | 0.05 |
| Maximum threshold | 0.95 |
| Threshold step | 0.01 |
| Total thresholds | 91 |
| Decision rule | Probability > threshold |
| Selection criterion | Minimum training OOF business cost |
| Tie-breaking rule | Lower threshold |

Every original training order receives exactly one
out-of-fold predicted cancellation probability.

Each prediction is generated by a pipeline fitted
without that order in its training fold.

Preprocessing is fitted independently within each
training fold. The approved target-independent restaurant
frequency dictionary is computed from the original
training dataset, consistent with B12.

No test data is loaded during threshold selection.

### B12 Cross-Validation Reproduction

| Fold | Training rows | Validation rows | PR-AUC (AP) |
| ---: | ---: | ---: | ---: |
| 1 | 7654 | 1914 | 0.308417487 |
| 2 | 7654 | 1914 | 0.288296871 |
| 3 | 7654 | 1914 | 0.240770027 |
| 4 | 7655 | 1913 | 0.268589620 |
| 5 | 7655 | 1913 | 0.211229506 |

| Verification metric | Actual result |
| :--- | ---: |
| OOF predictions | 9568 |
| Mean PR-AUC | 0.263460702 |
| PR-AUC standard deviation | 0.034372134 |

The reproduced mean PR-AUC and fold standard deviation
agree with the verified B12 results within an absolute
tolerance of 1e-8.

Every training order receives exactly one finite,
bounded out-of-fold probability.

All cross-validation reproduction assertions passed.

### Training OOF Threshold Sweep

All 91 thresholds from 0.05 to 0.95 inclusive
were evaluated in increments of 0.01.

The following table presents the ten lowest-cost
thresholds, ranked by training OOF business cost.

| Threshold | TN | FP | FN | TP | Total cost (INR) | Cost per 1000 (INR) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 7544 | 1398 | 275 | 351 | 53970 | 5640.677258 |
| 0.12 | 7886 | 1056 | 321 | 305 | 54360 | 5681.438127 |
| 0.09 | 7319 | 1623 | 252 | 374 | 54585 | 5704.954013 |
| 0.11 | 7721 | 1221 | 303 | 323 | 54675 | 5714.360368 |
| 0.13 | 8005 | 937 | 339 | 287 | 54735 | 5720.631271 |
| 0.14 | 8115 | 827 | 354 | 272 | 54885 | 5736.308528 |
| 0.08 | 7040 | 1902 | 232 | 394 | 56370 | 5891.513378 |
| 0.15 | 8201 | 741 | 378 | 248 | 56475 | 5902.487458 |
| 0.16 | 8274 | 668 | 389 | 237 | 56700 | 5926.003344 |
| 0.17 | 8339 | 603 | 402 | 224 | 57285 | 5987.144649 |

Threshold 0.10 is the unique minimum-cost threshold
among the 91 evaluated candidates.

The lower-threshold tie-breaking rule was defined for
reproducibility but was not required in this experiment.

### Training OOF Comparison

| Metric | Default threshold 0.50 | Selected threshold 0.10 |
| :--- | ---: | ---: |
| True negatives | 8908 | 7544 |
| False positives | 34 | 1398 |
| False negatives | 596 | 275 |
| True positives | 30 | 351 |
| Precision | 0.468750 | 0.200686 |
| Recall | 0.047923 | 0.560703 |
| Total cost (INR) | 72030 | 53970 |
| Cost per 1000 (INR) | 7528.219064 | 5640.677258 |

Training OOF cost reduction per 1000 orders:

7528.219064 - 5640.677258 = 1887.541806 INR

Training OOF cost reduction percentage:

((72030 - 53970) / 72030) * 100 = 25.072886%

The operational threshold is fixed at 0.10 before
loading the test dataset.

### Fixed-Threshold Test Evaluation

The selected Default Logistic Regression pipeline is
fitted on all 9568 original training orders.

The original test dataset contains 2392 orders,
including 2235 non-cancelled and 157 cancelled orders.

The same fitted model and predicted probabilities
are used to evaluate thresholds 0.50 and 0.10.

No model selection, hyperparameter tuning or threshold
selection is performed using the test dataset.

### Test Confusion Matrices

Rows represent actual classes and columns represent
predicted classes.

#### Default Threshold 0.50

| Actual / Predicted | Not cancelled (0) | Cancelled (1) |
| :--- | ---: | ---: |
| Not cancelled (0) | 2229 | 6 |
| Cancelled (1) | 144 | 13 |

TN = 2229, FP = 6, FN = 144, TP = 13.

#### Selected Threshold 0.10

| Actual / Predicted | Not cancelled (0) | Cancelled (1) |
| :--- | ---: | ---: |
| Not cancelled (0) | 1897 | 338 |
| Cancelled (1) | 62 | 95 |

TN = 1897, FP = 338, FN = 62, TP = 95.

Both confusion matrices account for all 2392
original test orders.

### Test Performance and Business Cost Comparison

| Metric | Default threshold 0.50 | Selected threshold 0.10 |
| :--- | ---: | ---: |
| Precision | 0.684210526 | 0.219399538 |
| Recall | 0.082802548 | 0.605095541 |
| Total cost (INR) | 17370 | 12510 |
| Cost per 1000 (INR) | 7261.705686 | 5229.933110 |

The default-threshold confusion matrix reproduces
the previously verified B11 Default Logistic Regression
results exactly.

### Independent Business Cost Verification

At threshold 0.50:

Total cost = (120 * 144) + (15 * 6)

Total cost = 17370 INR

Cost per 1000 = (17370 / 2392) * 1000

Cost per 1000 = 7261.705686 INR

At threshold 0.10:

Total cost = (120 * 62) + (15 * 338)

Total cost = 12510 INR

Cost per 1000 = (12510 / 2392) * 1000

Cost per 1000 = 5229.933110 INR

The cost was independently verified using individual
per-order false-positive and false-negative costs.

Precision and recall calculated from confusion-matrix
counts also agree with the scikit-learn metric values.

All independent numerical assertions passed.

### Test Cost Reduction

| Business metric | Actual result |
| :--- | ---: |
| Total test cost saving (INR) | 4860 |
| Test cost saving per 1000 orders (INR) | 2031.772575 |
| Test cost reduction | 27.979275% |
| Additional cancellations detected | 82 |
| Reduction in missed cancellations | 82 |
| Additional false-positive alerts | 332 |

Percentage reduction is calculated as:

((17370 - 12510) / 17370) * 100

The result is 27.979275%.

Calculations use unrounded values before displaying
rounded metrics.

### Business Interpretation

At the default threshold of 0.50, the model detects
only 13 of the 157 actual test cancellations.

Reducing the threshold to 0.10 increases the number
of correctly detected cancellations from 13 to 95
and reduces missed cancellations from 144 to 62.

Recall increases from approximately 8.28% to 60.51%,
while precision decreases from approximately 68.42%
to 21.94%.

The lower threshold generates 332 additional
false-positive alerts.

However, the higher cost of missed cancellations
makes this trade-off beneficial under the specified
business-cost assumptions.

The estimated test cost decreases by approximately
27.98%, or 2031.77 INR per 1000 orders.

These results demonstrate that the operational
classification threshold should reflect the business
objective rather than relying automatically on 0.50.

The reported savings are estimated using the specified
cost function and are not measured production savings.

The selected threshold is specific to the given model,
training data and business-cost assumptions.

Future changes in cancellation prevalence or operational
costs may require threshold re-evaluation using appropriate
training or validation data.

### Saved Threshold Artifact

The selected threshold is saved in:

`models/cancel_threshold.json`

The actual JSON content is:

```json
{
  "threshold": 0.1
}
```

| Artifact verification | Actual result |
| :--- | :--- |
| File created | PASS |
| File size | 26 bytes |
| JSON parsing | PASS |
| Threshold numeric type | PASS |
| Threshold value | 0.10 |
| JSON read-back verification | PASS |

The JSON artifact was generated by reproducing the
training-only threshold selection.

The chosen threshold and decision rule will be
reused by the final cancellation-risk serving pipeline
in Part E.

### Verification and Reproducibility

Run the following commands from the repository root.

Training-only threshold selection:

`python -c "from scripts.partB_cancel import select_b14_threshold; select_b14_threshold()"`

Fixed-threshold test evaluation:

`python -c "from scripts.partB_cancel import run_b14; run_b14()"`

Inspect the saved JSON artifact:

`python -m json.tool models/cancel_threshold.json`

Verified conditions:

- The selected B12 model configuration is preserved.
- All five stratified training folds are reproduced.
- Every training order receives exactly one OOF prediction.
- B12 mean PR-AUC and standard deviation are reproduced.
- All 91 required thresholds are evaluated.
- Business cost calculations are independently verified.
- Threshold selection uses only training OOF predictions.
- The minimum-cost threshold is fixed before test loading.
- Training and test order IDs do not overlap.
- B11 default-threshold results are reproduced.
- Both test confusion matrices account for all test orders.
- Test precision, recall and cost assertions pass.
- The saved JSON threshold equals the selected threshold.

Actual execution results:

- All B14 training-only assertions passed.
- All B14 fixed-threshold assertions passed.
- All threshold artifact assertions passed.
- JSON read-back verification: PASS.

No cancellation model pipeline artifact or experiment
log was written during B14. The threshold JSON is the
only new persistent artifact created by this task.

Verification date: 10 December 2026.


## B15 — Explanation with SHAP

### Objective

The objective is to explain cancellation-risk predictions
using SHAP and provide interpretable global and local
feature contributions for operational decision-making.

Although Default Logistic Regression was selected in B12,
the official assignment requires tree-based SHAP
explanations using XGBoost.

Therefore, a separate XGBoost classifier is fitted for
this explanation task without replacing the selected
cancellation-risk model.

### Experimental Configuration

The XGBoost classifier uses the approved leak-free feature
engineering and full one-hot preprocessing implementation
from `src/features.py`.

| Configuration | Value |
|---|---|
| Model | XGBClassifier |
| Training orders | 9568 |
| Training negative samples | 8942 |
| Training positive samples | 626 |
| Number of estimators | 100 |
| Random state | 42 |
| Scale positive weight | 14.284345047923322 |
| Processed features | 35 |
| SHAP explainer | TreeExplainer |
| SHAP output space | Raw log-odds margin |
| Additivity tolerance | 1e-4 |

The positive-class weight is calculated using:

scale_pos_weight = 8942 / 626

All preprocessing and model fitting are performed using
the original training dataset only.

The XGBoost model configuration follows the weighted
XGBoost candidate used in B12.

The test dataset is used only for the required local
explanations, not for fitting, tuning, model selection
or threshold selection.

### Global SHAP Importance

Global SHAP values are calculated for all 9568 original
training orders.

The processed feature matrix and SHAP value matrix both
have shape (9568, 35).

Global importance is measured as the mean absolute SHAP
value for each processed feature across all explained
training orders.

The five features with the highest global importance are:

| Rank | Feature | Mean absolute SHAP value |
|---:|---|---:|
| 1 | num__distance_km | 0.824072062 |
| 2 | num__order_value_inr | 0.800743032 |
| 3 | num__rider_load | 0.695387123 |
| 4 | cat__payment_mode_cod | 0.457168112 |
| 5 | num__avg_prep_min | 0.392075338 |

Distance, order value and rider load are the three most
influential processed features in the explanatory
XGBoost model.

Cash-on-delivery payment and historical restaurant average
preparation time also contribute substantially to the
model's predictions.

Mean absolute SHAP importance measures the magnitude of
feature contributions, not their direction.

A highly ranked feature may increase risk for some orders
and decrease risk for others.

These contributions represent learned predictive
associations rather than established causal relationships.

### Global SHAP Numerical Verification

| Verification | Actual result |
|---|---|
| Explained training orders | 9568 |
| Processed matrix shape | (9568, 35) |
| SHAP matrix shape | (9568, 35) |
| SHAP base value | -0.025432420895 |
| Maximum absolute additivity error | 5.875132046640e-06 |
| Required absolute tolerance | 1e-4 |
| Feature matrix verification | PASS |
| SHAP dimensions verification | PASS |
| Global raw-margin additivity | PASS |
| Margin-to-probability verification | PASS |
| Global importance ranking | PASS |

The maximum global additivity error is substantially
smaller than the required numerical tolerance.

Actual execution result:

`All B15 global SHAP assertions passed.`

### Local SHAP Order Selection

The fitted XGBoost pipeline generates cancellation
probabilities for all 2392 original test orders.

Three representative orders are selected:

- The order with the highest predicted cancellation risk.
- The order nearest to the median predicted probability.
- The order with the lowest predicted cancellation risk.

When selection scores are tied, the smaller order ID
is used as the deterministic tie-breaking rule.

The median test probability is approximately 0.028818659484.

The selected orders are distinct, and their selection
is independently verified.

Training and test order IDs do not overlap.

| Risk category | Order ID | Actual cancelled | Predicted probability |
|---|---:|---:|---:|
| Highest risk | 103198 | 1 | 0.996345221996 |
| Near median | 107654 | 0 | 0.028821446002 |
| Lowest risk | 108836 | 0 | 0.000032018583 |

These probabilities are outputs of the class-weighted
XGBoost classifier and should not automatically be
interpreted as calibrated real-world cancellation
probabilities.

### Local Explanation 1 — Highest Predicted Risk

Order ID: 103198

Actual cancellation outcome: 1 (Cancelled).

Predicted cancellation probability: approximately 99.6345%.

SHAP base value: -0.025432420895.

The top three contributions ranked by absolute SHAP
magnitude are:

| Rank | Feature | Original value | Signed SHAP contribution | Direction |
|---:|---|---|---:|---|
| 1 | num__order_value_inr | INR 1575 | +1.884489 | Increases risk |
| 2 | num__rider_load | 4 | +1.231206 | Increases risk |
| 3 | cat__payment_mode_cod | cod | +1.068716 | Increases risk |

All three leading contributions increase the predicted
cancellation log-odds for this order.

Operations manager explanation:

The model flags this order as very high risk because its
order value of INR 1575, rider load of 4 and cash-on-delivery
payment all contribute towards a higher cancellation
prediction, making proactive order confirmation a
reasonable operational consideration.

### Local Explanation 2 — Near-Median Predicted Risk

Order ID: 107654

Actual cancellation outcome: 0 (Not cancelled).

Predicted cancellation probability: approximately 2.8821%.

SHAP base value: -0.025432420895.

The top three contributions are:

| Rank | Feature | Original value | Signed SHAP contribution | Direction |
|---:|---|---|---:|---|
| 1 | num__order_value_inr | INR 1017 | -1.008388 | Decreases risk |
| 2 | num__distance_km | 2.44 km | -0.799540 | Decreases risk |
| 3 | num__rating | 4.5 | -0.503643 | Decreases risk |

All three leading contributions decrease the predicted
cancellation log-odds for this order.

Operations manager explanation:

The model assigns this order a relatively low cancellation
risk near the median because its order value of INR 1017,
short delivery distance of 2.44 km and rating of 4.5
contribute towards a lower cancellation prediction.

### Local Explanation 3 — Lowest Predicted Risk

Order ID: 108836

Actual cancellation outcome: 0 (Not cancelled).

Predicted cancellation probability: approximately 0.003202%.

SHAP base value: -0.025432420895.

The top three contributions are:

| Rank | Feature | Original value | Signed SHAP contribution | Direction |
|---:|---|---|---:|---|
| 1 | num__order_value_inr | INR 120 | -3.550574 | Decreases risk |
| 2 | num__rider_load | 1 | -1.145038 | Decreases risk |
| 3 | num__distance_km | 5.62 km | -0.870098 | Decreases risk |

The order value is the strongest risk-reducing
contribution for this individual prediction.

Operations manager explanation:

The model assigns this order its lowest predicted
cancellation risk because the INR 120 order value, rider
load of 1 and the distance contribution all reduce its
predicted cancellation log-odds.

### Local SHAP Additivity Verification

For binary XGBoost classification, SHAP values in raw
output space explain the model's log-odds margin.

The additivity relationship is:

Raw margin = Base value + Sum of all SHAP contributions

Although only the three largest feature contributions
are displayed for each order, all 35 SHAP contributions
are included in the numerical verification.

The actual model raw margin is obtained using:

`model.predict(X, output_margin=True)`

The reconstructed margin is compared against the actual
margin using:

`numpy.testing.assert_allclose`

The required absolute tolerance is 1e-4 and the relative
tolerance is zero.

| Order ID | SHAP base value | Sum of all 35 SHAP values | Reconstructed margin | Actual raw margin |
|---:|---:|---:|---:|---:|
| 103198 | -0.025432421 | +5.633491157 | 5.608058736 | 5.608057022 |
| 107654 | -0.025432421 | -3.491958498 | -3.517390919 | -3.517390490 |
| 108836 | -0.025432421 | -10.323729089 | -10.349161509 | -10.349162102 |

The numerical assertion results are:

| Order ID | Absolute additivity error | Required tolerance | Result |
|---:|---:|---:|---|
| 103198 | 1.714390e-06 | 1e-4 | PASS |
| 107654 | 4.298054e-07 | 1e-4 | PASS |
| 108836 | 5.923212e-07 | 1e-4 | PASS |

Displayed numerical values are rounded for readability.
Assertions are performed using the underlying numerical
values rather than the rounded report values.

All three individual raw-margin additivity assertions
passed successfully.

### Margin-to-Probability Verification

The sigmoid transformation converts the raw XGBoost
log-odds margin into a predicted probability:

Probability = 1 / (1 + exp(-Raw margin))

The probabilities independently reconstructed from
the raw margins are compared against the pipeline's
predicted probabilities.

The absolute tolerance for this verification is 1e-6.

Actual result: PASS.

Individual SHAP contributions are not percentage-point
changes in cancellation probability.

Positive SHAP contributions increase the raw margin,
while negative SHAP contributions decrease it.

### Business Interpretation and Limitations

Global SHAP importance provides an overview of the
features that most strongly influence the explanatory
XGBoost classifier.

Local SHAP explanations provide order-specific evidence
about the features that increase or decrease individual
cancellation predictions.

These explanations can help operations managers understand
why particular orders are flagged for additional attention.

SHAP explanations describe the fitted model's behaviour.
They do not prove that changing an individual feature
will necessarily cause cancellation risk to change.

The three representative orders are illustrative examples
and do not independently establish overall model quality.

The explanatory XGBoost classifier is separate from the
Default Logistic Regression selected in B12.

The operational threshold of 0.10 selected in B14 belongs
to the selected Logistic Regression model and is not
automatically applicable to the explanatory XGBoost model.

No SHAP explanation or test-set result is used to replace
the selected model or modify its operational threshold.

### Verification and Reproducibility

Run the following commands from the repository root.

XGBoost model fitting:

`python -c "from scripts.partB_cancel import fit_b15_xgb; fit_b15_xgb()"`

Global SHAP importance:

`python -c "from scripts.partB_cancel import run_b15_global; run_b15_global()"`

Complete global and local SHAP reproduction:

`python -c "from scripts.partB_cancel import run_b15_local; run_b15_local()"`

Verified conditions:

- The approved leak-free feature set is preserved.
- XGBoost fitting uses training data only.
- The original training class counts determine the
  positive-class weight.
- The processed feature matrix contains 35 features.
- Global SHAP values cover all 9568 training orders.
- The five global importance leaders are reported.
- Training and test order IDs do not overlap.
- Highest, near-median and lowest-risk orders are selected.
- Each selected order has a base value and three signed
  feature contributions.
- All 35 contributions are used for each additivity check.
- All three reconstructed margins agree with the actual
  XGBoost raw margins within 1e-4.
- The sigmoid-transformed margins agree with the predicted
  probabilities.
- One plain-language operations manager explanation is
  provided for each representative order.
- The B12 selected Default Logistic Regression remains
  unchanged.
- The B14 operational threshold remains unchanged.

Actual execution results:

- All B15 model fitting assertions passed.
- All B15 global SHAP assertions passed.
- All three local SHAP additivity assertions passed.
- Margin-to-probability verification: PASS.
- All B15 local SHAP assertions passed.

No model artifact or experiment log was written
during the B15 execution.

The test orders were used for explanation only.

Verification date: 10 December 2026.

## B16 — Final Cancellation Pipeline Artifact

### Objective

The objective is to save the final selected cancellation-risk
classifier as a complete fitted pipeline that can be reloaded
and reused for consistent operational predictions.

### Final Model Selection

The Default Logistic Regression selected in B12 is retained
as the final cancellation-risk model.

| Configuration | Verified value |
| :--- | ---: |
| Selected model | Default Logistic Regression |
| Mean cross-validated PR-AUC | 0.263460702 |
| Cross-validation PR-AUC SD | 0.034372134 |
| Training orders | 9568 |
| Negative samples | 8942 |
| Positive samples | 626 |
| Approved raw input columns | 10 |
| Engineered features | 19 |
| Processed features | 30 |
| Model iterations | 34 |
| Business threshold | 0.10 |

The model selection is based exclusively on training
cross-validation results from B12.

The business threshold was selected independently using
training out-of-fold predictions in B14.

The explanatory XGBoost model used in B15 does not replace
the selected Logistic Regression classifier.

### Complete Fitted Pipeline

The saved pipeline contains the following ordered steps:

1. features — FunctionTransformer using build_features
   with the embedded training restaurant frequency dictionary.
2. preprocessor — Numerical median imputation, standard
   scaling, categorical imputation and drop-first one-hot
   encoding.
3. model — Default LogisticRegression classifier.

The first step uses the same build_features implementation
from src/features.py as the Stage 1 ETA pipeline.

The complete pipeline was fitted using the original
training dataset only.

All preprocessing statistics and model parameters were
learned from the training dataset.

The restaurant frequency dictionary is embedded in the
saved feature transformer and is not recomputed from
incoming prediction requests.

### Saved Model Artifact

The complete fitted pipeline was serialized using
joblib.dump with compression level 3.

Exclusive file creation was used to prevent accidental
overwriting of an existing artifact.

| Artifact property | Actual result |
| :--- | :--- |
| File path | models/cancel_pipeline.joblib |
| Serialization format | Joblib |
| Compression level | 3 |
| Actual size in bytes | 3462 |
| Actual size in MB | 0.003462 |
| Required maximum size | Under 25 MB |
| Size requirement | PASS |
| Serialization verification | PASS |
| Trusted artifact reload | PASS |

SHA-256 checksum:

`b9dac7e546040f21726e966a7c0536f54d315f40071de9516f7ad4b8c92ecc92`

The saved model artifact is substantially smaller than
the official 25 MB limit.

### Reload and Prediction Equivalence

The trusted model artifact was reloaded using joblib.load.

The reloaded model retained its complete pipeline
structure, build_features function, embedded restaurant
frequency dictionary and binary class ordering.

The test dataset was loaded only after the final model
had been fitted and saved.

Predicted probabilities from the original fitted pipeline
were compared against those from the reloaded pipeline
for all 2392 test orders.

| Verification | Actual result |
| :--- | :--- |
| Test orders evaluated | 2392 |
| Probability comparison tolerance | 1e-12 |
| Maximum absolute probability difference | 0.0 |
| All test probabilities equivalent | PASS |
| Business threshold flags equivalent | PASS |
| Embedded frequency dictionary retained | PASS |

The saved artifact reproduces the original fitted
pipeline predictions without any observed numerical
difference.

### First Five Test Predictions

The saved pipeline produces the following cancellation
probabilities and operational flags.

| Order ID | Actual cancelled | Cancellation probability | Flag |
| ---: | ---: | ---: | ---: |
| 100376 | 0 | 0.019345795 | 0 |
| 105045 | 0 | 0.206257060 | 1 |
| 105272 | 0 | 0.011092385 | 0 |
| 104708 | 0 | 0.007455772 | 0 |
| 101619 | 1 | 0.529921173 | 1 |

The operational flag is 1 when the predicted cancellation
probability is strictly greater than the saved threshold
of 0.10, and 0 otherwise.

### B14 Business Cost Reproduction

The reloaded cancellation pipeline reproduces the
previously verified B14 test results.

| Metric | Threshold 0.50 | Threshold 0.10 |
| :--- | ---: | ---: |
| True negatives | 2229 | 1897 |
| False positives | 6 | 338 |
| False negatives | 144 | 62 |
| True positives | 13 | 95 |
| Total cost (INR) | 17370 | 12510 |
| Cost per 1000 orders (INR) | 7261.705686 | 5229.933110 |

Both confusion matrices and total business costs were
verified against the previously established B14 results.

The selected threshold reduces the estimated test cost
by INR 2031.772575 per 1000 orders, corresponding to
a reduction of 27.979275 percent.

These savings are estimates under the assignment's
business-cost assumptions, not measured production savings.

No test-based model selection or threshold tuning
was performed.

### Saved Threshold Configuration

The operational threshold remains stored separately in
models/cancel_threshold.json.

Its contents are:

    {
        "threshold": 0.1
    }

The threshold artifact remained unchanged throughout
the final model fitting and saving process.

### Deployment Readiness

The saved cancellation pipeline accepts the approved
order-time input columns and performs feature engineering,
preprocessing and probability prediction through a
single fitted pipeline.

The serving application must load this trusted pipeline
and the saved threshold configuration, and apply the
same probability-to-flag decision rule.

Never load a Joblib or other serialized model file from an
untrusted source, because deserialization may execute arbitrary code.

The shared feature engineering implementation must remain
consistent between training and serving.

API integration and endpoint verification will be
performed separately in Part E.

### Verification and Reproducibility

The training and artifact creation functions are
implemented in scripts/partB_cancel.py.

To verify final pipeline fitting from the repository root:

`python -c "from scripts.partB_cancel import fit_b16_pipeline; fit_b16_pipeline()"`

To create the cancellation artifact in an environment
where the artifact does not already exist:

`python -c "from scripts.partB_cancel import save_b16_artifact; save_b16_artifact()"`

The artifact creation command intentionally refuses to
overwrite an existing cancellation model file.

Verified conditions:

- Final model configuration matches the B12 selected model.
- The complete pipeline is fitted on training data only.
- Model fitting and convergence checks pass.
- The first pipeline step uses build_features.
- Training restaurant frequency counts are embedded.
- The saved model artifact is under 25 MB.
- The saved artifact can be reloaded successfully.
- All 2392 test probability predictions are equivalent.
- Operational threshold flags are equivalent.
- B14 confusion matrices and business costs are reproduced.
- The saved threshold configuration remains unchanged.
- The existing ETA experiment log remains unchanged.

Actual execution results:

- All B16 pipeline fitting assertions passed.
- All B16 artifact verification assertions passed.
- No test-based model or threshold selection performed.

Verification date: 10 December 2026.

<!-- BEGIN STUDENT PERSONAL ANALYSIS -->
## Student Personal Analysis

**Original student observation (Roman Hindi):**

Agar kisi order ka cancellation risk high hai, toh Zomato ko us order par extra attention dena chahiye aur delivery mein koi problem ho toh jaldi resolve karna chahiye, taaki cancellation ki possibility kam ho sake.

**English translation (AI-assisted language editing):**

If an order has a high cancellation risk, Zomato should give it additional attention and quickly resolve any delivery-related issues to reduce the possibility of cancellation.

<!-- END STUDENT PERSONAL ANALYSIS -->
