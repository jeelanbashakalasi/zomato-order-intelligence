# Model Card: Cancellation Risk Classification

Documentation date: 16 December 2026 (IST).

## 1. Model details

| Property | Value |
|---|---|
| Model name | Cancellation risk classification |
| Model family | Logistic regression |
| Selected candidate | Default LR |
| Target | cancelled |
| Positive class | 1 (cancelled) |
| Model artifact | models/cancel_pipeline.joblib |
| Threshold artifact | models/cancel_threshold.json |
| Saved threshold | 0.10 |
| Decision rule | Flag if probability > threshold |
| Regularisation parameter C | 1.0 |
| Solver | lbfgs |
| Class weight | None |
| Artifact size | 3462 bytes |
| Model version | b9dac7e54604 |
| SHA-256 | b9dac7e546040f21726e966a7c0536f54d315f40071de9516f7ad4b8c92ecc92 |
| API endpoint | POST /predict/cancel-risk |

The saved pipeline includes shared feature engineering,
fitted preprocessing and the LogisticRegression estimator.

The model produces a cancellation probability and
a binary risk flag. The flag is not a confirmed outcome.

## 2. Intended use

The model is intended to identify orders that may
require proactive operational assistance because of
elevated cancellation risk.

It can support prioritisation, confirmation messages
and appropriate human review.

The model must not be used to automatically cancel
orders, deny service, impose penalties or discriminate
against customers based on their location or risk score.

It is an educational prototype trained on synthetic
data, not a validated production Zomato model.

## 3. Training data and methodology

| Dataset property | Value |
|---|---|
| Training file | data/train.csv |
| Training orders | 9568 |
| Training cancellations | 626 |
| Training non-cancellations | 8942 |
| Training positive rate | 0.065426 |
| Test file | data/test.csv |
| Test orders | 2392 |
| Test cancellations | 157 |
| Test non-cancellations | 2235 |
| Test positive rate | 0.065635 |
| Total cleaned orders | 11960 |
| Train/test split | 80/20, stratified on cancelled |
| Split seed | 42 |
| Generator seed | 2026 |
| Data type | Synthetic |

The data covers the five assignment cities.

Raw model inputs:

- restaurant_id
- order_ts
- city
- items
- order_value_inr
- distance_km
- rider_load
- weather
- payment_mode
- promo_used

Shared feature engineering produces 19 features.
The fitted preprocessing pipeline produces 30
transformed features using numeric imputation,
scaling, categorical imputation and one-hot encoding.

Preprocessing statistics and restaurant frequencies
are learned from training data.

Actual delivery duration, actual preparation duration,
refund outcome and other leakage-prone fields are
excluded from model inputs.

The Default LR candidate was selected using
training-only cross-validation in Part B Stage 2.

The cancellation decision threshold of 0.10 was
selected by minimising the assignment business cost
using training out-of-fold predictions.

The cost sweep covered 91 thresholds from 0.05
to 0.95 inclusive, with a step size of 0.01.

The held-out test set was used for final evaluation,
not for selecting the model or its threshold.

Training dataset SHA-256:

    6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411

## 4. Overall performance metrics

The following metrics are reproduced from the saved
pipeline on the original held-out test population.

| Metric | Actual result |
|---|---:|
| Test orders | 2392 |
| Positive rate / no-skill AP reference | 0.065635 |
| Test PR-AUC (average precision) | 0.337409 |
| Test ROC-AUC | 0.805352 |
| AP relative to positive rate | 5.140658 |
| Accuracy at saved threshold | 0.832776 |
| Precision | 0.219400 |
| Recall / TPR | 0.605096 |
| F1 score | 0.322034 |
| False-positive rate | 0.151230 |
| Selection rate | 0.181020 |
| True negatives | 1897 |
| False positives | 338 |
| False negatives | 62 |
| True positives | 95 |
| Flagged orders | 433 |

Average precision exceeds twice the test positive rate,
satisfying the E3 cancellation performance gate.

Accuracy alone is not sufficient because cancellations
are a minority class.

The model detects approximately 60.51 percent
of actual cancellations at its saved threshold.

Of the flagged orders, approximately
21.94 percent actually cancel.

### Business-cost comparison

The assignment cost assumptions are INR 120 for
each false negative and INR 15 for each false positive.

| Metric | Threshold 0.50 | Threshold 0.10 |
|---|---:|---:|
| True negatives | 2229 | 1897 |
| False positives | 6 | 338 |
| False negatives | 144 | 62 |
| True positives | 13 | 95 |
| Precision | 0.684211 | 0.219400 |
| Recall | 0.082803 | 0.605096 |
| Total estimated cost (INR) | 17370.00 | 12510.00 |
| Estimated cost per 1000 orders (INR) | 7261.705686 | 5229.933110 |

Estimated reduction per 1000 orders:
INR 2031.772575.

Estimated relative cost reduction:
27.979275 percent.

These are simulated business-cost estimates, not
observed savings from real customer interventions.

### Performance by city

| City | Orders | Actual cancellations | Flagged | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 97 | 0.187259 | 0.575758 | 0.160825 | 0.195876 |
| Delhi | 450 | 25 | 68 | 0.151111 | 0.560000 | 0.127059 | 0.205882 |
| Hyderabad | 426 | 29 | 75 | 0.176056 | 0.689655 | 0.138539 | 0.266667 |
| Mumbai | 525 | 29 | 114 | 0.217143 | 0.655172 | 0.191532 | 0.166667 |
| Pune | 473 | 41 | 79 | 0.167019 | 0.560976 | 0.129630 | 0.291139 |

All rates are proportions between zero and one.

Every test order belongs to exactly one city.

### Fairness assessment

| Metric | Actual result |
|---|---:|
| Demographic parity difference | 0.066031746 |
| Equal opportunity difference | 0.129655172 |
| Selection ratio | 0.695906433 |
| Selection ratio screening cutoff | 0.80 |
| Fairness concern flagged | Yes |
| Lowest selection city | Delhi |
| Highest selection city | Mumbai |
| Minimum actual cancellations per city | 25 |
| Maximum actual cancellations per city | 41 |

Mumbai has a higher selection rate and false-positive
rate than the other evaluated cities despite having
the lowest observed cancellation rate.

This may lead to disproportionate unnecessary
customer interventions.

The observed differences are screening findings,
not proof of discrimination or its cause.

Each city contains only 25 to 41 actual cancellations.
The resulting rates may be unstable, especially TPR.

A proposed mitigation is to investigate city-specific
calibration using separate representative validation
data before evaluating a fairness-aware intervention
policy.

This could reduce disparities but may increase missed
cancellations, false positives, operational workload
or overall business cost.

No threshold was changed using these test findings.

## 5. Limitations

- The model is trained and evaluated on synthetic data.
- Real-world generalisation has not been established.
- Cancellation is a minority class.
- The saved threshold produces 338 false-positive flags
  and misses 62 actual cancellations on the test set.
- A flagged order is not necessarily a cancellation.
- Probability calibration on real orders is unverified.
- City-level selection disparities require investigation.
- City metrics rely on small positive sample counts.
- Changes in ordering patterns, distance or weather
  may reduce reliability.
- The cost assumptions are simplified and do not
  establish actual intervention effectiveness.
- Human review capacity and customer experience must
  be considered before operational use.

## 6. Ethical considerations

Risk predictions should support assistance rather
than punitive or discriminatory decisions.

Do not automatically cancel orders based on the model.

High-risk cases should be eligible for appropriate
human review under a documented oversight policy.

Monitor city-level selection rates, true-positive
rates, false-positive rates and precision.

Prediction logs must exclude customer, user, order
and ticket identifiers, including pseudonymised versions.

Raw request bodies, customer text and secrets must
not be written to prediction logs.

Identifiers are unnecessary for the current monitoring
metrics. However, the remaining log fields must still
be handled with appropriate privacy controls.

The fairness screening finding must be retained
rather than hidden or described as a fairness pass.

Any future production use requires representative
validation, privacy assessment, monitoring and
human oversight.

## 7. Verification and monitoring

Relevant repository evidence:

- reports/partB_cancel_risk.md
- reports/partE_serving_and_responsible_ai.md
- docs/verification_log.md
- src/responsible_ai.py
- src/privacy_inventory.py

Relevant commands from repository root:

    python -m src.responsible_ai
    python -m src.privacy_inventory
    python -m tests.partE_threshold_checks
    python -m tests.api_checks
    python -m mlops.pipeline_gates
    python -m scripts.partE_monitoring

The original Part B strict greater-than threshold rule
is consistently applied in API serving, release gates,
monitoring verification and fairness analysis.

The exact-threshold boundary case is covered by
the permanent threshold regression test.

This model card documents the existing selected
model. No retraining or test-based model selection
or threshold tuning was performed.

The proposed operational safeguards require further
validation before real-world deployment.

Never load serialized model files from untrusted sources.
