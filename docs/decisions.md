# Technical Decision Records and Risk Register

Documentation date: 16 December 2026 (IST).

Project: Zomato Order Intelligence Platform.

These records describe decisions made during the
educational capstone implementation. Measured results
are from synthetic datasets and local verification.
Proposed production safeguards are not claims of
production deployment.

## 1. Technical decision records

### ADR-001: Leakage-safe preprocessing

**Status:** Implemented and locally verified.

**Context**

Missing values, categorical features and restaurant
frequency information require preprocessing. Learning
these transformations from the entire dataset would
risk information leakage.

Actual preparation duration, delivery outcomes and
refund outcomes can also introduce information that
is unavailable at prediction time.

**Decision**

Use the fixed training and held-out test split with
seed 42, stratified on the cancellation target.

Learn preprocessing statistics and restaurant
frequencies from training data. Fit preprocessing
within the training cross-validation workflow.

Exclude leakage-prone inputs and reuse shared
build_features logic in both saved pipelines.

**Consequence**

The saved ETA and cancellation pipelines share a
consistent feature-engineering interface.

This supports reproducible evaluation and reduces
training-serving inconsistency. It also requires the
expected restaurant reference data to remain available.

Relevant evidence: src/features.py, both model cards
and the E1/E3 verification records.


### ADR-002: Select Lasso for delivery-time estimation

**Status:** Implemented and locally verified.

**Context**

Delivery-time prediction requires a model with
acceptable prediction error, reproducibility and
manageable deployment complexity.

**Decision**

Retain the Lasso regression model selected through
the Part B model-selection workflow.

Use the saved pipeline with alpha 0.01 instead
of retraining or selecting another model using
held-out test results.

**Consequence**

The final test RMSE is 5.581987 minutes compared
with the baseline RMSE of 14.749624 minutes.

The RMSE reduction is approximately 62.16 percent.

The saved pipeline is 3414 bytes.

However, missing-distance orders have an RMSE of
14.157909 minutes, demonstrating a significant
limitation despite strong overall performance.

Relevant evidence: docs/model_card_eta.md and
reports/partB_eta_model.md.


### ADR-003: Cost-sensitive cancellation decisions

**Status:** Implemented and locally verified.

**Context**

Cancellation is an imbalanced classification task.
The assignment assigns a cost of INR 120 to false
negatives and INR 15 to false positives.

A default threshold of 0.50 may miss many actual
cancellations.

**Decision**

Retain the selected Default Logistic Regression
pipeline and choose its decision threshold using
training out-of-fold probabilities.

Use the minimum-cost threshold of 0.10 from the
Part B Stage 2 threshold sweep.

Do not tune the threshold on held-out test results.

**Consequence**

At threshold 0.10, the model detects 95 of 157
actual test cancellations, compared with 13 at
threshold 0.50.

Estimated cost per 1000 test orders decreases
from INR 7261.705686 to INR 5229.933110.

The relative estimated reduction is 27.979275
percent.

The trade-off is an increase in false-positive
flags from 6 to 338.

These are assignment cost estimates, not
measured production savings.

Relevant evidence: docs/model_card_cancel_risk.md
and reports/partB_cancel_risk.md.


### ADR-004: Grounded support assistant with refusal

**Status:** Implemented and locally verified.

**Context**

A customer support assistant may generate unsupported
answers or follow malicious instructions supplied
through customer questions.

The platform must remain usable through a
CPU-friendly implementation path.

**Decision**

Use the Part D retrieval-based support assistant
with the curated synthetic help-center documents.

Apply input checks, retrieval thresholding,
reranking, grounded answer construction and
output safeguards.

Return the established refusal when sufficient
supported information is unavailable.

Do not expose internal retrieval context through
the public API.

**Consequence**

The E1 API checks verified a grounded support
answer, internal context exclusion and refusal
of the tested prompt injection.

The selected approach limits unsupported answers
but may refuse legitimate questions.

The tested examples do not establish protection
against every possible attack or unsupported query.

Relevant evidence: app/support.py, app/main.py,
tests/api_checks.py and Part D verification records.


### ADR-005: Do not retain identifiers in prediction logs

**Status:** Implemented logging allow-list and
locally verified schema coverage.

**Context**

Prediction monitoring requires operational metrics,
but does not require customer identities.

Identifiers and request bodies could introduce
unnecessary privacy and record-linkage risks.

**Decision**

Exclude customer, user, order and ticket identifiers,
including pseudonymised identifiers, from prediction
logs.

Use the restricted nine-field logging allow-list.
Do not store raw request bodies or secrets.

**Consequence**

Operational prediction counts, errors, confidence
values, latency and cancellation flag rates can
be monitored without retaining identity fields.

The E6 inventory covers all 38 generated field entries.
The privacy verification inspected 435 runtime log
records with no unexpected fields.

Individual customer-level investigation cannot be
performed directly from these prediction logs.

The absence of identifier fields does not prove
complete anonymisation; timestamps and prediction
values may still create linkage risk.

Relevant evidence: mlops/monitoring.py,
src/privacy_inventory.py and E4 verification records.


### ADR-006: Container specification and local serving fallback

**Status:** Local serving verified; Docker execution
not verified.

**Context**

The assignment requires reproducible API packaging.

The local Windows environment did not have Docker
CLI or WSL installed, and available system memory
was limited during inspection.

**Decision**

Provide the required Dockerfile, dependency pins
and Docker exclusion rules.

Use the documented local Uvicorn serving fallback
approved during the E2 implementation.

Do not claim that the Docker image was built
or executed successfully.

**Consequence**

The API was started locally and the health endpoint
returned HTTP 200.

The packaging files were statically checked.

Container build compatibility and Linux runtime
behaviour remain unverified. Fresh-clone dependency
installation and reproduction were subsequently verified
on 17 December 2026 in the Windows CPU environment.
See `docs/verification_log.md` for the audit scope.

The assignment fallback acceptance is subject
to the applicable assessment conditions.

Relevant evidence: Dockerfile, requirements.txt,
.dockerignore and the E2 report and verification log.


### ADR-007: Consistent cancellation threshold boundary

**Status:** Implemented and locally verified.

**Context**

During the E6 fairness evaluation, the Part B
decision rule used probability > threshold.

The API, release gates and associated tests
used the inclusive comparison.

Although the original test set contained no exact
threshold ties, future boundary predictions could
produce inconsistent flags.

**Decision**

Retain the original strict greater-than rule
throughout the cancellation implementation.

Correct the four affected files, retain threshold
0.10, and introduce a permanent boundary test.

**Consequence**

The API returns flag 0 for probabilities below
or exactly equal to the threshold, and flag 1
for probabilities above the threshold.

Boundary tests and E1, E3, E4 and E6 regression
verification passed.

The original datasets, saved models and measured
test results remained unchanged.

The fairness selection ratio remains 0.695906433;
the threshold correction is not a fairness mitigation.

Relevant evidence: tests/partE_threshold_checks.py
and the E6 threshold consistency correction section
of docs/verification_log.md.


## 2. Risk register

Priority represents a qualitative project-team
assessment, not a statistically measured risk score.

The listed mitigations distinguish existing
controls from proposed future safeguards.

| Risk ID | Risk and observed evidence | Priority | Existing control or proposed mitigation | Residual status |
|---|---|---|---|---|
| R-001 | Synthetic data may not represent production orders | High | Disclose the limitation in both model cards; require representative validation before deployment | Open |
| R-002 | City-level cancellation selection disparity; ratio 0.695906433 is below 0.80 | High | Existing fairness audit; proposed city-specific calibration investigation and fairness-aware validation | Flagged; mitigation not implemented |
| R-003 | High ETA errors when distance is missing; RMSE 14.157909 minutes | High | Existing imputation and segment reporting; proposed input-quality checks and uncertainty-aware operational review | Open |
| R-004 | Cancellation false positives and false negatives; 338 FP and 62 FN | High | Training cost-based threshold; proposed human oversight and monitoring of intervention effectiveness | Open |
| R-005 | Unsupported support answers or prompt injection | High | Existing retrieval grounding, refusal and input/output guards; extend adversarial evaluation before deployment | Partially controlled |
| R-006 | Privacy leakage or re-identification through logs | High | Existing identifier exclusion, restricted log schema and Git log exclusion; proposed production access and retention controls | Partially controlled |
| R-007 | Input drift may affect model reliability | Medium | Existing PSI/KS checks and simulated shift; proposed labelled performance review before retraining | Monitoring implemented; production risk remains |
| R-008 | Container or fresh-clone reproduction failure | Medium | Existing dependency pins, Docker specification, local health verification and Windows fresh-clone reproduction checks | Docker execution unverified |
| R-009 | Inconsistent classification at the exact threshold | Medium | Consistent strict comparison and permanent boundary regression test | Locally resolved; retain regression test |

## 3. Review and maintenance policy

Review the model cards, decisions and risk register
whenever model artifacts, feature engineering,
thresholds, dependencies, logging policies or
support-assistant behaviour change.

Update the associated verification evidence rather
than overwriting historical results.

Fairness findings and incomplete production
validation must remain visible.

Human oversight policies must be evaluated against
customer experience, operational capacity and
business cost before deployment.

No automated order cancellation, punitive action
or denial of service is authorised by these records.
