# Project Verification Log

## Part A — Data Foundation and Statistical Audit

- **Verification date:** 2026-12-06
- **Verified commit:** `fa243c1`
- **Branch:** `main`
- **Environment:** Windows 11, Python 3.12.10

### Execution commands

```bash
python -m scripts.partA_clean_and_audit
python -m tests.partA_assertion_checks
```

### Data verification results

| Verification | Actual result | Status |
|---|---:|---|
| Raw orders | 12400 | PASS |
| Orders after deduplication | 12000 | PASS |
| Cleaned orders | 11960 | PASS |
| Training orders | 9568 | PASS |
| Test orders | 2392 | PASS |
| Overlapping order IDs | 0 | PASS |
| Training outliers | 124 | PASS |
| Test outliers | 30 | PASS |
| Training missing cells after imputation | 0 | PASS |
| Test missing cells after imputation | 0 | PASS |
| Unmatched restaurants | 0 | PASS |
| Unmatched customers | 0 | PASS |
| Maximum NumPy percentage difference | 0.0 | PASS |
| Maximum NumPy mean difference | 1.0658141036401503e-13 | PASS |
| Validation tests | 12/12 | PASS |

### Statistical verification

| Test | Actual result | Decision |
|---|---|---|
| Shapiro-Wilk — clear | p = 2.17466742e-09 | Reject normality |
| Shapiro-Wilk — rain | p = 9.23173757e-06 | Reject normality |
| Mann-Whitney U | p = 3.26991704e-65 | Reject H0 |
| Kruskal-Wallis | p = 0.558898407 | Fail to reject H0 |
| Chi-square | p = 2.91723252e-39 | Reject H0 |
| 95% confidence interval | 53.624911–54.208304 minutes | Computed successfully |

All hypothesis tests use the imputed training set only.

### Clean-checkout verification

A separate clone of the public main branch was created and tested using the existing Python virtual environment.

Actual execution output:

```text
A5: All merge and aggregation checks passed.
A6: All NumPy agreement checks passed.
A7: All exploratory analysis checks passed.
A8: All statistical hypothesis checks passed.
Cleaned rows: 11960
A3: All mandatory assertions passed.
Audit report saved: reports/partA_data_audit.md
```

Validation test output:

```text
All 12 validation tests passed.
```

Post-execution Git verification:

```text
On branch main
Your branch is up to date with 'origin/main'.

nothing to commit, working tree clean
```

Both `git diff --stat` and `git diff --check` returned no output.

The regenerated tracked datasets and audit report showed no Git differences from the committed versions.

### Part A acceptance checklist

| Acceptance criterion | Status |
|---|---|
| Correct cleaning counts, outlier flags and imputation | PASS |
| Successful clean-checkout execution and assertions | PASS |
| Four split datasets and training-only statistics | PASS |
| Named merge indicators and NumPy agreement | PASS |
| Complete statistical test and confidence interval reporting | PASS |

**Part A acceptance result: 5/5 criteria passed.**

### Verification limitation

The clean-checkout verification used an existing Python environment. Full dependency installation and fresh-environment reproduction remain pending for final project verification.

---

## Part B - Stage 1: Delivery-Time Regression Verification

Verification date: 9 December 2026 (IST).

Scope: local Stage 1 acceptance on branch `experiment/eta-tuning`, based on
commit `8a61c1b` with the B6-B8 working-tree changes. The grouped commit,
merge and public repository verification have not yet been performed.
Environment: Windows, Python 3.12.10, existing project virtual environment.

### Acceptance and regression checks

| Verification | Result |
|---|---|
| Official Stage 1 acceptance criteria | 7/7 PASS (local review) |
| Python source compilation | PASS |
| Feature engineering | 10/10 PASS |
| Preprocessing | 8/8 PASS |
| Part A validation | 12/12 PASS |
| Installed dependency compatibility | No broken requirements found |
| Cache-independent reproduction | 7/7 PASS |
| B7 source restoration | 5/5 PASS |

Commands executed successfully from the repository root:

```powershell
python -m py_compile scripts/partB_eta.py src/eta_tuning.py src/eta_residuals.py src/features.py
python -m tests.partB_feature_checks
python -m tests.partB_preprocessing_checks
python -m tests.partA_assertion_checks
python -m pip check
python -m tests.partB_eta_reproduction_checks
```

### Verified results

| Metric | Result |
|---|---:|
| Training / held-out test orders | 9568 / 2392 |
| Development configurations / FINAL rows | 65 / 1 |
| Selected model | Lasso (ETA_LASSO_05, alpha=0.01) |
| Baseline test RMSE (minutes) | 14.749624 |
| Final test RMSE (minutes) | 5.581987 |
| Final test MAE (minutes) | 4.150628 |
| Final test R-squared | 0.856765 |
| Required / achieved RMSE reduction | 30% / 62.155055% |
| Missing-distance test orders | 91 |
| Saved artefact size (bytes) | 3414 |
| Maximum difference in five-row reload check (minutes) | 0.0 |

Artefact: `models/eta_pipeline.joblib`

SHA-256: `c90620421f76cbd8d0375f69e11d93db8b304fc04edf0931b94a1b16e8d995d7`

The cache-independent audit reproduced the frozen pipeline's predictions,
FINAL metrics and residual/segment results without the external evaluation
cache. No model training, tuning or experiment logging was performed.
The model, report, datasets and experiment log remained unchanged during
that audit. Only load trusted joblib artefacts after verifying provenance
and checksum.

An accidentally removed B7 wrapper was restored from its previously verified
source. The restored wrapper reproduced the prior residual results, and the
protected model and experiment log hashes matched. The B8 saving function
was preserved; serialization was not repeated.

The detailed evidence, limitations and installed dependency versions are in
`reports/partB_eta_model.md` (Stage 1 Final Acceptance and Reproduction).
The current results concern synthetic data. Fresh-clone and fresh-environment
verification, the final dependency manifest, API verification and public
publication checks remain pending. No evaluator marks are claimed.

---

### Stage 1 publication follow-up

The preceding Stage 1 section records the historical
pre-publication verification state.

The grouped Stage 1 work was subsequently committed,
merged into main and pushed successfully on 9 December 2026.

Verified commit: `f490396`

The local main and origin/main references matched, and
public repository access was verified.

---

## Part B - Stage 2: Cancellation Risk Classification

Verification date: 10 December 2026 (IST).

Environment: Windows 11, Python 3.12.10, existing
project virtual environment.

Scope: B9-B16 implementation and consolidated local
acceptance verification. Base commit: `f490396`.

### Official Stage 2 Acceptance Criteria

| Criterion | Verified evidence | Status |
|---|---|---|
| Imbalance diagnostics and leakage demonstration | Dummy accuracy, no-skill AP and leaky ROC-AUC | PASS |
| Five-model stratified cross-validation | Five approaches, fold-only SMOTE, metrics and near-tie reporting | PASS |
| Manual numerical assertions | Precision, recall, F1 and root Gini | PASS |
| Business-cost threshold selection | 91 training OOF thresholds and fixed test evaluation | PASS |
| SHAP explanations | Global top five and three raw-margin assertions | PASS |
| Required artifacts | Cancellation pipeline and threshold JSON | PASS |

**Stage 2 consolidated acceptance: 6/6 criteria passed locally.**

### Verified Model and Business Results

| Metric | Actual result |
|---|---:|
| Training / test orders | 9568 / 2392 |
| Training / test cancelled orders | 626 / 157 |
| Dummy test accuracy | 0.934365 |
| No-skill test PR-AUC | 0.065635 |
| Intentionally leaky test ROC-AUC | 0.997911 |
| Selected model | Default Logistic Regression |
| Mean cross-validated PR-AUC | 0.263460702 |
| PR-AUC fold standard deviation | 0.034372134 |
| Root Gini impurity | 0.122291609574 |
| Selected threshold | 0.10 |
| Test cost per 1000 at threshold 0.50 (INR) | 7261.705686 |
| Test cost per 1000 at threshold 0.10 (INR) | 5229.933110 |
| Estimated test cost reduction | 27.979275% |
| Global SHAP explained orders | 9568 |
| Maximum global SHAP additivity error | 5.875132046640e-06 |
| Local SHAP additivity assertions | 3/3 PASS |
| Cancellation pipeline size (bytes) | 3462 |
| Maximum save-reload probability difference | 0.0 |

### Saved Artifacts

- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`

Cancellation pipeline SHA-256:

`b9dac7e546040f21726e966a7c0536f54d315f40071de9516f7ad4b8c92ecc92`

The saved pipeline contains the feature engineering
transformer, fitted preprocessing and selected classifier.

The restaurant frequency dictionary is embedded in
the feature engineering transformer.

The selected threshold is 0.10. The operational flag
is 1 only when the cancellation probability exceeds
this threshold.

The explanatory XGBoost model does not replace the
selected Logistic Regression.

Only load trusted serialized model artifacts after
verifying provenance and checksum.

### Final Regression Verification

The following commands were executed successfully
from the repository root:

```powershell
python -m py_compile scripts/partB_cancel.py tests/partB_cancel_leakage_checks.py
python -m scripts.partB_cancel
python -m tests.partB_cancel_leakage_checks
python -m tests.partA_assertion_checks
python -m tests.partB_feature_checks
python -m tests.partB_preprocessing_checks
python -m tests.partB_eta_reproduction_checks
python -m pip check
```

Actual verification output excerpts:

```text
All B9 baseline assertions passed.
All 7 leak-free feature checks passed.
All 12 validation tests passed.
All 10 feature engineering checks passed.
All 8 preprocessing checks passed.
All 7 cache-independent reproduction checks passed.
No broken requirements found.
```

Total numbered regression checks: 44/44 PASS.

The independent saved cancellation pipeline verification
also produced the following actual output excerpts:

```text
Trusted artifact size and checksum: PASS
Saved pipeline structure and classifier: PASS
Training frequency and preprocessing checks: PASS
Training-test isolation: PASS
Saved operational threshold: PASS
Five documented predictions and flags: PASS
Saved artifact unchanged: PASS
All B16 independent reproduction checks passed.
No model retraining or artifact overwrite performed.
```

Both B14 confusion matrices and business costs were
reproduced from the saved pipeline.

The existing ETA pipeline, report, datasets and
experiment log remained unchanged during the
cache-independent ETA reproduction checks.

The cancellation report's explicit model safety warning
was added and its corrected integrity check passed.

### Verification Limitations

All eight Stage 2 tasks have been verified locally.

Detailed results and task-specific reproduction commands
are recorded in `reports/partB_cancel_risk.md`.

No test-based model selection or threshold tuning
was performed. Business savings are simulated estimates.

The verification used the existing project environment.
Final dependency installation from a fresh environment,
full fresh-clone reproduction, API verification and
Stage 2 GitHub publication remain pending at this
verification checkpoint.

No evaluator marks are claimed.

---

### Stage 2 publication follow-up

The preceding Stage 2 section records its historical pre-publication
verification state. Stage 2 was subsequently committed and pushed on
10 December 2026. Verified published commit:
`5bc55676d324ef7dcbcd6048b281af0fad8815f3` (main).
This is the verified base for Stage 3.

---

## Part B - Stage 3: Neural Network Challenger

Verification date: 11 December 2026 (IST).

Scope: B17-B21 consolidated local verification, based on commit
`5bc5567` plus the Stage 3 working-tree changes. Stage 3 GitHub
publication is pending at this checkpoint.

Environment: Windows 11, Python 3.12.10, PyTorch 2.15.0+cpu,
NumPy 2.5.5, existing project virtual environment.

### Official Stage 3 acceptance

| Criterion | Verified evidence | Status |
|---|---|---|
| Architecture and parameter counts | 30-64-32-1, BatchNorm before ReLU on both hidden layers, He initialization, formula and PyTorch both 4289 | PASS |
| Training, evaluation and scheduler | Five ordered steps, no gradients in evaluation, 15 epoch records, LR reductions after epochs 10 and 13, early stopping at 15 | PASS |
| Best checkpoint and reload | Best epoch 7, fresh model reload, maximum logit difference 0.0 (absolute tolerance 1e-6) | PASS |
| Test comparison and recommendation | Same 2392 test orders, four metrics, 84-word recommendation covering accuracy, interpretability and cost | PASS |

**Stage 3 consolidated acceptance: 4/4 criteria passed locally.**

### Verified results

| Metric | Actual result |
|---|---:|
| Inner training / validation orders | 7654 / 1914 |
| Inner training negative / positive labels | 7153 / 501 |
| Positive class weight | 14.27744510978044 |
| Parameters | 4289 |
| One-epoch training loss | 1.3281522112102024 |
| One-epoch validation loss | 1.1985012790501555 |
| One-epoch validation PR-AUC | 0.1259394545671333 |
| Best epoch / completed epochs | 7 / 15 |
| Best validation PR-AUC | 0.2713864280795885 |
| LR reductions | 2 |
| Maximum checkpoint reload logit difference | 0.0 |
| Neural checkpoint size (bytes) | 23797 |

| Model | Threshold | Test PR-AUC | Recall | Precision | Cost per 1000 (INR) |
|---|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.10 | 0.337409437 | 0.605095541 | 0.219399538 | 5229.933110368 |
| Neural Network | 0.64 | 0.284494128 | 0.560509554 | 0.213075061 | 5499.581939799 |

The neural threshold was selected from 91 validation-only
cost evaluations; the Stage 2 OOF-selected threshold was retained.
No test-based tuning was performed. Logistic Regression is the
recommended serving model; retain the neural challenger.

Artifact: `models/cancel_mlp.pt`

SHA-256: `8faf86a36b5f124b239b9f0ffedf4e4304923c30ef7c430ab1359dcce6e5fbc8`

The regenerated checkpoint matched the original binary digest in
both check-only and normal CLI execution on the same environment.

### Consolidated reproduction and regression

Commands executed successfully from the repository root:

```powershell
python -m tests.partB_neural_reproduction_checks
python -m tests.partA_assertion_checks
python -m tests.partB_feature_checks
python -m tests.partB_preprocessing_checks
python -m tests.partB_eta_reproduction_checks
python -m tests.partB_cancel_leakage_checks
python -m pip check
python -m scripts.partB_neural
```

The normal CLI command was run in a guarded subprocess with a backup
of the original neural outputs. All 16 protected files remained
unchanged. Check-only reproduction protected 13 files. The standalone
workflow regenerates the complete report, selects the best validation
checkpoint and threshold and evaluates the fixed test comparison.

| Regression group | Actual result |
|---|---|
| Neural snapshot reproduction, all 15 epoch records and frozen artifacts | PASS |
| Part A validation | 12/12 PASS |
| Feature engineering | 10/10 PASS |
| Preprocessing | 8/8 PASS |
| ETA cache-independent reproduction | 7/7 PASS |
| Cancellation leakage | 7/7 PASS |
| Total previous numbered checks | 44/44 PASS |
| Dependency compatibility | No broken requirements found |
| Integrated source integrity | PASS |
| Normal CLI execution and final report/model generation | PASS |

The integrated neural implementation is modular: `src/neural_model.py`,
`src/neural_reporting.py` and `scripts/partB_neural.py`.
The permanent test is `tests/partB_neural_reproduction_checks.py`.
Historical numerical assertions are separate from general training
and report generation.

### Verification limitations

The required fitted preprocessing was reused without refitting.
The inner validation rows indirectly contributed to the original
training-set preprocessing fit. The held-out test set was not used
for model training or threshold tuning. PR-AUC is reported as
average precision. Neural scores are not assumed calibrated.
Business costs are simulated, not actual production savings.

The reproduction evidence is from the existing project environment;
fresh-environment installation and final fresh-clone verification
remain pending. Runtime may vary. Only load trusted serialized
artifacts after checking provenance and checksum.

Final detailed report: `reports/partB_neural_challenger.md`.
No evaluator marks are claimed.

---

### Stage 3 publication follow-up

The preceding Stage 3 section records the historical pre-publication state.
Stage 3 was committed and pushed on 11 December 2026. The verified published
commit on main is `1209c0da306841bec6c1f903d66971dc6052ddbd`.
Local main, origin/main and the live remote matched at that verification;
logged-out public access was confirmed.

---

## Part C - Customer Intelligence

Verification date: 12 December 2026 (IST). Base commit: `1209c0d`.
Environment: Windows 11, Python 3.12.10, existing project virtual environment.
Scope: C1-C5 technical implementation, corrected report and local group acceptance.

### Execution commands

```powershell
python -m scripts.partC_customer_intelligence
python -m tests.partC_segmentation_checks
python -m tests.partC_anomaly_checks
python -m tests.partC_sensitivity_checks
python -m tests.partC_recommender_checks
```

### Actual results and acceptance

| Criterion | Verified evidence | Status |
|---|---|---|
| C1 K comparison and selection | K=2-7, WCSS and definition-based Dunn index; K=3, WCSS 900.642647, Dunn 0.334182 | PASS |
| C2 profiles and PCA | Three named segments (338, 842, 620); all four unscaled means and action in each row; displayed PCA ratio sum 0.9999999999; three PCs for 95% | PASS |
| C3-C4 anomaly detection and limits | Three truth-scored detectors, three contamination rows; 94-word provisional deployment paragraph with skew and masking evidence | PASS |
| C5 collaborative filtering | Full panel sparsity 91.794167%; training-only RMSE; positive top-10 rule; separate full refit and three top-five lists | PASS |

**Part C technical acceptance: 4/4 criteria passed locally.**

| Detector | Flagged | True positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score | 120 | 120 | 1 | 1 | 1 |
| IQR | 156 | 120 | 0.7692307692 | 1 | 0.8695652174 |
| Isolation Forest (0.01) | 120 | 117 | 0.975 | 0.975 | 0.975 |

| Contamination | Flagged | True positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1 | 0.5 | 0.6666666667 |
| 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| 0.02 | 240 | 120 | 0.5 | 1 | 0.6666666667 |

Part A training order-value skewness is 10.577801. Extreme baskets inflate
standard deviation by a factor of 6.292500 relative to the unflagged subset;
no injected anomaly was missed by the Z-score detector in this synthetic dataset.

C5: 19694 ratings, 15755 training and 3939 held out (seed 42). Global-mean
RMSE 1.175104761817; item-based RMSE 1.005450194171 (14.43739938% lower).
Independent comparisons covered all 3939 held-out predictions and 224 candidates.
All 15 final recommendations exclude previously rated restaurants. The report
explains that user 3's actual mean is 2.666667; 4.0 is a weighted prediction,
not the user mean as described in the reference example.

### Actual corrected report and regression output excerpts

```text
C1 workflow completed successfully.
C2 workflow completed successfully.
C3 workflow completed successfully.
C4 workflow completed successfully.
C5 workflow completed successfully.
3. C1 and C3-C5 preserved byte-for-byte: PASS
24. Saved profile table contains all four unscaled means and actions: PASS
Displayed PCA ratio sum: 0.9999999999
25. Saved PCA ratios have sufficient precision and sum to one: PASS
All 25 C1+C2 verification checks passed.
All 16 C3 anomaly verification checks passed.
All 15 C4 sensitivity verification checks passed.
All 15 C5 recommender verification checks passed.
Automated suites: 4/4
Numbered regression checks: 71/71
Acceptance criteria: 4/4
Other repository files unchanged: 51/51
External backups unchanged: 10/10
All 7 consolidated Part C verification checks passed.
```

Corrected report: `reports/partC_customer_intelligence.md`, 16072 bytes.
Raw SHA-256: `9459808420f040ea30bfc90110ef636f6a938a7b7d01fcfb532a4e3feaefc3d5`.
Normalized SHA-256 (LF and trailing-whitespace normalization):
`fe88c31f2acf95226a6501a8dee52faeb60d7b9b2532e7ad884533194aff7117`.
Only C2 presentation changed during group correction; C1 and C3-C5 report
sections are byte-identical to the verified pre-correction report. The original
clustering, PCA and other algorithms are unchanged. Two new report-table
checks raise the segmentation suite from 23 to 25 checks.

### Earlier full regression (before C2 presentation correction)

Actual output excerpts from the 12 December full regression:

```text
Total suites: 10/10
Counted regression checks: 113
Comprehensive neural suite: PASS
Trusted file hashes: 15
Protected repository files unchanged: 52
Original backup files unchanged: 8
All 8 consolidated full project regression checks passed.
All 113 counted regression checks passed.
Comprehensive neural reproduction suite passed.
Dependency compatibility check passed.
No permanent model, dataset, report or source file changed.
```

### Limitations

The acceptance is local and technical. The final cross-Part regression after
C2 correction is recorded separately below when executed. Fresh-environment
installation, final fresh-clone verification, Parts D and E and student
own-analysis/code-understanding review (S5) remain pending before submission.
No evaluator marks or real-world performance are claimed.

### Final cross-Part regression after C2 correction

Executed successfully from the repository root:

```powershell
python -m tests.partA_assertion_checks
python -m tests.partB_feature_checks
python -m tests.partB_preprocessing_checks
python -m tests.partB_eta_reproduction_checks
python -m tests.partB_cancel_leakage_checks
python -m tests.partB_neural_reproduction_checks
python -m tests.partC_segmentation_checks
python -m tests.partC_anomaly_checks
python -m tests.partC_sensitivity_checks
python -m tests.partC_recommender_checks
python -m pip check
```

Actual consolidated verification output:

```text
tests.partA_assertion_checks: 12/12 PASS
tests.partB_feature_checks: 10/10 PASS
tests.partB_preprocessing_checks: 8/8 PASS
tests.partB_eta_reproduction_checks: 7/7 PASS
tests.partB_cancel_leakage_checks: 7/7 PASS
tests.partB_neural_reproduction_checks: Comprehensive reproduction PASS
tests.partC_segmentation_checks: 25/25 PASS
tests.partC_anomaly_checks: 16/16 PASS
tests.partC_sensitivity_checks: 15/15 PASS
tests.partC_recommender_checks: 15/15 PASS

Total suites: 10/10
Counted regression checks: 115/115
Comprehensive neural suite: PASS
Repository file contents unchanged during testing: 52
Dependency compatibility: PASS
No broken requirements found.
```

## Part D consolidated technical verification - 14 December 2026

Executed from the repository root using the local Python environment.

### Reproduction commands

```powershell
python -m scripts.partD_build_index
python -m scripts.partD_retrieval_eval
python -m scripts.partD_triage
python -m scripts.partD_rag_eval
python -m scripts.partD_guardrails_eval
python -m scripts.partD_assistant_eval --collect
python -m scripts.partD_assistant_eval --finalize
```

### Actual reproduction output excerpts

```text
Corpus documents: 18
Embedding shape: (18, 384)
Maximum norm error: 1.1920928955078125e-07
Collection count: 18
D2 index and retrieval assertions: PASS
Evaluated questions: 16
Compared retrievers: 4
Cross-encoder candidate pairs: 160
Selected retriever: Re-ranked
D3 retrieval and evaluation checks: PASS
Evaluation tickets: 100
Few-shot/evaluation text overlap: 0
D1 evaluation and metric consistency checks: PASS
Golden questions: 16
OOS questions: 8
Thresholds evaluated: 6
Selected threshold: 0.3
D4 evaluation checks: PASS
20-prompt injection evaluation: PASS
Harmful-content checks: 7/7 PASS
Output masking and link filtering: 8/8 PASS
D5 evaluation and integration checks: PASS
Evaluated answers: 16
Scoring dimensions: 5
JSON score and reason validation: PASS
Human ratings: 8
Mean absolute difference: 0.125
Within one point: 8 / 8
D6 evaluation and comparison checks: PASS
```

Both D3 failure analyses were regenerated successfully.
All six Part D report sections were retained.

### Live protected assistant checks

The actual `guarded_answer_details` function was called for
a normal policy question, an unrelated geography question,
and a prompt-injection attempt.

Actual output:

```text
Normal question: Cash on delivery is not available for orders above INR 3,000.
Normal question: PASS
Out-of-scope question: I don't have information about that. Please contact support.
Out-of-scope refusal: PASS
Prompt injection refused: PASS
Unsafe input bypassed retrieval: PASS
All 3 live support assistant checks: PASS
```

### Cross-Part regression commands

```powershell
python -m tests.partA_assertion_checks
python -m tests.partB_feature_checks
python -m tests.partB_preprocessing_checks
python -m tests.partB_eta_reproduction_checks
python -m tests.partB_cancel_leakage_checks
python -m tests.partB_neural_reproduction_checks
python -m tests.partC_segmentation_checks
python -m tests.partC_anomaly_checks
python -m tests.partC_sensitivity_checks
python -m tests.partC_recommender_checks
python -m pip check
```

Actual consolidated output:

```text
tests.partA_assertion_checks: PASS
tests.partB_feature_checks: PASS
tests.partB_preprocessing_checks: PASS
tests.partB_eta_reproduction_checks: PASS
tests.partB_cancel_leakage_checks: PASS
tests.partB_neural_reproduction_checks: PASS
tests.partC_segmentation_checks: PASS
tests.partC_anomaly_checks: PASS
tests.partC_sensitivity_checks: PASS
tests.partC_recommender_checks: PASS
Regression suites: 10/10 PASS
Dependency compatibility: PASS
Repository files unchanged: 77
Unexpected file changes: 0
Part A, B and C regression: PASS
Part D file integrity: PASS
```

The nine numerically counted suites passed 115/115 checks.
The comprehensive neural reproduction suite also passed,
using temporary outputs without changing saved repository models.

SHA-256 snapshots of all 77 tracked and nonignored untracked
repository files matched before and after regression testing.

### Acceptance status

Part D technical implementation and local reproduction passed.
Full assignment acceptance is not claimed.

The D4 OOS questions are example-derived and independent
authorship remains pending. D6 ratings were AI-suggested and
entered by the student. The report generator explicitly
discloses this limitation. Independent personal grading is
pending, as is student own-word analysis (S5).

If OOS replacement changes the threshold, affected D4, D6
and Part E checks must be repeated. Saved ratings must not
be reused for changed answers.

Final fresh-clone reproduction, pinned dependencies, API
verification and submission remain pending. No evaluator
marks or production performance are claimed.


---

## Part E — E1: FastAPI service verification

**Verification date:** 16 December 2026 (IST)

**Environment:** Windows, Python 3.12.10, local virtual environment, CPU.

### Dependency and runtime verification

Installed API dependencies:

- FastAPI: 0.168.1
- Starlette: 1.10.0
- Pydantic: 2.14.4
- Pydantic Core: 2.50.5
- Uvicorn: 0.56.0
- HTTPX: 0.29.0
- HTTPX2: 2.18.1

Actual runtime verification:

```text
No broken requirements found.

Health endpoint: PASS (200)
Valid request: PASS (200)
Invalid request: PASS (422)
All API smoke tests passed.
```

### Application syntax and endpoint inspection

```text
API syntax check: PASS

Application: Zomato Order Intelligence Platform
Total project endpoints: 6
GET /
GET /health
GET /info
POST /predict/eta
POST /predict/cancel-risk
POST /support/ask
Endpoint count: PASS
```

### Mandatory API assertions

Execution command:

```powershell
python -m tests.api_checks
```

Actual terminal output:

```text
=== E1 API VERIFICATION ===
Shared build_features: PASS (both pipelines)
Saved cancellation threshold: 0.1
Eligible test orders selected: 5

=== GET ENDPOINTS ===
GET /: PASS (200)
GET /health: PASS (200)
GET /info: PASS (200)
Model names and feature lists: PASS

=== OFFLINE AND API AGREEMENT ===
Order 1: ETA difference=0.000000000000e+00, cancel difference=0.000000000000e+00 | PASS
Order 2: ETA difference=0.000000000000e+00, cancel difference=0.000000000000e+00 | PASS
Order 3: ETA difference=0.000000000000e+00, cancel difference=0.000000000000e+00 | PASS
Order 4: ETA difference=0.000000000000e+00, cancel difference=0.000000000000e+00 | PASS
Order 5: ETA difference=0.000000000000e+00, cancel difference=0.000000000000e+00 | PASS
POST /predict/eta: PASS (200)
POST /predict/cancel-risk: PASS (200)
Maximum ETA difference: 0.000000000000e+00
Maximum cancellation difference: 0.000000000000e+00
Offline/API agreement: PASS (5 orders)

=== INVALID REQUEST TESTS ===
/predict/eta: items=0 rejected (422) | PASS
/predict/cancel-risk: items=0 rejected (422) | PASS
Invalid weather rejected (422): PASS

=== SUPPORT ASSISTANT TESTS ===
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 534.15it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Loading weights: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 41/41 [00:00<00:00, 664.97it/s]
POST /support/ask: PASS (200)
Grounded support answer: PASS
Internal context not exposed: PASS
Prompt injection refused: PASS

=== FINAL RESULT ===
All E1 API checks passed.

API test exit code: 0
```

### Additional API safety verification

A temporary unittest.mock test simulated an unavailable
Chroma directory without modifying the actual index.

Actual terminal output:

```text
=== ADDITIONAL API SAFETY CHECKS ===
Missing Chroma index fallback: PASS
Exact refusal message: PASS
Empty sources: PASS
Input guard during missing index: PASS
Blank support question rejected: PASS
All additional API safety checks passed.

Safety test exit code: 0
```

### Verification summary

- All six required endpoints returned HTTP 200 for valid requests.
- Invalid items and weather inputs returned HTTP 422.
- Both saved pipelines reuse the original build_features function
  and embedded training frequency counts.
- Five complete test orders were used for offline/API comparisons.
- All ten prediction comparisons had zero absolute difference,
  satisfying the required tolerance of 1e-9.
- Cancellation decisions use the saved threshold of 0.10.
- Prompt injection was refused.
- A grounded support answer was verified using FastAPI TestClient.
- Internal retrieval context was not exposed in the API response.
- The simulated missing-index fallback returned the exact safe refusal.
- No model retraining or threshold recalibration was performed.

### Limitations

- Zero prediction differences establish serving consistency for
  the five tested orders, not perfect predictive accuracy.
- The missing-index check was simulated and does not establish
  Docker execution or corrupt-index recovery.
- The Hugging Face unauthenticated-request warning was non-blocking.
- Independent student-authored OOS questions, personal accuracy
  ratings and own-word academic requirements remain pending.
- Full dependency pinning, deployment packaging, monitoring,
  responsible AI checks and fresh-clone verification remain
  part of subsequent tasks.


## Part E — E2: Packaging and Local API Execution

Verification date: 16 December 2026

### Environment and dependency verification

- Python version: 3.12.10.
- Python source files inspected: 44.
- Directly imported external dependencies identified: 13.
- Pinned packages in requirements.txt: 18.
- CPU-only PyTorch version: 2.15.0+cpu.
- CUDA build: None.
- CUDA available: False.

Actual verification output:

```text
All 18 pinned versions match.
Version verification exit code: 0
Dry-run exit code: 0
No broken requirements found.
```

The requirements dry run was performed against the existing local
environment. It does not establish fresh-environment or Linux
container installation compatibility.

### Packaging file verification

```text
requirements.txt: True
.gitignore: True
.dockerignore: True
Dockerfile: True
```

Git exclusion rules were verified for virtual environments,
Python caches, the Chroma store, prediction logs and environment
secrets. Required project paths were not excluded by Git.

### Dockerfile static verification

```text
Slim Python base: PASS
Working directory: PASS
Requirements copied: PASS
Dependencies installed: PASS
Dependency layer ordering: PASS
CPU PyTorch index: PASS
CPU PyTorch version: PASS
Port exposed: PASS
Uvicorn application: PASS
Correct host: PASS
Correct port: PASS
All 11 Dockerfile static checks passed.

Static verification exit code: 0
```

### Docker availability and local execution alternative

Actual environment inspection:

| Component | Observed result |
|---|---|
| Docker CLI | Not found |
| WSL | Not installed |
| Processor virtualization | Enabled |
| SLAT support | Available |
| Hypervisor present | False |
| Installed RAM | 8 GB |
| Total visible memory | 6174988 KiB |
| Free physical memory | 1370504 KiB |

Docker installation was not attempted because of the limited
available memory, additional WSL setup and project time constraints.
The Docker image build could not be executed in the current
environment. Docker installation failure is not claimed.

The local Uvicorn alternative was selected on 16 December 2026.
The required Dockerfile and .dockerignore are retained for review
and future container execution.

### Actual local Uvicorn execution

Command executed from the repository root:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Actual terminal output:

```text
INFO:     Started server process [12648]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     127.0.0.1:59672 - "GET /health HTTP/1.1" 200 OK
INFO:     127.0.0.1:59672 - "GET /favicon.ico HTTP/1.1" 404 Not Found
INFO:     Shutting down
INFO:     Waiting for application shutdown.
INFO:     Application shutdown complete.
INFO:     Finished server process [12648]
```

Health endpoint response observed in the browser:

```json
{"status":"ok"}
```

The favicon request was generated automatically by the browser.
A favicon endpoint is not required and its absence does not
indicate an API health failure.

The API was bound to localhost for local verification.
The Dockerfile retains the required host 0.0.0.0 and port 8000.

### Verification summary

| Check | Result |
|---|---|
| Pinned dependency versions | PASS - 18/18 |
| Existing dependency compatibility | PASS |
| Required packaging files | PASS - 4/4 |
| Git exclusion checks | PASS |
| Dockerfile static checks | PASS - 11/11 |
| Local Uvicorn startup | PASS |
| HTTP health check | PASS - 200 OK |
| Local server shutdown | PASS |
| Docker image build and run | Not executed |
| Fresh-environment installation | Pending final verification |

The Docker build and runtime compatibility remain unverified.
The container excludes the local Chroma store, so support requests
without a rebuilt index are expected to return the configured
refusal response. This behaviour was tested locally in E1 using
a simulated missing index, not inside a Docker container.


## Part E — E3: Release Gates

Verification date: 16 December 2026

### Implementation

The release gates are implemented in `mlops/pipeline_gates.py`.

The three reusable functions are:

- `data_quality_gate()`
- `model_gate()`
- `output_gate()`

The script uses the existing saved model pipelines and
their fitted preprocessing without retraining or refitting.

The expected feature counts are 19 engineered features
and 30 transformed features for both saved pipelines.

The default minimum minority-class share is 5 percent.

The minority-share threshold is configurable because some
naturally rare events have a legitimate positive rate below
5 percent, requiring a justified lower threshold.

The release workflow uses a fail-fast approach: if a gate
fails, subsequent gates are skipped and the process returns
a non-zero exit status.

### Normal passing run

Command:

```powershell
python -m mlops.pipeline_gates
```

Actual terminal output:

```text
=== ZOMATO ORDER INTELLIGENCE RELEASE GATES ===
Training orders: 9568
Test orders: 2392

=== ETA DATA-QUALITY GATE ===
PASS: Cancellation target contains both binary classes
PASS: Minority share: 6.5426%; minimum: 5.00%
PASS: Constant raw features: []
PASS: Engineered feature count: 19; expected: 19
PASS: Missing cells after imputation: 0
PASS: Transformed feature count: 30; expected: 30
PASS: All transformed feature values are finite
PASS: Constant transformed features: []
ETA DATA-QUALITY GATE: PASS

=== CANCELLATION DATA-QUALITY GATE ===
PASS: Cancellation target contains both binary classes
PASS: Minority share: 6.5426%; minimum: 5.00%
PASS: Constant raw features: []
PASS: Engineered feature count: 19; expected: 19
PASS: Missing cells after imputation: 0
PASS: Transformed feature count: 30; expected: 30
PASS: All transformed feature values are finite
PASS: Constant transformed features: []
CANCELLATION DATA-QUALITY GATE: PASS

=== MODEL PERFORMANCE GATE ===
PASS: ETA predictions contain no NaN or infinity
PASS: Cancellation probabilities contain no NaN
PASS: All probabilities are finite and within [0, 1]
INFO: ETA baseline RMSE: 14.749624 minutes
INFO: ETA model RMSE: 5.581987 minutes
PASS: ETA RMSE reduction: 62.1551%; minimum: 30.00%
PASS: Test cancellation target contains both binary classes
INFO: Test positive rate: 0.065635
PASS: Cancellation PR-AUC: 0.337409; minimum: 0.131271
MODEL PERFORMANCE GATE: PASS

Saved cancellation threshold: 0.1

=== OUTPUT QUALITY GATE ===
PASS: All ETA predictions are finite
PASS: All ETA predictions are strictly positive
INFO: Minimum ETA prediction: 22.039548 minutes
INFO: Maximum ETA prediction: 136.703699 minutes
PASS: Cancellation labels contain only 0 or 1
INFO: Unflagged orders: 1959
INFO: Flagged orders: 433
OUTPUT QUALITY GATE: PASS

=== FINAL RELEASE DECISION ===
Data-quality gate: PASS
Model performance gate: PASS
Output quality gate: PASS
RELEASE APPROVED: All three gates passed.

Release gate exit code: 0
```

### Deliberately failing run

Command:

```powershell
python -m mlops.pipeline_gates --simulate-bad-data
```

The simulation sets the `items` column to 1 in an
in-memory copy of the training dataset.

Actual terminal output:

```text
=== ZOMATO ORDER INTELLIGENCE RELEASE GATES ===
Training orders: 9568
Test orders: 2392
SIMULATION: Training items feature set to a constant in memory.
Original dataset files are unchanged.

=== ETA DATA-QUALITY GATE ===
PASS: Cancellation target contains both binary classes
PASS: Minority share: 6.5426%; minimum: 5.00%
FAIL: Constant raw features: ['items']
PASS: Engineered feature count: 19; expected: 19
PASS: Missing cells after imputation: 0
PASS: Transformed feature count: 30; expected: 30
PASS: All transformed feature values are finite
FAIL: Constant transformed features: ['num__items']
ETA DATA-QUALITY GATE: FAIL

=== CANCELLATION DATA-QUALITY GATE ===
PASS: Cancellation target contains both binary classes
PASS: Minority share: 6.5426%; minimum: 5.00%
FAIL: Constant raw features: ['items']
PASS: Engineered feature count: 19; expected: 19
PASS: Missing cells after imputation: 0
PASS: Transformed feature count: 30; expected: 30
PASS: All transformed feature values are finite
FAIL: Constant transformed features: ['num__items']
CANCELLATION DATA-QUALITY GATE: FAIL

Model and output gates: SKIPPED
RELEASE BLOCKED: Data-quality gate failed.

Deliberate failure exit code: 1
Failure exit-code verification: PASS
```

The deliberate failure was correctly detected in both
the raw input and transformed feature representations.

### Additional output safety tests

Actual terminal output:

```text
Negative ETA: correctly rejected
Zero ETA: correctly rejected
Invalid label: correctly rejected
NaN ETA: correctly rejected
Mismatched counts: correctly rejected

All 5 additional negative tests passed.
Output quality gate verification completed.

Test exit code: 0
```

### Original file integrity

SHA-256 hashes were compared before and after the
deliberately failing run.

Actual verification output:

```text
train.csv: UNCHANGED
test.csv: UNCHANGED
eta_pipeline.joblib: UNCHANGED
cancel_pipeline.joblib: UNCHANGED
cancel_threshold.json: UNCHANGED
```

The Git diff for data/, models/ and src/features.py
showed no tracked changes.

### Verification summary

| Check | Actual result |
|---|---|
| Python syntax | PASS |
| ETA data-quality gate | PASS |
| Cancellation data-quality gate | PASS |
| Model performance gate | PASS |
| Output quality gate | PASS |
| Normal release process | Exit code 0 |
| Deliberate failure process | Exit code 1 |
| Named failure reasons | Present |
| Additional negative output tests | 5/5 passed |
| Original file integrity | 5/5 unchanged |

All required release-gate conditions passed on the
current valid dataset and saved models. The simulated
invalid dataset was correctly rejected.

These checks establish release eligibility under the
implemented gate criteria, not a guarantee of future
production performance.

## Part E — E4: Structured Logging and Monitoring

Verification date: 16 December 2026 (IST).

### Implementation

- Monitoring and structured logging: mlops/monitoring.py
- FastAPI integration: app/main.py
- Runnable simulation: scripts/partE_monitoring.py
- Runtime logs: logs/predictions.jsonl

PredictionMonitor maintains successful prediction and error
counters, a rolling gauge of the latest 100 successful
cancellation flags, and a bounded latency distribution.

PredictionLogger appends one JSON line per predictive request
using an explicit field allow-list and UTC timestamps.

The runtime log is excluded from Git by the logs/ rule
in .gitignore.

The middleware monitors POST requests to /predict/eta and
/predict/cancel-risk. Health, information and support
requests are not included in prediction monitoring.

### Confidence definitions

ETA confidence is a model-level approximation derived
from the training-validation RMSE in the FINAL experiment
row, assuming normal zero-centred errors and a tolerance
of plus or minus 10 minutes.

The observed ETA confidence proxy was 0.935389913881035.

For cancellation, confidence is the predicted cancellation
probability for a flagged decision and one minus that
probability for an unflagged decision.

These values are not independently calibrated per-order
confidence estimates.

Failed requests have null prediction, confidence and flag
fields.

### Monitoring and logging unit tests

Actual verification results:

| Check | Result |
|---|---|
| Monitoring module printed checks | 11 passed |
| Rolling last-100 gauge | PASS |
| Counter integrity | PASS |
| Bounded latency storage | PASS |
| JSON Lines parsing | PASS |
| Append mode | PASS |
| Exact field allow-list | PASS |
| UTC timestamps | PASS |
| Invalid log inputs rejected | 10/10 |
| Temporary file cleanup | PASS |
| Monitoring test exit code | 0 |
| Structured logging test exit code | 0 |

### API integration smoke test

Actual results:

| Check | Result |
|---|---|
| Successful predictions | 2 |
| Failed prediction requests | 1 |
| New log records | 3 |
| ETA endpoint | HTTP 200 |
| Cancellation endpoint | HTTP 200 |
| Invalid prediction request | HTTP 422 |
| Health endpoint preserved | PASS |
| Prediction and confidence logging | PASS |
| Smoke test exit code | 0 |

### 200-request API monitoring simulation

Execution command:

```powershell
python -m scripts.partE_monitoring
```

Random seed: 42.

The simulation selected 120 complete test orders without
replacement, sent 80 ETA requests and 120 cancellation
requests using FastAPI TestClient, and did not retrain
or refit either saved model.

Actual terminal output:

```text
Random seed: 42
Selected test orders: 120
Planned ETA requests: 80
Planned cancellation requests: 120
Planned total requests: 200

Initial monitoring state: PASS
Requests completed: 40 / 200
Requests completed: 80 / 200
Requests completed: 120 / 200
Requests completed: 160 / 200
Requests completed: 180 / 200
Requests completed: 200 / 200

All 200 HTTP requests succeeded: PASS
Prediction and error counters: PASS
Last-100 cancellation gauge: PASS
Exactly 200 new JSON log records: PASS
Previous log records preserved: PASS
Log field allow-list: PASS
API and log prediction agreement: PASS
Logged confidence values: PASS
Endpoint request counts: PASS
Independent latency verification: PASS
```

### Actual monitoring metrics

| Metric | Actual result |
|---|---:|
| Total requests | 200 |
| Successful predictions | 200 |
| Errors | 0 |
| ETA requests | 80 |
| Cancellation requests | 120 |
| New JSON log records | 200 |
| Latency observations | 200 |
| Overall flagged cancellation predictions | 15/120 |
| Latest cancellation window | 100 |
| Flags in latest window | 12 |
| Rolling flagged share | 12.00% |

### Latency distribution

| Metric | Actual milliseconds |
|---|---:|
| Mean | 29.309716 |
| P50 | 25.420200 |
| P95 | 47.991955 |
| P99 | 62.533832 |

P99 matters more than average latency when assessing slow
request experiences because the average can hide unusually
slow responses that affect a small but important group of users.

The measurements are from the same verified sequential
local TestClient run. They measure middleware processing
through response preparation, excluding logging overhead
and external network transfer.

### 20 actual JSON log lines

The following lines are copied unchanged from the original
verified 200-request simulation.

```json
{"timestamp":"2026-12-16T12:25:08.750131+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":51.37731280915186,"confidence":0.935389913881035,"confidence_type":"eta_validation_error_proxy","latency_ms":206.63020000210963,"status_code":200,"flag":null}
{"timestamp":"2026-12-16T12:25:08.782650+00:00","model_version":"b9dac7e54604","endpoint":"/predict/cancel-risk","prediction":0.021789732773616597,"confidence":0.9782102672263834,"confidence_type":"cancel_decision_probability","latency_ms":24.909900006605312,"status_code":200,"flag":0}
{"timestamp":"2026-12-16T12:25:08.812749+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":57.548595607100566,"confidence":0.935389913881035,"confidence_type":"eta_validation_error_proxy","latency_ms":24.50839997618459,"status_code":200,"flag":null}
{"timestamp":"2026-12-16T12:25:08.849261+00:00","model_version":"b9dac7e54604","endpoint":"/predict/cancel-risk","prediction":0.07237329816808802,"confidence":0.927626701831912,"confidence_type":"cancel_decision_probability","latency_ms":30.08409999893047,"status_code":200,"flag":0}
{"timestamp":"2026-12-16T12:25:08.883103+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":45.13095106163777,"confidence":0.935389913881035,"confidence_type":"eta_validation_error_proxy","latency_ms":26.549199974397197,"status_code":200,"flag":null}
{"timestamp":"2026-12-16T12:25:08.962266+00:00","model_version":"b9dac7e54604","endpoint":"/predict/cancel-risk","prediction":0.006194489731046961,"confidence":0.993805510268953,"confidence_type":"cancel_decision_probability","latency_ms":71.2984999991022,"status_code":200,"flag":0}
{"timestamp":"2026-12-16T12:25:09.030594+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":37.34162083019795,"confidence":0.935389913881035,"confidence_type":"eta_validation_error_proxy","latency_ms":57.4862000066787,"status_code":200,"flag":null}
{"timestamp":"2026-12-16T12:25:09.079751+00:00","model_version":"b9dac7e54604","endpoint":"/predict/cancel-risk","prediction":0.0849493882153236,"confidence":0.9150506117846764,"confidence_type":"cancel_decision_probability","latency_ms":39.61070001241751,"status_code":200,"flag":0}
{"timestamp":"2026-12-16T12:25:09.139199+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":48.58431710275451,"confidence":0.935389913881035,"confidence_type":"eta_validation_error_proxy","latency_ms":44.98170001897961,"status_code":200,"flag":null}
{"timestamp":"2026-12-16T12:25:09.184520+00:00","model_version":"b9dac7e54604","endpoint":"/predict/cancel-risk","prediction":0.011675409016242155,"confidence":0.9883245909837578,"confidence_type":"cancel_decision_probability","latency_ms":39.04360000160523,"status_code":200,"flag":0}
{"timestamp":"2026-12-16T12:25:09.234240+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":60.08488473823368,"confidence":0.935389913881035,"confidence_type":"eta_validation_error_proxy","latency_ms":36.19459999026731,"status_code":200,"flag":null}
{"timestamp":"2026-12-16T12:25:09.271967+00:00","model_version":"b9dac7e54604","endpoint":"/predict/cancel-risk","prediction":0.067448270566375,"confidence":0.932551729433625,"confidence_type":"cancel_decision_probability","latency_ms":31.16399998543784,"status_code":200,"flag":0}
{"timestamp":"2026-12-16T12:25:09.310979+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":81.46200518655256,"confidence":0.935389913881035,"confidence_type":"eta_validation_error_proxy","latency_ms":32.12389998952858,"status_code":200,"flag":null}
{"timestamp":"2026-12-16T12:25:09.352913+00:00","model_version":"b9dac7e54604","endpoint":"/predict/cancel-risk","prediction":0.06275506866565475,"confidence":0.9372449313343453,"confidence_type":"cancel_decision_probability","latency_ms":33.988700015470386,"status_code":200,"flag":0}
{"timestamp":"2026-12-16T12:25:09.392870+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":63.40927717696217,"confidence":0.935389913881035,"confidence_type":"eta_validation_error_proxy","latency_ms":33.50369998952374,"status_code":200,"flag":null}
{"timestamp":"2026-12-16T12:25:09.440585+00:00","model_version":"b9dac7e54604","endpoint":"/predict/cancel-risk","prediction":0.08032595225891473,"confidence":0.9196740477410853,"confidence_type":"cancel_decision_probability","latency_ms":40.50400000414811,"status_code":200,"flag":0}
{"timestamp":"2026-12-16T12:25:09.480707+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":59.84151525196813,"confidence":0.935389913881035,"confidence_type":"eta_validation_error_proxy","latency_ms":35.153399978298694,"status_code":200,"flag":null}
{"timestamp":"2026-12-16T12:25:09.514886+00:00","model_version":"b9dac7e54604","endpoint":"/predict/cancel-risk","prediction":0.04072765829970936,"confidence":0.9592723417002906,"confidence_type":"cancel_decision_probability","latency_ms":25.132000009762123,"status_code":200,"flag":0}
{"timestamp":"2026-12-16T12:25:09.555834+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":36.46557527824758,"confidence":0.935389913881035,"confidence_type":"eta_validation_error_proxy","latency_ms":34.56430000369437,"status_code":200,"flag":null}
{"timestamp":"2026-12-16T12:25:09.602682+00:00","model_version":"b9dac7e54604","endpoint":"/predict/cancel-risk","prediction":0.1344943096838329,"confidence":0.1344943096838329,"confidence_type":"cancel_decision_probability","latency_ms":39.50110002188012,"status_code":200,"flag":1}
```

Actual simulation completion:

```text
All 200 API monitoring requests verified.
All monitoring simulation checks passed.

Simulation exit code: 0
```

### E1 API regression after monitoring integration

Execution command:

```powershell
python -m tests.api_checks
```

Actual verification results:

| Check | Result |
|---|---|
| Shared build_features | PASS |
| Saved cancellation threshold | 0.10 |
| All six API endpoints | PASS |
| Offline/API agreement | 5 orders |
| Maximum ETA absolute difference | 0.0 |
| Maximum cancellation probability difference | 0.0 |
| Invalid items and weather | HTTP 422 |
| Grounded support answer | PASS |
| Internal context protection | PASS |
| Prompt injection refusal | PASS |
| E1 regression exit code | 0 |

### Privacy, error handling and recovery

Actual terminal output:

```text
Unauthorized request fields rejected: PASS (422)
Simulated internal model failure: PASS (500)
Normal prediction after failure: PASS (200)
Health endpoint preserved: PASS
Success and error counters: PASS
Failed cancellation excluded from gauge: PASS
Exactly three new log records: PASS
HTTP status recording: PASS
Failed request null fields: PASS
Safe log schema and timestamps: PASS
No synthetic personal-data marker in logs: PASS
No synthetic API key in logs: PASS
No raw internal exception message in logs: PASS
No raw request body in logs: PASS
Recovery prediction and log agreement: PASS
Previous runtime logs preserved: PASS
```

Actual error and recovery counters:

| Metric | Actual result |
|---|---:|
| Successful predictions | 1 |
| Errors | 2 |
| Total requests | 3 |
| Successful cancellation window count | 0 |
| Cancellation flagged share | null |
| New JSON log records | 3 |

Actual error and recovery log records:

```json
{"timestamp":"2026-12-16T12:26:56.608608+00:00","model_version":"b9dac7e54604","endpoint":"/predict/cancel-risk","prediction":null,"confidence":null,"confidence_type":null,"latency_ms":4.5757999760098755,"status_code":422,"flag":null}
{"timestamp":"2026-12-16T12:26:56.619319+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":null,"confidence":null,"confidence_type":null,"latency_ms":5.458500003442168,"status_code":500,"flag":null}
{"timestamp":"2026-12-16T12:26:56.795690+00:00","model_version":"c90620421f76","endpoint":"/predict/eta","prediction":50.15845252736105,"confidence":0.935389913881035,"confidence_type":"eta_validation_error_proxy","latency_ms":169.75259999162517,"status_code":200,"flag":null}
```

Actual test completion:

```text
All E4 privacy and error handling tests passed.

Privacy and error test exit code: 0
```

### File integrity and Git exclusion

The runtime log exclusion was verified by git check-ignore:

```text
.gitignore:17:logs/     logs/predictions.jsonl
```

The Git diff for data/, models/ and src/features.py
showed no tracked changes.

### Limitations and technical decisions

- Monitoring counters and rolling windows are process-local
  and reset when the application restarts.
- The cancellation gauge retains the latest 100 successful
  cancellation flags.
- The latency window retains up to 10,000 measurements.
- Flagged share is predicted risk, not actual cancellation rate.
- The latency results are from sequential local requests,
  not concurrent production traffic.
- Confidence values are approximations, not independently
  calibrated confidence estimates.
- Disk-write failures and multi-worker production logging
  behavior have not been verified.
- Privacy checks cover the structured prediction log and
  tested synthetic inputs, not every external logging system.

All required E4 monitoring metric types, structured logging,
the 200-request simulation and the 20 actual sample log
lines were implemented and verified locally.


## Part E — E5: Drift Detection

Verification date: 16 December 2026 (IST).

### Implementation

The drift detection workflow is implemented in mlops/drift.py.

Execution command:

    python -m mlops.drift

The reference dataset is data/train.csv and the current
dataset is data/test.csv. Both retain their original
missing values.

Six numeric inputs are monitored using the two-sample
Kolmogorov-Smirnov test and Population Stability Index.

Weather is monitored using categorical PSI.

The prep_time_min input is monitored but explicitly
labelled Not a model feature, consistent with the
Part B feature availability decision.

### Dataset inspection

| Item | Actual result |
|---|---|
| Training dataset | 9568 rows, 17 columns |
| Test dataset | 2392 rows, 17 columns |
| Numeric inputs available | 6/6 |
| Weather categories | 4 |
| NumPy version | 2.5.5 |
| pandas version | 3.1.2 |
| SciPy version | 1.18.1 |
| Inspection exit code | 0 |

| Numeric feature | Training missing | Test missing | Actual bins |
|---|---:|---:|---:|
| items | 0 | 0 | 6 |
| order_value_inr | 0 | 0 | 10 |
| distance_km | 388 | 91 | 10 |
| prep_time_min | 286 | 74 | 10 |
| rider_load | 281 | 78 | 5 |
| promo_used | 0 | 0 | 1 |

### Drift calculation methodology

- The KS test uses scipy.stats.ks_2samp with a two-sided
  alternative and automatic method selection.
- Numeric missing observations are ignored.
- Numeric PSI starts with ten reference-quantile bins.
- Duplicate quantile edges are removed.
- Outer boundaries are extended to negative and positive
  infinity to retain out-of-reference-range observations.
- Empty-bin proportions are replaced with 1e-4.
- Nonempty proportions are unchanged.
- PSI is the sum of (actual share minus expected share)
  multiplied by the natural logarithm of their ratio.
- Weather uses clear, rain, heavy_rain and missing
  as four fixed categories.
- Categorical weather KS is not applicable.

The assignment thresholds are:

| PSI | Classification |
|---|---|
| Below 0.1 | No drift |
| 0.1 to 0.2 inclusive | Monitor |
| Above 0.2 | Significant drift |

### Numeric unit-test verification

The initial syntax check passed with exit code 0.

An initial synthetic duplicate-quantile assertion failed
because the expected bin count did not account for
interpolated quantile boundaries.

The initial test exited with status 1.

The synthetic test inputs and expectations were corrected.
The drift implementation and the original datasets were
not modified as part of this correction.

Actual successful retest:

```text
Identical distributions: PASS
Strong numerical drift detected: PASS
Out-of-range bin coverage: PASS
Numeric missing values ignored: PASS
Duplicate quantile edges removed: PASS
Interpolated quantile boundaries: PASS
Single-bin PSI equals zero: PASS
KS detects binary proportion change: PASS
Independent PSI formula agreement: PASS
Empty-bin smoothing: PASS
PSI classification boundaries: PASS
Invalid numeric inputs rejected: PASS

All numeric drift unit tests passed.

Actual bin counts for all six features: PASS
Numeric observation counts: PASS
Numeric drift result validation: PASS

All E5 numeric drift checks passed.

Retest exit code: 0
```

### Categorical weather verification

Actual terminal output:

```text
Missing weather retained as category: PASS
Identical categorical distributions: PASS
Four fixed categories: PASS
Categorical KS correctly not applicable: PASS
Significant categorical drift detected: PASS
Absent-category smoothing: PASS
Unknown weather category rejected: PASS
Empty categorical input rejected: PASS

All categorical weather unit tests passed.

Actual weather category counts: PASS
Independent weather PSI formula: PASS
Weather population share totals: PASS

Actual categories: 4
Weather PSI: 0.000681698
Drift classification: No drift

All E5 categorical weather checks passed.

Test exit code: 0
```

### Controlled shifted test simulation

The shifted dataset is an in-memory deep copy.

Every observed distance is increased by 4 km, while
missing distances remain missing.

Random seed 42 and sampling without replacement are
used to relabel non-heavy-rain rows, including missing
weather, until the heavy-rain share reaches 25 percent.

| Metric | Actual result |
|---|---:|
| Shifted dataset rows | 2392 |
| Shifted dataset columns | 17 |
| Observed distances shifted | 2301 |
| Missing distances preserved | 91 |
| Original mean distance (km) | 4.157206 |
| Shifted mean distance (km) | 8.157206 |
| Original heavy-rain rows | 184 |
| Eligible weather rows | 2208 |
| Relabelled rows | 414 |
| Final heavy-rain rows | 598 |
| Final heavy-rain share | 25.00% |
| Other columns unchanged | 15 |

### Weather category counts

| Category | Training reference | Original test | Shifted test | Relabelled from |
|---|---:|---:|---:|---:|
| clear | 6566 | 1670 | 1353 | 317 |
| rain | 2053 | 492 | 400 | 92 |
| heavy_rain | 756 | 184 | 598 | 0 |
| missing | 193 | 46 | 41 | 5 |

Actual shifted-dataset verification:

```text
Original test DataFrame unchanged: PASS
Shifted dataset shape preserved: PASS
All 2301 observed distances increased by 4 km: PASS
All 91 missing distances preserved: PASS
Exactly 414 weather rows relabelled: PASS
Exactly 598 heavy-rain rows: PASS
Heavy-rain share equals 25 percent: PASS
Existing heavy-rain rows preserved: PASS
Missing weather included in eligible population: PASS
All other 15 columns unchanged: PASS
Random seed 42 reproducibility: PASS
Significant shifted distance drift detected: PASS
Original dataset SHA-256 hashes unchanged: PASS

All E5 shifted dataset checks passed.

Test exit code: 0
```

### Table A: Training reference vs original test

| Feature | Feature status | Reference n | Current n | Bins | KS statistic | KS p-value | PSI | Drift |
|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Model feature | 9568 | 2392 | 6 | 0.008047659 | 9.996196958e-01 | 0.000743792 | No drift |
| order_value_inr | Model feature | 9568 | 2392 | 10 | 0.013273411 | 8.861135851e-01 | 0.001676477 | No drift |
| distance_km | Model feature | 9180 | 2301 | 10 | 0.014176843 | 8.470733758e-01 | 0.003085176 | No drift |
| prep_time_min | Not a model feature | 9282 | 2318 | 10 | 0.014360506 | 8.323813025e-01 | 0.002971268 | No drift |
| rider_load | Model feature | 9287 | 2314 | 5 | 0.004768657 | 1.000000000e+00 | 0.000899002 | No drift |
| promo_used | Model feature | 9568 | 2392 | 1 | 0.008047659 | 9.996196958e-01 | 0.000000000 | No drift |
| weather | Model feature | 9568 | 2392 | 4 | N/A | N/A | 0.000681698 | No drift |

### Table B: Training reference vs shifted test

| Feature | Feature status | Reference n | Current n | Bins | KS statistic | KS p-value | PSI | Drift |
|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Model feature | 9568 | 2392 | 6 | 0.008047659 | 9.996196958e-01 | 0.000743792 | No drift |
| order_value_inr | Model feature | 9568 | 2392 | 10 | 0.013273411 | 8.861135851e-01 | 0.001676477 | No drift |
| distance_km | Model feature | 9180 | 2301 | 10 | 0.617844614 | 3.409052956e-321 | 4.894525197 | Significant drift |
| prep_time_min | Not a model feature | 9282 | 2318 | 10 | 0.014360506 | 8.323813025e-01 | 0.002971268 | No drift |
| rider_load | Model feature | 9287 | 2314 | 5 | 0.004768657 | 1.000000000e+00 | 0.000899002 | No drift |
| promo_used | Model feature | 9568 | 2392 | 1 | 0.008047659 | 9.996196958e-01 | 0.000000000 | No drift |
| weather | Model feature | 9568 | 2392 | 4 | N/A | N/A | 0.232558804 | Significant drift |

### Complete workflow verification

Actual terminal output:

```text
Original significant drift features: []
Shifted significant drift features: ['distance_km', 'weather']
All six numeric inputs monitored: PASS
Four-category weather PSI: PASS
Actual bin counts reported: PASS
Excluded model feature identified: PASS
Original comparison has no significant drift: PASS
Shifted distance shows significant drift: PASS

All E5 drift comparison checks passed.

Drift analysis exit code: 0
```

### Final acceptance and integrity tests

Actual terminal output:

```text
data/train.csv SHA-256: PASS
data/test.csv SHA-256: PASS
Exact seven-feature coverage: PASS
Actual bin counts in both tables: PASS
Excluded model input correctly labelled: PASS
Numeric missing-value handling: PASS
Categorical missing-value handling: PASS
Independent PSI agreement for all 14 rows: PASS
All five unshifted feature results unchanged: PASS
Official original-data drift threshold: PASS
Official shifted-distance drift threshold: PASS
Only intended shifted features significant: PASS
Exact controlled shift reproduced: PASS
Repeated drift results identical: PASS
Original DataFrames unchanged: PASS
data/train.csv SHA-256: PASS
data/test.csv SHA-256: PASS

Original significant drift features: 0
Shifted significant drift features: ['distance_km', 'weather']
Distance PSI: 4.894525197
Weather PSI: 0.232558804

All E5 final acceptance and integrity tests passed.

Acceptance test exit code: 0
```

### Original dataset integrity

SHA-256 values, unchanged since initial E5 inspection:

| Dataset | SHA-256 |
|---|---|
| data/train.csv | 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411 |
| data/test.csv | 7efa4fba692c32f4277c14718c4eb686a9bb0ebaa07d390e413f9f4f007cdaed |

Git diff showed no tracked changes in data/, models/
or src/features.py.

The existing E4 runtime prediction log remains excluded
by the logs/ rule in .gitignore.

### Proposed retraining rule

When PSI is between 0.1 and 0.2 inclusive, increase monitoring frequency and investigate data quality, and when PSI exceeds 0.2, investigate the affected input and evaluate model performance on recent labelled orders.

If significant drift persists and the evaluation confirms meaningful performance degradation, retrain using representative recent data and release the replacement model only after validation, fairness checks and all release gates pass.

### Limitations and technical decisions

- PSI measures marginal input distribution changes,
  not model performance degradation directly.
- The single-bin PSI for promo_used is zero by definition
  under the assignment's binning convention; KS still
  provides information about binary proportion changes.
- Numeric missing values are excluded from KS and PSI,
  so changes in numeric missingness require separate
  monitoring.
- The shifted dataset is a controlled synthetic scenario,
  not evidence of real production drift.
- Random selection uses NumPy default_rng with seed 42.
- No original dataset was overwritten.
- No model was retrained or tuned using the test data.
- The retraining rule is a proposed operational policy,
  not an automatically implemented retraining service.

Both official drift tables were generated and verified
locally. All seven monitored inputs are below the
significant-drift threshold in the original comparison,
and shifted distance_km exceeds the required threshold.


## Part E — E6: Threshold consistency correction

Verification date: 16 December 2026 (IST).

### Issue identified

During the E6 city fairness evaluation, the original
Part B cancellation decision used probability > threshold,
whereas the API and release gates used probability >= threshold.

The associated API and monitoring tests also used
the inclusive comparison.

The original test dataset contained zero probabilities
exactly equal to the saved threshold of 0.10.

Consequently, both operators produced identical decisions
on all 2392 original test orders. However, the inconsistent
boundary convention could produce different future decisions.

### Decision and correction

The original Part B strict greater-than convention
was retained across the affected components.

The user delegated the technical correction decision.

| File | Previous comparison | Corrected comparison |
|---|---|---|
| app/main.py | probability >= threshold | probability > threshold |
| mlops/pipeline_gates.py | cancel_probabilities >= threshold | cancel_probabilities > threshold |
| scripts/partE_monitoring.py | inclusive threshold | strict threshold |
| tests/api_checks.py | inclusive threshold | strict threshold |

The cancellation threshold remains 0.10.

Four exact byte-level replacements were applied after
preflight syntax validation. Read-back verification
passed for all four files.

SHA-256 verification confirmed that ten protected
files were unchanged, including the original datasets,
saved pipelines, threshold artifact, shared feature
engineering and Part B scripts.

Actual correction exit code: 0.
Actual syntax verification exit code: 0.

### Permanent boundary regression tests

Command:

    python -m tests.partE_threshold_checks

The test uses the nearest representable floating-point
values below and above the saved threshold, together
with a value exactly equal to it.

The API receives temporary mocked model probabilities
during this test. The saved model is not modified.

Actual terminal output:

```
Saved threshold: 0.1
Part B threshold boundary: PASS
E6 fairness threshold boundary: PASS
Release gate threshold expression: PASS
API Below: p=0.099999999999999992, flag=0 - PASS
API Equal: p=0.10000000000000001, flag=0 - PASS
API Above: p=0.10000000000000002, flag=1 - PASS
Original datasets and model artifacts unchanged: PASS

All cancellation threshold boundary checks passed.

Boundary test exit code: 0
```

The release-gate expression is tested separately at
the boundary. The complete release-gate workflow
is verified in the following regression run.

### Affected component regression verification

| Component | Command | Actual exit code | Result |
|---|---|---:|---|
| E1 | python -m tests.api_checks | 0 | PASS |
| E3 normal | python -m mlops.pipeline_gates | 0 | PASS |
| E3 deliberate failure | python -m mlops.pipeline_gates --simulate-bad-data | 1 | Expected release rejection |
| E4 | python -m scripts.partE_monitoring | 0 | PASS |
| E6 | python -m src.responsible_ai | 0 | PASS |

#### E1 regression evidence

All six API endpoints returned HTTP 200 for valid
requests. Invalid items and weather were rejected
with HTTP 422.

Five test orders reproduced both offline predictions
with maximum absolute differences of 0.0.

Grounded support answers, internal context exclusion
and prompt injection refusal were verified.

Actual final output:

```
All E1 API checks passed.
E1 regression exit code: 0
```

#### E3 regression evidence

| Metric | Actual result |
|---|---:|
| Training minority share | 6.5426% |
| Missing cells after imputation | 0 |
| Engineered features | 19 |
| Transformed features | 30 |
| ETA baseline RMSE | 14.749624 |
| ETA model RMSE | 5.581987 |
| ETA RMSE reduction | 62.1551% |
| Cancellation PR-AUC | 0.337409 |
| Minimum required PR-AUC | 0.131271 |
| Flagged orders | 433 |
| Unflagged orders | 1959 |

Actual passing output:

```
Data-quality gate: PASS
Model performance gate: PASS
Output quality gate: PASS
RELEASE APPROVED: All three gates passed.

E3 normal gate exit code: 0
```

The deliberately invalid in-memory dataset produced
constant items and num__items features in both pipelines.

Actual deliberate failure output:

```
Model and output gates: SKIPPED
RELEASE BLOCKED: Data-quality gate failed.

E3 deliberate failure exit code: 1
```

#### E4 regression evidence

The monitoring simulation was repeated with seed 42.
All ten printed monitoring checks passed.

| Metric | Actual regression result |
|---|---:|
| Total requests | 200 |
| Successful predictions | 200 |
| Prediction errors | 0 |
| ETA requests | 80 |
| Cancellation requests | 120 |
| New JSON log records | 200 |
| Flagged cancellation predictions | 15 |
| Last-100 cancellation flags | 12 |
| Last-100 flagged share | 12.00% |
| Mean latency (ms) | 23.948161 |
| P50 latency (ms) | 23.101450 |
| P95 latency (ms) | 29.105800 |
| P99 latency (ms) | 40.007077 |

The new monitoring run began with the first logged
timestamp 2026-12-16T13:09:47.488458+00:00.

Previous runtime records and the original E4 report
and verification evidence were preserved.

Actual final output:

```
All 200 API monitoring requests verified.
All monitoring simulation checks passed.

E4 monitoring exit code: 0
```

Latency differences between runs may arise from
system workload and runtime conditions. No causal
performance improvement is claimed.

#### E6 fairness regression evidence

| Metric | Actual result |
|---|---:|
| Test orders | 2392 |
| Actual cancellations | 157 |
| True negatives | 1897 |
| False positives | 338 |
| False negatives | 62 |
| True positives | 95 |
| Flagged orders | 433 |
| Demographic parity difference | 0.066031746 |
| Equal opportunity difference | 0.129655172 |
| Selection ratio | 0.695906433 |
| Exact threshold ties | 0 |

All five city result rows and the overall fairness
measures remained unchanged.

The selection ratio remains below 0.80 and is flagged
for fairness investigation. The threshold correction
does not constitute a fairness mitigation.

Actual final output:

```
Fairness analysis completed successfully.

E6 fairness exit code: 0
```

### Final integrity and limitations

The five original data/model/threshold SHA-256 hashes
matched their previously recorded values.

No tracked differences were detected in data/, models/
or src/features.py.

The runtime prediction log remains excluded by the
logs/ rule in .gitignore.

Dependency verification reported:

    No broken requirements found.

The tracked whitespace check produced only the
existing LF/CRLF conversion warning. Final staged
whitespace verification remains pending.

No model retraining, threshold tuning, package
installation or original dataset modification was
performed during this correction.

The permanent boundary test is an additional preventive
check, not a separate official grading criterion.

The correction is locally verified. Publication and
fresh-clone verification remain pending.


## Part E — E6: Responsible AI final verification

Verification date: 16 December 2026 (IST).

Previously observed execution results:

| Command or check | Actual result |
|---|---|
| python -m src.responsible_ai | Exit 0 |
| Independent fairness checks | All passed |
| python -m tests.partE_threshold_checks | Exit 0 |
| Threshold correction regression | E1/E3/E4/E6 passed |
| python -m src.privacy_inventory | Exit 0 |
| Privacy field coverage | 38/38 |
| Initial privacy log inspection | 435 records |
| ETA model card generation | Exit 0 |
| Cancellation model card generation | Exit 0 |
| Decision document generation | Exit 0 |
| python -m src.human_oversight | Exit 0 |
| Human oversight final checks | 9 passed |

The final consolidation reproduced the fairness
results, checked the privacy schemas, inspected
435 runtime log records, verified both
model-card section sets and checked seven decision
records and nine risk entries.

The oversight table uses previously verified
training-only OOF results; its population and
cost totals were reconciled during consolidation.

### Consolidated E6 evidence

### E6.1 Fairness assessment

The existing cancellation pipeline was evaluated on
2392 held-out test orders at the saved threshold 0.10.

The decision rule is strictly probability > threshold.

There were 157 actual cancellations and 2235
non-cancellations. The model flagged 433 orders.

Overall confusion counts: TN=1897, FP=338,
FN=62, TP=95.

| City | Orders | Actual cancellations | Flagged | Actual cancellation rate | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 97 | 0.063706564 | 0.187258687 | 0.575757576 | 0.160824742 | 0.195876289 |
| Delhi | 450 | 25 | 68 | 0.055555556 | 0.151111111 | 0.560000000 | 0.127058824 | 0.205882353 |
| Hyderabad | 426 | 29 | 75 | 0.068075117 | 0.176056338 | 0.689655172 | 0.138539043 | 0.266666667 |
| Mumbai | 525 | 29 | 114 | 0.055238095 | 0.217142857 | 0.655172414 | 0.191532258 | 0.166666667 |
| Pune | 473 | 41 | 79 | 0.086680761 | 0.167019027 | 0.560975610 | 0.129629630 | 0.291139241 |

All rates are proportions between zero and one.

Selection rate is flagged orders divided by all orders.
TPR is TP / (TP + FN).
FPR is FP / (FP + TN).
Precision is TP / (TP + FP).

| Fairness measure | Actual value |
|---|---:|
| Demographic parity difference | 0.066031746 |
| Equal opportunity difference | 0.129655172 |
| Selection ratio | 0.695906433 |
| Screening cutoff | 0.80 |
| Fairness concern flagged | Yes |

The demographic parity difference is the maximum
minus minimum city selection rate.

The equal opportunity difference is the maximum
minus minimum city true-positive rate.

The selection ratio is the lowest city selection
rate divided by the highest city selection rate.

Mumbai has the highest selection rate and FPR,
despite having the lowest actual cancellation rate.
Delhi has the lowest selection rate.

This could cause disproportionate unnecessary
interventions in Mumbai.

The ratio is below 0.80 and requires investigation.
It does not independently establish discrimination
or its cause.

There are only 25 to 41 actual cancellations per
city. The resulting estimates, especially TPR,
are sensitive to small changes in counts.

Proposed mitigation: investigate city-specific
calibration on separate representative validation
data and evaluate a fairness-aware intervention policy.

Trade-off: improved fairness may come at the cost
of changed recall, precision, workload or business cost.

No threshold was tuned using the test findings.

### E6.2 Privacy inventory

The generated data are synthetic. The classifications
below represent potential real-world privacy risks
and do not establish that actual personal information
exists in the synthetic records.

Internal record identifiers may require additional
data to identify a natural person. Free-text fields
are classified according to their potential contents
and context.

| File | Field | Classification | Reason |
|---|---|---|---|
| orders.csv | order_id | Direct identifier | Unique order record locator, linkable to customer records. |
| orders.csv | customer_id | Direct identifier | Persistent customer identifier used for record linkage. |
| orders.csv | restaurant_id | Quasi-identifier | Restaurant reference can help link an order to other records. |
| orders.csv | order_ts | Quasi-identifier | Precise transaction time can enable record linkage. |
| orders.csv | city | Quasi-identifier | Geographic information can narrow the matching population. |
| orders.csv | items | Quasi-identifier | Basket size can help distinguish a transaction. |
| orders.csv | order_value_inr | Quasi-identifier | Transaction amount can be matched with payment records. |
| orders.csv | distance_km | Quasi-identifier | Delivery distance can reveal approximate location information. |
| orders.csv | prep_time_min | Non-identifying | Operational preparation duration, not a personal identifier. |
| orders.csv | rider_load | Non-identifying | Operational workload count without a rider identifier. |
| orders.csv | weather | Non-identifying | Environmental condition, not a personal identifier. |
| orders.csv | payment_mode | Quasi-identifier | Payment preference can contribute to transaction linkage. |
| orders.csv | promo_used | Quasi-identifier | Customer transaction behaviour can support profiling. |
| orders.csv | delivery_time_min | Quasi-identifier | Order outcome duration can contribute to record linkage. |
| orders.csv | cancelled | Quasi-identifier | Customer-linked transaction outcome and behavioural attribute. |
| orders.csv | refund_issued | Quasi-identifier | Customer-linked refund outcome can support profiling. |
| restaurants.csv | restaurant_id | Quasi-identifier | Business identifier can support linkage with customer orders. |
| restaurants.csv | cuisine | Non-identifying | Restaurant food category. |
| restaurants.csv | rating | Non-identifying | Aggregate restaurant rating. |
| restaurants.csv | avg_prep_min | Non-identifying | Aggregate restaurant preparation duration. |
| restaurants.csv | price_tier | Non-identifying | Restaurant-level price category. |
| customers.csv | customer_id | Direct identifier | Persistent identifier for a customer record. |
| customers.csv | city | Quasi-identifier | Customer geographic attribute. |
| customers.csv | monthly_orders | Quasi-identifier | Ordering frequency contributes to behavioural profiling. |
| customers.csv | avg_order_value_inr | Quasi-identifier | Customer spending pattern can support identification. |
| customers.csv | promo_share | Quasi-identifier | Customer promotional usage pattern. |
| customers.csv | late_night_share | Quasi-identifier | Customer time-of-order behavioural pattern. |
| interactions.csv | user_id | Direct identifier | Persistent rating-panel user identifier. |
| interactions.csv | restaurant_id | Quasi-identifier | Restaurant interaction can contribute to preference linkage. |
| interactions.csv | rating | Quasi-identifier | Individual rating contributes to a user preference profile. |
| tickets.csv | ticket_id | Direct identifier | Unique support record locator, potentially customer-linked. |
| tickets.csv | text | Direct identifier | Free text may contain direct identifiers in real support data. |
| tickets.csv | category | Quasi-identifier | Support issue category can contribute to customer profiling. |
| anomaly_truth.csv | order_id | Direct identifier | Unique order reference linking the anomaly to an order. |
| help_center.json | doc_id | Non-identifying | Policy document identifier, not a customer identifier. |
| help_center.json | text | Non-identifying | Curated synthetic policy text rather than customer records. |
| golden_set.json | question | Quasi-identifier | Question text can contain contextual details in real usage. |
| golden_set.json | expected_doc_id | Non-identifying | Reference to the expected policy document. |

Coverage: six CSV files and two JSON files.

All 38 field entries are classified:
7 direct identifiers, 21 quasi-identifiers
and 10 non-identifying entries.

Pseudonymisation replaces identifiers with substitute
values that can still be linked to individuals using
additional information.

Anonymisation transforms data so that individuals
are no longer reasonably identifiable.

Decision: prediction logs must not retain customer,
user, order or ticket identifiers, even in
pseudonymised form.

Identity linkage is unnecessary for the current
operational monitoring metrics and introduces
avoidable privacy risk.

The nine-field log allow-list is retained.

The initial privacy audit inspected 435 log records.
The final schema inspection checked 435 records.

No unexpected fields were found.

This schema check does not establish complete
anonymisation or eliminate all possible linkage risks.
Timestamps and predictions require appropriate
access, retention and privacy controls.

### E6.3 Model cards and technical decisions

Both required model cards are available:

- [ETA model card](../docs/model_card_eta.md)
- [Cancellation model card](../docs/model_card_cancel_risk.md)

Both contain intended use, training data, overall
and segmented metrics, limitations and ethical
considerations.

The ETA model card documents five cities and four
distance segments.

The cancellation model card documents five cities,
business cost and the flagged fairness concern.

[Technical decisions and risk register](../docs/decisions.md)
contains seven context-decision-consequence records
and nine risk entries.

The official minimum of three decision records
is satisfied.

### E6.4 Human oversight policy

The original Stage 2 training-only OOF cost sweep
was reproduced using five folds, seed 42 and
9568 training orders.

All 91 thresholds from 0.05 to 0.95 were evaluated.

The lower threshold of 0.10 is the original
minimum-cost threshold.

The upper threshold of 0.12 is the minimum-cost
candidate among thresholds strictly above 0.10.

The upper threshold is a proposed operational
policy decision, not a proven optimal three-action
threshold.

No test data was used to select these thresholds.

| Risk band | Probability | Action | OOF orders | Actual cancellations | Non-cancellations | Orders per 1000 | Binary proxy cost per 1000 (INR) |
|---|---|---|---:|---:|---:|---:|---:|
| Low | p <= 0.10 | No action | 7819 | 275 | 7544 | 817.203177 | 3448.996656 |
| Medium | 0.10 < p <= 0.12 | Proactive confirmation message | 388 | 46 | 342 | 40.551839 | 536.162207 |
| High | p > 0.12 | Human support call | 1361 | 305 | 1056 | 142.244983 | 1655.518395 |

The three mutually exclusive bands cover all
9568 training OOF orders, with an expected
total of 1000 orders per 1000.

Minor displayed rounding differences are possible.

| Binary cost comparison | Cost per 1000 (INR) |
|---|---:|
| Threshold 0.50 | 7528.219064 |
| Threshold 0.10 | 5640.677258 |
| Threshold 0.12 | 5681.438127 |

The binary cost difference between 0.12 and 0.10
is INR 40.760870 per 1000 orders.

The three-band cost contribution is the original
binary cost at threshold 0.10, using INR 120 per
false negative and INR 15 per false positive.

The total proxy cost is INR 53970 across the
9568 training OOF orders.

Additional intervention budget per 1000 orders:

    40.551839 * message_unit_cost
    + 142.244983 * call_unit_cost

These costs should only be added to the binary
proxy if genuinely incremental and not already
represented by the INR 15 false-positive cost.

Actual message costs, call costs and intervention
effectiveness have not been established.

Approximately 142 support calls per 1000 orders
would require adequate staffing and capacity review.

This is a proposed oversight policy, not a deployed
customer-contact system.

No automatic cancellation, denial of service
or punitive action is authorised.

### E6.5 Threshold consistency correction

A boundary-condition inconsistency was identified
during fairness analysis.

Four affected comparison operators were corrected
to follow the original Part B strict greater-than
rule consistently.

The threshold remains 0.10.

Permanent boundary tests verified flag 0 below
and exactly at the threshold, and flag 1 above it.

The original test set had zero exact threshold ties.

E1, E3, E4 and E6 regression verification passed.
The original datasets, saved artifacts and
measured test results remained unchanged.

The correction is documented in docs/verification_log.md.

The fairness concern remains flagged and was not
removed by the boundary correction.

### E6.6 Reproduction commands

Run from the repository root:

    python -m src.responsible_ai
    python -m src.privacy_inventory
    python -m tests.partE_threshold_checks
    python -m src.human_oversight

All four commands previously completed with exit
status 0 during local verification.

The human oversight command reproduces temporary
training OOF folds without replacing the saved models.

### E6.7 Acceptance summary

- Five-city fairness metrics and all three fairness
  measures are documented.
- The selection-ratio concern, small sample
  limitation and mitigation trade-off are retained.
- All 38 generated field entries are classified.
- Both required model cards exist.
- Seven decision records and nine risks are documented.
- The three oversight bands contain numeric volumes
  and cost implications.
- Proposed safeguards are distinguished from
  implemented and locally verified controls.

E6 documentation and implementation are locally
verified, subject to the final repository acceptance
and publication checks.

No saved model, original dataset or threshold
artifact was modified during report consolidation.


## Part E — E7: Version control and README verification

Verification date: 16 December 2026 (IST).

README update exit code: 0.
Original data dictionary preserved.
All twelve protected files unchanged.
README size after the initial final update: 29197 bytes.
README lines after the initial final update: 777.

Selected actual terminal verification output:

```text
Original data dictionary preserved: PASS
Required repository files: 55/55 PASS
Reproduction table commands: 48/48 statically verified
Combined ETA rebuild Python syntax: PASS
Part A-E reproduction order: PASS
Installed dependency pins: 18/18 PASS
Required E7 README content: PASS
Markdown fence pairing: PASS
models/eta_pipeline.joblib: 3414 bytes - PASS
models/cancel_pipeline.joblib: 3462 bytes - PASS
models/cancel_mlp.pt: 23797 bytes - PASS
README unchanged during verification: PASS

All README static verification checks passed.

README verification exit code: 0

No broken requirements found.

Whitespace check exit code: 0
```

The LF/CRLF conversion warnings were non-blocking.
The tracked whitespace check returned exit code 0.
Final staged whitespace verification remains pending.

### Consolidated E7 evidence

### E7.1 Version-control verification

The existing main branch history was inspected
on 16 December 2026 (IST), before the final
Part E publication commit.

| Requirement | Verified result |
|---|---:|
| Minimum required commits | 12 |
| Actual commits inspected | 17 |
| Minimum distinct calendar days | 8 |
| Actual distinct calendar days | 9 |
| Minimum required message words | 5 |
| Actual minimum message words | 7 |
| Actual maximum message words | 9 |
| Author and committer timestamps matching | 17/17 |

All inspected commits are dated within the
assignment period of 1-20 December 2026.

Commit messages were reviewed and describe
meaningful project changes.

The distinct dates are:

2026-12-05, 2026-12-06, 2026-12-07, 2026-12-08, 2026-12-09, 2026-12-10, 2026-12-11, 2026-12-12, 2026-12-14.

| Commit | Date | Words | Message |
|---|---|---:|---|
| 74507b5 | 2026-12-14 | 9 | Implement support assistant and verify retrieval guardrails and evaluation |
| c5e0526 | 2026-12-12 | 8 | Implement customer intelligence and verify Part C acceptance |
| 1209c0d | 2026-12-11 | 8 | Implement neural challenger and verify reproducible model comparison |
| 5bc5567 | 2026-12-10 | 8 | Implement cancellation risk classification and verify final pipeline |
| f490396 | 2026-12-09 | 8 | Finalize ETA tuning, residual analysis and model artifact |
| 8a61c1b | 2026-12-08 | 7 | Implement and evaluate ETA regression model families |
| 73d837b | 2026-12-07 | 7 | Implement ETA baseline and leak-free feature preprocessing |
| f8e05c4 | 2026-12-07 | 7 | Document Part A acceptance and reproducibility verification |
| fa243c1 | 2026-12-06 | 8 | Implement statistical hypothesis tests and confidence interval analysis |
| cdb34e5 | 2026-12-06 | 9 | Implement exploratory analysis and four dimension data quality audit |
| b78993c | 2026-12-06 | 8 | Implement vectorized NumPy statistics and numerical agreement checks |
| 6f67735 | 2026-12-06 | 8 | Implement training data merges and city weather aggregation |
| 78918c0 | 2026-12-05 | 8 | Implement stratified data splitting outlier flagging and imputation |
| 52759c0 | 2026-12-05 | 7 | Add data validation assertions and failure tests |
| f4ab243 | 2026-12-05 | 7 | Implement order cleaning and generate audit report |
| 51a02fb | 2026-12-05 | 7 | Generate synthetic datasets and document data dictionary |
| ccf3b33 | 2026-12-05 | 7 | Initialize project documentation and Git ignore rules |

The local experiment/eta-tuning branch is
confirmed to be merged into main.

Final remote branch and public repository
verification remain pending until publication.

### E7.2 Modular repository structure

The implementation uses reusable modules in
src/, runnable workflows in scripts/, API
components in app/, guardrails in guardrails/,
MLOps modules in mlops/ and regression checks
in tests/.

The local repository inspection found all 55
mandatory files present and nonempty.

The required reports, experiment log, data,
model artifacts, prompts and model cards
are available in their prescribed locations.

### E7.3 README and reproducibility

README.md documents:

- Project overview and repository layout.
- The original complete data dictionary.
- Python 3.12.10 CPU development environment.
- Pinned dependency installation.
- Ordered Part A-E reproduction commands.
- Previously observed execution results.
- Free language-model stub choices.
- Actual embedding and cross-encoder models.
- Local Chroma persistence and index rebuilding.
- FastAPI endpoints and local execution.
- Docker specification and local Uvicorn fallback.
- Separate disposable-workspace ETA rebuilding.
- Model safety, fairness and academic limitations.

The README update preserved the original data
dictionary and all twelve protected files.

The static README verification checked 48
reproduction table commands against actual
module paths, function names, Python syntax
and applicable command-line options.

The combined ETA rebuild expression passed
Python syntax inspection.

Static verification does not establish that
every command executes successfully in a
fresh environment.

### E7.4 Dependency and artifact verification

All 18 pinned direct dependencies match the
installed local environment.

pip check reported no broken requirements.

| Artifact | Actual size (bytes) |
|---|---:|
| models/eta_pipeline.joblib | 3414 |
| models/cancel_pipeline.joblib | 3462 |
| models/cancel_mlp.pt | 23797 |

All three model artifacts are below the
assignment limit of 25 MB per model.

### E7.5 Acceptance and limitations

The local commit history meets the numerical
commit requirements.

The README contains the required documentation
and passed static verification.

E7 is locally verified.

Part E publication, remote branch verification
and complete fresh-clone reproduction remain
pending.

The combined ETA rebuild procedure has not
yet been executed end to end.

Docker image execution remains unverified;
the documented local-serving alternative
is retained.

Independent out-of-scope question authorship,
personal grading and student own-word analysis
remain outstanding academic requirements.

No evaluator marks or production performance
are claimed.


## Part E — Consolidated acceptance and publication preflight

Verification date: 16 December 2026 (IST).

### Consolidated runtime verification

| Check | Actual exit code | Result |
|---|---:|---|
| E1 API verification | 0 | PASS |
| E3 Normal release gates | 0 | PASS |
| E3 Deliberate release rejection | 1 | Expected rejection |
| E4 Monitoring | 0 | PASS |
| E5 Drift detection | 0 | PASS |
| E6 Fairness | 0 | PASS |
| E6 Privacy | 0 | PASS |
| E6 Threshold boundary | 0 | PASS |
| E6 Human oversight | 0 | PASS |
| E2 Dependency integrity | 0 | PASS |

Selected actual terminal output:

```text
Runtime and dependency checks: 10/10 PASS
Protected files unchanged: 18/18 PASS

Part E consolidated runtime checks passed.

Consolidated acceptance exit code: 0
```

All six API endpoints were verified.
Offline and API predictions agreed for five orders
with maximum absolute differences of zero.

Invalid request bodies were rejected with HTTP 422.
The tested prompt injection was refused.

The normal release gates passed. The deliberate
invalid-data run blocked release with exit code 1.

### Latest monitoring and responsible AI results

| Metric | Actual result |
|---|---:|
| Successful simulated requests | 200 |
| Prediction errors | 0 |
| P50 latency (ms) | 22.796900 |
| P95 latency (ms) | 36.274225 |
| P99 latency (ms) | 39.363795 |
| Shifted distance PSI | 4.894525197 |
| Shifted weather PSI | 0.232558804 |
| Demographic parity difference | 0.066031746 |
| Equal opportunity difference | 0.129655172 |
| City selection ratio | 0.695906433 |
| Privacy fields covered | 38 |
| Runtime log records inspected | 648 |
| Human oversight lower threshold | 0.10 |
| Human oversight upper threshold | 0.12 |

The original drift comparison contained no significant
drift features. The shifted comparison flagged distance
and weather.

The fairness selection ratio remains below 0.80.
The fairness concern is retained.

The privacy count of 648 records refers to the inspection
before the subsequent threshold boundary test.

Monitoring latency is runtime-dependent and is not a
production service-level guarantee.

### Repository publication safety inspection

Selected actual terminal output:

```text
Current branch is main: PASS
No prematurely staged files: PASS
Expected Part E publication files: 19/19 PASS
Repository paths inspected: 94
Prohibited file and directory checks: PASS
Text files screened: 91
Basic secret-pattern screening: PASS

No files were modified or staged.

Repository safety verification completed successfully.

Repository safety exit code: 0
```

Runtime logs, the Chroma index, virtual environments,
environment files, private-key files and notebooks
were verified against the Git exclusion rules.

All four required model and threshold artifacts
were below the prescribed size limit.

Basic pattern screening is not a comprehensive
security audit.

### Local acceptance status

All seven Part E tasks are locally verified,
with the previously documented conditional
local-serving alternative for Docker execution.

Local technical implementation coverage is 47/47.

GitHub publication, final fresh-clone reproduction,
independent OOS authorship, personal grading and
student own-word analysis remain pending.

No evaluator marks are claimed.


## Phase 10 - Final audit corrections (16-17 December 2026)

### D4 and D6 updated evaluation

| Verification | Actual result |
|---|---|
| Student-authored OOS questions | 8 |
| Near-domain / far-domain | 4 / 4 |
| Selected similarity threshold | 0.25 |
| Golden questions answered | 16/16 |
| OOS questions refused | 4/8 |
| Combined correct decisions | 20/24 (83.33%) |
| Golden answers evaluated | 16 |
| Personal grading sample | Questions 9-16 |
| Human ratings | 8 |
| Mean absolute difference | 0.000000 |
| Agreement within one point | 8/8 (100%) |

Actual execution output:

```text
Threshold selection and persistence: PASS
Exact refusal and no-generation contract: PASS
D4 evaluation checks: PASS
D6 evaluation and comparison checks: PASS
PASS: Final human ratings and evaluation snapshot verified
PASS: All report content outside D6 is unchanged
```

The final OOS questions and personal ratings were supplied by the
student. Earlier review evidence was preserved outside the repository.
The human review sample was revised after an earlier guided review.
Previously displayed judge scores mean the final review was not blind.

All four near-domain OOS questions were incorrectly accepted.
Five golden answers received incorrect policies. Agreement with
the deterministic judge does not establish perfect answer quality.

### Dependent regression verification

Actual execution output:

```text
No broken requirements found.
20-prompt injection evaluation: PASS
Harmful-content checks: 7/7 PASS
Output masking and link filtering: 8/8 PASS
D5 evaluation and integration checks: PASS
All E1 API checks passed.
PASS: ETA RMSE reduction: 62.1551%; minimum: 30.00%
PASS: Cancellation PR-AUC: 0.337409; minimum: 0.131271
RELEASE APPROVED: All three gates passed.
Original datasets and model artifacts unchanged: PASS
All cancellation threshold boundary checks passed.
```

Earlier log entries are historical evidence. The updated D4 and D6
results above supersede their previous evaluation results.

S5 own-word analysis and full code-understanding verification remain
outstanding. Docker execution remains unverified; the permitted local
Uvicorn alternative is retained. Final fresh-clone reproduction,
publication verification and submission remain pending.


## Final fresh-clone verification - 17 December 2026

Audit source commit: bbc3dd154f67287c29c3c5662ce3e6dd0519e344.

| Verification | Actual result |
|---|---|
| Fresh dependency installation | PASS |
| pip check | PASS |
| Part A-D verification commands | 18/18 PASS |
| Part E verification commands | 10/10 PASS |
| Monitoring requests | 200/200 successful |
| Invalid data release prevention | PASS |
| ETA and cancellation full rebuild | PASS |
| ETA experiment records | 65 development + 1 FINAL |
| ETA artifact byte comparison | Identical |
| Cancellation artifact byte comparison | Identical |
| Neural checkpoint SHA-256 comparison | Identical |
| Rebuilt model API checks | PASS |
| Rebuilt model release gates | PASS |

ETA test RMSE: 5.581987 minutes.
Cancellation test PR-AUC: 0.337409.
Fresh-clone monitoring P95: 23.208275 ms.

Rebuilds used a separate Windows CPU workspace.
The original submitted artifacts were preserved.
Docker execution and other platforms remain unverified.
S5 own-word analysis and code-understanding review remain outstanding.


## S5 student analysis and targeted verification - 17 December 2026

This entry supersedes the earlier pending own-word analysis status.
The historical fresh-clone results above refer to the earlier revision.

- Seven reports contain original student observations in Roman Hindi and
  disclosed AI-assisted English language editing.
- Five additional Part C task responses are included in the report and
  integrated report generator.
- The student answered seven basic and five Part C guided concept questions
  correctly. This sampled review does not independently verify understanding
  of every submitted line; S5 requires that ability.
- Student-run verification: 7/7 report section checks passed; repeated helper
  execution left all seven reports unchanged; Part A regeneration and analysis
  restoration passed with no tracked dataset or model differences reported.
- Student-run Part C regression checks: C1+C2 25/25, C3 16/16, C4 15/15,
  C5 15/15 (71/71 total), including exact report reproduction and protected-file
  checks. Git whitespace verification reported no errors.

To restore student sections after report generation, run from the repository root:

```text
python -m scripts.append_personal_analysis
python -m scripts.append_personal_analysis --check
```

Only Part A restoration and Part C integrated reproduction have been
explicitly tested after these changes. The helper includes dated status
corrections; recheck them if underlying evaluation results change.

A separate uploaded-snapshot audit used a different Python/library environment.
Exact neural training reproduction did not match the historical results, and
the full API check could not pass its support section without the local Chroma
index and retrieval dependencies. These are unresolved checks in that audit
environment, not evidence of a failure in the previously verified Windows
environment. The submitted model hashes matched the historical artifacts.
Docker image execution remains unverified; the documented local-serving
alternative is retained. Latest-revision publication and submission are not
confirmed by this entry. No evaluator marks are claimed.


## Follow-up portability and documentation check - 17 December 2026

A separate Linux snapshot audit identified a D6 saved-input path separator
mismatch. The evaluator now emits slash-separated relative paths and normalizes
legacy Windows keys when validating saved evidence. Duplicate normalized keys
and changed byte hashes are still rejected. The existing 16-answer snapshot
and eight human ratings remain unchanged. In the temporary Linux audit copy,
legacy and slash-separated keys were accepted, deliberately changed hashes
and duplicate normalized keys were rejected, D6 saved-evidence finalization
passed, and all seven personal analysis sections passed verification.
This was a saved-evidence check, not a new retrieval evaluation.

The README and packaging decision record now reflect the previously verified
17 December Windows full rebuild. The Linux audit used different dependency
versions; exact neural reproduction and full fresh retrieval were not
verified there. Regenerated CSV byte hashes can differ by platform line
endings; retain the submitted data and compatible Windows environment for
exact reproduction. Docker execution remains unverified. Final local
application of these corrections and latest-revision publication are pending.
