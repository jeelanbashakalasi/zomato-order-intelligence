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
