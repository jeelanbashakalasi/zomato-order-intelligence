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
