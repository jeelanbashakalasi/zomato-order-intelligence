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