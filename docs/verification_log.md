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
