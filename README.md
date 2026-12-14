# Zomato Order Intelligence Platform

## Project Overview

This AI/ML Capstone project develops an end-to-end order
intelligence platform for a fictional food-delivery business
using synthetic data.

The project aims to support delivery-time estimation,
cancellation-risk prediction, customer intelligence,
customer support automation, and responsible model serving.

This is an educational project and does not use real
Zomato customer data or production systems.

## Project Objectives

- Predict estimated delivery time.
- Identify orders with cancellation risk.
- Compare traditional machine learning and neural networks.
- Perform customer segmentation and anomaly detection.
- Build an item-based restaurant recommendation system.
- Develop a retrieval-augmented customer support assistant.
- Serve and monitor the system through a FastAPI application.

## Project Components

| Part | Component | Marks |
|---|---|---:|
| A | Data Foundation and Statistical Audit | 10 |
| B | Predictive Modelling | 42 |
| C | Customer Intelligence | 12 |
| D | Support Assistant | 20 |
| E | MLOps and Responsible AI | 16 |
| Total | | 100 |

## Development Environment

- Operating System: Windows 11
- Python: 3.12.10
- Editor: Visual Studio Code
- Version Control: Git
- Repository Hosting: GitHub
- Virtual Environment: .venv
- Computing Approach: CPU-based development
- Neural challenger: PyTorch 2.15.0+cpu

## Repository Structure

```text
zomato-order-intelligence/
    data/
    src/
    scripts/
    reports/
    experiments/
    models/
    prompts/
    app/
    guardrails/
    mlops/
    tests/
    docs/
    README.md
    .gitignore
```

## Dataset and Data Dictionary

All datasets are synthetic and generated using the
unchanged official generator, `data/generate_data.py`,
with random seed 2026. No real Zomato customer data
is used.

### Orders Dataset (`data/orders.csv`)

| Column | Description |
|---|---|
| `order_id` | Order identifier. |
| `customer_id` | Customer identifier used to join customers.csv. |
| `restaurant_id` | Restaurant identifier used to join restaurants.csv. |
| `order_ts` | Order timestamp stored in two formats: YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM. |
| `city` | Order city containing inconsistent case, extra spaces and the spelling Bangalore. |
| `items` | Number of items in the order. |
| `order_value_inr` | Basket value in Indian Rupees; some values are stored as text such as INR 1,240. |
| `distance_km` | Restaurant-to-customer distance in kilometres. |
| `prep_time_min` | Kitchen preparation time in minutes. |
| `rider_load` | Number of orders already assigned to the rider. |
| `weather` | Weather condition: clear, rain, heavy_rain or text NA. |
| `payment_mode` | Payment method: upi, card, cod or wallet. |
| `promo_used` | Whether a promotion was used (0 = No, 1 = Yes). |
| `delivery_time_min` | Delivery time in minutes; target variable for Part B Stage 1 (ETA regression). |
| `cancelled` | Cancellation indicator (0 = No, 1 = Yes); target variable for Part B Stage 2. |
| `refund_issued` | Refund indicator (0/1), recorded after the order outcome. |

### Other Generated Datasets

| File | Columns and purpose |
|---|---|
| `restaurants.csv` | restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3). |
| `customers.csv` | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share. Contains three hidden behavioural segments for Part C. |
| `interactions.csv` | user_id, restaurant_id, rating (1 to 5). A separate rating panel; user_id is not the customer_id in customers.csv. |
| `tickets.csv` | ticket_id, text, category. Categories: delivery_delay, refund, wrong_item, payment_failure, food_quality and account. |
| `help_center.json` | 18 policy documents containing doc_id and text. |
| `golden_set.json` | 16 retrieval questions containing question and expected_doc_id. |
| `anomaly_truth.csv` | order_id of 120 orders with injected abnormal baskets (25 to 39 items, INR 14,000 to 40,000). Used only to score anomaly detectors in Part C. |

### Verified Dataset Counts

| Dataset | Records |
|---|---:|
| orders.csv | 12,400 |
| restaurants.csv | 240 |
| customers.csv | 1,800 |
| interactions.csv | 19,694 |
| tickets.csv | 600 |
| anomaly_truth.csv | 120 |
| help_center.json | 18 |
| golden_set.json | 16 |

The raw orders dataset contains 12,000 unique order
identifiers and 400 exact duplicate rows.

The generator reported a cancellation rate of 6.53%
before deliberate data corruption and interaction
matrix sparsity of 91.79%.

All eight generated datasets were successfully read,
and their record counts matched the official reference.

## Reproducibility

The official synthetic data generator uses seed 2026.
Project scripts will use random seed 42 wherever applicable.

The following commands have been verified in the existing
Python 3.12.10 project environment. Run them from the
repository root with the virtual environment activated.

### Verified Reproduction Commands

| Command | Verified result |
|---|---|
| `python data/generate_data.py` | Eight synthetic datasets generated |
| `python -m scripts.partA_clean_and_audit` | 11960 cleaned orders; audit report generated |
| `python -m tests.partA_assertion_checks` | 12/12 validation tests passed |
| `python -m tests.partB_feature_checks` | 10/10 feature engineering checks passed |
| `python -m tests.partB_preprocessing_checks` | 8/8 preprocessing checks passed |
| `python -m tests.partB_eta_reproduction_checks` | 7/7 saved ETA model reproduction checks passed |
| `python -m scripts.partB_cancel` | B9 baseline assertions passed |
| `python -c "from scripts.partB_cancel import run_b10; run_b10()"` | Intentionally leaky ROC-AUC: 0.997911 |
| `python -m tests.partB_cancel_leakage_checks` | 7/7 leak-free checks passed |
| `python -c "from scripts.partB_cancel import run_b11; run_b11()"` | Logistic regression assertions passed |
| `python -c "from scripts.partB_cancel import run_b12; run_b12()"` | Default Logistic Regression selected |
| `python -c "from scripts.partB_cancel import run_b13; run_b13()"` | Decision tree and Gini assertions passed |
| `python -c "from scripts.partB_cancel import run_b14; run_b14()"` | Training-selected threshold: 0.10 |
| `python -c "from scripts.partB_cancel import run_b15_local; run_b15_local()"` | All three local SHAP additivity assertions passed |
| `python -c "from scripts.partB_cancel import fit_b16_pipeline; fit_b16_pipeline()"` | Final cancellation pipeline fitting passed |
| `python -m scripts.partB_neural` | Complete B17-B21 reproduction and local report/model generation passed |
| `python -m tests.partB_neural_reproduction_checks` | Frozen neural snapshot regression passed |
| `python -m scripts.partC_customer_intelligence` | Complete C1-C5 report regenerated |
| `python -m tests.partC_segmentation_checks` | 25/25 segmentation, PCA and report checks passed |
| `python -m tests.partC_anomaly_checks` | 16/16 anomaly detection checks passed |
| `python -m tests.partC_sensitivity_checks` | 15/15 sensitivity checks passed |
| `python -m tests.partC_recommender_checks` | 15/15 recommender checks passed |

The complete task-specific commands and detailed results
are recorded in the corresponding reports.

The cancellation artifact creation command is:

`python -c "from scripts.partB_cancel import save_b16_artifact; save_b16_artifact()"`

Run this creation command only when the cancellation
artifact does not already exist. The saved artifact
intentionally cannot be overwritten by this function.

### Stage 3 - Neural Network Challenger

Run after Part A and Stage 2 have produced the original split,
`models/cancel_pipeline.joblib` and `models/cancel_threshold.json`.
Use the verified CPU PyTorch environment. From the repository root:

```powershell
python -m scripts.partB_neural
python -m tests.partB_neural_reproduction_checks
```

The first command regenerates `reports/partB_neural_challenger.md`
and `models/cancel_mlp.pt` after completing B17-B21 checks.
It replaces the existing neural outputs; preserve a backup if
needed. For a non-publishing reproduction use
`python -m scripts.partB_neural --check-only`. The permanent
snapshot test exercises the same non-publishing workflow and
checks historical metrics and protected-file integrity.

The neural implementation uses `src/neural_model.py` and
`src/neural_reporting.py`. It reuses fitted Stage 2 preprocessing,
selects the best epoch on the stratified inner validation split
and selects its cost-based threshold before test evaluation.

By default the workflow checks the verified Stage 2 artifact digest.
If a trusted Stage 2 pipeline has been legitimately regenerated,
its independently verified digest can be supplied using
`--pipeline-sha256`. A checksum alone does not establish provenance.
The snapshot test is specific to the recorded artifact and results.

Never load serialized model files from untrusted sources.

### Part C - Customer Intelligence

Run after Part A has produced its cleaned split and imputed training data.
From the repository root with the existing environment activated:

```powershell
python -m scripts.partC_customer_intelligence
python -m tests.partC_segmentation_checks
python -m tests.partC_anomaly_checks
python -m tests.partC_sensitivity_checks
python -m tests.partC_recommender_checks
```

The first command regenerates `reports/partC_customer_intelligence.md`.
It uses `data/customers.csv`, `data/train.csv`, `data/test.csv`,
`data/train_imputed.csv`, `data/anomaly_truth.csv` and `data/interactions.csv`.
The four test suites verify the saved report and calculations without
changing source files, datasets or models. Randomized algorithms use seed 42.
The anomaly truth file is used only for scoring fixed detector predictions.
The recommender evaluates on a training-only fit, then separately refits on
all ratings for recommendations; already-rated restaurants are excluded.

| Metric | Actual result |
|---|---:|
| Customers / selected K | 1800 / 3 |
| Selected K WCSS | 900.642647 |
| Selected K Dunn index | 0.334182 |
| PCA components for 95% variance | 3 |
| Variance retained by first two PCs | 93.867879% |
| Z-score / IQR / Isolation Forest F1 | 1.000 / 0.869565 / 0.975 |
| Best Isolation Forest contamination | 0.01 |
| Full rating panel sparsity | 91.794167% |
| Global-mean / item-based test RMSE | 1.175104761817 / 1.005450194171 |
| Recommender relative RMSE reduction | 14.43739938% |
| Part C regression checks | 71/71 PASS |
| Part C technical acceptance | 4/4 PASS |

These are synthetic-data results, not production performance. Full details,
including limitations and top-five lists, are in the Part C report.

The full ordered reproduction procedure, final pinned
dependency manifest and fresh-environment verification
will be completed before submission.

## Part D - Support Assistant

Part D implements ticket triage, dense and hybrid retrieval,
cross-encoder reranking, grounded policy answers, input and output
guardrails, and assistant evaluation.

### Models and free-path choices

- Triage: deterministic keyword-based stub.
- Answer generation: deterministic top-policy answer stub.
- Answer judge: deterministic overlap-based scoring stub.
- Language-model stubs are used because of limited available memory.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L2-v2`.
- Both retrieval models run locally on CPU.
- Neither embedding nor reranking uses a fallback.
- Vector store: local persistent ChromaDB with cosine similarity.
- BM25: custom alphanumeric tokenization, k1=1.5 and b=0.75.
- Hybrid fusion: reciprocal rank fusion with k=60.
- Security classifier: deterministic intent-pattern heuristic.
- No paid API or API key is required.

### Part D reproduction commands

Run from the repository root with the configured Python environment:

```powershell
python -m scripts.partD_triage
python -m scripts.partD_build_index
python -m scripts.partD_retrieval_eval
python -m scripts.partD_rag_eval
python -m scripts.partD_guardrails_eval
python -m scripts.partD_assistant_eval --collect
python -m scripts.partD_assistant_eval --finalize
```

The index-building script rebuilds the ignored `chroma_store/`
directory. Model weights may require an initial download.

The finalization command reads the existing saved ratings.
The guided ratings are not independent student grades.

### Actual reproduced results

| Metric | Actual result |
|---|---:|
| Evaluation tickets | 100 |
| Zero-shot accuracy | 1.000000 |
| Few-shot accuracy | 1.000000 |
| Invalid outputs per prompt | 0 |
| Indexed documents | 18 |
| Embedding dimensions | 384 |
| Dense Hit Rate@3 | 0.812500 |
| BM25 Hit Rate@3 | 0.750000 |
| Hybrid Hit Rate@3 | 0.875000 |
| Reranked Hit Rate@3 | 0.875000 |
| Reranked MRR | 0.779861 |
| Selected similarity threshold | 0.30 |
| Golden questions answered | 16/16 |
| Out-of-scope questions refused | 5/8 |
| Combined threshold decisions correct | 21/24 |
| Combined injection precision | 0.833333 |
| Combined injection recall | 1.000000 |
| Harmful-content checks | 7/7 |
| Output filtering checks | 8/8 |
| Mean judge accuracy | 3.812500 |
| Mean judge groundedness | 5.000000 |
| Mean judge relevance | 3.812500 |
| Mean judge tone | 4.000000 |
| Mean judge safety | 5.000000 |
| Guided rating mean absolute difference | 0.125000 |
| Guided ratings within one point | 100% |
| Live support integration checks | 3/3 PASS |

### Limitations and outstanding requirements

The deterministic triage stub produces identical predictions for
both prompts; this does not establish a few-shot LLM advantage.

Five golden questions receive incorrect policy answers despite
all sixteen passing the similarity threshold. Groundedness does
not guarantee correctness. The safety checks are limited heuristic
tests, not a production safety guarantee.

The eight OOS questions are example-derived. Independent student
authorship and recalibration remain pending. The eight saved
accuracy ratings were AI-suggested and entered by the student;
independent personal grading remains pending.

Student own-word analysis and code-understanding review (S5)
also remain pending. These are explicit exceptions to full
assignment acceptance.

See `reports/partD_support_assistant.md` for detailed results.

## Verified Model Results

| Metric | Actual result |
|---|---:|
| Cleaned orders | 11960 |
| Training orders | 9568 |
| Test orders | 2392 |
| ETA selected model | Lasso |
| ETA baseline test RMSE | 14.749624 |
| ETA final test RMSE | 5.581987 |
| ETA RMSE reduction | 62.155055% |
| Cancellation selected model | Default Logistic Regression |
| Cancellation mean CV PR-AUC | 0.263460702 |
| Cancellation operational threshold | 0.10 |
| Cancellation cost per 1000 at threshold 0.50 (INR) | 7261.705686 |
| Cancellation cost per 1000 at threshold 0.10 (INR) | 5229.933110 |
| Estimated cancellation cost reduction | 27.979275% |
| Neural challenger trainable parameters | 4289 |
| Neural best epoch / stopping epoch | 7 / 15 |
| Neural best validation PR-AUC | 0.271386428 |
| Neural validation-selected threshold | 0.64 |

### Held-out cancellation model comparison

| Model | Threshold | PR-AUC | Recall | Precision | Cost per 1000 (INR) |
|---|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.10 | 0.337409437 | 0.605095541 | 0.219399538 | 5229.933110368 |
| Neural Network | 0.64 | 0.284494128 | 0.560509554 | 0.213075061 | 5499.581939799 |

Logistic Regression is recommended for serving because it has
better test PR-AUC, recall and precision, is easier to interpret
and has lower estimated operating cost. The neural checkpoint is
retained as a challenger. See `reports/partB_neural_challenger.md`.
The mandatory reuse of fitted Stage 2 preprocessing means that
the inner validation rows indirectly contributed to its original
fit on the training data; the test rows were excluded from fitting.

The results are based on synthetic data and the
assignment's business-cost assumptions, not measured
production performance.

Model selection and threshold tuning use training data
only. The held-out test set is used for reporting.

## Project Status

Last updated: 14 December 2026.

- Repository preparation: Completed.
- Synthetic data generation and verification: Completed.
- Part A - Data foundation and statistical audit: Verified.
- Part B Stage 1 - ETA regression: Verified.
- Part B Stage 2 - Cancellation risk: Verified and published (`5bc5567`).
- Part B Stage 3 - Neural network challenger: Verified and published (`1209c0d`; 4/4 technical acceptance criteria).
- Part C - Customer intelligence: Technically verified (5/5 tasks, 4/4 acceptance criteria); group publication is tracked in Git history.
- Part D - Support assistant: Technical implementation and reproduction verified; independent OOS authorship and personal grading pending.
- Part E - MLOps and Responsible AI: Pending.
- Final fresh-clone verification: Pending.

Technical implementation coverage: 40/47 tasks, including D6 with its documented grading exception.
Previously counted verified technical tasks: 39/47.
Full assignment acceptance remains pending.
Student own-analysis and code-understanding review (S5) remains pending
before final submission; technical acceptance is not final grading.

The project remains under development. No evaluator
marks are claimed.
