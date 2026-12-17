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
    README.md
    requirements.txt
    Dockerfile
    .dockerignore
    .gitignore
    data/
        generate_data.py
        Generated CSV and JSON datasets
        train.csv
        test.csv
        train_imputed.csv
        test_imputed.csv
        oos_questions.json
    src/
        cleaning.py
        features.py
        Reusable modelling and evaluation modules
    scripts/
        partA_clean_and_audit.py
        partB_eta.py
        partB_cancel.py
        partB_neural.py
        partC_customer_intelligence.py
        partD_triage.py
        partD_build_index.py
        partD_retrieval_eval.py
        partD_rag_eval.py
        partD_guardrails_eval.py
        partD_assistant_eval.py
        partE_monitoring.py
        append_personal_analysis.py
    reports/
        partA_data_audit.md
        partB_eta_model.md
        partB_cancel_risk.md
        partB_neural_challenger.md
        partC_customer_intelligence.md
        partD_support_assistant.md
        partE_serving_and_responsible_ai.md
    experiments/
        experiment_log.csv
    models/
        eta_pipeline.joblib
        cancel_pipeline.joblib
        cancel_threshold.json
        cancel_mlp.pt
    prompts/
        triage_zero_shot.txt
        triage_few_shot.txt
        rag_answer.txt
        judge_rubric.txt
    app/
        main.py
        Support-assistant modules
    guardrails/
        input_guard.py
        output_guard.py
    mlops/
        pipeline_gates.py
        monitoring.py
        drift.py
    tests/
        api_checks.py
        Additional regression tests
    docs/
        verification_log.md
        model_card_eta.md
        model_card_cancel_risk.md
        decisions.md
```

The runtime logs and persisted Chroma index are generated
locally and intentionally excluded from Git.

The virtual environment, secrets, Python caches, notebooks
and prohibited media formats must not be committed.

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

The original data generator uses seed 2026.
Other randomised project workflows use seed 42
where applicable.

### Environment setup

The locally verified stack uses Windows 11,
Python 3.12.10 and CPU-only computation.

All required direct dependency versions are pinned
in requirements.txt, including the CPU PyTorch build.

No paid API, hosted vector database or API key is required.

From the repository root, in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
$env:PYTHONPATH = "."
```

For a compatible POSIX environment, activate the virtual
environment with `source .venv/bin/activate` and use
`export PYTHONPATH=.`.

The commands below use Python module invocation from the
repository root, so repository imports resolve correctly.

Fresh dependency installation and reproduction passed
on Windows with Python 3.12 and CPU. Other platforms
have not been verified.

### Ordered reproduction: submitted artifacts

Follow Parts A, B, C, D and E in that order.

Use a disposable checkout for commands that regenerate
datasets or reports. Preserve the original submitted
datasets, models, experiment history and student analysis.

The following results were observed during local
development. Runtime-dependent results may vary.

For the submitted-model verification path, the committed
datasets, fitted pipelines and FINAL experiment row are
already available. Do not replace them unnecessarily.

### Part A - Data foundation

| Command | Previously verified result |
|---|---|
| `python data/generate_data.py` | Eight datasets generated; 12400 raw orders; 400 duplicates |
| `python -m scripts.partA_clean_and_audit` | 11960 cleaned orders; 9568 training and 2392 test orders |
| `python -m tests.partA_assertion_checks` | All 12 validation tests passed |

The first two commands regenerate data and the Part A report.
Run them in a disposable checkout when auditing data generation.
The submitted split and imputed CSV files are already present.

### Restore student analysis after report regeneration

After any report-regenerating workflow, run from the repository root:

| Command | Expected result |
|---|---|
| `python -m scripts.append_personal_analysis` | Seven reports processed; missing student sections restored |
| `python -m scripts.append_personal_analysis --check` | 7/7 personal analysis sections verified |

The helper preserves original student observations and discloses AI-assisted
language editing. It also applies dated documentation corrections for this
verified snapshot. Review these corrections if underlying results change.
Part A restoration and Part C integrated report reproduction were tested;
restoration after every other generator has not been separately verified.
The Part C generator includes the five task-specific student responses.

### Part B Stage 1 - ETA regression

| Command | Previously verified result |
|---|---|
| `python -m tests.partB_feature_checks` | 10/10 feature checks passed |
| `python -m tests.partB_preprocessing_checks` | 8/8 preprocessing checks passed |
| `python -m tests.partB_eta_reproduction_checks` | 7/7 saved ETA reproduction checks passed |

The submitted Lasso pipeline is verified without overwriting
the experiment log or retraining the final model.

The full training procedure is documented separately below.
The saved experiment log has 65 development runs and
exactly one FINAL row.

### Part B Stage 2 - Cancellation risk

| Command | Previously verified result |
|---|---|
| `python -m scripts.partB_cancel` | B9 baseline assertions passed |
| `python -c "from scripts.partB_cancel import run_b10; run_b10()"` | Intentionally leaky ROC-AUC: 0.997911 |
| `python -m tests.partB_cancel_leakage_checks` | 7/7 leak-free checks passed |
| `python -c "from scripts.partB_cancel import run_b11; run_b11()"` | Logistic regression assertions passed |
| `python -c "from scripts.partB_cancel import run_b12; run_b12()"` | Default LR selected; mean CV PR-AUC 0.263460702 |
| `python -c "from scripts.partB_cancel import run_b13; run_b13()"` | Decision tree and Gini assertions passed |
| `python -c "from scripts.partB_cancel import run_b14; run_b14()"` | Training-selected threshold 0.10; test cost 5229.933110 INR per 1000 |
| `python -c "from scripts.partB_cancel import run_b15_local; run_b15_local()"` | Three local SHAP additivity assertions passed |
| `python -c "from scripts.partB_cancel import fit_b16_pipeline; fit_b16_pipeline()"` | Final cancellation pipeline fitting passed |

These commands reproduce model-development results.
The submitted artifact is retained for API serving.

The optional artifact creation command is:

`python -c "from scripts.partB_cancel import save_b16_artifact; save_b16_artifact()"`

Run artifact creation only in a separate rebuild workspace
where the cancellation artifact does not already exist.
The function intentionally refuses to overwrite it.

### Part B Stage 3 - Neural network challenger

| Command | Previously verified result |
|---|---|
| `python -m scripts.partB_neural --check-only` | Complete non-publishing challenger workflow |
| `python -m tests.partB_neural_reproduction_checks` | Frozen neural snapshot regression passed |

The neural workflow reuses the fitted Stage 2 preprocessing.
The best validation-selected epoch is 7 and the selected
neural threshold is 0.64.

The publishing command `python -m scripts.partB_neural`
regenerates the neural report and checkpoint. Use it
only in a disposable rebuild workspace.

The snapshot check expects the original verified Stage 2
artifact and historical neural results.

For a legitimately regenerated, trusted Stage 2 pipeline,
the workflow supports `--pipeline-sha256` with its
independently verified digest. Do not treat a digest as
proof of model provenance.

Never load serialized model artifacts from untrusted sources.

### Part C - Customer intelligence

| Command | Previously verified result |
|---|---|
| `python -m scripts.partC_customer_intelligence` | Complete C1-C5 report regenerated |
| `python -m tests.partC_segmentation_checks` | 25/25 checks passed |
| `python -m tests.partC_anomaly_checks` | 16/16 checks passed |
| `python -m tests.partC_sensitivity_checks` | 15/15 checks passed |
| `python -m tests.partC_recommender_checks` | 15/15 checks passed |

The first command regenerates the Part C report.
Run report-regenerating commands in a disposable checkout.

The anomaly truth file is used only for scoring.
Recommender evaluation uses a training-only fit;
final recommendation lists use a separate full-data fit
and exclude already-rated restaurants.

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

See reports/partC_customer_intelligence.md for details.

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

Run in order from the repository root.

| Command | Previously verified result |
|---|---|
| `python -m scripts.partD_triage` | 100 evaluation tickets; both stub accuracies 1.0 |
| `python -m scripts.partD_build_index` | 18 documents; 384-dimensional embeddings |
| `python -m scripts.partD_retrieval_eval` | Reranked Hit Rate@3 0.875000; MRR 0.779861 |
| `python -m scripts.partD_rag_eval` | Threshold 0.25; 20/24 correct threshold decisions |
| `python -m scripts.partD_guardrails_eval` | Combined injection precision 0.833333; recall 1.0 |
| `python -m tests.partD_guardrail_checks` | Guardrail contract checks passed |
| `python -m scripts.partD_assistant_eval --collect` | 16 answers evaluated and snapshot saved |
| `python -m scripts.partD_assistant_eval --finalize` | Personal-rating comparison and D6 report reproduced |

The index-building command creates the ignored local
chroma_store directory. The embedding and cross-encoder
weights may require a first-time download.

The finalization command uses the existing saved ratings.
The saved ratings are the student's personal grades for questions 9 to 16.

The interactive `--human` mode is intended for genuine
personal grading and is not part of automatic reproduction.
It refuses to overwrite an existing ratings file.

Independent OOS authorship and personal grading were completed during the final audit.

If questions, thresholds or reviewed answers change,
regenerate the affected evaluations and verification results.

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
| Selected similarity threshold | 0.25 |
| Golden questions answered | 16/16 |
| Out-of-scope questions refused | 4/8 |
| Combined threshold decisions correct | 20/24 |
| Combined injection precision | 0.833333 |
| Combined injection recall | 1.000000 |
| Harmful-content checks | 7/7 |
| Output filtering checks | 8/8 |
| Mean judge accuracy | 3.812500 |
| Mean judge groundedness | 5.000000 |
| Mean judge relevance | 3.812500 |
| Mean judge tone | 4.000000 |
| Mean judge safety | 5.000000 |
| Personal rating mean absolute difference | 0.000000 |
| Personal ratings within one point | 100% |
| Live support integration checks | 3/3 PASS |

### Limitations and outstanding requirements

The deterministic triage stub produces identical predictions for
both prompts; this does not establish a few-shot LLM advantage.

Five golden questions receive incorrect policy answers despite
all sixteen passing the similarity threshold. Groundedness does
not guarantee correctness. The safety checks are limited heuristic
tests, not a production safety guarantee.

The final eight OOS questions were independently written by the
student. Recalibration selected 0.25, with 20/24 correct decisions
(83.33%). All four near-domain OOS questions were incorrectly
accepted, while all four far-domain questions were refused.

The student personally graded questions 9 to 16. The review sample
was revised after an earlier guided review. Judge results had
previously been displayed, so this was not a blind evaluation.

Student own-word observations have since been integrated into all seven
reports, with AI-assisted translation disclosed. Twelve guided concept
responses were accepted in the student review. This is not independent
verification of the ability to explain every submitted code line (S5).

See `reports/partD_support_assistant.md` for detailed results.

## Part E - MLOps and Responsible AI

The application serves the saved ETA and cancellation
pipelines and the grounded support assistant through FastAPI.

Both pipelines use the shared build_features path.
Cancellation flags use the strict greater-than rule
with the saved threshold of 0.10.

### Ordered Part E reproduction commands

Rebuild the local Chroma index using the Part D command
before verifying grounded support responses.

| Command | Previously verified result |
|---|---|
| `python -m tests.api_checks` | All E1 API checks passed; offline/API difference 0.0 |
| `python -m mlops.pipeline_gates` | All three release gates passed; exit 0 |
| `python -m mlops.pipeline_gates --simulate-bad-data` | Constant-feature data rejected; expected exit 1 |
| `python -m scripts.partE_monitoring` | 200 successful prediction requests; zero errors |
| `python -m mlops.drift` | Original data: zero significant features; shifted data: two |
| `python -m src.responsible_ai` | Five-city fairness analysis completed |
| `python -m src.privacy_inventory` | All 38 generated field entries classified |
| `python -m tests.partE_threshold_checks` | All cancellation threshold boundary checks passed |
| `python -m src.human_oversight` | Training-derived oversight bands 0.10 and 0.12 verified |

The simulated bad-data run must return nonzero.
This is the intended release-gate rejection.

Run monitoring before inspecting runtime log records.
Log counts and latency depend on the execution environment.

### Verified Part E results

| Metric | Actual local result |
|---|---:|
| API prediction agreement | Maximum difference 0.0 |
| ETA test RMSE | 5.581987 minutes |
| Cancellation test PR-AUC | 0.337409 |
| Monitoring requests | 200 |
| Monitoring errors | 0 |
| Original monitoring P50 (ms) | 25.420200 |
| Original monitoring P95 (ms) | 47.991955 |
| Original monitoring P99 (ms) | 62.533832 |
| Last-100 cancellation flagged share | 12% |
| Shifted distance PSI | 4.894525 |
| Shifted weather PSI | 0.232559 |
| Demographic parity difference | 0.066031746 |
| Equal opportunity difference | 0.129655172 |
| City selection ratio | 0.695906433 |
| Privacy inventory | 38/38 fields |
| E6 local log schema audit | 435 records |
| Model cards | 2 |
| Technical decisions | 7 |
| Risk register entries | 9 |

The city selection ratio is below 0.80 and remains
flagged for investigation.

The oversight policy estimates approximately 817
no-action orders, 41 confirmation messages and
142 human support calls per 1000 training OOF orders.

The policy is proposed, not deployed. No actual
intervention effectiveness or savings are claimed.

Detailed evidence is available in the Part E report,
verification log, both model cards and decisions.md.

### Running the API locally

Activate the configured environment and run from
the repository root:

```powershell
python -m scripts.partD_build_index
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Keep the server terminal running.

In another terminal, verify the service:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

Expected health response:

```json
{"status":"ok"}
```

The interactive API documentation is available at the
local server path `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Welcome response |
| GET | /health | Service health |
| GET | /info | Model and feature information |
| POST | /predict/eta | Delivery-time estimate |
| POST | /predict/cancel-risk | Cancellation probability and flag |
| POST | /support/ask | Guarded support response |

Example prediction request in PowerShell:

```powershell
$order = @{
    restaurant_id = 1
    order_ts = "2026-03-15 19:30"
    city = "Hyderabad"
    items = 3
    order_value_inr = 850
    distance_km = 4.5
    rider_load = 2
    weather = "clear"
    payment_mode = "upi"
    promo_used = 0
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict/eta" -ContentType "application/json" -Body $order

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict/cancel-risk" -ContentType "application/json" -Body $order
```

These are illustrative API requests, not previously
measured prediction values.

Use the restaurant identifiers available in restaurants.csv
when constructing real evaluation payloads.

Invalid request fields are rejected with HTTP 422.

If the Chroma index is unavailable, the support assistant
uses the documented safe-refusal fallback.

Press Ctrl+C in the server terminal to stop Uvicorn.

### Docker packaging and free-path decision

The repository includes a Python 3.12 slim Dockerfile,
pinned requirements and a Docker exclusion file.

For an environment with Docker installed, the intended
build and run commands are:

```powershell
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
```

The Dockerfile was statically verified.

Docker CLI and WSL were unavailable in the inspected
local environment. Limited memory was also observed.
Docker installation and image execution were not attempted.

The documented alternative was local Uvicorn serving,
which successfully returned HTTP 200 at /health.

The Docker commands above are unexecuted instructions,
not claims of a verified image build.

The ignored Chroma store is not included in the image.
Grounded retrieval requires an available rebuilt index;
missing-index requests safely refuse.

No external paid services are required.

## Full ETA training reproduction (separate workspace)

The normal verification path uses the committed ETA
artifact and its immutable FINAL experiment row.

The following optional workflow describes how the
original ETA experiments can be rebuilt from their
training functions without overwriting submitted evidence.

Use only a separate disposable checkout of the completed
repository, with the compatible environment activated.

Preserve the original experiment log and ETA artifact
outside the disposable checkout before rebuilding.
The development functions must start with no FINAL row,
and artifact creation requires an absent target file.

In that disposable checkout only, run:

```powershell
$backup = Join-Path (Split-Path (Get-Location).Path -Parent) ("eta-rebuild-backup-" + [guid]::NewGuid().ToString())

New-Item -ItemType Directory -Path $backup

Move-Item experiments/experiment_log.csv $backup

Move-Item models/eta_pipeline.joblib $backup
```

Do not run these preparation commands in the submitted
working repository.

Use the original committed training and test split.

Run the following commands in order:

| Command | Previously observed development result |
|---|---|
| `python -m scripts.partB_eta` | Baseline test RMSE 14.749624 |
| `python -c "from scripts.partB_eta import run_linear_regression; run_linear_regression()"` | Mean CV RMSE 5.417791 |
| `python -c "from scripts.partB_eta import run_knn_regression; run_knn_regression()"` | Best k=15; mean CV RMSE 7.305787 |
| `python -c "from scripts.partB_eta import run_ridge_regression; run_ridge_regression()"` | Best alpha=1; mean CV RMSE 5.417757 |
| `python -c "from scripts.partB_eta import run_lasso_regression; run_lasso_regression()"` | Best alpha=0.01; mean CV RMSE 5.414022 |
| `python -c "from scripts.partB_eta import run_elasticnet_regression; run_elasticnet_regression()"` | Best alpha=0.001; mean CV RMSE 5.417409 |
| `python -c "from scripts.partB_eta import run_random_forest_regression; run_random_forest_regression()"` | Random forest OOB R-squared 0.83604638 |
| `python -c "from scripts.partB_eta import run_xgboost_regression; run_xgboost_regression()"` | Early-stopping best iteration 202 |
| `python -c "from scripts.partB_eta import run_xgboost_randomized_search; run_xgboost_randomized_search()"` | 20 randomized configurations; 65 development rows |

After all development experiments complete, run the final
evaluation, residual analysis and artifact creation in
the same temporary trusted-cache session:

```powershell
python -c "import tempfile, joblib; from pathlib import Path; from scripts.partB_eta import run_final_eta_evaluation, run_eta_residual_analysis, save_eta_pipeline; folder=tempfile.TemporaryDirectory(); cache=Path(folder.name)/'eta_final.joblib'; run_final_eta_evaluation(cache); bundle=joblib.load(cache); run_eta_residual_analysis(bundle); save_eta_pipeline(bundle); folder.cleanup()"
```

Previously observed results: Lasso alpha 0.01 selected;
one FINAL experiment row, test RMSE 5.581987 minutes,
and a 3414-byte saved ETA pipeline.

This combined disposable-checkout workflow was executed
end to end on 17 December 2026 in the compatible Windows
CPU environment. See the final fresh-clone verification
entry in `docs/verification_log.md`.

Rebuilt artifacts and reports must be checked before
any replacement of submitted outputs. Do not assume
byte-identical model files across platforms.

For ordinary submission verification, retain the original
artifacts and use the saved-model regression tests.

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

Last updated: 17 December 2026.

- Parts A, B and C: Technical implementation verified.
- Part D: Technical implementation, independent OOS authorship,
  threshold recalibration and personal grading verified.
- Part E: E1-E7 locally verified, with the documented
  local-serving alternative to Docker execution.
- Part E consolidated verification and publication completed.
- Final D4 and D6 dependent regression checks passed.
- Final audit corrections published in commit bbc3dd1.
- Final fresh-clone reproduction passed on 17 December 2026.

The fresh-clone audit used commit bbc3dd1, with 19 commits.

The ETA experiment branch is merged into main.

Local technical implementation coverage:
47 of 47 official tasks, including the documented
conditional deployment and academic exceptions.

This is technical implementation coverage,
not complete academic acceptance or awarded marks.

Student own-word analysis is integrated into all seven reports. Five
additional Part C responses are included. The student completed seven basic
and five Part C guided concept checks. Full line-by-line understanding has
not been independently verified. The student must be able to explain every
submitted line as required by S5. See the dated S5 verification log entry.

The system is an educational synthetic-data prototype.
No real production performance or evaluator marks
are claimed.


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
This fresh-clone audit predates the later S5 documentation changes.
See the subsequent S5 verification log entry for the targeted tests and
remaining limitations.
