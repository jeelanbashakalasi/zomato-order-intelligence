# Part E — Serving, MLOps and Responsible AI

## Overview

This part converts the trained predictive models and the
customer support assistant into an API service, establishes
release gates and monitoring, evaluates data drift, and
documents responsible AI practices.

The implementation follows the official Part E requirements.

## E1 — FastAPI service (3.5 marks)

### Objective

Serve delivery-time predictions, cancellation-risk predictions,
and grounded customer support responses through a consistent
and validated API interface.

### Implementation

The application is implemented in `app/main.py` using FastAPI.

| Component | Implementation |
|---|---|
| API framework | FastAPI |
| Request validation | Pydantic |
| ASGI server | Uvicorn |
| ETA model | Saved Lasso pipeline |
| Cancellation model | Saved Logistic Regression pipeline |
| Cancellation threshold | 0.10, loaded from saved JSON |
| Support assistant | Existing Part D guarded retrieval system |
| RAG threshold | 0.25 as of the 17 December 2026 D4 evaluation, loaded from saved JSON |
| Model versioning | First 12 characters of artifact SHA-256 hash |
| API verification | FastAPI TestClient and Python assertions |

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | Service health status |
| GET | `/info` | Model names, versions and feature lists |
| POST | `/predict/eta` | Delivery-time prediction |
| POST | `/predict/cancel-risk` | Cancellation probability and risk flag |
| POST | `/support/ask` | Guarded customer support answer |

The ETA response contains `eta_minutes` and `model_version`.

The cancellation response contains `cancel_probability`,
`flag`, `threshold` and `model_version`.

The support response contains `answer`, `refused`, `sources`
and structured `guardrails` decisions.

### Request validation

Prediction requests use the ten raw input columns expected
by the existing feature engineering pipeline.

Pydantic validates required fields, numeric constraints,
timestamps and supported categorical values.

The number of items must be at least one. Weather must be
one of `clear`, `rain` or `heavy_rain`.

Invalid request bodies return HTTP 422.

### Training-serving consistency

Both trained predictive pipelines are loaded once during
application startup using FastAPI's lifespan mechanism.

Each saved pipeline begins with a FunctionTransformer
that calls the same `build_features` function used during
training.

The restaurant frequency counts are embedded in the saved
pipelines and are not recomputed from API request data.

Both pipelines use:

- 10 raw input columns.
- 14 numerical engineered features.
- 5 categorical engineered features.
- 30 final transformed features.
- Stored training frequency counts for 240 restaurants.

The API converts validated requests into pandas DataFrames
and passes them directly to the existing saved pipelines.

No model retraining or independent serving-time feature
engineering was introduced.

### Cancellation-risk decision

The cancellation threshold is loaded from
`models/cancel_threshold.json`.

The verified threshold is 0.10.

The risk flag equals 1 when the predicted cancellation
probability is strictly greater than the saved threshold;
otherwise, it equals 0.

### Support assistant and guardrails

The support endpoint reuses `guarded_answer_details`
from `app/support.py`.

The existing protection mechanisms include:

- Input injection detection and harmful-content handling.
- Dense retrieval and similarity threshold checks.
- Hybrid retrieval and reranking for accepted questions.
- Grounded deterministic answer generation.
- Output masking and link filtering.

Internal retrieval context and retrieval identifiers are
not exposed in the public API response.

When the local Chroma directory is absent, the application
uses an empty retrieval result to produce a safe refusal
while preserving the input and output guardrails.

### Verification methodology

The verification script is `tests/api_checks.py`.

It uses plain Python assertions and FastAPI TestClient
as a context manager so that application startup executes.

Five complete orders were selected from `data/test.csv`
without missing values in the required raw input columns.

Offline predictions were compared with API predictions
using an absolute difference tolerance of 1e-9.

Execution command:

```powershell
python -m tests.api_checks
```

### Actual API verification results

Verification date: 16 December 2026 (IST).

| Verification | Actual result |
|---|---|
| Dependency health | No broken requirements found |
| Application syntax | PASS |
| Six required endpoints | 6/6 passed |
| Valid requests | HTTP 200 |
| Invalid items | HTTP 422 |
| Invalid weather | HTTP 422 |
| Shared feature engineering | PASS |
| Saved cancellation threshold | 0.10 |
| Grounded support answer | PASS |
| Prompt injection refusal | PASS |
| Internal context protection | PASS |
| API test exit code | 0 |

### Offline and API prediction agreement

| Test order | ETA absolute difference | Cancellation probability absolute difference |
|---|---:|---:|
| 1 | 0.0 | 0.0 |
| 2 | 0.0 | 0.0 |
| 3 | 0.0 | 0.0 |
| 4 | 0.0 | 0.0 |
| 5 | 0.0 | 0.0 |
| Maximum | 0.0 | 0.0 |

All ten prediction comparisons satisfied the official
tolerance of 1e-9.

These results demonstrate agreement between offline and
API predictions for the five tested orders.

### Additional safety verification

| Check | Actual result |
|---|---|
| Simulated missing Chroma directory | PASS |
| Exact safe refusal message | PASS |
| Empty sources during refusal | PASS |
| Input guard during missing-index condition | PASS |
| Blank support question rejection | HTTP 422 |
| Additional safety test exit code | 0 |

The missing-directory condition was simulated using
Python's unittest.mock without modifying the actual index.

### Limitations and technical decisions

- Exact offline/API agreement establishes serving
  consistency for the tested orders, not perfect
  predictive accuracy.
- SHA-256-based artifact identifiers were selected as a
  reproducible model-versioning mechanism.
- API verification was performed locally using TestClient,
  not through a deployed production server.
- The missing-directory simulation does not establish
  Docker execution or corrupt-index recovery.
- The Hugging Face unauthenticated-request warning did
  not prevent successful support assistant verification.
- Model and dependency packaging, monitoring, drift
  analysis and responsible AI verification remain
  subsequent Part E tasks.

### Verification evidence

The actual terminal output is recorded in:

`docs/verification_log.md`

## E2 — Packaging and Reproducible Environment

### Packaging artifacts

| File | Purpose | Verification |
|---|---|---|
| requirements.txt | Pinned Python dependencies | 18/18 versions matched |
| .gitignore | Exclude unnecessary repository files | Required exclusions passed |
| .dockerignore | Exclude unnecessary Docker build files | Content inspected |
| Dockerfile | Reproducible container configuration | 11/11 static checks passed |

### Environment and dependency management

The project uses Python 3.12.10 with a CPU-only PyTorch
installation (torch 2.15.0+cpu). All 18 explicitly pinned
package versions match the tested local environment.

The requirements installation dry run completed with exit
code 0, and pip check reported no broken requirements.

### Container design

The Dockerfile uses a Python 3.12 slim base image, sets
/app as the working directory, installs pinned requirements
before copying the project files, and starts Uvicorn on
host 0.0.0.0 and port 8000.

The CPU-specific PyTorch package index avoids unnecessary
CUDA dependencies. The dependency installation layer can
be reused when only application code changes.

The local virtual environment, Python caches, prediction
logs, Chroma store and environment secrets are excluded
from the Docker build context by configuration.

### Local API execution

The API was started locally with:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

| Verification | Actual result |
|---|---|
| Application startup | Successful |
| GET /health | HTTP 200 OK |
| Health response | `{"status":"ok"}` |
| Application shutdown | Successful |
| Dockerfile static checks | 11/11 passed |

### Deployment alternative and limitations

Docker CLI and WSL were not available on the local machine.
At inspection time, usable RAM was approximately 5.89 GiB,
with approximately 1.31 GiB of free physical memory.

Given the resource limitations and additional setup required,
local Uvicorn execution was selected as the deployment
verification alternative on 16 December 2026.

Docker installation was not attempted. The Docker image
build and container execution were not performed.

The Dockerfile is retained for review and future execution.

The local Chroma store is excluded from the Docker build
context. Without a rebuilt index, the support endpoint is
expected to return the configured refusal response.
Missing-index behavior was tested locally during E1,
not inside a container.

Fresh Windows environment installation was subsequently verified on 17 December 2026. Linux container compatibility remains unverified.

### Verification evidence

Actual dependency checks, Dockerfile static checks, hardware
inspection, Uvicorn commands, HTTP health response and
server shutdown output are recorded in
`docs/verification_log.md` under the E2 section.


## E3 — Pipeline gates (2.5 marks)

### Objective

Prevent the release of predictive models when data quality,
model performance or prediction validity fails the required
acceptance conditions.

### Implementation

The release gates are implemented in
`mlops/pipeline_gates.py`.

| Function | Responsibility |
|---|---|
| data_quality_gate() | Validate training data and fitted preprocessing |
| model_gate() | Validate predictive performance and probabilities |
| output_gate() | Validate final ETA predictions and cancellation flags |
| print_gate_result() | Print gate decisions and supporting reasons |
| main() | Execute the complete release workflow |

The existing saved model pipelines and their fitted
preprocessing are reused without retraining or refitting.

The release workflow uses a fail-fast approach. A failed
gate blocks release, skips subsequent gates and returns
a non-zero process exit code.

### Gate 1 — Data quality

The data-quality gate evaluates data/train.csv using
both saved predictive pipelines.

| Check | Required | Actual result | Status |
|---|---|---|---|
| Binary cancellation target | Both classes 0 and 1 | 0 and 1 | PASS |
| Minority-class share | At least 5% | 6.5426% | PASS |
| Engineered feature count | 19 | 19 | PASS |
| Transformed feature count | 30 | 30 | PASS |
| Missing cells after imputation | 0 | 0 | PASS |
| Constant raw features | None | None | PASS |
| Constant transformed features | None | None | PASS |
| Finite transformed values | All finite | All finite | PASS |

All eight checks passed for both saved pipelines.

The 5 percent minority-class threshold is configurable
because a naturally rare event can legitimately occur
in less than 5 percent of observations, requiring a
justified lower threshold.

### Gate 2 — Model performance

The saved ETA and cancellation pipelines were evaluated
on the existing held-out test set of 2,392 orders.

The ETA baseline predicts the training-set mean delivery
time. Cancellation PR-AUC is computed using
average_precision_score, consistently with Part B.

| Metric | Required | Actual result | Status |
|---|---|---|---|
| ETA baseline RMSE | Reference | 14.749624 min | Reference |
| ETA model RMSE | At most 70% of baseline | 5.581987 min | PASS |
| ETA RMSE reduction | At least 30% | 62.1551% | PASS |
| Test positive rate | Reference | 0.065635 | Reference |
| Cancellation PR-AUC | At least 0.131271 | 0.337409 | PASS |
| Cancellation probabilities containing NaN | None | None | PASS |
| Probability range | Finite and within [0, 1] | Valid | PASS |

The model gate passed without changing the selected
models, fitted preprocessing or business-cost threshold.

### Gate 3 — Output quality

Cancellation flags are generated using the saved
threshold of 0.10 from models/cancel_threshold.json.

| Check | Actual result | Status |
|---|---|---|
| ETA prediction count | 2392 | PASS |
| Cancellation prediction count | 2392 | PASS |
| Finite ETA predictions | All finite | PASS |
| Strictly positive ETA predictions | All positive | PASS |
| Minimum predicted ETA | 22.039548 min | PASS |
| Maximum predicted ETA | 136.703699 min | PASS |
| Binary cancellation flags | Only 0 and 1 | PASS |
| Unflagged orders | 1959 | Valid |
| Flagged orders | 433 | Valid |

Flagged orders represent predicted cancellation risk,
not observed cancellations.

### Normal and deliberately failing runs

Normal execution:

```powershell
python -m mlops.pipeline_gates
```

Controlled failure demonstration:

```powershell
python -m mlops.pipeline_gates --simulate-bad-data
```

| Verification | Normal run | Simulated bad data |
|---|---|---|
| ETA data-quality gate | PASS | FAIL |
| Cancellation data-quality gate | PASS | FAIL |
| Model performance gate | PASS | SKIPPED |
| Output quality gate | PASS | SKIPPED |
| Release decision | APPROVED | BLOCKED |
| Process exit code | 0 | 1 |

The deliberate failure sets the items feature to a
constant value of 1 in an in-memory copy of the training
dataset.

Both pipelines correctly identify the constant raw
feature items and the constant transformed feature
num__items.

### Additional safety verification

| Invalid output test | Result |
|---|---|
| Negative ETA | Correctly rejected |
| Zero ETA | Correctly rejected |
| Invalid cancellation label | Correctly rejected |
| NaN ETA | Correctly rejected |
| Mismatched prediction counts | Correctly rejected |

All five additional negative tests passed.

SHA-256 hash comparisons confirmed that the training
dataset, test dataset, both saved predictive pipelines
and saved cancellation threshold remained unchanged
during the deliberate failure simulation.

### Limitations and technical decisions

- Both saved pipelines are checked independently.
- The expected feature counts are specific to the current
  model and preprocessing contracts.
- The minority-class threshold can be configured using
  the --min-minority-share command-line option.
- Additional finite-value, probability-range and output
  shape checks provide preventive validation.
- The release decision establishes compliance with the
  implemented gates on the tested dataset. It does not
  guarantee future production performance.
- Continuous monitoring and drift detection are addressed
  in subsequent Part E tasks.

### Verification evidence

Verification date: 16 December 2026.

Actual passing and failing execution outputs, printed
failure reasons, process exit codes, negative tests and
file-integrity results are recorded in
`docs/verification_log.md` under the E3 section.


## E4 — Monitoring (2 marks)

### Objective

Monitor predictive API requests, identify operational
failures, measure response latency and track cancellation
risk while protecting sensitive request information.

### Implementation

| Component | File |
|---|---|
| Monitoring metrics | mlops/monitoring.py |
| Structured JSON logger | mlops/monitoring.py |
| API middleware | app/main.py |
| Reproducible simulation | scripts/partE_monitoring.py |
| Runtime prediction log | logs/predictions.jsonl |
| Verification evidence | docs/verification_log.md |

The PredictionMonitor class maintains counters, a rolling
cancellation-risk gauge and latency statistics.

The PredictionLogger class appends structured JSON records
using an explicit field allow-list.

FastAPI middleware monitors POST requests to /predict/eta
and /predict/cancel-risk, including validation failures
and internal model errors.

Non-prediction endpoints are excluded from these metrics.

### Structured logging

Each predictive request produces one JSON line with
the following fields:

| Field | Description |
|---|---|
| timestamp | Request completion timestamp in UTC |
| model_version | SHA-256-based model artifact identifier |
| endpoint | Predictive API endpoint |
| prediction | ETA in minutes or cancellation probability |
| confidence | Defined confidence estimate |
| confidence_type | Confidence calculation method |
| latency_ms | Request processing time in milliseconds |
| status_code | HTTP response status |
| flag | Binary cancellation decision or null |

Failed requests have null prediction, confidence,
confidence_type and flag fields.

The logger does not receive raw request bodies.
Customer identifiers, personal information, API keys
and raw exception messages are excluded.

The runtime logs directory is excluded from Git.

### Monitoring metrics

| Metric | Type | Definition |
|---|---|---|
| Total predictions | Counter | Successful predictive requests |
| Total errors | Counter | Failed predictive requests |
| Total requests | Derived counter | Successful predictions plus errors |
| Cancellation flagged share | Gauge | Flagged proportion among the latest 100 successful cancellation predictions |
| Request latency | Distribution | Latest 10,000 predictive request latency observations |

Counters and rolling windows are process-local.
They reset when the application restarts.

The cancellation gauge excludes ETA predictions
and failed cancellation requests.

### Confidence definitions

The ETA model is a regression model and does not
directly provide a prediction probability.

Its confidence proxy is derived from the training-validation
RMSE in the FINAL row of experiments/experiment_log.csv.

The calculation uses the normal-distribution probability
of an error falling within plus or minus 10 minutes,
assuming normally distributed, zero-centred errors.

The calculation is equivalent to:

confidence = erf(10 / (sqrt(2) * validation_RMSE))

The observed ETA confidence proxy was
0.935389913881035, approximately 93.5390 percent.

This is a model-level approximation, not a calibrated
per-order probability or a measure of model accuracy.

Cancellation confidence is defined as:

- Predicted cancellation probability for a flagged order.
- One minus that probability for an unflagged order.

The cancellation flag uses the saved business-cost
threshold of 0.10. Therefore, a flagged prediction can
have a decision confidence below 0.50.

### Verification methodology

Execution command:

    python -m scripts.partE_monitoring

The simulation selected 120 complete test orders without
replacement using random seed 42.

It sent 80 ETA requests and 120 cancellation-risk requests
through FastAPI TestClient, producing 200 total requests.

The 120 cancellation requests were selected to exercise
the rolling last-100 cancellation gauge.

Both saved predictive pipelines were reused without
retraining or refitting.

### Actual monitoring results

Verification date: 16 December 2026 (IST).

| Metric | Actual result |
|---|---:|
| Total predictive requests | 200 |
| Successful predictions | 200 |
| Failed requests | 0 |
| Successful request rate | 100% |
| ETA requests | 80 |
| Cancellation requests | 120 |
| Newly appended JSON log records | 200 |
| Latency observations | 200 |
| Overall flagged cancellation predictions | 15/120 |
| Overall flagged share | 12.50% |
| Rolling cancellation window | 100 |
| Flags in the latest window | 12 |
| Rolling flagged share | 12.00% |

The flagged share measures predicted cancellation risk,
not the observed cancellation rate.

### Actual latency distribution

| Metric | Milliseconds |
|---|---:|
| Mean | 29.309716 |
| P50 | 25.420200 |
| P95 | 47.991955 |
| P99 | 62.533832 |

Latency statistics were independently recomputed from
the 200 newly appended JSON log records and matched
the monitoring snapshot.

P99 matters more than average latency when assessing
slow user experiences because the average can hide
unusually slow requests affecting a small group of users.

These measurements represent sequential local TestClient
requests through response preparation, excluding logging
overhead and external network transfer.

### Simulation verification

| Check | Actual result |
|---|---|
| All 200 HTTP requests succeeded | PASS |
| Prediction and error counters | PASS |
| Last-100 cancellation gauge | PASS |
| Exactly 200 new JSON records | PASS |
| Previous runtime records preserved | PASS |
| Explicit log field allow-list | PASS |
| API and logged predictions agree | PASS |
| Logged confidence values | PASS |
| Endpoint request counts | PASS |
| Independent latency verification | PASS |
| Simulation exit code | 0 |

### Privacy, error handling and recovery

A separate controlled verification tested unauthorized
request fields, a simulated internal model failure and
successful prediction recovery.

| Check | Actual result |
|---|---|
| Unauthorized request fields | HTTP 422 |
| Simulated internal model failure | HTTP 500 |
| Normal prediction after failure | HTTP 200 |
| Successful predictions | 1 |
| Failed predictive requests | 2 |
| Total predictive requests | 3 |
| Newly appended log records | 3 |
| Failed cancellation excluded from gauge | PASS |
| Failed request prediction fields | null |
| Synthetic personal-data marker absent | PASS |
| Synthetic API key absent | PASS |
| Raw exception message absent | PASS |
| Raw request body absent | PASS |
| Previous runtime logs preserved | PASS |
| Privacy and error test exit code | 0 |

The internal model failure was simulated temporarily
using unittest.mock. The saved model was not modified.

### E1 API regression verification

The existing API checks were executed again after
monitoring integration:

    python -m tests.api_checks

| Check | Actual result |
|---|---|
| All six API endpoints | PASS |
| Shared feature engineering | PASS |
| Maximum offline/API ETA difference | 0.0 |
| Maximum offline/API cancellation probability difference | 0.0 |
| Invalid request rejection | PASS |
| Grounded support answer | PASS |
| Prompt injection refusal | PASS |
| Internal context protection | PASS |
| Regression exit code | 0 |

No tracked changes were detected in the original
datasets, saved models or shared feature engineering.

### Limitations and technical decisions

- The 80 ETA and 120 cancellation request distribution
  is a controlled verification design.
- Monitoring metrics are process-local rather than
  persistent or shared across multiple workers.
- Latency storage is bounded to 10,000 observations.
- The ETA confidence proxy depends on the experiment
  log and assumptions about prediction errors.
- Confidence values are not independently calibrated.
- Local sequential simulation does not establish
  concurrent production performance.
- Disk-write failures and multi-worker logging have
  not been verified.
- Privacy verification covers the structured prediction
  log and tested synthetic inputs.

### Verification evidence

The E4 section of docs/verification_log.md contains:

- Actual simulation results and latency measurements.
- Twenty unchanged JSON lines from the verified
  200-request simulation.
- Three actual error and recovery log records.
- Monitoring and structured logging unit-test results.
- API regression and privacy verification results.
- Runtime log Git exclusion evidence.

All required E4 monitoring functions and execution
evidence have been verified locally.

## E5 — Drift analysis (2 marks)

### Objective

Detect changes in the distributions of incoming order
data relative to the training reference population.

The objective is to identify potential changes that
require investigation before they affect the reliability
of ETA and cancellation-risk predictions.

### Implementation

| Component | File |
|---|---|
| Numeric KS and PSI functions | mlops/drift.py |
| Categorical weather PSI | mlops/drift.py |
| Controlled drift simulation | mlops/drift.py |
| Training reference | data/train.csv |
| Original comparison dataset | data/test.csv |
| Verification evidence | docs/verification_log.md |

Execution command from the repository root:

    python -m mlops.drift

The reference dataset contains 9568 rows and the test
dataset contains 2392 rows. Both contain 17 columns.

### Monitored inputs

| Input | KS test | PSI | Model feature |
|---|---|---|---|
| items | Yes | Yes | Yes |
| order_value_inr | Yes | Yes | Yes |
| distance_km | Yes | Yes | Yes |
| prep_time_min | Yes | Yes | Not a model feature |
| rider_load | Yes | Yes | Yes |
| promo_used | Yes | Yes | Yes |
| weather | N/A | Yes | Yes |

Although prep_time_min was excluded from the predictive
models because it is unavailable at order time, it is
still monitored as a data input as required.

### Kolmogorov-Smirnov test

The two-sample KS test compares the empirical cumulative
distribution functions of the reference and current
numeric observations.

The KS statistic measures their maximum absolute
difference.

The null hypothesis is that both samples come from
the same underlying distribution.

The implementation uses scipy.stats.ks_2samp with a
two-sided alternative and automatic method selection.

Missing numeric observations are ignored.

Weather is nominal categorical data, so the numeric
KS test is not applied to it.

### Population Stability Index

PSI is calculated as:

    PSI = sum((A_i - E_i) * ln(A_i / E_i))

where E_i is the reference proportion and A_i is
the current proportion in bin or category i.

Numeric bin boundaries are computed exclusively from
the training-reference quantiles.

The implementation initially requests ten bins,
removes duplicate quantile boundaries, and reports
the actual number of bins used.

Outer boundaries are extended to negative and positive
infinity to retain observations outside the reference
range.

Empty-bin proportions are replaced with 0.0001.
Nonempty proportions remain unchanged.

Weather PSI uses four fixed categories:

- clear
- rain
- heavy_rain
- missing

Missing weather observations are retained as their
own category rather than discarded.

### Drift classification

| PSI range | Classification |
|---|---|
| Below 0.1 | No drift |
| 0.1 to 0.2 inclusive | Monitor |
| Above 0.2 | Significant drift |

These classification thresholds follow the assignment.

### Actual missing values and bin counts

| Numeric input | Training missing | Test missing | Actual bins |
|---|---:|---:|---:|
| items | 0 | 0 | 6 |
| order_value_inr | 0 | 0 | 10 |
| distance_km | 388 | 91 | 10 |
| prep_time_min | 286 | 74 | 10 |
| rider_load | 281 | 78 | 5 |
| promo_used | 0 | 0 | 1 |

Repeated reference-quantile boundaries reduce the
actual number of bins for items, rider_load and promo_used.

The promo_used feature collapses to one bin, giving
PSI equal to zero under the assignment convention.

The KS test is still calculated for promo_used.

### Table A: Training reference vs original test

Verification date: 16 December 2026 (IST).

| Feature | Feature status | Reference n | Current n | Bins | KS statistic | KS p-value | PSI | Drift |
|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Model feature | 9568 | 2392 | 6 | 0.008047659 | 9.996196958e-01 | 0.000743792 | No drift |
| order_value_inr | Model feature | 9568 | 2392 | 10 | 0.013273411 | 8.861135851e-01 | 0.001676477 | No drift |
| distance_km | Model feature | 9180 | 2301 | 10 | 0.014176843 | 8.470733758e-01 | 0.003085176 | No drift |
| prep_time_min | Not a model feature | 9282 | 2318 | 10 | 0.014360506 | 8.323813025e-01 | 0.002971268 | No drift |
| rider_load | Model feature | 9287 | 2314 | 5 | 0.004768657 | 1.000000000e+00 | 0.000899002 | No drift |
| promo_used | Model feature | 9568 | 2392 | 1 | 0.008047659 | 9.996196958e-01 | 0.000000000 | No drift |
| weather | Model feature | 9568 | 2392 | 4 | N/A | N/A | 0.000681698 | No drift |

All seven monitored inputs have PSI below 0.1.

The highest original PSI is 0.003085176 for distance_km.

No significant drift is detected under the specified
PSI thresholds.

The numeric KS tests also do not reject the common
distribution null hypothesis at significance level 0.05.
This does not prove that the distributions are identical.

### Controlled shifted test simulation

A deep copy of the original test dataset is created
in memory.

Every observed distance is increased by 4 km, while
missing distance values remain unchanged.

Using NumPy default_rng with random seed 42, eligible
non-heavy-rain rows are sampled without replacement.

Missing weather rows are included in the eligible
population.

The selected weather values are changed to heavy_rain
until the exact target of 25 percent is reached.

| Simulation metric | Actual result |
|---|---:|
| Shifted rows | 2392 |
| Shifted columns | 17 |
| Observed distances increased | 2301 |
| Missing distances preserved | 91 |
| Original mean distance (km) | 4.157206 |
| Shifted mean distance (km) | 8.157206 |
| Original heavy-rain rows | 184 |
| Original heavy-rain share | 7.692308% |
| Eligible weather rows | 2208 |
| Relabelled weather rows | 414 |
| Final heavy-rain rows | 598 |
| Final heavy-rain share | 25.00% |
| Other columns unchanged | 15 |

### Actual weather category distributions

| Category | Training reference | Original test | Shifted test | Relabelled from |
|---|---:|---:|---:|---:|
| clear | 6566 | 1670 | 1353 | 317 |
| rain | 2053 | 492 | 400 | 92 |
| heavy_rain | 756 | 184 | 598 | 0 |
| missing | 193 | 46 | 41 | 5 |
| Total | 9568 | 2392 | 2392 | 414 |

The 414 relabelled rows consist of 317 clear, 92 rain
and 5 missing-weather observations.

All existing heavy-rain observations are preserved.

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

### Results comparison

| Feature | Original PSI | Shifted PSI | Shifted classification |
|---|---:|---:|---|
| distance_km | 0.003085176 | 4.894525197 | Significant drift |
| weather | 0.000681698 | 0.232558804 | Significant drift |

Both deliberately modified inputs exceed the
significant-drift threshold of 0.2.

All five unchanged monitored inputs retain identical
drift statistics in the original and shifted comparisons.

The controlled simulation detects the intended
distribution changes without changing the original data.

### Business interpretation

A substantial increase in delivery distance could
expose the ETA model to a different operating
distribution from its training reference.

An increase in heavy-rain orders could also affect
delivery-time and cancellation-risk predictions.

The simulated distance and weather changes therefore
justify investigating predictive performance using
recent labelled orders.

The PSI values do not establish that model accuracy
has actually deteriorated.

### Proposed retraining rule

When PSI is between 0.1 and 0.2 inclusive, increase
monitoring frequency and investigate data quality,
and when PSI exceeds 0.2, investigate the affected
input and evaluate model performance on recent
labelled orders.

If significant drift persists and the evaluation
confirms meaningful performance degradation, retrain
using representative recent data and release the
replacement model only after validation, fairness
checks and all release gates pass.

### Verification results

| Check | Actual result |
|---|---|
| Numeric drift unit tests | 12 printed checks passed |
| Numeric actual-data checks | 3 printed checks passed |
| Categorical weather checks | 11 printed checks passed |
| Shifted dataset checks | 13 printed checks passed |
| Complete drift comparison | PASS |
| Independent PSI calculation | 14/14 result rows agree |
| Actual bin counts in both tables | PASS |
| Excluded feature identification | PASS |
| Original significant drift features | 0 |
| Shifted significant drift features | distance_km and weather |
| Unchanged feature comparisons | 5/5 identical |
| Seed 42 reproducibility | PASS |
| Original DataFrames unchanged | PASS |
| Original CSV SHA-256 integrity | PASS |
| Final acceptance printed checks | 17 passed |
| Final acceptance exit code | 0 |

The initial numeric unit test contained an incorrect
expected bin count for synthetic discrete data because
quantile interpolation created additional boundaries.

The synthetic test was corrected and successfully
rerun without changing the drift implementation.

### Dataset integrity

The original SHA-256 hashes remained unchanged
throughout the E5 execution and verification.

| Dataset | SHA-256 |
|---|---|
| data/train.csv | 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411 |
| data/test.csv | 7efa4fba692c32f4277c14718c4eb686a9bb0ebaa07d390e413f9f4f007cdaed |

No tracked changes were detected in the datasets,
saved models or shared feature engineering.

### Limitations and technical decisions

- PSI detects marginal distribution changes rather
  than model performance degradation directly.
- The single-bin promo_used PSI cannot reveal changes
  in binary category proportions; KS provides
  additional information.
- Numeric missing observations are excluded, so
  changes in numeric missingness require separate
  monitoring.
- KS p-values for discrete features with tied values
  require cautious interpretation.
- Infinite outer bin boundaries ensure complete
  numeric observation coverage.
- Empty-bin smoothing prevents undefined logarithms.
- The shifted dataset is a controlled synthetic
  simulation, not evidence of production drift.
- The proposed retraining rule is an operational
  policy rather than an automated retraining service.
- No model was retrained, tuned or selected using
  the shifted or original test data.

### Verification evidence

The E5 section of docs/verification_log.md contains
the actual drift tables, weather counts, numerical
verification results, initial test error and correction,
dataset hashes and the proposed retraining rule.

Both required drift comparisons and all official
E5 execution acceptance conditions have been verified
locally.

## E6 — Responsible AI (3 marks)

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

## E7 — Version control and README (1.5 marks)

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

Remote branch and public repository verification were subsequently completed on 17 December 2026 at commit 2dc2b9f.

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

Part E publication, remote branch verification and fresh-clone reproduction were subsequently verified on 17 December 2026, including the end-to-end ETA rebuild. See docs/verification_log.md for evidence and limitations.

Docker image execution remains unverified;
the documented local-serving alternative
is retained.

The student supplied eight out-of-scope questions and personally graded eight answers in the final D4/D6 review. The student observation for this report is included below. Complete code-understanding verification remains outstanding.

No evaluator marks or production performance
are claimed.

<!-- BEGIN STUDENT PERSONAL ANALYSIS -->
## Student Personal Analysis

**Original student observation (Roman Hindi):**

Zomato ko customer ki personal information protect karna aur AI models ki performance regularly check karna zaroori hai, taaki data ka misuse na ho, models accurate aur fair results dein aur customers ka company par trust bana rahe.

**English translation (AI-assisted language editing):**

Zomato should protect customers' personal information and regularly monitor AI model performance to prevent data misuse, help maintain accurate and fair predictions, and preserve customer trust.

<!-- END STUDENT PERSONAL ANALYSIS -->
