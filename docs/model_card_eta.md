# Model Card: Delivery-Time Estimation (ETA)

Documentation date: 16 December 2026 (IST).

## 1. Model details

| Property | Value |
|---|---|
| Model name | Delivery-time estimation |
| Model family | Lasso regression |
| Target | delivery_time_min |
| Output unit | Minutes |
| Model artifact | models/eta_pipeline.joblib |
| Lasso alpha | 0.01 |
| Artifact size | 3414 bytes |
| Model version | c90620421f76 |
| SHA-256 | c90620421f76cbd8d0375f69e11d93db8b304fc04edf0931b94a1b16e8d995d7 |
| API endpoint | POST /predict/eta |

The saved pipeline contains shared feature engineering,
fitted preprocessing and the final Lasso estimator.

## 2. Intended use

The model estimates food-delivery duration at order
time using available operational order information.

It is intended to support customer-facing ETA estimates
and operational planning.

The estimate is not a guaranteed delivery deadline.
It must not be used as the sole basis for penalising
delivery riders, restaurants or customers.

The model is an educational prototype trained on
synthetic data, not a validated production Zomato model.

## 3. Training data and methodology

| Dataset property | Value |
|---|---|
| Training file | data/train.csv |
| Training orders | 9568 |
| Held-out test file | data/test.csv |
| Test orders | 2392 |
| Total cleaned orders | 11960 |
| Split | 80/20, stratified on cancelled |
| Split seed | 42 |
| Generator seed | 2026 |
| Data type | Synthetic |

Data covers the five assignment cities and the
January-April 2026 order period.

The training data contains deliberately introduced
missing values and retained extreme order baskets.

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

Feature engineering joins restaurant information,
extracts time features, applies training restaurant
frequencies, and creates interaction and distance
band features.

Numeric imputation, scaling and categorical encoding
are contained in the fitted pipeline.

The preprocessing statistics are learned from
training data only.

The actual preparation duration, cancellation,
refund outcomes and other leakage-prone inputs
are excluded from the prediction feature set.

Model selection was performed in Part B using
training cross-validation. The test data was not
used for model selection or tuning.

Training dataset SHA-256:

    6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411

## 4. Overall performance metrics

The following results reproduce the final held-out
evaluation of the existing saved model.

| Metric | Actual result |
|---|---:|
| Test orders | 2392 |
| Baseline RMSE (minutes) | 14.749624 |
| Final test RMSE (minutes) | 5.581987 |
| Final test MAE (minutes) | 4.150628 |
| Test R-squared | 0.856765 |
| Validation RMSE (minutes) | 5.411412 |
| Training CV RMSE (minutes) | 5.414022 |
| Baseline RMSE reduction (%) | 62.155055 |
| Residual mean (minutes) | 0.008571 |
| Residual SD (minutes) | 5.581981 |

The model meets the assignment requirement of at
least a 30 percent reduction in baseline RMSE.

The mean absolute prediction error is approximately
4.15 minutes on the synthetic held-out
test population.

Residuals are defined as actual minus predicted.
Residual standard deviation uses ddof=0.

### Performance by city

| Segment | Orders | RMSE (min) | MAE (min) | Residual mean (min) | Residual SD (min) |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 5.283288 | 4.094924 | 0.006607 | 5.283283 |
| Delhi | 450 | 5.479532 | 4.033097 | 0.172456 | 5.476818 |
| Hyderabad | 426 | 5.438269 | 3.878686 | -0.063332 | 5.437901 |
| Mumbai | 525 | 5.427323 | 4.091555 | 0.194467 | 5.423838 |
| Pune | 473 | 6.253588 | 4.633937 | -0.286767 | 6.247010 |

### Performance by distance segment

| Segment | Orders | RMSE (min) | MAE (min) | Residual mean (min) | Residual SD (min) |
|---|---:|---:|---:|---:|---:|
| Short (0 < d <= 3 km) | 950 | 4.349784 | 3.486175 | 0.120103 | 4.348125 |
| Medium (3 < d <= 7 km) | 1021 | 4.964354 | 3.962514 | -0.305346 | 4.954955 |
| Long (d > 7 km) | 330 | 6.313468 | 4.952045 | 0.261626 | 6.308044 |
| Distance missing | 91 | 14.157909 | 10.291595 | 1.448643 | 14.083601 |

Every test order belongs to exactly one city and
one distance segment, with missing distances
reported separately.

## 5. Limitations

- The training and evaluation data are synthetic.
  Performance on real production orders is unverified.
- Pune has the highest RMSE among the five cities.
- Orders with missing distance have the highest
  RMSE among the evaluated distance segments.
- Error spread increases across the known short,
  medium and long distance bands.
- Missing-value imputation cannot recover all
  information lost from an unavailable distance.
- Distribution changes in distance or weather
  may reduce predictive reliability.
- The model produces point estimates, not calibrated
  prediction intervals.
- The API confidence proxy is model-level and is
  not an individually calibrated uncertainty estimate.

## 6. Ethical considerations

ETA estimates should be communicated as estimates,
rather than guaranteed delivery times.

City-level error differences should be monitored.
The observed differences do not by themselves prove
unfair treatment or discrimination.

Low-information and high-uncertainty orders should
receive appropriate operational review rather
than automatic penalties.

Prediction logs must exclude customer identifiers,
order identifiers, raw request bodies and secrets.

The synthetic training data does not establish that
the system is suitable for real-world deployment.

Any future deployment would require representative
validation data, ongoing monitoring, privacy controls
and human oversight.

## 7. Verification and monitoring

The saved pipeline is evaluated through the existing
feature-engineering and preprocessing path.

Relevant repository evidence:

- reports/partB_eta_model.md
- experiments/experiment_log.csv
- reports/partE_serving_and_responsible_ai.md
- docs/verification_log.md

Relevant verification commands from repository root:

    python -m tests.api_checks
    python -m mlops.pipeline_gates
    python -m mlops.drift

The model card reports the existing selected model.
No model retraining, test-based tuning or threshold
selection was performed to generate this document.

Model files must never be loaded from untrusted sources.
