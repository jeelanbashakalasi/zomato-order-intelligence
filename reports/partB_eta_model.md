
# Part B - Stage 1: Delivery-Time Regression

## Task 1: Problem Framing and Baseline

### Business Objective

The objective is to provide customers with a reliable
estimated delivery time in minutes. Reliable estimates
can help customers plan their time and reduce uncertainty
while waiting for their orders.

### Machine Learning Problem

| Parameter | Description |
|---|---|
| Learning type | Supervised learning |
| Problem type | Regression |
| Target variable | delivery_time_min |
| Prediction unit | Minutes |
| Primary evaluation metric | Root Mean Squared Error (RMSE) |
| Training dataset | data/train.csv |
| Test dataset | data/test.csv |
| Training orders | 9568 |
| Test orders | 2392 |
| Random seed | 42 |

### Baseline Method

The baseline predicts the mean delivery time calculated
exclusively from the training dataset. The same constant
prediction is assigned to every test order.

The original Part A train-test split is preserved.
The test dataset is not used to fit the baseline or
make model selection and tuning decisions.

### Baseline Results

| Metric | Actual result |
|---|---:|
| Training mean (minutes) | 53.916607 |
| Baseline test RMSE (minutes) | 14.749624 |
| Independently calculated RMSE (minutes) | 14.749624 |
| Required RMSE reduction | 30% |
| Maximum target RMSE (minutes) | 10.324737 |

### Verification

- Dataset integrity assertions: PASSED.
- Training and test order ID overlap: Zero.
- Target values are finite in both datasets.
- Scikit-learn and NumPy RMSE calculations agree
  within an absolute tolerance of 1e-9.
- Baseline calculation completed successfully.

### Business Interpretation

The baseline predicts approximately 53.92 minutes for
every order, regardless of its individual characteristics.
Its test RMSE is approximately 14.75 minutes.

A feature-based regression model should improve upon
this constant prediction by learning patterns associated
with delivery duration.

RMSE penalises larger prediction errors more heavily,
making it useful when large delivery-time estimation
errors are undesirable.

### Success Criterion

The final model must achieve at least a 30% reduction
in test RMSE relative to the baseline.

Maximum target RMSE = Baseline RMSE * 0.70

RMSE reduction (%) =
(Baseline RMSE - Final model RMSE) / Baseline RMSE * 100

The baseline test RMSE is a reporting figure only.
Model selection and hyperparameter tuning will use
training data and validation results exclusively.

Final model evaluation: Completed. See Task 6 for verified results.

### Reproduction Command

Run from the repository root:

`python -m scripts.partB_eta`



---

## Task 2: Feature Engineering and Leakage Register

### Feature Engineering Approach

The reusable function `build_features(df, freq_counts)`
is implemented in `src/features.py`.

The original Part A training split is used with missing
values preserved. Restaurant information is added using
a many-to-one left join on restaurant_id.

The function preserves the original row count and index
and returns only approved model features.

### Engineered Features

| Feature | Description |
|---|---|
| hour | Hour extracted from order_ts |
| is_peak_hour | 1 for hours 19, 20 and 21; otherwise 0 |
| hour_sin | sin(2 * pi * hour / 24) |
| hour_cos | cos(2 * pi * hour / 24) |
| restaurant_frequency | Number of orders for the restaurant in the training set |
| distance_rain | Distance multiplied by an indicator for rain or heavy rain |
| distance_band | Short, medium or long distance category |
| cuisine | Restaurant cuisine from restaurants.csv |
| rating | Restaurant rating from restaurants.csv |
| avg_prep_min | Historical average preparation time |
| price_tier | Restaurant price category |

Cyclical encoding preserves the circular relationship
between hours of the day, including midnight.

Restaurant frequency counts are computed using:

`train["restaurant_id"].value_counts().to_dict()`

These counts are computed once using the full training
set. This is permitted because the counts do not use
the target variable. Unseen restaurant IDs receive a
frequency of zero.

The counts are stored in the FunctionTransformer
keyword arguments and are not recomputed from
validation, test or serving inputs.

### Distance Binning

| Band | Distance in kilometres |
|---|---|
| Short | 0 to 3 inclusive |
| Medium | Greater than 3 and up to 7 inclusive |
| Long | Greater than 7 |
| Missing | Preserved as missing before preprocessing |

The distance boundaries are fixed implementation
choices and were not selected using test data.

Missing weather or distance values are preserved in
the interaction feature until pipeline imputation.

### Approved Feature Groups

Numerical features (14):

- items
- order_value_inr
- distance_km
- rider_load
- promo_used
- hour
- is_peak_hour
- hour_sin
- hour_cos
- restaurant_frequency
- rating
- avg_prep_min
- price_tier
- distance_rain

Categorical features (5):

- city
- weather
- payment_mode
- cuisine
- distance_band

### Leakage Register

| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Unique identifier; not a meaningful predictive input |
| customer_id | Excluded | Direct customer identifier; avoids identity-based memorisation |
| delivery_time_min | Excluded from features | Target variable for ETA regression |
| cancelled | Excluded | Future order outcome unavailable at prediction time |
| refund_issued | Excluded | Recorded after the order outcome |
| prep_time_min | Excluded | Actual preparation duration is not assumed to be known when the ETA is shown |
| rider_load | Included | Assumed to be a current workload snapshot available when the ETA is requested |
| restaurant_id | Transformed only | Used for restaurant lookup and training frequency encoding; raw ID excluded |
| order_ts | Transformed only | Used for hour, peak-hour and cyclical features; raw timestamp excluded |
| is_value_outlier | Excluded | Part A flag uses full-training IQR statistics; excluded to avoid fold-level preprocessing leakage |

The ETA is assumed to be generated when the order
is placed or confirmed, before actual preparation
duration and final order outcomes are known.

The historical restaurant average preparation time
(avg_prep_min) is used instead of actual preparation
time. Restaurant reference attributes are assumed
to be available at prediction time.

Rider load is assumed to represent the current
operational workload. This assumption must remain
consistent with the API input contract in Part E.

### Preprocessing Pipeline

The shared preprocessing pipeline is implemented
by `build_preprocessing_pipeline(freq_counts, drop_first)`.

The first step is FunctionTransformer with
build_features and the fixed training frequency counts.

The second step is ColumnTransformer, which applies
separate numerical and categorical preprocessing.

| Feature type | Preprocessing |
|---|---|
| Numerical | Median imputation followed by StandardScaler |
| Categorical | Most-frequent imputation followed by OneHotEncoder |

Linear-family models use:

`OneHotEncoder(drop="first", handle_unknown="ignore")`

Tree-based models use:

`OneHotEncoder(drop=None, handle_unknown="ignore")`

Dense output is used for the current feature matrix.

All fitted imputation, scaling and encoding statistics
are learned from the relevant training partition only.
During cross-validation, preprocessing must be fitted
inside each training fold, not before cross-validation.

The fixed target-independent restaurant counts are
the explicitly permitted full-training exception.

### Full-Rank Verification

The linear-family design matrix includes an additional
intercept column of ones.

| Metric | Actual result |
|---|---:|
| Training rows | 9568 |
| Original columns | 17 |
| Engineered features | 19 |
| Numerical features | 14 |
| Categorical features | 5 |
| Processed linear-family features | 30 |
| Processed tree-model features | 35 |
| Missing values after preprocessing | 0 |
| Required rank including intercept | 31 |
| Actual matrix rank | 31 |

Full-column-rank verification: PASSED.

Dropping the first category prevents redundant dummy
columns when an intercept is included. The numerical
rank check confirms that the complete training design
matrix has full column rank.

### Feature Engineering Verification

| Check | Result |
|---|---|
| Original input integrity | PASS |
| Approved feature schema | PASS |
| Hour and peak-hour encoding | PASS |
| Cyclical encoding consistency | PASS |
| Restaurant frequency encoding | PASS |
| Unknown restaurant frequency | PASS |
| Distance bin boundaries | PASS |
| Missing-value preservation | PASS |
| Leakage exclusion test | PASS |
| Serving input compatibility | PASS |

Total feature engineering checks passed: 10/10.

These checks were executed directly during development.
Serving input compatibility here means that feature
generation works without target and outcome columns;
the actual API integration is not yet tested.

### Training-Fold Preprocessing Verification

A shuffled five-fold KFold splitter with random_state=42
was used to select the first fold for verification.

| Partition | Actual rows |
|---|---:|
| Training fold | 7654 |
| Validation fold | 1914 |

| Check | Result |
|---|---|
| Full-rank verification | PASS |
| Training-fold medians | PASS |
| Training-fold categorical modes | PASS |
| Training-fold scaling statistics | PASS |
| Training-fold encoder categories | PASS |
| Validation transformation | PASS |
| Validation statistics isolation | PASS |
| Tree preprocessing verification | PASS |

Total preprocessing checks passed: 8/8.

Changing validation distance values in memory did not
change the fitted imputation statistics or scaler means.

No test dataset was used to fit or verify the
Task 2 preprocessing design.

### Reproduction Command

Run from the repository root:

`python -m tests.partB_preprocessing_checks`

Actual result: All 8 preprocessing checks passed.
Matrix rank: 31 out of 31.

### Business Interpretation

Distance, weather, order timing and restaurant
characteristics provide operational context for
delivery-time prediction.

Excluding future order outcomes makes the model design
more representative of a real prediction scenario.

The predictive usefulness of these features will be
evaluated through training and validation in later tasks.



### Final Reproducibility and Regression Checks

All feature engineering and preprocessing verification
checks are now available as permanent Python test files.

Run the following commands from the repository root:

| Command | Actual result |
|---|---|
| `python -m tests.partB_feature_checks` | 10/10 PASS |
| `python -m tests.partB_preprocessing_checks` | 8/8 PASS |
| `python -m tests.partA_assertion_checks` | 12/12 PASS |
| Total | 30/30 PASS |

The final linear-family design matrix has 30 processed
features and a full column rank of 31 including the
intercept.

The tree-model preprocessing produces 35 features.
All processed values are finite.

The Part A validation tests continue to pass after
the Part B feature engineering implementation.

Git integrity checks detected only the five intended
new files and no changes to previously tracked files.

Verification date: 7 December 2026.

Final model training, evaluation and API integration
remain pending.

---

## Task 3: Linear and Distance-Based Models

### Modelling and Validation Protocol

Linear Regression and K-Nearest Neighbours Regression
were evaluated using the original Part A training
dataset containing 9,568 orders.

Both models use the shared feature engineering and
preprocessing pipeline implemented in src/features.py.

The evaluation protocol uses:

- Five-fold cross-validation.
- shuffle=True and random_state=42.
- RMSE as the evaluation metric.
- Numerical imputation and StandardScaler.
- Categorical imputation and one-hot encoding.
- Preprocessing fitted inside each CV training fold.

Restaurant frequency counts use the explicitly
permitted full-training, target-independent approach.

A fixed ETA validation split is implemented through
make_eta_validation_split(train) in scripts/partB_eta.py.

The split uses test_size=0.2 and random_state=42.

| Partition | Orders |
|---|---:|
| Original training dataset | 9568 |
| Model fitting partition | 7654 |
| ETA validation partition | 1914 |

The split is reproducible, has zero overlapping order
IDs and preserves all original training orders.

The fixed validation partition and the first shuffled
CV validation fold contain the same 1,914 order IDs.
Therefore, their results are not independent estimates
of generalisation performance.

The original Part A test dataset was not accessed
during Task 3 model training or model selection.

### Linear Regression

LinearRegression(fit_intercept=True) was fitted using
the shared preprocessing pipeline with drop_first=True.

The fitted preprocessing produces 30 numerical
features after transformation and encoding.

#### Cross-Validation Results

All RMSE values are in minutes.

| Fold | RMSE |
|---|---:|
| 1 | 5.423207 |
| 2 | 5.707415 |
| 3 | 5.379358 |
| 4 | 5.174631 |
| 5 | 5.404343 |
| Mean | 5.417791 |
| Standard deviation | 0.170115 |

Fixed ETA validation RMSE: 5.423207 minutes.

The CV standard deviation is calculated using ddof=0.

#### Coefficient Interpretation

The coefficients below are taken from the model fitted
on the fixed ETA fitting partition of 7,654 orders.

The three largest coefficients by absolute magnitude
are:

| Rank | Feature | Coefficient | Absolute magnitude |
|---:|---|---:|---:|
| 1 | cat__weather_heavy_rain | 14.272229 | 14.272229 |
| 2 | num__distance_km | 11.075804 | 11.075804 |
| 3 | cat__weather_rain | 6.143231 | 6.143231 |

1. Heavy rain: The heavy-rain dummy contributes
   approximately 14.27 additional minutes compared
   with the baseline weather category, clear, with
   the remaining model terms held fixed.

2. Distance: A one-standard-deviation increase in
   distance contributes approximately 11.08 additional
   minutes through the numerical distance term.

   The fitted distance scaling factor is 2.740540 km.

   Original-unit coefficient:

   11.075804 / 2.740540 = 4.041468 minutes per km.

3. Rain: The rain dummy contributes approximately
   6.14 additional minutes compared with the baseline
   weather category, clear, with the remaining model
   terms held fixed.

These are individual fitted model contributions and
not independently established causal effects.

Because the model also includes distance_rain and
distance_band, the total prediction change caused by
changing distance or weather can differ from these
individual coefficient contributions.

#### Dropped Categorical Baselines

| Feature | Baseline category |
|---|---|
| city | Bengaluru |
| weather | clear |
| payment_mode | card |
| cuisine | Biryani |
| distance_band | long |

Fitted intercept: 52.476794 minutes.

The intercept corresponds to zero-valued transformed
numerical inputs and baseline categorical encodings.
It is not necessarily the prediction for a realistic
individual order.

### K-Nearest Neighbours Regression

KNeighborsRegressor was evaluated using scaled numerical
features and full one-hot encoding.

Full one-hot encoding preserves symmetric distances
between distinct categories.

The model uses uniform neighbour weights, Euclidean
distance and one worker for CPU-friendly execution.

All 15 required odd values of k from 3 to 31 were
evaluated using the same five-fold CV protocol.

#### KNN Hyperparameter Results

All RMSE values are in minutes.

| k | Mean CV RMSE | CV RMSE std | Validation RMSE |
|---:|---:|---:|---:|
| 3 | 8.123370 | 0.158737 | 7.982061 |
| 5 | 7.644900 | 0.163239 | 7.628801 |
| 7 | 7.471348 | 0.221482 | 7.414303 |
| 9 | 7.385811 | 0.229321 | 7.322448 |
| 11 | 7.335074 | 0.232492 | 7.277039 |
| 13 | 7.313395 | 0.254273 | 7.242986 |
| 15 | 7.305787 | 0.244441 | 7.245420 |
| 17 | 7.315399 | 0.229180 | 7.250237 |
| 19 | 7.331834 | 0.233350 | 7.241535 |
| 21 | 7.348697 | 0.228198 | 7.238771 |
| 23 | 7.361507 | 0.229830 | 7.261925 |
| 25 | 7.367563 | 0.223793 | 7.270143 |
| 27 | 7.382546 | 0.230835 | 7.281731 |
| 29 | 7.390599 | 0.232383 | 7.282316 |
| 31 | 7.406334 | 0.234428 | 7.290424 |

#### Selected KNN Configuration

| Parameter | Selected value |
|---|---|
| n_neighbors | 15 |
| weights | uniform |
| metric | euclidean |
| n_jobs | 1 |
| Processed features | 35 |
| Mean CV RMSE | 7.305787 |
| CV RMSE std | 0.244441 |
| Validation RMSE | 7.245420 |

The selected value is k=15 because it produces the
lowest mean cross-validation RMSE.

Although k=21 has a slightly lower fixed validation
RMSE, it is not selected because the specified
selection criterion is mean five-fold CV RMSE.

Exact ties in mean CV RMSE are resolved by selecting
the smaller k.

### Model Comparison

| Model | Mean CV RMSE | CV RMSE std | Validation RMSE |
|---|---:|---:|---:|
| Linear Regression | 5.417791 | 0.170115 | 5.423207 |
| KNN (k=15) | 7.305787 | 0.244441 | 7.245420 |

Linear Regression currently performs better than KNN
under the evaluated feature and validation protocol.

Its mean CV RMSE is approximately 1.89 minutes lower.

This comparison is preliminary. The final model will
be selected only after the remaining required model
families and hyperparameter searches are evaluated.

No final test performance or 30 percent improvement
claim is made at this stage.

### Experiment Tracking

All 16 development configurations are recorded in:

`experiments/experiment_log.csv`

The log contains one Linear Regression configuration
and 15 KNN configurations.

The data_version field contains the SHA-256 hash
of the original data/train.csv file.

All configurations use the same dataset version
and fixed ETA validation split.

All three test metric columns remain empty.

| Verification | Actual result |
|---|---|
| Required experiment schema | PASS |
| All 16 unique experiment IDs | PASS |
| Consistent training SHA-256 | PASS |
| Empty test metric columns | PASS |
| Numerical metric integrity | PASS |
| Model parameter verification | PASS |
| Terminal and CSV metric agreement | PASS |
| Best k selection | PASS |

All 8 experiment log verification checks passed.

The minimum experiment count of 12 has been exceeded.
However, experiment tracking remains in progress until
all remaining configurations and the single FINAL row
are recorded.

### Business Interpretation

The current results indicate that a linear model can
capture useful relationships between delivery duration,
distance, weather and other order characteristics.

Heavy rain and travel distance are prominent fitted
model terms that can help explain changes in estimated
delivery times.

Final generalisation performance and reliability across
different order segments will be assessed later.

### Reproduction Commands

Run from the repository root.

Linear Regression:

`python -c "from scripts.partB_eta import run_linear_regression; run_linear_regression()"`

KNN Regression:

`python -c "from scripts.partB_eta import run_knn_regression; run_knn_regression()"`

These are development-stage commands. Re-running the
same configurations updates their existing run IDs
rather than creating duplicate experiment entries.

Verification date: 7 December 2026.



---

## Task 4: Regularisation

### Objective

Ridge, Lasso and ElasticNet regression were evaluated
to investigate whether coefficient regularisation
improves delivery-time prediction and reduces
unnecessary model complexity.

All three models use the existing shared feature
engineering and preprocessing pipeline.

### Evaluation Protocol

- Original training dataset: 9,568 orders.
- Five-fold cross-validation with shuffle=True.
- Random seed: 42.
- Selection criterion: minimum mean CV RMSE.
- Fixed ETA fitting partition: 7,654 orders.
- Fixed ETA validation partition: 1,914 orders.
- Numerical median imputation and standard scaling.
- Categorical most-frequent imputation.
- OneHotEncoder with drop="first".
- Preprocessing fitted inside each CV training fold.
- Target-independent full-training restaurant
  frequency counts, as explicitly permitted.
- No test data used for model training or selection.

All three models use 30 transformed features.

Nine logarithmically spaced alpha values were evaluated
for each model, exceeding the required minimum of eight.

### Penalty Grid Design

| Model | Alpha grid | Configurations |
|---|---|---:|
| Ridge | np.logspace(-3, 5, 9) | 9 |
| Lasso | np.logspace(-4, 0, 9) | 9 |
| ElasticNet | np.logspace(-4, 0, 9) | 9 |

Ridge uses a different alpha range because its penalty
formulation differs from those of Lasso and ElasticNet
in scikit-learn.

ElasticNet uses a fixed l1_ratio of 0.5, giving equal
mixing weights to the L1 and L2 penalty components.

The mixing ratio is an implementation choice and is
not tuned in this experiment.

All configurations were evaluated using CPU-friendly
single-worker cross-validation.

### Ridge Regression

Ridge applies an L2 penalty to the squared
magnitudes of model coefficients.

The objective is to minimise:

    Sum of squared residuals + alpha * sum(w_j ** 2)

The intercept is not penalised.

Ridge was evaluated using exhaustive GridSearchCV
with the following settings:

- fit_intercept=True
- solver="svd"
- n_jobs=1 for GridSearchCV
- refit=False
- scoring="neg_root_mean_squared_error"
- Five-fold shuffled cross-validation, seed 42.

Each configuration was additionally fitted on the
fixed ETA fitting partition and evaluated on the
fixed ETA validation partition.

#### Ridge Grid Results

All RMSE values are in minutes.

| Alpha | Mean CV RMSE | CV RMSE std | Validation RMSE | Zero coefficients |
|---:|---:|---:|---:|---:|
| 0.001 | 5.417791 | 0.170115 | 5.423207 | 0 |
| 0.01 | 5.417791 | 0.170115 | 5.423201 | 0 |
| 0.1 | 5.417786 | 0.170115 | 5.423146 | 0 |
| 1 | 5.417757 | 0.170116 | 5.422605 | 0 |
| 10 | 5.418568 | 0.170189 | 5.418499 | 0 |
| 100 | 5.479255 | 0.173007 | 5.444933 | 0 |
| 1000 | 6.009219 | 0.184608 | 5.903125 | 0 |
| 10000 | 9.065984 | 0.238978 | 8.882357 | 0 |
| 100000 | 13.463475 | 0.281907 | 13.231984 | 0 |

#### Selected Ridge Configuration

| Parameter | Actual result |
|---|---:|
| Best alpha | 1.0 |
| Mean CV RMSE | 5.417757 |
| CV RMSE std | 0.170116 |
| Validation RMSE | 5.422605 |
| Total coefficients | 30 |
| Exactly zero coefficients | 0 |
| Non-zero coefficients | 30 |

The selected alpha minimises mean cross-validation RMSE
and agrees with the GridSearchCV best score.

Although alpha=10 produces a slightly lower fixed
validation RMSE, alpha=1 is selected according to
the predefined mean CV RMSE criterion.

The selected alpha is not at a grid boundary.

Large penalty strengths increase the prediction error,
indicating excessive regularisation and underfitting.

The difference between the selected Ridge model and
ordinary Linear Regression is practically negligible.

### Lasso Regression

Lasso applies an L1 penalty to the absolute
magnitudes of model coefficients.

The objective is to minimise:

    (1 / (2 * n)) * sum((y_i - y_pred_i) ** 2)
    + alpha * sum(abs(w_j))

The intercept is not penalised.

The following settings were used:

- fit_intercept=True
- max_iter=100000
- tol=1e-6
- selection="cyclic"
- random_state=42

All nine configurations completed without detected
convergence warnings.

#### Lasso Grid Results

Alpha values are rounded for display only.
The exact values are generated using np.logspace.

| Alpha | Mean CV RMSE | CV RMSE std | Validation RMSE | Zero coefficients |
|---:|---:|---:|---:|---:|
| 0.00010000 | 5.417701 | 0.170106 | 5.423017 | 0 |
| 0.00031623 | 5.417508 | 0.170086 | 5.422611 | 0 |
| 0.00100000 | 5.416933 | 0.170053 | 5.421372 | 0 |
| 0.00316228 | 5.415718 | 0.169714 | 5.418012 | 3 |
| 0.01000000 | 5.414022 | 0.169405 | 5.411412 | 8 |
| 0.03162278 | 5.416489 | 0.169324 | 5.403783 | 15 |
| 0.10000000 | 5.460505 | 0.170650 | 5.426339 | 23 |
| 0.31622777 | 5.778572 | 0.174152 | 5.711187 | 24 |
| 1.00000000 | 6.487692 | 0.165816 | 6.451760 | 25 |

#### Selected Lasso Configuration

| Parameter | Actual result |
|---|---:|
| Best alpha | 0.01 |
| Mean CV RMSE | 5.414022 |
| CV RMSE std | 0.169405 |
| Validation RMSE | 5.411412 |
| Total coefficients | 30 |
| Exactly zero coefficients | 8 |
| Non-zero coefficients | 22 |
| Zero coefficient percentage | 26.67% |

The selected alpha achieves the minimum mean CV RMSE.

Although alpha approximately equal to 0.03162278
produces a lower fixed validation RMSE and more zero
coefficients, it is not selected because the
predefined criterion is minimum mean CV RMSE.

#### Exactly Zero Feature Coefficients

The following coefficients are exactly zero in the
selected model fitted on the fixed ETA fitting partition.

The zero count is calculated using coefficients == 0,
not by rounding small non-zero coefficients.

| Feature | Coefficient | Feature type |
|---|---:|---|
| num__items | 0 | Numerical |
| num__hour | 0 | Numerical |
| num__hour_sin | 0 | Numerical |
| num__restaurant_frequency | 0 | Numerical |
| cat__city_Pune | 0 | Categorical dummy |
| cat__payment_mode_cod | 0 | Categorical dummy |
| cat__cuisine_North Indian | 0 | Categorical dummy |
| cat__cuisine_Pizza | 0 | Categorical dummy |

Four numerical features and four categorical dummy
features have exactly zero coefficients.

A zero numerical coefficient means the corresponding
transformed feature contributes no direct linear term
to this fitted model's prediction.

This does not establish that the original variable
has no real-world relationship with delivery time.

For example, hour has a zero coefficient, but other
hour-derived features, such as is_peak_hour and
hour_cos, retain non-zero coefficients.

#### Categorical Baseline Interpretation

The fitted encoder uses the following reference
categories:

| Feature | Baseline category |
|---|---|
| city | Bengaluru |
| weather | clear |
| payment_mode | card |
| cuisine | Biryani |
| distance_band | long |

The zeroed categorical dummy coefficients mean:

| Zeroed category | Baseline | Interpretation |
|---|---|---|
| Pune | Bengaluru | No additional direct city contribution |
| COD | Card | No additional direct payment contribution |
| North Indian | Biryani | No additional direct cuisine contribution |
| Pizza | Biryani | No additional direct cuisine contribution |

These comparisons hold with all remaining model
terms fixed.

A zero coefficient does not imply identical observed
delivery times across the two categories.

Other features, such as distance, weather and
restaurant characteristics, may still differ.

#### Why Lasso Produces Exact Zeros but Ridge Generally Does Not

Lasso uses an L1 penalty, which is non-differentiable
at zero. This allows the optimisation process to set
some coefficients exactly to zero.

Ridge uses a smooth, differentiable L2 penalty.
It generally shrinks coefficients towards zero
without directly producing sparse feature selection.

A Ridge coefficient can be zero in special cases,
but exact sparsity is not its characteristic
regularisation behaviour.

The actual selected models demonstrate this difference:

- Ridge: 0 of 30 coefficients exactly zero.
- Lasso: 8 of 30 coefficients exactly zero.

The selected Lasso model therefore retains 22
non-zero transformed feature coefficients.

### ElasticNet Regression

ElasticNet combines L1 and L2 regularisation.

Its objective is to minimise:

    (1 / (2 * n)) * sum((y_i - y_pred_i) ** 2)
    + alpha * l1_ratio * sum(abs(w_j))
    + 0.5 * alpha * (1 - l1_ratio) * sum(w_j ** 2)

The intercept is not penalised.

The following settings were used:

- l1_ratio=0.5
- fit_intercept=True
- max_iter=100000
- tol=1e-6
- selection="cyclic"
- random_state=42

All nine configurations completed without detected
convergence warnings.

#### ElasticNet Grid Results

| Alpha | Mean CV RMSE | CV RMSE std | Validation RMSE | Zero coefficients |
|---:|---:|---:|---:|---:|
| 0.00010000 | 5.417730 | 0.170111 | 5.422879 | 0 |
| 0.00031623 | 5.417615 | 0.170103 | 5.422190 | 0 |
| 0.00100000 | 5.417409 | 0.170076 | 5.420205 | 0 |
| 0.00316228 | 5.418149 | 0.170154 | 5.415820 | 1 |
| 0.01000000 | 5.430520 | 0.171029 | 5.414182 | 5 |
| 0.03162278 | 5.507014 | 0.174583 | 5.461822 | 13 |
| 0.10000000 | 5.743027 | 0.179738 | 5.661525 | 18 |
| 0.31622777 | 6.217053 | 0.184970 | 6.107565 | 21 |
| 1.00000000 | 7.585051 | 0.205819 | 7.447132 | 21 |

#### Selected ElasticNet Configuration

| Parameter | Actual result |
|---|---:|
| Best alpha | 0.001 |
| L1 ratio | 0.5 |
| Mean CV RMSE | 5.417409 |
| CV RMSE std | 0.170076 |
| Validation RMSE | 5.420205 |
| Total coefficients | 30 |
| Exactly zero coefficients | 0 |
| Non-zero coefficients | 30 |

The selected alpha produces the minimum mean CV RMSE
and is not at a grid boundary.

Higher alpha values produce sparse coefficients,
but also increase cross-validation prediction error.

The selected model contains no exactly zero
coefficients. This is a valid result because model
selection is based on predictive performance,
not on maximising the number of zero coefficients.

### Regularisation Comparison

| Model | Best alpha | Mean CV RMSE | Zero coefficients | Non-zero coefficients |
|---|---:|---:|---:|---:|
| Ridge | 1.0 | 5.417757 | 0 | 30 |
| Lasso | 0.01 | 5.414022 | 8 | 22 |
| ElasticNet | 0.001 | 5.417409 | 0 | 30 |

Lasso achieves the lowest mean CV RMSE among the
three regularised models and produces the sparsest
selected coefficient vector.

However, the differences in mean CV RMSE between
the regularised models are very small.

These results alone do not establish a statistically
significant or practically substantial improvement.

### Combined Model Comparison: Tasks 3 and 4

| Model | Selected configuration | Mean CV RMSE | CV RMSE std | Validation RMSE |
|---|---|---:|---:|---:|
| Linear Regression | fit_intercept=True | 5.417791 | 0.170115 | 5.423207 |
| KNN | k=15 | 7.305787 | 0.244441 | 7.245420 |
| Ridge | alpha=1 | 5.417757 | 0.170116 | 5.422605 |
| Lasso | alpha=0.01 | 5.414022 | 0.169405 | 5.411412 |
| ElasticNet | alpha=0.001, l1_ratio=0.5 | 5.417409 | 0.170076 | 5.420205 |

Lasso currently achieves the lowest mean CV RMSE.

The difference between Lasso and ordinary Linear
Regression is approximately 0.003769 minutes.

The improvement is practically small, although
Lasso provides a sparser fitted coefficient vector.

Final model selection remains pending until the
required tree ensemble models and remaining
hyperparameter searches have been evaluated.

No final test performance or 30 percent test RMSE
improvement claim is made at this stage.

### Experiment Tracking and Verification

All 43 development configurations are recorded in:

`experiments/experiment_log.csv`

| Model family | Genuine configurations |
|---|---:|
| Linear Regression | 1 |
| KNN Regression | 15 |
| Ridge Regression | 9 |
| Lasso Regression | 9 |
| ElasticNet Regression | 9 |
| Total | 43 |

All records contain the same SHA-256 version of
the original training dataset.

The three test metric columns remain empty for
every development configuration.

The minimum required experiment count of 12 has
been exceeded.

The following consolidated readback checks were
executed successfully:

| Verification | Actual result |
|---|---|
| Required experiment schema | PASS |
| All 43 unique experiment IDs | PASS |
| Model family counts | PASS |
| Consistent training SHA-256 | PASS |
| Empty development test metrics | PASS |
| Numerical metric integrity | PASS |
| Linear and KNN parameters | PASS |
| All 27 regularisation parameters | PASS |
| Regularisation terminal and CSV metrics | PASS |
| All previous B3 metrics preserved | PASS |
| Best configuration selection | PASS |
| Recorded zero coefficient counts | PASS |

Total experiment verification checks: 12/12 PASS.

Verified distinct dataset versions: 1.

Verified duplicate run IDs: 0.

These checks validate the recorded experiment
configuration and metric consistency.

The selected configuration IDs are:

| Model | Run ID |
|---|---|
| Linear Regression | ETA_LINEAR |
| KNN | ETA_KNN_15 |
| Ridge | ETA_RIDGE_04 |
| Lasso | ETA_LASSO_05 |
| ElasticNet | ETA_ELASTICNET_03 |

The exhaustive grid search requirement is addressed
through the Ridge GridSearchCV implementation.

Randomised search, final model selection, full-training
refit and the single FINAL experiment row remain
pending under Task 6.

### Business Interpretation

Regularisation can reduce unnecessary model
complexity while retaining useful predictive
relationships.

The selected Lasso model sets eight transformed
feature coefficients to zero while maintaining
prediction performance comparable to the other
linear-family models.

This supports a potentially simpler coefficient-based
explanation of the fitted delivery-time model.

However, zero coefficients should not be interpreted
as evidence that the corresponding business factors
are causally irrelevant.

Final predictive performance, operational reliability
and segment-level errors require additional evaluation.

### Reproduction Commands

Run from the repository root.

Ridge Regression:

`python -c "from scripts.partB_eta import run_ridge_regression; run_ridge_regression()"`

Lasso Regression:

`python -c "from scripts.partB_eta import run_lasso_regression; run_lasso_regression()"`

ElasticNet Regression:

`python -c "from scripts.partB_eta import run_elasticnet_regression; run_elasticnet_regression()"`

The commands reproduce the corresponding development
experiments using the established training and
validation protocol.

Re-running identical configurations updates their
existing run IDs rather than creating duplicate entries.

Verification date: 7 December 2026.

## Task 5: Tree Ensembles

### Objective

Random Forest and XGBoost regression were evaluated
to determine whether tree ensembles improve
delivery-time prediction by capturing nonlinear
relationships and feature interactions.

### Evaluation Protocol

Both models reuse the existing feature engineering
and preprocessing pipeline.

- Original training dataset: 9,568 orders.
- Fixed ETA fitting partition: 7,654 orders.
- Fixed ETA validation partition: 1,914 orders.
- Five-fold cross-validation with shuffle=True.
- Random seed: 42.
- Numerical median imputation and standard scaling.
- Categorical most-frequent imputation.
- Full one-hot encoding with unknown categories ignored.
- Transformed features: 35.
- Preprocessing fitted inside each CV training fold.
- Target-independent restaurant frequency counts
  computed from the original training set, as permitted.

The shared ETA validation split is created by
make_eta_validation_split(train) in scripts/partB_eta.py
using test_size=0.2 and random_state=42.

The fixed validation partition has the same membership
as the first shuffled CV validation fold. Therefore,
these are not independent estimates of generalisation
performance.

The original test dataset is not used for Task 5
model fitting, early stopping or model selection.

### Random Forest Regression

Random Forest combines predictions from multiple
decision trees trained using bootstrap samples.

#### Model Configuration

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| min_samples_leaf | 10 |
| bootstrap | True |
| oob_score | True |
| random_state | 42 |
| n_jobs | 1 |
| drop_first | False |

The minimum leaf size limits tree growth and helps
control model complexity and potential artefact size.

The configuration is an implementation choice.
Final hyperparameter tuning remains pending.

#### Cross-Validation Results

All RMSE values are in minutes.

| Fold | RMSE |
|---|---:|
| 1 | 5.838197 |
| 2 | 6.081934 |
| 3 | 5.914373 |
| 4 | 5.611566 |
| 5 | 5.949144 |
| Mean | 5.879043 |
| Standard deviation | 0.155267 |

The CV standard deviation uses ddof=0.

#### Out-of-Bag and Validation Comparison

An out-of-bag prediction for a training observation
is generated using trees whose bootstrap samples
did not contain that observation.

The Random Forest was fitted on the fixed ETA
fitting partition of 7,654 orders with out-of-bag
scoring enabled.

| Metric | Actual result |
|---|---:|
| OOB R-squared | 0.836046 |
| Fixed validation R-squared | 0.834042 |
| Validation minus OOB R-squared | -0.002004 |
| Fixed validation RMSE (minutes) | 5.828764 |

The OOB and validation R-squared values are close.
The validation R-squared is approximately 0.002
lower than the OOB R-squared.

This indicates broadly consistent performance
under the two evaluation approaches.

However, OOB scoring is an internal forest estimate.
Preprocessing is fitted on the fitting partition,
rather than separately for each bootstrap sample.

The held-out validation partition provides an
additional evaluation of the fitted pipeline.

The optional Random Forest test R-squared is not
reported at this development stage.

#### Top Five Impurity-Based Features

Impurity-based importance measures the normalised
reduction in tree splitting impurity attributed
to each transformed feature.

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | num__distance_km | 0.695997 |
| 2 | num__avg_prep_min | 0.129430 |
| 3 | num__distance_rain | 0.058020 |
| 4 | num__rider_load | 0.027618 |
| 5 | num__is_peak_hour | 0.024467 |

Distance is the most prominent feature according
to the impurity-based importance measure.

#### Top Five Permutation-Based Features

Permutation importance measures the reduction in
model performance after randomly shuffling an
individual feature.

Permutation importance was calculated on the
transformed fixed ETA validation dataset using
R-squared scoring and 10 repetitions.

| Rank | Feature | Mean importance | Standard deviation |
|---:|---|---:|---:|
| 1 | num__distance_km | 1.038182 | 0.021667 |
| 2 | num__avg_prep_min | 0.196434 | 0.007992 |
| 3 | num__distance_rain | 0.092684 | 0.004615 |
| 4 | num__is_peak_hour | 0.042079 | 0.003058 |
| 5 | num__rider_load | 0.040626 | 0.002281 |

Permutation importance values represent decreases
in R-squared, not normalised percentages.
A decrease greater than one is possible because
R-squared can become negative after permutation.

#### Comparison of Importance Methods

Both methods identify the same five transformed
features, although rider load and peak hour
exchange their fourth and fifth positions.

Impurity-based importance can favour features
with many possible split points, whereas permutation
importance measures validation performance changes
and can be affected by correlated features.

The engineered distance-rain interaction is
related to the original distance feature.
Consequently, the importance scores should not
be interpreted as independent causal effects.

### XGBoost Regression

XGBoost builds trees sequentially to reduce the
prediction errors of the existing ensemble.

#### Model Configuration

| Parameter | Value |
|---|---|
| XGBoost version | 3.4.1 |
| n_estimators | 600 |
| learning_rate | 0.05 |
| max_depth | 3 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| reg_lambda | 1.0 |
| objective | reg:squarederror |
| eval_metric | rmse |
| tree_method | hist |
| device | cpu |
| random_state | 42 |
| n_jobs | 1 |
| drop_first | False |
| Early stopping patience | 30 |

The model parameters are initial implementation
choices and are not claimed to be optimal.

#### Separate Cross-Validation and Early Stopping

Two separate XGBoost estimator instances are used.

The cross-validation estimator uses a fixed
600-round budget without early stopping.

The separate validation-fit estimator uses
early_stopping_rounds=30 and receives the
transformed fixed ETA validation dataset through
eval_set.

Preprocessing is fitted only on the fitting
partition before transforming the validation
partition.

Early stopping must not be enabled on estimators
passed to cross-validation, GridSearchCV or
RandomizedSearchCV under this protocol.

#### Cross-Validation Results

All RMSE values are in minutes.

| Fold | RMSE |
|---|---:|
| 1 | 5.548782 |
| 2 | 5.834576 |
| 3 | 5.532097 |
| 4 | 5.285826 |
| 5 | 5.561075 |
| Mean | 5.552471 |
| Standard deviation | 0.173888 |

The CV standard deviation uses ddof=0.

#### Early Stopping Results

| Parameter | Actual result |
|---|---:|
| Maximum boosting rounds | 600 |
| Executed boosting rounds | 233 |
| Stopped before round cap | True |
| Early stopping patience | 30 |
| Best iteration (zero-based) | 202 |
| Best number of boosting rounds | 203 |
| Best XGBoost validation score | 5.492460 |
| Fixed validation RMSE (minutes) | 5.492460 |
| Processed features | 35 |

The best validation score occurred at zero-based
iteration 202, corresponding to 203 boosting rounds.

Training stopped after 233 rounds because validation
performance did not improve during the subsequent
30 rounds.

A total of 367 rounds from the original 600-round
budget were not executed in the early-stopping fit.

Predictions use the best iteration rather than
all executed boosting rounds.

#### XGBoost Verification

| Check | Result |
|---|---|
| Environment smoke test | 6/6 PASS |
| Five-fold CV execution | PASS |
| Early stopping disabled in CV | PASS |
| Preprocessing integrity | PASS |
| Best iteration verification | PASS |
| Best-iteration predictions | PASS |
| Pipeline prediction agreement | PASS |
| Validation RMSE agreement | PASS |

The CV metrics describe the fixed 600-round
configuration, while the validation RMSE describes
the separate early-stopped fit.

The difference between these two evaluation
protocols is explicitly recorded in the experiment log.

The smoke-test dataset was temporary artificial
data and its metrics are not project model results.

### Combined Model Comparison: Tasks 3, 4 and 5

All RMSE values are in minutes.

| Model | Selected or evaluated configuration | Mean CV RMSE | CV RMSE std | Validation RMSE |
|---|---|---:|---:|---:|
| Linear Regression | fit_intercept=True | 5.417791 | 0.170115 | 5.423207 |
| KNN | k=15 | 7.305787 | 0.244441 | 7.245420 |
| Ridge | alpha=1 | 5.417757 | 0.170116 | 5.422605 |
| Lasso | alpha=0.01 | 5.414022 | 0.169405 | 5.411412 |
| ElasticNet | alpha=0.001, l1_ratio=0.5 | 5.417409 | 0.170076 | 5.420205 |
| Random Forest | 200 trees, min_samples_leaf=10 | 5.879043 | 0.155267 | 5.828764 |
| XGBoost | 600-round CV, depth=3 | 5.552471 | 0.173888 | 5.492460 |

Lasso currently has the lowest mean CV RMSE.

The evaluated XGBoost configuration performs
better than the evaluated Random Forest
configuration by mean CV RMSE.

However, the current tree ensemble configurations
have not outperformed the best linear-family model.

These are preliminary development results.
The final model will be selected only after the
required hyperparameter searches are completed.

No final test performance or 30 percent test
RMSE improvement claim is made at this stage.

### Experiment Tracking and Verification

All 45 development configurations are recorded in:

`experiments/experiment_log.csv`

| Model family | Genuine configurations |
|---|---:|
| Linear Regression | 1 |
| KNN | 15 |
| Ridge | 9 |
| Lasso | 9 |
| ElasticNet | 9 |
| Random Forest | 1 |
| XGBoost | 1 |
| Total | 45 |

The two new experiment IDs are:

- ETA_RF_BASE
- ETA_XGB_BASE

All previous 43 experiment records remain unchanged.

Every experiment uses the SHA-256 version of the
original training dataset.

The test_rmse, test_mae and test_r2 columns remain
empty for all development configurations.

| Verification | Actual result |
|---|---|
| Required experiment schema | PASS |
| All 45 unique experiments | PASS |
| Previous 43 experiments unchanged | PASS |
| Training dataset SHA-256 | PASS |
| Empty development test metrics | PASS |
| Numerical metric integrity | PASS |
| Random Forest record preserved | PASS |
| XGBoost parameters | PASS |
| XGBoost metric agreement | PASS |
| Early stopping metadata | PASS |

Total consolidated experiment checks: 10/10 PASS.

The minimum required experiment count of 12
has been exceeded.

The randomised hyperparameter search, final model
selection, full-training refit and single FINAL
experiment row remain pending under Task 6.

### Business Interpretation

Distance, historical restaurant preparation time,
weather interactions, rider workload and peak-hour
conditions are useful predictive inputs in the
evaluated Random Forest model.

These factors may help explain why some orders
receive longer estimated delivery times.

The XGBoost early-stopping procedure avoids
continuing training after validation performance
has stopped improving.

More complex models do not necessarily produce
better predictions. The current comparison suggests
that a simpler regularised linear model remains
competitive for this dataset.

Final predictive reliability, segment-level errors
and operational limitations will be assessed
after final model selection.

### Reproduction Commands

Run from the repository root using the
configured Python environment.

Random Forest:

`python -c "from scripts.partB_eta import run_random_forest_regression; run_random_forest_regression()"`

XGBoost:

`python -c "from scripts.partB_eta import run_xgboost_regression; run_xgboost_regression()"`

These commands reproduce the corresponding
development experiments.

Re-running identical configurations updates their
existing run IDs rather than creating duplicate
experiment entries.

Verification date: 8 December 2026.


## Task 6: Validation Protocol, Tuning and Experiment Tracking

### Objective

The objective is to select the best ETA regression
configuration using training-only evaluation and
measure its final performance on the held-out
test dataset.

### Validation Protocol

| Parameter | Value |
|---|---|
| Original training orders | 9568 |
| Fixed fitting partition | 7654 |
| Fixed validation partition | 1914 |
| Held-out test orders | 2392 |
| Cross-validation folds | 5 |
| Shuffle | True |
| Random seed | 42 |
| Primary selection metric | Mean CV RMSE |

All model selection and hyperparameter tuning
decisions use training data only.

Preprocessing is fitted inside each CV training
fold. The fixed ETA validation split is reused
for every development configuration.

The restaurant frequency dictionary is computed
from the original training set, as permitted
because it does not use the target.

The fixed ETA validation partition has the same
membership as the first shuffled CV validation
fold. These scores are therefore not independent
estimates of generalisation performance.

The original test dataset is not used for
hyperparameter tuning or model selection.

### Exhaustive Grid Search

Ridge regression was tuned using GridSearchCV
during Task 4.

The logarithmic alpha grid contains nine values
generated using np.logspace(-3, 5, 9).

| Parameter | Result |
|---|---|
| Search configurations | 9 |
| Cross-validation folds | 5 |
| Selected alpha | 1.0 |
| Mean CV RMSE | 5.417757 |
| CV RMSE standard deviation | 0.170116 |
| Fixed validation RMSE | 5.422605 |

All nine configurations are recorded in the
experiment log.

### Randomized Hyperparameter Search

XGBoost was selected as the second model family
for hyperparameter search.

The reusable tuning implementation is located in
`src/eta_tuning.py` and is invoked from
`scripts/partB_eta.py`.

#### Search Space

| Hyperparameter | Candidate values |
|---|---|
| n_estimators | 100, 200, 300, 400 |
| max_depth | 2, 3, 4 |
| learning_rate | 0.03, 0.05, 0.1 |
| subsample | 0.8, 1.0 |
| colsample_bytree | 0.8, 1.0 |
| reg_lambda | 1.0, 5.0 |

| Search setting | Value |
|---|---|
| Total possible configurations | 288 |
| Randomly sampled configurations | 20 |
| Random seed | 42 |
| CV folds | 5 |
| CV model fits | 100 |
| Fixed validation fits | 20 |
| Total search and validation fits | 120 |
| Scoring | neg_root_mean_squared_error |
| CPU workers | 1 |
| Automatic full-training refit | False |
| Early stopping during search | Disabled |

All 20 sampled configurations were unique and
reproducible with random_state=42.

Early stopping was disabled during cross-validation
and the corresponding fixed validation fits.
The separate early-stopping experiment from
Task 5 remains preserved.

### Randomized Search Results

All RMSE values are in minutes.

| Run ID | Mean CV RMSE | CV RMSE std | Validation RMSE |
|---|---:|---:|---:|
| ETA_XGB_RS_01 | 5.542910 | 0.169653 | 5.527475 |
| ETA_XGB_RS_02 | 5.563814 | 0.190310 | 5.543411 |
| ETA_XGB_RS_03 | 5.536577 | 0.173129 | 5.512007 |
| ETA_XGB_RS_04 | 5.540535 | 0.179181 | 5.502028 |
| ETA_XGB_RS_05 | 5.586742 | 0.182140 | 5.537953 |
| ETA_XGB_RS_06 | 5.675518 | 0.194418 | 5.636891 |
| ETA_XGB_RS_07 | 5.545163 | 0.176435 | 5.509512 |
| ETA_XGB_RS_08 | 5.521758 | 0.172415 | 5.489248 |
| ETA_XGB_RS_09 | 5.529116 | 0.174156 | 5.528893 |
| ETA_XGB_RS_10 | 6.328786 | 0.228169 | 6.230067 |
| ETA_XGB_RS_11 | 5.540516 | 0.170817 | 5.525067 |
| ETA_XGB_RS_12 | 6.053193 | 0.203024 | 6.009115 |
| ETA_XGB_RS_13 | 5.540118 | 0.176920 | 5.505497 |
| ETA_XGB_RS_14 | 5.606704 | 0.172380 | 5.580276 |
| ETA_XGB_RS_15 | 5.503544 | 0.188811 | 5.489591 |
| ETA_XGB_RS_16 | 5.529646 | 0.175073 | 5.515563 |
| ETA_XGB_RS_17 | 6.052956 | 0.212010 | 5.985529 |
| ETA_XGB_RS_18 | 5.614826 | 0.187136 | 5.569080 |
| ETA_XGB_RS_19 | 5.587379 | 0.158799 | 5.588793 |
| ETA_XGB_RS_20 | 5.530450 | 0.181423 | 5.517383 |

The complete parameter configurations are recorded
as JSON in the params_json column of
`experiments/experiment_log.csv`.

#### Best Randomized XGBoost Configuration

| Parameter | Selected value |
|---|---|
| Run ID | ETA_XGB_RS_15 |
| n_estimators | 300 |
| max_depth | 2 |
| learning_rate | 0.05 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| reg_lambda | 1.0 |
| objective | reg:squarederror |
| eval_metric | rmse |
| tree_method | hist |
| device | cpu |
| random_state | 42 |
| n_jobs | 1 |
| drop_first | False |

The mean CV RMSE improved from 5.552471 for the
initial XGBoost configuration to 5.503544 after
randomized hyperparameter search.

This represents approximately 0.88 percent
reduction in mean CV RMSE.

However, the tuned XGBoost model did not outperform
the best regularised linear regression model.

### Final Model Selection

All 65 development configurations were ranked
using the following selection rule:

1. Lowest mean cross-validation RMSE.
2. Lowest CV standard deviation in an exact tie.
3. Alphabetical run ID in a further exact tie.

Validation RMSE is reported as supporting evidence.
No test metric is used for selection.

#### Best Configuration Per Model Family

| Model | Run ID | Mean CV RMSE | CV RMSE std | Validation RMSE |
|---|---|---:|---:|---:|
| Lasso | ETA_LASSO_05 | 5.414022 | 0.169405 | 5.411412 |
| ElasticNet | ETA_ELASTICNET_03 | 5.417409 | 0.170076 | 5.420205 |
| Ridge | ETA_RIDGE_04 | 5.417757 | 0.170116 | 5.422605 |
| Linear Regression | ETA_LINEAR | 5.417791 | 0.170115 | 5.423207 |
| XGBoost | ETA_XGB_RS_15 | 5.503544 | 0.188811 | 5.489591 |
| Random Forest | ETA_RF_BASE | 5.879043 | 0.155267 | 5.828764 |
| KNN | ETA_KNN_15 | 7.305787 | 0.244441 | 7.245420 |

The selected final model is Lasso regression
with alpha=0.01, corresponding to ETA_LASSO_05.

The closest competing configuration is
ETA_LASSO_04 with mean CV RMSE of 5.415718.

The difference is approximately 0.001696 minutes.
This is very small relative to the variation
across CV folds, so the selected model should not
be described as substantially superior to the
other leading linear-family models.

ETA_LASSO_06 has a lower fixed validation RMSE,
but the predefined selection criterion is mean
CV RMSE. The selection rule is not changed after
observing the results.

Lasso also offers a relatively simple and
interpretable model with sparse coefficients.

#### Selected Final Configuration

| Parameter | Value |
|---|---|
| Model | Lasso |
| Selected run | ETA_LASSO_05 |
| alpha | 0.01 |
| fit_intercept | True |
| max_iter | 100000 |
| random_state | 42 |
| selection | cyclic |
| tol | 0.000001 |
| drop_first | True |

### Complete Training Refit

Before refitting, the selected configuration
was reproduced on the fixed ETA fitting and
validation partitions.

| Verification | Result |
|---|---|
| Fitting rows | 7654 |
| Validation rows | 1914 |
| Logged validation RMSE | 5.411412 |
| Reproduced validation RMSE | 5.411412 |
| Validation reproduction | PASS |

The selected pipeline was then refitted using
all 9568 original training orders.

| Metric | Actual result |
|---|---:|
| Complete training rows | 9568 |
| Processed features | 30 |
| Design matrix rank with intercept | 31 |
| Required matrix rank | 31 |
| Training RMSE | 5.406298 |
| Exactly zero coefficients | 11 |
| Non-zero coefficients | 19 |

The development validation fit had eight
exactly zero coefficients, whereas the full
training fit has eleven.

The difference is expected because the
coefficients are estimated from different
training sample sizes. The selected model
hyperparameters remain unchanged.

Model convergence, full-rank verification,
training frequency counts and prediction
integrity checks passed.

### Final Held-Out Test Evaluation

The selected Lasso pipeline was evaluated on
2392 held-out test orders after model selection
and complete training refit.

Train-test order ID overlap was zero.

| Metric | Actual result |
|---|---:|
| Baseline test RMSE (minutes) | 14.749624 |
| Required improvement | 30% |
| Maximum target RMSE (minutes) | 10.324737 |
| Final test RMSE (minutes) | 5.581987 |
| Final test MAE (minutes) | 4.150628 |
| Final test R-squared | 0.856765 |
| Actual RMSE improvement | 62.155055% |
| Target exceeded by | 32.155055 percentage points |
| Success criterion achieved | Yes |

RMSE improvement (%) =
(1 - Final test RMSE / Baseline test RMSE) * 100

The improvement is calculated using the
unrounded baseline and final RMSE values.

The final model achieves a 62.155055 percent
reduction in test RMSE relative to the
training-mean baseline.

Therefore, the required minimum reduction
of 30 percent has been achieved.

This result supersedes the pending final
evaluation status stated in Task 1.

### Generalisation Assessment

| Evaluation dataset | RMSE (minutes) |
|---|---:|
| Complete training dataset | 5.406298 |
| Five-fold cross-validation mean | 5.414022 |
| Fixed validation partition | 5.411412 |
| Held-out test dataset | 5.581987 |

The test RMSE is slightly higher than the
development RMSE values.

The observed difference does not indicate
a large generalisation gap, although similar
scores alone cannot prove the absence of
overfitting or data leakage.

### Experiment Tracking

The final experiment log contains 66 records.

| Model family | Development configurations |
|---|---:|
| Linear Regression | 1 |
| KNN | 15 |
| Ridge | 9 |
| Lasso | 9 |
| ElasticNet | 9 |
| Random Forest | 1 |
| XGBoost | 21 |
| Total development records | 65 |
| FINAL record | 1 |
| Total records | 66 |

All records use the following SHA-256 hash
of the original data/train.csv file:

`6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

The required experiment columns are:

`run_id, model, data_version, params_json, cv_rmse_mean, cv_rmse_std, val_rmse, test_rmse, test_mae, test_r2, notes`

All three test metric columns remain empty in
the 65 development records.

Exactly one row has run_id=FINAL.

The FINAL row preserves the selected
configuration's parameters, cross-validation
metrics and pre-refit validation RMSE.

Its test metrics correspond to the pipeline
refitted on the complete training dataset.

| FINAL field | Actual result |
|---|---|
| run_id | FINAL |
| model | Lasso |
| cv_rmse_mean | 5.414022 |
| cv_rmse_std | 0.169405 |
| val_rmse | 5.411412 |
| test_rmse | 5.581987 |
| test_mae | 4.150628 |
| test_r2 | 0.856765 |

Values in this report are rounded for readability.
The experiment log retains the full numerical
precision.

### Independent Verification

The randomized search experiment verification
passed all ten checks, including preservation
of the previous 45 records, reproducibility of
all 20 configurations and agreement of all
60 recorded numerical metrics with the
execution output.

The final evaluation was independently checked
using the saved predictions without retraining
the model or generating new test predictions.

| FINAL verification check | Result |
|---|---|
| Exactly 66 unique records | PASS |
| Test metrics only in FINAL | PASS |
| Selected configuration preserved | PASS |
| Pre-refit validation RMSE preserved | PASS |
| Training dataset SHA-256 | PASS |
| Evaluation cache and dataset integrity | PASS |
| All 2392 cached predictions aligned | PASS |
| FINAL test metrics agreement | PASS |
| Official improvement target | PASS |
| Cached fitted pipeline integrity | PASS |

Total independent FINAL verification checks:
10/10 PASS.

### Business Interpretation

The original baseline assigns the same delivery
time to every order, regardless of its distance,
weather or restaurant characteristics.

The selected model provides order-specific
delivery-time estimates instead.

On the held-out synthetic test dataset, the
average absolute prediction error is
approximately 4.15 minutes.

The RMSE of approximately 5.58 minutes gives
greater weight to larger prediction errors.

The model explains approximately 85.68 percent
of the delivery-time variation in the test data.
R-squared is not a percentage accuracy measure.

The improvement is plausible because the
constant baseline does not use predictive
features, while the synthetic data generator
contains strong, largely linear relationships
between delivery time and its inputs.

The dataset is synthetic, and these results
do not establish equivalent performance in
a real food-delivery environment.

Individual orders may experience substantially
larger errors than the average. Segment-level
reliability will be evaluated under Task 7.

### Reproduction and Evaluation Protection

Reusable implementation functions:

- run_xgboost_randomized_search()
- refit_selected_eta_model()
- run_final_eta_evaluation(cache_path)

These functions are defined in
`scripts/partB_eta.py`.

A temporary trusted local evaluation cache
preserves the exact fitted pipeline and the
2392 final test predictions for Tasks 7 and 8.

The cache is not a submission artefact.

The existing experiment log must not be
overwritten or the final evaluation accidentally
repeated during project development.

The complete fresh-clone reproduction workflow
will be documented and verified before submission.
It must not depend on a machine-specific backup.

Verification date: 8 December 2026.


## Task 7: Residual and Segment Analysis

### Objective

The objective is to assess the reliability of
the selected final ETA model across different
cities and delivery-distance segments.

Overall model performance alone may conceal
segments with substantially larger errors.

### Evaluation Protocol

The analysis uses the final Lasso regression
pipeline selected under Task 6, corresponding
to experiment ETA_LASSO_05 with alpha=0.01.

All 2392 existing held-out test predictions
are reused from the verified final evaluation.

No model retraining, additional model selection
or new test predictions are performed.

Residual is defined as:

Residual = Actual delivery time - Predicted delivery time

A positive residual indicates underprediction,
whereas a negative residual indicates
overprediction.

Residual standard deviation is calculated using
the population convention (ddof=0).

All error metrics are expressed in minutes.

### Overall Residual Statistics

| Metric | Actual result |
|---|---:|
| Test orders | 2392 |
| Residual mean | 0.008571 |
| Residual standard deviation | 5.581981 |
| RMSE | 5.581987 |
| MAE | 4.150628 |

The residual mean is close to zero, indicating
very little overall signed prediction bias
on the held-out test dataset.

However, positive and negative residuals may
cancel each other. A near-zero mean does not
imply that individual predictions are accurate.

The residual standard deviation indicates that
prediction errors have a spread of approximately
5.58 minutes around their mean.

The overall RMSE and MAE match the verified
FINAL experiment record from Task 6.

### City-Wise Error Analysis

| City | Orders | Residual mean | Residual SD | RMSE | MAE |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 0.006607 | 5.283283 | 5.283288 | 4.094924 |
| Delhi | 450 | 0.172456 | 5.476818 | 5.479532 | 4.033097 |
| Hyderabad | 426 | -0.063332 | 5.437901 | 5.438269 | 3.878686 |
| Mumbai | 525 | 0.194467 | 5.423838 | 5.427323 | 4.091555 |
| Pune | 473 | -0.286767 | 6.247010 | 6.253588 | 4.633937 |

All five cities collectively account for
2392 test orders.

Bengaluru has the lowest city-level RMSE
of 5.283288 minutes.

Hyderabad has the lowest city-level MAE
of 3.878686 minutes.

Pune has the highest city-level RMSE
of 6.253588 minutes and the highest MAE
of 4.633937 minutes.

Therefore, Pune is the least reliable city
segment according to RMSE in this evaluation.

These descriptive differences do not establish
that the city itself causes larger errors.

### Distance Band Definitions

The analysis reuses the distance boundaries
defined during Task 2.

| Distance segment | Definition |
|---|---|
| Short | 0 < distance <= 3 km |
| Medium | 3 < distance <= 7 km |
| Long | distance > 7 km |
| Distance missing | Original distance_km is missing |

The boundaries are mutually exclusive.

Orders with missing original distance values
are excluded from all three distance bands.

Although the model pipeline imputes missing
distances during preprocessing, the segment
analysis uses the original distance_km column
rather than the imputed values.

### Distance-Wise Error Analysis

| Distance segment | Orders | Residual mean | Residual SD | RMSE | MAE |
|---|---:|---:|---:|---:|---:|
| Short | 950 | 0.120103 | 4.348125 | 4.349784 | 3.486175 |
| Medium | 1021 | -0.305346 | 4.954955 | 4.964354 | 3.962514 |
| Long | 330 | 0.261626 | 6.308044 | 6.313468 | 4.952045 |
| Distance missing | 91 | 1.448643 | 14.083601 | 14.157909 | 10.291595 |

### Segment Coverage Verification

| Coverage category | Orders |
|---|---:|
| Short distance | 950 |
| Medium distance | 1021 |
| Long distance | 330 |
| Total known-distance orders | 2301 |
| Missing-distance orders | 91 |
| Total test orders | 2392 |

Missing-distance orders represent 3.804348
percent of the held-out test dataset.

Every test order belongs to exactly one of
the four distance segments.

### Error Spread and Distance

The residual standard deviation increases
across the three known-distance bands:

- Short: 4.348125 minutes.
- Medium: 4.954955 minutes.
- Long: 6.308044 minutes.

The corresponding RMSE values also increase
from 4.349784 to 4.964354 and 6.313468 minutes.

The observed results therefore show a widening
error pattern as delivery distance increases.

This is descriptive evidence of non-constant
error spread across distance segments.

The model's ETA should consequently be
communicated with greater uncertainty for
long-distance deliveries than for short-distance
deliveries.

This analysis does not establish calibrated
prediction intervals or guaranteed error limits.

### Missing-Distance Analysis

The 91 orders with missing distance information
have an RMSE of 14.157909 minutes and a residual
standard deviation of 14.083601 minutes.

Their MAE is 10.291595 minutes, substantially
higher than the overall MAE of 4.150628 minutes.

The mean residual is positive at 1.448643 minutes,
indicating average underprediction within this
segment.

Missing distance is the least reliable of the
four evaluated distance segments.

Median imputation allows the pipeline to produce
a prediction when distance is unavailable, but
it cannot recover the actual order-specific
distance information.

### Business Interpretation

Across all 2392 held-out test orders, a typical
ETA estimate is off by approximately 4.15 minutes
on average in absolute terms.

For short-distance orders, the average absolute
prediction error is approximately 3.49 minutes,
compared with 4.95 minutes for long-distance orders.

For orders with missing distance information,
the average absolute error increases to
approximately 10.29 minutes.

The platform could communicate greater
uncertainty for long-distance orders and flag
missing-distance estimates as lower confidence.

Recovering missing distance information before
generating an ETA could be investigated as a
future improvement.

These are business recommendations, not
implemented confidence-calibration features.

### Model Limitations

The model is least reliable for orders with
missing distance information, with an RMSE of
14.157909 minutes, and its error spread also
increases across the known-distance bands.

Because the evaluation uses synthetic data,
the observed performance may not generalise to
real delivery environments with unpredictable
traffic, operational disruptions and changing
customer behaviour.

### Technical Verification

The reusable residual analysis implementation
is located in:

`src/eta_residuals.py`

It provides the following functions:

- summarize_residuals(frame)
- analyze_eta_residuals(predictions)

The execution wrapper is located in:

`scripts/partB_eta.py`

The wrapper function is:

`run_eta_residual_analysis(bundle)`

The function accepts the existing final
evaluation bundle without requiring a
hardcoded backup path.

#### Initial Residual Analysis Checks

| Check | Result |
|---|---|
| Cache and FINAL record integrity | PASS |
| Overall metrics match FINAL record | PASS |
| City and distance segment coverage | PASS |
| Residual mathematical consistency | PASS |
| Original predictions unchanged | PASS |
| Experiment log unchanged | PASS |

Total: 6/6 checks passed.

#### Independent Residual Verification

Independent NumPy calculations and Boolean
segment masks were used to verify the
original analysis.

| Check | Result |
|---|---|
| Original test data alignment | PASS |
| Overall residual statistics | PASS |
| All five city statistics | PASS |
| Distance boundaries and coverage | PASS |
| All four distance statistics | PASS |
| Missing-distance isolation | PASS |
| Business findings agreement | PASS |
| Experiment log unchanged | PASS |

Total: 8/8 independent checks passed.

The reusable execution wrapper was also
successfully executed and reproduced the
verified overall, city-wise and distance-wise
statistics.

Dataset version integrity and prediction
alignment checks passed.

No model retraining was performed.

No new test predictions were generated.

All 66 experiment records, including exactly
one FINAL record, remain unchanged.

### Reproduction

The residual analysis function operates on
the final evaluation bundle produced by
Task 6.

During development, the existing trusted
local evaluation cache was used to preserve
the exact final test predictions.

The cache is not a submission artefact.

The complete cache-independent reproduction
workflow remains subject to final Stage 1
verification.

Verification date: 9 December 2026.


## Task 8: Final Model Artefact

### Objective

The objective is to preserve the selected final ETA
pipeline as a reusable model artefact that can be
loaded for future predictions without retraining.

### Selected Model

The final model is the Lasso regression pipeline
selected during Task 6 using the minimum mean
cross-validation RMSE criterion.

| Parameter | Value |
|---|---|
| Selected experiment | ETA_LASSO_05 |
| Final experiment record | FINAL |
| Model | Lasso |
| Alpha | 0.01 |
| Training orders | 9568 |
| Processed features | 30 |
| Exactly zero coefficients | 11 |
| Non-zero coefficients | 19 |
| Random seed | 42 |

The pipeline was refitted on the complete original
training dataset before its final test evaluation.

The exact fitted pipeline from that evaluation
was reused for serialization.

No additional model selection, hyperparameter
tuning or model retraining was performed.

### Saved Pipeline Structure

The saved pipeline contains three sequential steps.

| Step | Component | Purpose |
|---|---|---|
| features | FunctionTransformer | Apply reusable feature engineering |
| preprocessor | ColumnTransformer | Apply fitted imputation, scaling and encoding |
| model | Lasso | Predict delivery time in minutes |

The first step uses build_features(df, freq_counts)
with the training restaurant frequency dictionary
stored in the FunctionTransformer keyword arguments.

The preprocessing statistics are learned from
training data only.

The linear-family preprocessing uses drop-first
one-hot encoding.

The saved artefact contains the fitted pipeline
rather than the complete temporary evaluation bundle.

### Model Serialization

The final fitted pipeline was saved using
joblib.dump with compression level 3.

| Artefact property | Actual value |
|---|---|
| File path | models/eta_pipeline.joblib |
| Serialization library | joblib |
| Joblib version | 1.6.0 |
| Compression level | 3 |
| File size in bytes | 3414 |
| File size in decimal KB | 3.414 |
| File size in decimal MB | 0.003414 |
| Maximum permitted size | 25 MB |
| Size requirement | PASS |

The artefact uses approximately 0.013656 percent
of the permitted file size.

The compact size is consistent with the selected
regularised linear model, which stores fitted
coefficients and preprocessing information rather
than the complete training dataset.

### SHA-256 Integrity Verification

The SHA-256 checksum of the saved artefact is:

`c90620421f76cbd8d0375f69e11d93db8b304fc04edf0931b94a1b16e8d995d7`

The checksum was calculated using hashlib.sha256
over the actual model file bytes.

An independent checksum calculation using
PowerShell Get-FileHash with SHA256 produced
the same value.

Uppercase and lowercase hexadecimal
representations refer to the same checksum.

The checksum can be used to verify that the
model file matches this recorded artefact.

A matching checksum verifies file integrity
relative to the expected checksum; it does not
by itself establish that the file is trustworthy.

### Model Reload Verification

The saved pipeline was reloaded using joblib.load.

The reloaded object was verified to be a fitted
scikit-learn Pipeline containing all three
required processing and prediction steps.

The first five original rows of data/test.csv
were selected for prediction verification.

The delivery_time_min target column was excluded
from the prediction inputs.

Predictions were generated using both the
original fitted pipeline and the reloaded pipeline.

The reloaded predictions were also compared with
the corresponding predictions preserved from
the original Task 6 final evaluation.

### Five-Prediction Comparison

All prediction values are in minutes.

| Order ID | Original prediction | Reloaded prediction | Absolute difference |
|---|---:|---:|---:|
| 100376 | 50.158452527 | 50.158452527 | 0.000000000 |
| 105045 | 59.072642827 | 59.072642827 | 0.000000000 |
| 105272 | 57.556577697 | 57.556577697 | 0.000000000 |
| 104708 | 37.420849794 | 37.420849794 | 0.000000000 |
| 101619 | 58.148111274 | 58.148111274 | 0.000000000 |

| Reload verification metric | Actual result |
|---|---:|
| Test rows verified | 5 |
| Matching predictions | 5 |
| Maximum absolute prediction difference | 0.0 |
| Absolute numerical tolerance | 0.000000001 |
| Original B6 prediction agreement | PASS |
| Five-row reload verification | PASS |

All five reloaded predictions exactly match
the original fitted pipeline predictions.

They also agree with the original Task 6
cached predictions within the specified tolerance.

This verifies that the model's prediction
behaviour was preserved during serialization
and reloading for the five tested orders.

The five-row check is a serialization and
inference verification, not a new model
selection or full test performance evaluation.

### Technical Verification

#### Pipeline Readiness

| Check | Result |
|---|---|
| Local evaluation cache | PASS |
| FINAL experiment agreement | PASS |
| Dataset integrity | PASS |
| Pipeline structure | PASS |
| Fitted Lasso model | PASS |
| Training frequency counts | PASS |
| Five test inputs ready | PASS |
| Artefact destination and log protection | PASS |

Total: 8/8 readiness checks passed.

#### Model Serialization

| Check | Result |
|---|---|
| FINAL experiment integrity | PASS |
| Dataset integrity | PASS |
| Final fitted pipeline integrity | PASS |
| Pipeline serialization | PASS |
| Artefact size limit | PASS |
| SHA-256 calculation | PASS |
| Experiment log unchanged | PASS |

Total: 7/7 serialization checks passed.

#### Independent Artefact Verification

| Check | Result |
|---|---|
| Artefact file and size | PASS |
| Artefact SHA-256 | PASS |
| Reloaded fitted pipeline | PASS |
| FINAL model configuration | PASS |
| Dataset integrity | PASS |
| Five original test inputs | PASS |
| Original and reloaded predictions | PASS |
| Original B6 prediction agreement | PASS |
| Model and experiment log unchanged | PASS |

Total: 9/9 independent artefact checks passed.

### Security Considerations

A model file must never be loaded from an
untrusted source.

Joblib uses pickle-based serialization, which
can execute arbitrary code during deserialization.

Only trusted model artefacts with verified
provenance should be loaded.

The expected SHA-256 checksum should be
verified before loading the model.

Compatible Python and package versions should
also be maintained to avoid serialization
compatibility issues.

### Serving Dependencies

The saved pipeline uses the reusable feature
engineering implementation in src/features.py.

The current feature engineering implementation
also reads data/restaurants.csv to obtain
restaurant information.

Therefore, the model artefact, feature code,
required restaurant reference dataset and
compatible software dependencies must be
available for inference.

The pipeline should be executed from the
repository root under the configured environment.

These dependencies will also be relevant
when integrating the ETA model into the
serving API.

### Reproduction

The reusable model saving function is:

save_eta_pipeline(bundle)

It is defined in scripts/partB_eta.py.

During development, the trusted evaluation
bundle from Task 6 was used to save the exact
previously evaluated fitted pipeline.

The temporary evaluation cache is not a
submission artefact.

Loading and predicting with the official saved
pipeline does not require that temporary cache.

Fresh-clone reproduction and dependency
verification remain part of the final
Stage 1 acceptance checks.

### Final Artefact Status

The final ETA pipeline has been successfully
saved, reloaded and used to predict five
original test orders.

The actual file size is below 25 MB and its
SHA-256 checksum has been independently verified.

All 66 experiment records, including exactly
one FINAL record, remain unchanged.

No model retraining or repeated full test
evaluation was performed.

Verification date: 9 December 2026.

---

## Stage 1 Final Acceptance and Reproduction

Verification date: 9 December 2026 (IST).

### Current status and historical results

Tasks 1–8 are verified complete locally. The earlier dated task
sections preserve the actual development sequence. Statements in those
sections about pending model searches, final selection, refit, FINAL
logging, artefact creation or local cache-independent reproduction
refer to those earlier checkpoints and are superseded by this summary.
API integration and fresh-clone verification were subsequently completed on 17 December 2026; see the final audit in docs/verification_log.md. Submission itself is not confirmed.

The final model was selected by minimum mean five-fold CV RMSE, not by
test performance. The selected Lasso configuration (ETA_LASSO_05,
alpha=0.01) was refitted on all 9568 training orders. The experiment log
contains 65 development configurations and exactly one FINAL record.
The held-out test set contains 2392 orders; development rows have no
test metrics.

| Metric | Verified result |
|---|---:|
| Baseline test RMSE (minutes) | 14.749624 |
| Required RMSE reduction (%) | 30 |
| Maximum target RMSE (minutes) | 10.324737 |
| Final test RMSE (minutes) | 5.581987 |
| Final test MAE (minutes) | 4.150628 |
| Final test R-squared | 0.856765 |
| Actual RMSE reduction (%) | 62.155055 |
| Missing-distance test orders | 91 |
| Artefact size (bytes) | 3414 |

The required improvement is met. The observed performance is on
synthetic data; it is not a claim of real-world predictive performance.

### Official Stage 1 acceptance review

| Criterion | Evidence | Local result |
|---|---|---|
| Baseline, target and FINAL result | Tasks 1 and 6; one FINAL row | PASS |
| Training-only preprocessing and full-rank linear design | Task 2; rank 31 including intercept, 31 columns | PASS |
| Leakage register and availability decisions | Task 2; prep_time_min and rider_load decisions | PASS |
| Experiment log and early stopping protocol | Tasks 3–6; 66 records, test metrics only in FINAL; no early stopping in CV | PASS |
| Saved feature step, shared validation split and data version | Tasks 2, 5, 6 and 8; 80/20 seed 42; train SHA-256 | PASS |
| Required numeric model and segment tables | Tasks 3–5 and 7 | PASS |
| Model path, size, checksum and five-row inference | Task 8 | PASS |

### Verification in the existing environment

The following commands were successfully executed from the repository
root with the existing virtual environment active.

```powershell
python -m py_compile scripts/partB_eta.py src/eta_tuning.py src/eta_residuals.py src/features.py
python -m tests.partB_feature_checks
python -m tests.partB_preprocessing_checks
python -m tests.partA_assertion_checks
python -m pip check
python -m tests.partB_eta_reproduction_checks
```

| Check | Actual result |
|---|---|
| Source compilation | PASS |
| Feature engineering | 10/10 PASS |
| Preprocessing | 8/8 PASS |
| Part A validation | 12/12 PASS |
| Installed dependency compatibility | No broken requirements found |
| Cache-independent reproduction | 7/7 PASS |

The restored B7 wrapper and preserved B8 saving function were verified
before the acceptance checks. The existing model and experiment log
were not changed during the recovery.

### Cache-independent reproduction

Run from the repository root in a compatible environment:

```powershell
python -m tests.partB_eta_reproduction_checks
```

The script uses the trusted existing `models/eta_pipeline.joblib`,
`data/train.csv`, `data/test.csv`, `data/restaurants.csv`, feature and
residual source modules, the experiment log and the report. It does not
require the development evaluation cache or any external backup path.
Only load trusted joblib files after checking provenance and checksum.

| Reproduction check | Actual result |
|---|---|
| Trusted project artefact size and checksum | PASS |
| Dataset and FINAL log integrity | PASS |
| Saved fitted pipeline reload | PASS |
| Five documented test predictions | PASS |
| Existing FINAL metrics and baseline target | PASS |
| Existing B7 residual and segment results | PASS |
| Model, report, datasets and experiment log unchanged | PASS |

This audit reproduced the frozen model's predictions and existing test
metrics; it did not train, tune or select another model and did not
write another FINAL row. Earlier statements about not repeating full
test evaluation describe the earlier task-specific work, not this
subsequent read-only reproduction audit.

### Verified environment snapshot

Development environment: Windows, Python 3.12.10. The installed versions
reported by pip freeze on 9 December 2026 were:

| Package | Version |
|---|---|
| cloudpickle | 3.1.3 |
| joblib | 1.6.0 |
| narwhals | 2.30.0 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| python-dateutil | 4.0.0 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| threadpoolctl | 3.8.0 |
| tzdata | 2026.6 |
| xgboost | 3.4.1 |

This snapshot documents the working environment, not a completed
fresh-environment installation or final project dependency manifest.
The complete project dependency file, Stage 1 publication and fresh-clone verification were subsequently completed. See the 17 December 2026 final audit in docs/verification_log.md for the full rebuild and artifact verification evidence.

<!-- BEGIN STUDENT PERSONAL ANALYSIS -->
## Student Personal Analysis

**Original student observation (Roman Hindi):**

Delivery time prediction accurate hone se customer ko apna order kab aayega iska sahi andaaza milega aur Zomato ko customer complaints kam karne aur customer satisfaction badhane mein madad milegi.

**English translation (AI-assisted language editing):**

Accurate delivery-time predictions help customers estimate when their orders will arrive. They can also help Zomato reduce customer complaints and improve customer satisfaction.

<!-- END STUDENT PERSONAL ANALYSIS -->
