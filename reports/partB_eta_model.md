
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

Final model evaluation: Pending.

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

The independent validation partition provides an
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
