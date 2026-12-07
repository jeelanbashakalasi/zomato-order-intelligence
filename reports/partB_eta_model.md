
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
