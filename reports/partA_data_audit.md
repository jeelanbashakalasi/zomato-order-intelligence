# Part A - Data Foundation and Statistical Audit

## A2 - Data Cleaning

Missing cells are counted across distance_km, prep_time_min, rider_load and weather.

| Processing stage | Rows | Missing cells |
|---|---:|---:|
| Raw data | 12400 | 1245 |
| Step 1 - Remove duplicates | 12000 | 1200 |
| Step 2 - Standardise strings | 12000 | 1440 |
| Step 3 - Correct types | 12000 | 1440 |
| Step 4 - Remove impossible values | 11960 | 1437 |
| A4 - Outlier flagging (train) | 9568 | 1148 |
| A4 - Outlier flagging (test) | 2392 | 289 |
| A4 - Imputation (train) | 9568 | 0 |
| A4 - Imputation (test) | 2392 | 0 |

Cleaned row count: 11960.

Remaining missing values are retained for A4.
Extreme basket values are retained for Part C.
The original orders.csv is not overwritten.

## A3 - Assertion Checks

| Validation check | Result |
|---|---|
| No duplicate rows | PASS |
| Exactly five valid cities | PASS |
| Items at least 1 | PASS |
| Present distances positive | PASS |
| All timestamps parsed | PASS |
| Timestamps within allowed range | PASS |
| Numeric order amounts | PASS |

Verified cleaned row count: 11960.

All mandatory assertions passed.


## A4 - Train-Test Split, Outliers and Imputation

### Stratified train-test split

| Parameter | Result |
|---|---:|
| Training rows | 9568 |
| Testing rows | 2392 |
| Training percentage | 80% |
| Testing percentage | 20% |
| Random seed | 42 |
| Stratification | cancelled |
| Overlapping order IDs | 0 |

### IQR outlier analysis

IQR fences are computed on training data only and applied to both datasets.

| Parameter | Value |
|---|---:|
| Q1 | 404.0 |
| Q3 | 1066.0 |
| IQR | 662.0 |
| Lower fence | -589.0 |
| Upper fence | 2059.0 |
| Training outliers | 124 |
| Testing outliers | 30 |

All outlier rows are retained without removal or capping.

### Missing value imputation

Medians and weather mode are computed on training data only and applied to both datasets.

| Column | Method | Filling value |
|---|---|---:|
| distance_km | Median | 3.56 |
| prep_time_min | Median | 18.2 |
| rider_load | Median | 2.0 |
| weather | Mode | clear |

### Saved datasets

| File | Rows | Columns | Missing cells |
|---|---:|---:|---:|
| data/train.csv | 9568 | 17 | 1148 |
| data/test.csv | 2392 | 17 | 289 |
| data/train_imputed.csv | 9568 | 17 | 0 |
| data/test_imputed.csv | 2392 | 17 | 0 |

The original train and test datasets retain missing values for Part B cross-validation pipelines.

Both imputed datasets passed zero-missing-value assertions.

### Data leakage prevention

The split is performed before outlier calculation, imputation and feature engineering.

No test-set values are used to calculate IQR fences, medians or mode.
