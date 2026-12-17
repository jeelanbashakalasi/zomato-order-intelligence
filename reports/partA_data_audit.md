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


## A5 - Pandas Merging and Aggregation

Only data/train_imputed.csv is used for this analysis.
Restaurant and customer details are added using left joins.
The customer city column is dropped before merging to preserve the original order city.

### Merge verification

| Parameter | Result |
|---|---:|
| Merged rows | 9568 |
| Merged columns | 27 |
| Unmatched restaurant rows | 0 |
| Unmatched customer rows | 0 |
| Original training values preserved | PASS |

### City and weather aggregation

Cancellation rate is expressed as a proportion from 0 to 1.

| City | Weather | Mean delivery time (min) | Order count | Cancellation rate |
|---|---|---:|---:|---:|
| Bengaluru | clear | 51.683033 | 1332 | 0.059309 |
| Bengaluru | heavy_rain | 65.616429 | 140 | 0.164286 |
| Bengaluru | rain | 57.987857 | 420 | 0.052381 |
| Delhi | clear | 51.387730 | 1304 | 0.052147 |
| Delhi | heavy_rain | 64.714094 | 149 | 0.134228 |
| Delhi | rain | 57.213203 | 409 | 0.046455 |
| Hyderabad | clear | 51.418014 | 1249 | 0.056845 |
| Hyderabad | heavy_rain | 65.838655 | 119 | 0.117647 |
| Hyderabad | rain | 56.650411 | 365 | 0.063014 |
| Mumbai | clear | 51.495473 | 1502 | 0.073236 |
| Mumbai | heavy_rain | 64.611290 | 186 | 0.134409 |
| Mumbai | rain | 58.149884 | 431 | 0.074246 |
| Pune | clear | 51.621429 | 1372 | 0.051020 |
| Pune | heavy_rain | 67.693827 | 162 | 0.160494 |
| Pune | rain | 57.215187 | 428 | 0.056075 |

### Orders taking more than 60 minutes

| City | Total orders | Delayed orders | Delayed percentage (%) |
|---|---:|---:|---:|
| Bengaluru | 1892 | 573 | 30.285412 |
| Delhi | 1862 | 572 | 30.719656 |
| Hyderabad | 1733 | 506 | 29.197923 |
| Mumbai | 2119 | 638 | 30.108542 |
| Pune | 1962 | 589 | 30.020387 |

All merge and aggregation assertions passed.
No test-set data is used for A5 statistics.


## A6 - NumPy Operations

The same imputed merged training dataset from A5 is used for all calculations.

Boolean masks, broadcasting and axis operations are used without Python loops over data rows.

### Delayed delivery percentage comparison

| City | Pandas (%) | NumPy (%) |
|---|---:|---:|
| Bengaluru | 30.285412 | 30.285412 |
| Delhi | 30.719656 | 30.719656 |
| Hyderabad | 29.197923 | 29.197923 |
| Mumbai | 30.108542 | 30.108542 |
| Pune | 30.020387 | 30.020387 |

### NumPy city-weather mean delivery matrix (minutes)

| City | clear | heavy_rain | rain |
|---|---:|---:|---:|
| Bengaluru | 51.683033 | 65.616429 | 57.987857 |
| Delhi | 51.387730 | 64.714094 | 57.213203 |
| Hyderabad | 51.418014 | 65.838655 | 56.650411 |
| Mumbai | 51.495473 | 64.611290 | 58.149884 |
| Pune | 51.621429 | 67.693827 | 57.215187 |

### Numerical agreement verification

| Parameter | Result |
|---|---:|
| Maximum delayed percentage difference | 0.0000000000000000e+00 |
| Maximum mean delivery difference | 1.0658141036401503e-13 |
| Absolute tolerance | 1.0e-06 |
| Relative tolerance | 0 |
| Delayed percentage agreement | PASS |
| Mean delivery matrix agreement | PASS |

Both NumPy results agree with the A5 pandas results within the required absolute tolerance of 1e-6.

Comparisons use full-precision values before rounding.
No test-set data is used for A6 statistics.


## A7 - Exploratory Data Analysis

Skewness and correlation are calculated using the imputed training set only.

### Skewness and log transformation

The transformation uses log1p(x), which calculates the natural logarithm of 1 + x.

| Column | Original skewness | Log-transformed skewness |
|---|---:|---:|
| delivery_time_min | 0.717260 | -0.073006 |
| order_value_inr | 10.577801 | 0.674052 |

Log transformation reduces absolute skewness for both variables. This does not establish normality.
Original values are preserved for subsequent tasks.

### Top three correlations with delivery time

Pearson correlations are ranked by absolute magnitude.
Identifiers, the target itself, cancellation and refund outcomes are excluded from feature candidates.

| Rank | Feature | Pearson correlation |
|---:|---|---:|
| 1 | distance_km | 0.782005 |
| 2 | prep_time_min | 0.370282 |
| 3 | rider_load | 0.191450 |

Distance has the strongest positive correlation with delivery time among the evaluated features.
Correlation does not establish causation.
Model feature eligibility is assessed separately in Part B.

### Data-quality audit

Counting basis: 12000 deduplicated raw order rows.

Affected rows are counted once within each dimension. The same row may be affected in multiple dimensions.
Missing cells and affected rows are different counts.

The raw-data audit documents original cleaning defects. It is separate from training-only exploratory statistics.

The timestamp audit uses the stated January-April 2026 window and a fixed reference date of 2026-12-06.

| Dimension | Concrete defect | Affected rows | Cleaning step |
|---|---|---:|---|
| Accuracy | 25 zero-item rows; 15 negative distances | 40 | A2 Step 4: Remove impossible values |
| Completeness | 1200 genuine missing cells; 240 weather text NA values | 1382 | A2 Step 2: Standardize NA; A4: Impute missing values |
| Consistency | 1438 inconsistent cities; 2400 day-first timestamps; 1200 formatted amounts | 4408 | A2 Steps 2 and 3: Standardize strings and correct types |
| Timeliness | 0 outside date range; 0 future timestamps | 0 | A2 Step 3: Parse timestamps; A3: Validate date range |

All A7 analysis assertions passed.
No test-set data is used for skewness or correlation.


## A8 - Hypothesis Tests and Statistical Inference

All statistical tests use the imputed training set only. The significance level is 0.05.

### A8.1 - Weather and delivery time

#### Shapiro-Wilk normality tests

- H0: Delivery times follow a normal distribution within the weather group.
- H1: Delivery times do not follow a normal distribution.

Random samples of 500 orders per weather group are selected without replacement using seed 42.

| Weather | Sample size | W statistic | p-value | Alpha | Decision |
|---|---:|---:|---:|---:|---|
| clear | 500 | 0.96582349 | 2.17466742e-09 | 0.05 | Reject H0 |
| rain | 500 | 0.98234381 | 9.23173757e-06 | 0.05 | Reject H0 |

Selected test: Mann-Whitney U test.

Justification: At least one Shapiro-Wilk test rejects normality.

Only clear and rain groups are compared; heavy_rain is excluded from this comparison.

| Weather | Orders | Mean delivery (min) | Median (min) |
|---|---:|---:|---:|
| clear | 6759 | 51.522903 | 49.700000 |
| rain | 2053 | 57.468680 | 55.500000 |

- H0: Clear and rain delivery-time distributions are equal.
- H1: Clear and rain delivery-time distributions differ.

| Parameter | Result |
|---|---|
| Test | Mann-Whitney U test |
| U statistic | 5216525.00000000 |
| p-value | 3.26991704e-65 |
| Significance level | 0.05 |
| Decision | Reject H0 |
| Mean difference (rain minus clear, min) | 5.945777 |

Business decision: Delivery times differ significantly between clear and rain conditions, supporting weather-aware delivery planning.

The Mann-Whitney U test compares distributions, not means directly; the observed mean difference is reported descriptively.

### A8.2 - Delivery time across five cities

The city test is selected using the normality decision from A8.1, as specified in the assignment.

Selected test: Kruskal-Wallis test.

| City | Orders | Mean delivery (min) | Median (min) |
|---|---:|---:|---:|
| Bengaluru | 1892 | 54.113636 | 52.400000 |
| Delhi | 1862 | 53.733727 | 52.000000 |
| Hyderabad | 1733 | 53.510271 | 51.500000 |
| Mumbai | 2119 | 54.000236 | 51.900000 |
| Pune | 1962 | 54.168756 | 52.500000 |

- H0: Delivery-time distributions are equal across all five cities.
- H1: At least one city has a different delivery-time distribution.

| Parameter | Result |
|---|---|
| Test | Kruskal-Wallis test |
| H statistic | 2.99359158 |
| p-value | 5.58898407e-01 |
| Significance level | 0.05 |
| Decision | Fail to reject H0 |

Business decision: There is insufficient statistical evidence of a city-level difference to justify different delivery targets solely from this test.

A non-significant result does not prove that all cities have identical delivery times.

### A8.3 - Payment mode and cancellation

- H0: Payment mode and cancellation are independent.
- H1: Payment mode and cancellation are associated.

#### Observed frequency table

| Payment mode | Not cancelled (0) | Cancelled (1) |
|---|---:|---:|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

#### Expected frequency table

| Payment mode | Not cancelled (0) | Cancelled (1) |
|---|---:|---:|
| card | 1810.269022 | 126.730978 |
| cod | 1701.858487 | 119.141513 |
| upi | 4577.541388 | 320.458612 |
| wallet | 852.331104 | 59.668896 |

| Parameter | Result |
|---|---|
| Test | Chi-square test of independence |
| Chi-square statistic | 182.22491195 |
| Degrees of freedom | 3 |
| p-value | 2.91723252e-39 |
| Minimum expected frequency | 59.668896 |
| Significance level | 0.05 |
| Decision | Reject H0 |

Business decision: Payment mode is statistically associated with cancellation and merits further risk analysis.

All expected cell frequencies are at least five.

Association does not prove causation because other variables may influence both payment mode and cancellation.

### A8.4 - 95% confidence interval

Formula: mean +/- 1.96 * sample standard deviation / sqrt(n).

| Parameter | Result |
|---|---:|
| Sample size | 9568 |
| Sample mean (min) | 53.91660744 |
| Sample standard deviation | 14.55747680 |
| Standard error | 0.14882487 |
| Margin of error | 0.29169675 |
| Critical value | 1.96 |
| Confidence level | 95% |
| Alpha | 0.05 |
| Lower bound (min) | 53.62491069 |
| Upper bound (min) | 54.20830419 |

Interpretation: If sampling and interval construction were repeated under the same assumptions, approximately 95% of the resulting intervals would contain the true population mean delivery time.

This is an estimation procedure, not a separate hypothesis test; H0, H1, test statistic, p-value and rejection decision are not applicable.

### Type I and Type II errors for the weather test

- Type I error: Concluding that clear and rain delivery-time distributions differ when they do not, potentially triggering unnecessary weather-specific changes.

- Type II error: Failing to detect a real difference between clear and rain delivery-time distributions, potentially missing useful delivery-planning improvements.

Statistical inference assumes independent observations; repeated customers or restaurants may introduce dependence.

All A8 statistical assertions passed. No test-set data is used for A8 statistics.

<!-- BEGIN STUDENT PERSONAL ANALYSIS -->
## Student Personal Analysis

**Original student observation (Roman Hindi):**

Rain ke time customer ko pehle hi delivery delay ke baare mein inform karna chahiye aur updated delivery time batana chahiye, taaki customer ko unnecessary wait aur frustration na ho.

**English translation (AI-assisted language editing):**

During rainy weather, customers should be informed about possible delivery delays in advance and provided with an updated estimated delivery time to reduce unnecessary waiting and frustration.

<!-- END STUDENT PERSONAL ANALYSIS -->
