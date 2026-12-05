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
