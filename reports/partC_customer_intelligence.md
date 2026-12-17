# Part C — Customer Intelligence

## C1 — Customer Segmentation

### Dataset and preprocessing

- Source: `data/customers.csv`
- Total customers: 1800
- Learning type: Unsupervised learning
- Selected behavioural features:
  - `monthly_orders`
  - `avg_order_value_inr`
  - `promo_share`
  - `late_night_share`

Customer ID and city were excluded from clustering.
The four behavioural features were standardised using StandardScaler before fitting K-Means.

### Model configuration

- Algorithm: K-Means
- K values: 2, 3, 4, 5, 6, 7
- Initialisations: 10
- Random seed: 42
- Distance metric: Euclidean

### WCSS and Dunn index comparison

WCSS measures the sum of squared distances from customers to their assigned cluster centroids.

The Dunn index is calculated directly from its definition: the minimum distance between points in different clusters divided by the maximum distance between two points in the same cluster.

| K | WCSS | WCSS reduction (%) | Dunn index |
|---:|---:|---:|---:|
| 2 | 3587.042519 | - | 0.174048 |
| 3 | 900.642647 | 74.891777 | 0.334182 |
| 4 | 811.790502 | 9.865416 | 0.010842 |
| 5 | 741.751326 | 8.627740 | 0.013770 |
| 6 | 702.148664 | 5.339075 | 0.028165 |
| 7 | 667.213076 | 4.975526 | 0.028165 |

### Final K selection

Selected K: **3**

The WCSS results indicate an elbow at K=3. The largest observed percentage reduction is 74.89%, with smaller improvements at subsequent K values. K=3 also has the highest Dunn index (0.334182) among the evaluated models. Together, these results support the selected number of clusters rather than choosing the model solely by its lowest WCSS.

The selection uses the observed elbow and Dunn index evidence for this dataset. The largest percentage reduction is not a universal elbow-selection rule.

### Own-analysis review

**Original student response (Roman Hindi; guided concept review):**

Hamne K=3 select kiya kyunki is par sabse zyada WCSS reduction (74.89%) aur highest Dunn Index (0.3342) mila, jo indicate karta hai ki teen groups banane se customers apne cluster ke andar similar hain aur doosre clusters se achhi tarah separated hain.

**English translation (AI-assisted language editing):**

I selected K=3 because it had the largest WCSS reduction (74.89%) and the highest Dunn Index (0.3342) among the tested choices, indicating relatively compact and separated clusters.

This records a targeted concept review, not verification of every submitted code line.

## C2 — Segment Profiles and Dimensionality Reduction

### Customer segment profiles

Profiles use the original unscaled behavioural features and the selected C1 cluster assignments.

| Cluster | Segment | Customers | Customer share (%) | Monthly orders | Average order value (INR) | Promo share | Late-night share | Recommended action |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 0 | Premium Night Owls | 338 | 18.777778 | 5.075976 | 647.267929 | 0.150118 | 0.401598 | Run personalised recommendations for premium restaurants available during late-night hours. |
| 1 | Casual Low-Spend Customers | 842 | 46.777778 | 3.063040 | 280.618480 | 0.100843 | 0.054454 | Recommend affordable meal combos to encourage repeat ordering. |
| 2 | Frequent Promo Users | 620 | 34.444444 | 9.007887 | 421.313806 | 0.450790 | 0.097419 | Run a loyalty campaign that rewards customers with a coupon after a fixed number of orders. |

Promo share and late-night share are proportions between zero and one.

### Recommended business actions

The action in each profile row is a proposed business intervention.
These recommendations are based on observed segment behaviour; their commercial effectiveness has not been tested.

### Principal Component Analysis

PCA was fitted on all four standardized behavioural features using full SVD and random seed 42.
The existing K-Means assignments were preserved.

| Component | Explained variance ratio | Explained variance (%) | Cumulative variance (%) |
|---|---:|---:|---:|
| PC1 | 0.5341052932 | 53.410529 | 53.410529 |
| PC2 | 0.4045734959 | 40.457350 | 93.867879 |
| PC3 | 0.0336991432 | 3.369914 | 97.237793 |
| PC4 | 0.0276220676 | 2.762207 | 100.000000 |

- Sum of explained variance ratios: 1.000000000000
- Components required for 95% variance: 3
- Variance retained by those components: 97.237793%
- Variance retained by PC1 and PC2: 93.867879%

### Two-dimensional PCA centroid coordinates

| Cluster | Segment | PC1 | PC2 |
|---:|---|---:|---:|
| 0 | Premium Night Owls | 1.433960 | 2.230463 |
| 1 | Casual Low-Spend Customers | -1.510578 | 0.039807 |
| 2 | Frequent Promo Users | 1.269723 | -1.270023 |

### PCA limitations

The first two principal components retain 93.87% of total variance, so the two-dimensional centroid representation loses some behavioural information.
Because PCA combines original features linearly, its components are less directly interpretable than the original customer behaviour variables.

### Own-analysis review

**Original student response (Roman Hindi; guided concept review):**

Agar ham StandardScaler use nahi karte, toh average order value jaise bade numerical scale wale features distance calculation mein dominate kar sakte hain, jiski wajah se K-Means doosre features ko kam importance dega aur customer groups balanced nahi banenge.

**English translation (AI-assisted language editing):**

Without StandardScaler, features with large numerical scales, such as average order value, could dominate distance calculations, causing K-Means to give less influence to other features. Standardization does not guarantee equally sized clusters.

This records a targeted concept review, not verification of every submitted code line.

## C3 — Anomaly Detection using Three Methods

### Combined cleaned orders and median imputation

- Training rows: 9568
- Test rows: 2392
- Combined cleaned orders: 11960
- Input files: `data/train.csv` and `data/test.csv`.
- Numeric medians are learned from the combined cleaned orders for Part C only; the Part A and B files and models are unchanged.
- Existing basket values and item counts are preserved; the previous training-only outlier flag is not used.
- Non-numeric missing values are left unchanged.

| Numeric feature | Missing before | Combined median | Missing after |
|---|---:|---:|---:|
| distance_km | 479 | 3.5500000000 | 0 |
| prep_time_min | 360 | 18.2000000000 | 0 |
| rider_load | 359 | 2.0000000000 | 0 |

Total numeric cells imputed: 1198.
Remaining numeric missing cells: 0.

### Detector configuration and thresholds

Z-score uses the population standard deviation (ddof=0) on `order_value_inr`; the strict rule is absolute z > 3.
IQR uses linear percentiles on the same column and flags values strictly outside Q1 - 1.5*IQR and Q3 + 1.5*IQR.

| Z-score statistic | Value (INR) |
|---|---:|
| Mean | 1019.2277591973 |
| Population standard deviation | 2721.3713237516 |
| Lower threshold | -7144.8862120576 |
| Upper threshold | 9183.3417304523 |

| IQR statistic | Value (INR) |
|---|---:|
| Q1 | 405.0000000000 |
| Median | 710.0000000000 |
| Q3 | 1064.0000000000 |
| IQR | 659.0000000000 |
| Lower fence | -583.5000000000 |
| Upper fence | 2052.5000000000 |

Isolation Forest uses exactly these features: `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`.
Contamination: 0.01; seed: 42; trees: 100; samples per tree: 256.
Fitted score offset: -0.6573502266.
An observation is flagged when its decision score is negative.

### Truth-based anomaly detection comparison

All 120 injected anomaly IDs are present in the 11960 cleaned orders.
`data/anomaly_truth.csv` is loaded only for scoring after all three detectors have generated predictions. Evaluation joins by order ID, not row position; manual counts and metrics are asserted against scikit-learn.

| Method | Flagged count | True positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score | 120 | 120 | 1.0000000000 | 1.0000000000 | 1.0000000000 |
| IQR | 156 | 120 | 0.7692307692 | 1.0000000000 | 0.8695652174 |
| Isolation Forest | 120 | 117 | 0.9750000000 | 0.9750000000 | 0.9750000000 |

### Confusion matrix counts

| Method | TP | FP | FN | TN |
|---|---:|---:|---:|---:|
| Z-score | 120 | 0 | 0 | 11840 |
| IQR | 120 | 36 | 0 | 11804 |
| Isolation Forest | 117 | 3 | 3 | 11837 |

### Observed results

Highest observed F1: Z-score (1.0000000000).
These metrics measure recovery of the synthetic injected anomalies on the combined cleaned orders; they do not establish real-world fraud detection performance or out-of-sample generalisation.

### Own-analysis review

**Original student response (Roman Hindi; guided concept review):**

Agar Anomaly Detection model kisi order ko unusual flag karta hai, toh usko automatically fraud nahi maanna chahiye, kyunki customer kisi special occasion ya party ke liye bhi bada order kar sakta hai, isliye fraud confirm karne se pehle further investigation karni chahiye.

**English translation (AI-assisted language editing):**

An unusual order should not automatically be treated as fraud: a customer may place a large order for a special occasion or party. Further investigation is necessary before confirming fraud.

This records a targeted concept review, not verification of every submitted code line.

## C4 — Sensitivity and Limits

### Isolation Forest contamination sensitivity

Three independent fits use the same combined cleaned orders, median imputation, five features, seed 42 and tree configuration as C3. Only contamination changes.
Truth is used only to score fixed predictions. Raw scores agree across runs within 1e-10; increasing contamination changes the offset and yields nested flags.

| Contamination | Flagged count | True positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.0000000000 | 0.5000000000 | 0.6666666667 |
| 0.01 | 120 | 117 | 0.9750000000 | 0.9750000000 | 0.9750000000 |
| 0.02 | 240 | 120 | 0.5000000000 | 1.0000000000 | 0.6666666667 |

### Thresholds and confusion matrix counts

| Contamination | Offset | Flagged (%) | TP | FP | FN | TN |
|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | -0.7080908387 | 0.5016722408 | 60 | 0 | 60 | 11840 |
| 0.01 | -0.6573502266 | 1.0033444816 | 117 | 3 | 3 | 11837 |
| 0.02 | -0.5842179923 | 2.0066889632 | 120 | 120 | 0 | 11720 |

### Incremental detection outcomes

| From | To | Additional flags | Additional TP | Additional FP |
|---:|---:|---:|---:|---:|
| 0.005 | 0.01 | 60 | 57 | 3 |
| 0.01 | 0.02 | 120 | 3 | 117 |

### Skewness and masking diagnostics

Part A training-only order-value skewness: 10.577801; after log1p: 0.674052.
The following subsets are descriptive diagnostics only; no rows are removed from the operational detector or saved datasets.

| Dataset | Orders | Mean | Median | Population std | Skewness | Upper 3-sigma | Min | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All combined orders | 11960 | 1019.2277591973 | 710.0000000000 | 2721.3713237516 | 10.4566297046 | 9183.3417304523 | 60.0000000000 | 39937.0000000000 |
| Without Z-score flags | 11840 | 758.6405405405 | 704.0000000000 | 432.4785567388 | 0.5851835896 | 2056.0762107570 | 60.0000000000 | 2738.0000000000 |
| Z-score flagged orders | 120 | 26730.5000000000 | 26607.5000000000 | 7203.7234666062 | 0.0360965261 | 48341.6703998187 | 14264.0000000000 | 39937.0000000000 |

- Mean ratio: 1.3434923455
- Standard deviation ratio: 6.2925000127
- Upper threshold increase (INR): 7127.2655196952
- Minimum flagged absolute Z-score: 4.8669478234
- Maximum unflagged absolute Z-score: 0.6315831382

### Controlled masking example

Hypothetical 100 baskets, ordinary value INR 500 and extreme value INR 20000; the strict absolute Z-score > 3 rule is unchanged.

| Extreme count | Mean | Population std | Extreme Z-score | Flagged |
|---:|---:|---:|---:|---|
| 1 | 695.0000000000 | 1940.2255023579 | 9.9498743711 | True |
| 5 | 1475.0000000000 | 4249.9264699522 | 4.3588989435 | True |
| 10 | 2450.0000000000 | 5850.0000000000 | 3.0000000000 | False |
| 20 | 4400.0000000000 | 7800.0000000000 | 2.0000000000 | False |

### Deployment recommendation and limitations

I would deploy Z-score as a first-pass basket alert on this synthetic dataset because it achieved precision 1.00, recall 1.00 and F1 1.00. Isolation Forest performed best at contamination 0.01 (F1 0.975). Strong right skew is present (Part A order-value skewness 10.577801). Z-score can fail on skewed data because many extreme values inflate the mean and standard deviation, masking anomalies. Here, the standard deviation is 6.29 times that of the unflagged subset, but no injected anomalies were missed: the minimum flagged absolute Z-score is 4.87. I would validate on new data before production use.

Recommendation word count: 94 (maximum 120).

### Own-analysis review

**Original student response (Roman Hindi; guided concept review):**

Haan, contamination 1% se 5% badhane par model zyada orders ko anomaly flag karega, jiski wajah se kuch normal orders bhi incorrectly anomaly classify ho sakte hain aur false positives ka risk badh sakta hai.

**English translation (AI-assisted language editing):**

Increasing contamination from 1% to 5% can flag more orders, including normal orders, and increase the risk of false positives.

This records a targeted concept review, not verification of every submitted code line.

## C5 — Item-based Collaborative Filtering

### Rating matrix and sparsity

Source: `data/interactions.csv`. This rating panel uses user IDs, not the customer IDs from `customers.csv`. Missing cells are unrated entries, not zero-star ratings. The full generator panel includes users without ratings.

| Matrix | Users | Restaurants | Total cells | Rated cells | Missing cells | Sparsity | Sparsity (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Observed-user matrix | 2996 | 80 | 239680 | 19694 | 219986 | 0.9178321095 | 91.783211 |
| Full generator panel | 3000 | 80 | 240000 | 19694 | 220306 | 0.9179416667 | 91.794167 |

Sparsity is the number of unrated cells divided by all possible cells. The full generator panel is the primary denominator.

### Evaluation protocol and neighbour rule

- Total ratings: 19694
- Training ratings: 15755
- Held-out ratings: 3939
- Random rating-level holdout: 20%, seed 42, no stratification.
- Training matrix sparsity: 93.435417%
- Global training mean: 2.938432243732

User means and item-item cosine similarities are fitted on training ratings only. Subtract each user's training mean from observed ratings and replace missing centred entries with zero for cosine similarity. Preserve the observed-rating mask.
For each target restaurant, use at most 10 other restaurants actually rated by the user, with strictly positive similarity. Sort by descending similarity and break equal-similarity ties by smaller restaurant ID. Predict the user mean plus sum(similarity * centred rating) / sum(abs(similarity)). An observed zero deviation remains eligible. If there are no positive neighbours, use the user mean; if the user has no training ratings, use the global training mean. No clipping or rounding is applied during evaluation.
Held-out rating values are used only for scoring; both methods use the same test pairs.

### Held-out RMSE comparison

| Method | Test ratings | RMSE |
|---|---:|---:|
| Global-mean baseline | 3939 | 1.175104761817 |
| Item-based collaborative filtering | 3939 | 1.005450194171 |

Absolute RMSE reduction: 0.169654567646.
Relative RMSE reduction: 14.43739938%.

### Prediction coverage and limitations

| Prediction method | Ratings | Share (%) | Baseline RMSE | Item RMSE | Mean neighbours |
|---|---:|---:|---:|---:|---:|
| global_mean_fallback | 10 | 0.2538715410 | 1.1083400611 | 1.1083400611 | 0.0000000000 |
| user_mean_fallback | 573 | 14.5468392993 | 1.1923810319 | 1.8077828789 | 0.0000000000 |
| weighted_neighbors | 3356 | 85.1992891597 | 1.1723233439 | 0.7905053807 | 2.1498808105 |

Item-based collaborative filtering achieved the lower RMSE.
Although the full panel is 91.79% sparse, positive neighbours were available for 85.20% of test predictions, allowing the model to use personalised restaurant rating patterns. The remaining 14.80% required fallback predictions; sparse histories limit the available evidence.
In this evaluation, the user-mean fallback group performed worse than its global-mean baseline.

### Full-data refit and top-five recommendations

After evaluation, refit user means and similarities on all 19694 ratings (global mean 2.935208693003). This fit is used only for recommendations, not for either test RMSE. All previously rated restaurants are excluded, including those held out during evaluation. Rank by predicted rating rounded to six decimals in descending order, then by smaller restaurant ID.

| User | Full-data user mean | Eligible candidates |
|---:|---:|---:|
| 1 | 2.142857142857 | 73 |
| 2 | 3.000000000000 | 74 |
| 3 | 2.666666666667 | 77 |

| User | Rank | Restaurant ID | Predicted rating | Neighbours |
|---:|---:|---:|---:|---|
| 1 | 1 | 71 | 2.469076 | 77, 75, 67, 18, 33 |
| 1 | 2 | 58 | 2.343936 | 77, 75, 33, 67, 18 |
| 1 | 3 | 56 | 2.288605 | 77, 18, 67, 75, 33 |
| 1 | 4 | 46 | 2.282392 | 77, 75, 33, 67, 18 |
| 1 | 5 | 6 | 2.278685 | 77, 33, 67, 75, 18 |
| 2 | 1 | 42 | 4.781524 | 33, 6 |
| 2 | 2 | 68 | 4.723649 | 33, 6 |
| 2 | 3 | 10 | 4.698831 | 33, 6 |
| 2 | 4 | 8 | 4.680101 | 33, 6 |
| 2 | 5 | 59 | 4.644614 | 33, 6 |
| 3 | 1 | 1 | 4.000000 | 28 |
| 3 | 2 | 11 | 4.000000 | 28 |
| 3 | 3 | 12 | 4.000000 | 28 |
| 3 | 4 | 13 | 4.000000 | 28 |
| 3 | 5 | 14 | 4.000000 | 28 |

User 3's actual mean is 2.666667, not the reference example's stated mean of 4.0. Each selected item has restaurant 28 as its only positive neighbour, yielding a weighted prediction of 4.000000. There are 21 candidates tied at that score; the smaller-ID tie rule selects the five shown.

### Own-analysis review

**Original student response (Roman Hindi; guided concept review):**

Recommendation system User 3 ko Restaurant B recommend kar sakta hai kyunki Restaurant A aur B ki historical ratings similar hain aur User 3 ne Restaurant A ko achhi rating di hai, isliye possibility hai ki User 3 ko Restaurant B bhi pasand aaye.

**English translation (AI-assisted language editing):**

In the illustrative example, the system may recommend Restaurant B to User 3 because A and B have similar historical rating patterns and User 3 rated A highly. This suggests, but does not guarantee, that User 3 may like B.

This records a targeted concept review, not verification of every submitted code line.

<!-- BEGIN STUDENT PERSONAL ANALYSIS -->
## Student Personal Analysis

**Original student observation (Roman Hindi):**

Har customer group ki ordering habits ke hisaab se offers aur recommendations dene se Zomato ko customer satisfaction badhane, zyada orders generate karne aur marketing cost kam karne mein madad milegi.

**English translation (AI-assisted language editing):**

Providing offers and recommendations based on each customer group's ordering habits can help Zomato improve customer satisfaction, generate more orders and reduce marketing costs.

<!-- END STUDENT PERSONAL ANALYSIS -->
