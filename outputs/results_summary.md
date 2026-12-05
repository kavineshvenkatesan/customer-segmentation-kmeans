# Results summary (auto-generated)

## Dataset
- Customers analysed: **200**
- Features used: Age, Annual_Income, Spending_Score (standardised with StandardScaler)

## Data quality
- Missing values in model features: 0 (filled with median if any)
- Duplicate rows removed: 0
- Duplicate CustomerID values: 0
- Outliers in Age (IQR rule, kept): 0
- Outliers in Annual_Income (IQR rule, kept): 2
- Outliers in Spending_Score (IQR rule, kept): 0

## Choosing K
- Elbow Method suggested K = **4**
- Highest Silhouette Score was at K = 6
- Final K used: **4**

## Model quality
- Silhouette Score: **0.404** (higher is better)
- Davies-Bouldin Index: **0.931** (lower is better)
- Calinski-Harabasz Score: **125.7** (higher is better)

## Segment profile
| Cluster | Segment | Customers | Avg_Age | Avg_Income_k | Avg_Spending_Score | Share_% | Female_% |
|---|---|---|---|---|---|---|---|
| 0 | Low income, Low spending, Older | 65 | 54.0 | 47.7 | 40.0 | 32.5 | 56.9 |
| 1 | High income, High spending, Younger | 40 | 32.9 | 86.1 | 81.5 | 20.0 | 55.0 |
| 2 | Low income, High spending, Younger | 57 | 25.4 | 40.0 | 60.3 | 28.5 | 59.6 |
| 3 | High income, Low spending, Mid-age | 38 | 39.4 | 86.5 | 19.6 | 19.0 | 50.0 |

## Suggested marketing actions (review before using)
- **Cluster 0 - Low income, Low spending, Older:** Use low-cost awareness campaigns and avoid heavy discounting.
- **Cluster 1 - High income, High spending, Younger:** Reward with a loyalty / VIP programme and early access to new products.
- **Cluster 2 - Low income, High spending, Younger:** Keep engaged with budget-friendly bundles and loyalty points.
- **Cluster 3 - High income, Low spending, Mid-age:** Re-engage with personalised premium offers - high budget but low spending.

> Segment names and actions are rule-based suggestions. Review them against the numbers above.