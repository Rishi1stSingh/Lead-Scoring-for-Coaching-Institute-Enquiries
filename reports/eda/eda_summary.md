# EDA summary — Primary V2 dataset (2,000 records, train split only)

The EDA uses the development split only: 1,600 records in `data/processed/train.csv`. The full primary dataset has exactly 2,000 records (generator seed 20270120). The final test split (400 records) was not opened here.

## Data quality

- Rows: 1,600. Columns: 12 (10 input features + `enquiry_id` + `outcome`).
- Missing values: 0 in every column.
- Duplicate full rows: 0. Duplicate IDs: 0. IDs are unique.
- Invalid values: 0 (response time ≤0: 0; >10080: 0; follow-up outside 0–8: 0).
- Joined: 775 of 1,600 (48.44%).

## Numeric features

- Response time: mean 87.60, median 47.00, max 1563. Skew is 4.68. Log response time skew is 0.04, so the log form is near symmetric.
- Follow-up replies: mean 2.37, range 0–8. Joining rises with replies: 22.6% at 0 replies, 44.8% at 2, 69.6% at 4, 81.5% pooled trend upward (small counts at 7–8).

## Joining rates

- Interest: Low 17.03% (n=323), Medium 37.36% (n=538), High 62.15% (n=465), Very High 83.94% (n=274). Interest is the strongest single signal.
- Demo attended: 67.26% joined vs 34.81% if not.
- Callback requested: 66.24% vs 41.01%.
- Budget: Above fees 61.52%, Near fees 49.07%, Below fees 34.65%.
- Source: Referral 65.68% and Walk-in 58.13% are highest; Facebook 33.73% and Instagram 36.54% are lowest.
- Course: 43.81% (Web Development) to 53.76% (Cloud Computing). Range is small.
- Location: 43.98% (Jalandhar) to 51.04% (Chandigarh). Range is small.
- Preferred batch: 46.99%–50.37%. Almost flat.

## Correlations with outcome

- Interest code: 0.452. Demo: 0.321. Follow-up replies: 0.307. Log response time: -0.284. Callback: 0.230. Budget code: 0.202. Raw response time: -0.190.

## Category links (Cramer's V)

- Interest–demo: 0.442 (strong link). Interest–callback: 0.327. Demo–callback: 0.139.
- Course–source: 0.097. Course–location: 0.090. Source–location: 0.053. These are weak.

## Small groups at 2,000 records

Course × source combinations: minimum n=12, maximum n=78. 16 of 42 combinations have fewer than 30 records. This is a risk for sparse interaction features at this size. It is one reason interaction candidates need training-only cross-validation proof before use.

## Charts

See the PNG files in this folder: target distribution, join rate by each feature, frequency by course/source/location/budget/interest, response-time and log response-time distributions, follow-up distribution, and the correlation heatmap.

## Interpretation

At the assignment size of 2,000 records, the counselling-stage features still carry most of the signal. Interest, demo and follow-ups are the top signals. Course, location and preferred batch are weak. Sparse course–source groups must be handled with care in feature engineering.
