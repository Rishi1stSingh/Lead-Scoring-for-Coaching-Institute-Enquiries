# V2 EDA Report - Punjab Skills Academy (synthetic data)

**Data used:** development/training split only (1,600 records, `data/processed/train.csv`). The 400-record final test was not opened for this analysis. Full primary dataset: 2,000 records, seed 20270120. All associations below are in synthetic data. They are not causal effects.

## 1. Dataset overview
- Records in this EDA: 1600. Columns: 12 (10 approved features + `enquiry_id` + `outcome`).
- Approved features (config): course, source, location, response_time_minutes, follow_up_count, demo_attended, callback_requested, budget_range, student_interest_level, preferred_batch.
- Identifier: `enquiry_id` (unique: True; duplicate ids: 0). Duplicate full rows: 0.
- Missing values per column: {'enquiry_id': 0, 'course': 0, 'source': 0, 'location': 0, 'response_time_minutes': 0, 'follow_up_count': 0, 'demo_attended': 0, 'callback_requested': 0, 'budget_range': 0, 'student_interest_level': 0, 'preferred_batch': 0, 'outcome': 0}.
- Target: `outcome`. Joined: 775 (48.44%). Not joined: 825 (51.56%).
- Invalid checks: {'response_le0': 0, 'response_gt_10080': 0, 'follow_outside_0_8': 0}.

## 2. Numerical features
- `response_time_minutes`: mean 87.60, median 47.00, std 133.61, min 1, max 1563, Q1 20.00, Q3 99.00; skew 4.68. (Log response skew: 0.04.) Charts: `response_time_dist.png`, `log_response_time_dist.png`, `follow_up_dist.png`.
- `follow_up_count`: mean 2.37, median 2.00, std 1.75, min 0, max 8, Q1 1.00, Q3 3.00; skew 0.74. (Log response skew: 0.04.) Charts: `response_time_dist.png`, `log_response_time_dist.png`, `follow_up_dist.png`.

## 3. Categorical features
- `course` (7 categories): Data Science=309 (19.3%), Python Programming=275 (17.2%), AI & Machine Learning=255 (15.9%), Web Development=226 (14.1%), Full Stack Development=204 (12.8%), Cloud Computing=173 (10.8%), Cyber Security=158 (9.9%).
- `source` (6 categories): Google=389 (24.3%), Website=313 (19.6%), Instagram=301 (18.8%), Referral=271 (16.9%), Facebook=166 (10.4%), Walk-in=160 (10.0%).
- `location` (6 categories): Amritsar=360 (22.5%), Ludhiana=346 (21.6%), Chandigarh=288 (18.0%), Other=237 (14.8%), Jalandhar=216 (13.5%), Patiala=153 (9.6%).
- `budget_range` (3 categories): Near fees=697 (43.6%), Below fees=456 (28.5%), Above fees=447 (27.9%).
- `student_interest_level` (4 categories): Medium=538 (33.6%), High=465 (29.1%), Low=323 (20.2%), Very High=274 (17.1%).
- `preferred_batch` (4 categories): Evening=549 (34.3%), Weekend=409 (25.6%), Morning=397 (24.8%), Afternoon=245 (15.3%).
- `demo_attended` (2 categories): 0=928 (58.0%), 1=672 (42.0%).
- `callback_requested` (2 categories): 0=1129 (70.6%), 1=471 (29.4%).
Charts: `freq_by_course.png`, `freq_by_source.png`, `freq_by_location.png`, `freq_by_budget_range.png`, `freq_by_student_interest_level.png`.

## 4. Outcome relationships (training data only; synthetic associations, not causal)
- Interest: Low 17.03% (n=323), Medium 37.36% (n=538), High 62.15% (n=465), Very High 83.94% (n=274).
- Demo attended=1: 67.26% (n=672); demo=0: 34.81% (n=928).
- Callback=1: 66.24% (n=471); callback=0: 41.01% (n=1129).
- Budget: Below fees 34.65% (n=456), Near fees 49.07% (n=697), Above fees 61.52% (n=447).
- source: Referral 65.7% (n=271), Walk-in 58.1% (n=160), Google 49.1% (n=389), Website 47.0% (n=313), Instagram 36.5% (n=301), Facebook 33.7% (n=166).
- course: Cloud Computing 53.8% (n=173), Data Science 50.8% (n=309), Full Stack Development 49.0% (n=204), AI & Machine Learning 48.6% (n=255), Cyber Security 48.1% (n=158), Python Programming 45.8% (n=275), Web Development 43.8% (n=226).
- location: Chandigarh 51.0% (n=288), Amritsar 50.6% (n=360), Other 48.1% (n=237), Ludhiana 47.7% (n=346), Patiala 47.1% (n=153), Jalandhar 44.0% (n=216).
- preferred_batch: Weekend 50.4% (n=409), Afternoon 49.4% (n=245), Morning 47.9% (n=397), Evening 47.0% (n=549).
- Follow-up replies: 0 replies 22.6% (n=212), 1 replies 38.6% (n=363), 2 replies 44.8% (n=362), 3 replies 54.0% (n=296), 4 replies 69.6% (n=161), 5 replies 74.1% (n=112), 6 replies 67.9% (n=53), 7 replies 84.4% (n=32), 8 replies 77.8% (n=9). Small counts at high replies - read with care.
- Response-time groups: <=15m 69.9% (n=289), 16-60m 51.8% (n=676), 61-240m 36.5% (n=521), 4-24h 29.5% (n=112), >24h 0.0% (n=2).
Charts: `target_distribution.png`, `join_rate_by_*.png`, `correlation_heatmap.png`.

## 5. Correlations and category links
- Correlation with outcome: {'response_time_minutes': -0.19, 'log_response_time': -0.284, 'follow_up_count': 0.307, 'demo_attended': 0.321, 'callback_requested': 0.23, 'interest_code': 0.452, 'budget_code': 0.202}.
- Cramer's V: {'course-source': 0.09736304765070093, 'course-location': 0.09037939336419344, 'source-location': 0.053265738054601906, 'interest-demo': 0.4418343048276988, 'interest-callback': 0.32734218659177294, 'demo-callback': 0.13942305365940125}.

## 6. Small groups - explicit warning
- Course x source combinations: min n=12, max n=78; 16 of 42 combinations have n<30. Do not trust join rates from those cells. Interaction features need training-only cross-validation proof.

## 7. Leakage and data-quality audit
- `enquiry_id` is an identifier only. It is not in the model feature list (`BASE_FEATURES` in `src/features/preprocessing.py`).
- `outcome` is the target only. The generator creates all features first, then the outcome probability, then draws the outcome. No feature is computed from the outcome.
- No target-derived feature exists in the production schema. Candidate derived features tested in experiments were rejected (see `reports/feature_engineering/`), except log response time, which replaces raw response time and uses only the response-time input.
- Preprocessing is fitted inside the scikit-learn pipeline on training data only (each CV fold refits). No fitted transformation uses final-test information.
- Train/test overlap: splits are disjoint by construction (stratified split of unique ids 1-2000; verified 0 overlapping ids in CORRECTION_REPORT). This EDA opens the train split only.
- Prediction-time availability: all ten features are recorded at/before the counselling/demo decision point (see README). No post-decision field is used.
- The consumed V1 holdout was not opened. The V2 final test was not opened for this EDA.

## 8. Findings and limits
- Strongest associations: student interest, demo attendance, follow-up replies, fast response, callback, budget.
- Weak: course, location, preferred batch. Their full-sample differences are small.
- Limits: synthetic generator assumptions drive these patterns. Real coefficients are unknown. Do not read associations as causes. Do not trust tiny-group rates.
