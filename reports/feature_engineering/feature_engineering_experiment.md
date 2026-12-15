# Feature engineering experiment — Primary V2 (2,000 records)

Method: Logistic Regression, 5-fold cross-validation on the 1,600 development records only. Preprocessing is fitted inside each fold. ROC-AUC is the main score. The full result table was kept as a local-only intermediate file (not published); the
verified values are in the tables below.

## Results

| Config | ROC-AUC | PR-AUC |
|---|---:|---:|
| A_original_v2_raw | 0.8044 | 0.7984 |
| A_original_v2_log_replace | 0.8083 | 0.8024 |
| B_log_plus_budget_fit | 0.8083 | 0.8023 |
| B_log_plus_engagement_score | 0.8083 | 0.8024 |
| B_log_plus_speed_band | 0.8074 | 0.8010 |
| B_log_plus_followup_band | 0.8086 | 0.8018 |
| B_log_plus_course_source | 0.7999 | 0.7936 |
| B_log_plus_interest_demo | 0.8061 | 0.8005 |
| B_log_plus_all_selected | 0.8062 | 0.8006 |
| C_v1_features_only_raw | 0.6883 | 0.6588 |
| C_reduced_no_batch_no_course | 0.8121 | 0.8057 |
| C_reduced_no_interest | 0.7763 | 0.7699 |

## Decision

- **Retained (as replacement, not extra): log response time.** It beats raw response time by +0.0039 ROC-AUC (0.8083 vs 0.8044). EDA also shows log response is near symmetric. The final pipeline uses log response time in place of raw response time.
- **Rejected as extra features:** budget fit, engagement score, speed band, follow-up band, course–source interaction, interest–demo interaction, and the combined set. None beats the log baseline by a clear margin. Course–source is worse (-0.0084), consistent with 16 sparse course–source groups at this size.
- **Ablation note:** removing `preferred_batch` and `course` gives 0.8121, slightly above the full log baseline (0.8083). The difference is small (+0.0038) and was not used to drop approved features. The assignment requires the ten approved inputs, so both stay in the model. Their permutation importance is near zero.
- Removing interest drops ROC-AUC to 0.7763 (-0.0320). Using only the five V1 features gives 0.6883. This confirms the counselling features carry the gain.

## Permutation importance (final config, development folds)

Mean ROC-AUC drop when one column is shuffled: interest 0.0943, follow-up replies 0.0318, demo 0.0218, response time 0.0196, budget 0.0107, callback 0.0075, source 0.0009, location 0.0002, course 0.0001, preferred batch -0.0004. The local permutation importance table and chart are not published; the values are listed here. Importance is predictive reliance, not causality. SHAP is not used because the winner is Logistic Regression, not a tree model.
