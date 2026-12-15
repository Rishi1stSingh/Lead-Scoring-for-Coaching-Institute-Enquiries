# Feature Audit — Next Phase

**Date:** 2026-12-14
**Scope:** Training data only (1,600 rows, same 80/20 split, seed 42, as `src/models/train.py`). The previously inspected 400-row test set was not used. `data/holdout_untouched.csv` was not opened, read, or inspected. No production file, saved model, API, or dataset was changed. No new production model was trained. The earlier `log_response_time` experiment (EXP-LOG-001) was not repeated.

This report is an audit only. It does not approve any candidate for production. Experiments need separate approval.

## 1. Existing features (training set, n=1,600, Joined rate 45.50%)

All five features have **no missing values** in training.

### course — categorical, 7 values
- Counts: 144–306 per value. No rare value.
- Joined rate by course: 39.6% (Cloud Computing) to 47.3% (Cyber Security); most courses sit near 45.5–46.1%.
- Read: course alone gives weak outcome signal. Its main value may be through combinations or through `source` (see §1.6).

### source — categorical, 6 values
- Counts: 140–344 per value.
- Joined rate: Referral 55.6% (highest), Walk-in 46.4%, Google 45.6%, Instagram 42.7%, Facebook 42.3%, Website 39.9% (lowest).
- Read: source has a real spread (about 16 points). This matches the generator: source sets response-time speed, follow-up replies, and indirectly joining.

### location — categorical, 6 values
- Counts: 170–347 per value.
- Joined rate: Chandigarh 51.4% (highest), Amritsar 47.0%, Other 44.8%, Ludhiana 43.5%, Patiala 42.9%, Jalandhar 42.8%.
- Read: a modest spread (about 9 points). Location has no direct effect in the generator outcome formula; its signal is indirect, through course mix and noise.

### response_time_minutes — numeric, integer minutes
- Missing 0; min 1, 25th percentile 21.75, median 47, mean 90.9, 75th percentile 106, 95th percentile 307, max 1,636; 327 distinct values.
- Skewness 4.81 (strong right skew). A few very slow replies pull the mean far above the median.
- Correlation with outcome: −0.146 (raw), −0.177 for log1p form. Joiners replied faster: median 37.5 min vs 59 min for non-joiners; mean 69.5 vs 108.8.
- Read: useful, but raw scale is dominated by the tail. This is why the earlier log test helped Logistic Regression and made almost no difference to Gradient Boosting (EXP-LOG-001).

### follow_up_count — numeric, integer 0–8 (replies received, not attempts)
- Missing 0; median 2, mean 2.36, 75th percentile 3, 95th percentile 6, max 8; 9 distinct values (0–8). Counts: 0:199, 1:377, 2:366, 3:282, 4:185, 5:101, 6:59, 7:27, 8:4.
- Skewness 0.68 (mild right skew).
- Correlation with outcome: +0.280 — the strongest single-feature link in training.
- Joined rate rises with count in a fairly smooth curve: 0→23.1%, 1→38.5%, 2→40.2%, 3→50.0%, 4→60.5%, 5→63.4%, 6→78.0%, 7→88.9%, 8→75.0% (only 4 rows at 8, so treat that point as noise).
- Read: the main driver. Non-linearity is mild (steady rise, possible slowdown at the top), which matters for §2 candidates.

### 1.6 Relations between features (training)
- `response_time_minutes` vs `follow_up_count`: correlation −0.202 raw, −0.297 on log scale. Faster responders also reply to more follow-ups — consistent with one hidden engagement factor in the generator.
- Cramér's V (categorical pairs): course–source 0.092, course–location 0.089, source–location 0.059. All weak. The categories are not near-duplicates of each other.
- Generator structure (from `src/data/config.py` / `generate_features.py`): course depends on location, source depends on course, response time and follow-up replies depend on source and engagement, and joining depends on log response time, follow-up count, and engagement. So every feature's outcome link is partly direct and partly passed through source/engagement. No feature reads `outcome`.

## 2. Derived candidates — feasibility

For each candidate: formula, why it might help, redundancy risk, API availability, leakage risk. All seven can be built from the five API inputs at prediction time, so **API availability is not a blocker for any of them**. None reads `outcome`, so **none leaks the target by construction**. The risks below are about duplication and small-sample noise, not leakage. Thresholds for flags must be fixed before experiments, not tuned on result.

### response_followup_interaction
- **Formula:** `response_time_minutes × follow_up_count`. A variant seen in earlier experiments: `log1p(response_time_minutes) × follow_up_count`.
- **Rationale:** Tests whether the effect of follow-ups depends on response speed (for example, many follow-ups after a fast reply may mean strong interest).
- **Training check:** raw product — skew 8.76, correlation with outcome −0.003 (none), correlation with log response time 0.50, with follow-ups 0.23. The log variant — skew 0.88, correlation with outcome +0.209, with follow-ups 0.877 (very high).
- **Redundancy risk: high.** The raw product is almost a noise-scale copy of response time and shows no outcome link. The log product is almost a copy of `follow_up_count` itself. A tree model can already split on both inputs, so the interaction adds little for Gradient Boosting. Earlier pooled training experiments with the log interaction also showed no gain over log alone.
- **Verdict for approval stage:** low priority. If tested at all, test the log variant only, as an addition — not the raw product.

### course_source
- **Formula:** combined category `course + "|" + source` (for example "Data Science|Referral"), later one-hot encoded. 7 × 6 = 42 values.
- **Rationale:** The generator draws source from course, so some combinations are common and may carry extra signal (for example a referred Data Science lead).
- **Training check:** 42 values; smallest cell 8 rows; joined-rate range 30.3%–68.9% across cells.
- **Redundancy risk: moderate–high.** It restates information already in the two separate features. Trees can already learn course×source splits. With 1,600 training rows, 8-row cells will mostly reflect noise, and one-hot encoding adds 42 columns. Unseen combinations at prediction time fall to all-zeros under `handle_unknown="ignore"` — safe, but they lose the extra signal.
- **API availability:** yes, both fields are API inputs. **Leakage:** none.
- **Verdict:** testable, but expect small or no gain; watch cell counts. Approval decision needed.

### course_location
- **Formula:** combined category `course + "|" + location`, 7 × 6 = 42 values.
- **Rationale:** Course mix depends on location in the generator, so some course–location pairs may be stronger markets.
- **Training check:** 42 values; smallest cell 11 rows; joined-rate range 21.7%–71.4%.
- **Redundancy risk: moderate–high**, same as course_source. The wide rate range looks impressive but rests on small cells; most spread is likely noise. Location also has no direct outcome effect in the generator, so any true gain would be indirect.
- **API availability:** yes. **Leakage:** none.
- **Verdict:** testable, low expectation. Do not approve both pair features without a reason; they double the small-cell problem.

### response_time_squared
- **Formula:** `response_time_minutes²`.
- **Rationale:** In a linear model it allows a curved (U-shaped) response-time effect.
- **Training check:** skew 13.11, max 2,676,496, correlation with outcome −0.098, with log response time 0.41. Squaring makes the tail problem worse, not better.
- **Redundancy risk: high.** It is a monotone re-scaling of a feature already present; a tree model gains nothing from it because split order is unchanged. For Logistic Regression the earlier log form already covers the useful curvature.
- **API availability:** yes. **Leakage:** none.
- **Verdict:** not recommended. No plausible gain for the production Gradient Boosting model.

### followup_squared
- **Formula:** `follow_up_count²`.
- **Rationale:** Allows the follow-up effect to bend (rising faster, or flattening, at high counts). Training joined rates do rise steeply up to 6–7 replies.
- **Training check:** correlation with outcome +0.264, with `follow_up_count` itself 0.941 — very high duplication. Only 9 distinct values before and after squaring.
- **Redundancy risk: high for Gradient Boosting** (monotone transform, same splits). It could matter for Logistic Regression, where the count currently enters as a straight line.
- **API availability:** yes. **Leakage:** none.
- **Verdict:** low priority for Gradient Boosting; a possible Logistic Regression experiment only.

### high_followup_flag
- **Formula:** `1 if follow_up_count >= 3 else 0` (threshold to fix before any experiment; 3 is the training median-plus-one / upper-middle split used here).
- **Rationale:** Marks engaged leads with several replies. Training joined rate: 59.3% at flag=1 vs 35.9% at flag=0; flag prevalence 41.1%.
- **Training check:** correlation with outcome +0.231, with `follow_up_count` 0.829.
- **Redundancy risk: moderate.** It discards the 0–8 detail but states the main contrast plainly. Trees can already cut at 3, so gain is doubtful; the flag is more readable for business rules than for accuracy.
- **API availability:** yes. **Leakage:** none.
- **Verdict:** testable as an addition, low expectation for Gradient Boosting. Threshold must be fixed in advance, not tuned.

### slow_response_flag
- **Formula:** `1 if response_time_minutes > 1440` (more than 24 hours) else 0.
- **Rationale:** Marks leads who took over a day to respond.
- **Training check:** only **2 of 1,600** training rows (0.1%) exceed 24h; both did not join. Correlation with outcome −0.032. The flag is almost constant.
- **Redundancy risk / risk of harm: high.** A near-constant feature adds noise and can produce unstable splits. Lower thresholds (for example >60 min) would be common but then it is just a coarser copy of response time, like the rejected band feature from the earlier audit.
- **API availability:** yes. **Leakage:** none.
- **Verdict:** not recommended at the 24h threshold. Evidence base is 2 rows.

### Summary table

| Candidate | Adds new info? | Main risk | API ready | Leakage | Recommendation |
|---|---|---|---|---|---|
| response_followup_interaction | Little (log form ≈ follow-ups) | Duplication | Yes | None | Low priority; log form only if tested |
| course_source | Some, via 42 cells | Small cells (min 8 rows) | Yes | None | Testable; low expectation |
| course_location | Some, via 42 cells | Small cells (min 11 rows) | Yes | None | Testable; low expectation |
| response_time_squared | No (monotone) | Worse tail skew (13.1) | Yes | None | Do not test for GB |
| followup_squared | No (monotone) | Duplication (r=0.94) | Yes | None | LR only, if at all |
| high_followup_flag | Coarser copy | Loses 0–8 detail (r=0.83) | Yes | None | Testable; low expectation |
| slow_response_flag | Almost constant | Only 2 rows = 1 | Yes | None | Do not test at 24h |

## 3. Feature importance — production Gradient Boosting, training-only CV

Method: 5-fold stratified CV on the 1,600 training rows (shuffle=True, seed 42). Each fold fits the exact production pipeline (preprocessor + tuned Gradient Boosting, `GB_PARAMS` from `src/models/train.py`; the uncalibrated estimator, since calibration is a monotone step fitted per fold in production and does not change ranking importance materially). Permutation importance: shuffle one raw feature at a time in the validation fold (5 repeats), measure ROC-AUC drop. SHAP: TreeExplainer per fold on transformed features, grouped back to the five raw features, mean absolute value summed within group.

Fold ROC-AUC of the uncalibrated pipeline: 0.665, 0.681, 0.687, 0.692, 0.632 (mean ≈ 0.671).

### Permutation importance (mean ROC-AUC drop ± std across folds)

| Feature | Mean drop | Std |
|---|---:|---:|
| follow_up_count | +0.1333 | 0.0181 |
| response_time_minutes | +0.0435 | 0.0061 |
| source | +0.0204 | 0.0121 |
| location | +0.0173 | 0.0112 |
| course | −0.0028 | 0.0086 |

### SHAP (grouped mean absolute value, averaged over folds)

| Feature | Mean \|SHAP\| |
|---|---:|
| follow_up_count | 0.432 |
| response_time_minutes | 0.282 |
| source | 0.261 |
| location | 0.191 |
| course | 0.161 |

### Reading
- Both methods agree on the order for the top two: `follow_up_count` first by a wide margin, then `response_time_minutes`.
- Permutation says `course` adds nothing on its own (drop ≈ 0, sometimes negative). SHAP still assigns it some credit because correlated splits share credit (course informs source). Trust permutation here: course alone carries no usable signal beyond source.
- `source` and `location` sit in the middle: real but small contributions. Their permutation drops (0.02 and 0.017) match their direct/indirect generator roles.
- Practical meaning for §2: the strong features are already in the model. Candidates built only from them (squares, flags, raw interaction) mostly restate them. The pair features (`course_source`, `course_location`) are the only ones that could add combination signal — and `course` showing no solo value argues against `course_location` in particular.

## 4. What was not done

- No production file, model artifact, API endpoint, notebook, or dataset was modified.
- `data/holdout_untouched.csv` was not opened or used in any way.
- No new production model was trained; CV models existed only inside this audit run.
- No candidate feature was implemented in `src/features/preprocessing.py` or elsewhere.
- Temporary audit scripts under `.freebuff/` were deleted after use.

## 5. Recommendation

Wait for approval before any experiment. If experiments are approved, the sensible order is:
1. `course_source` and `course_location` (one at a time, addition to baseline, Gradient Boosting + Logistic Regression, same CV protocol as EXP-LOG-001). Watch small-cell noise.
2. `high_followup_flag` (threshold fixed in advance) and the log form of `response_followup_interaction`, as additions only.
Skip `response_time_squared`, `followup_squared` (GB), and `slow_response_flag` at 24h: the audit shows duplication or near-constancy, not new signal.
