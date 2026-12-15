# Final Evaluation Report — Lead Scoring for Coaching Institute Enquiries (V2)

**Project:** Lead Scoring for Coaching Institute Enquiries, 4ARKS AI-C take-home task (Punjab Skills Academy)
**Repository:** https://github.com/Rishi1stSingh/Lead-Scoring-for-Coaching-Institute-Enquiries
**Report date:** 15 December 2026
**Model evaluated:** frozen V2 production model only. No model was trained, retrained or tuned for this report.

> **Scope note.** This report brings together the existing approved V2 evaluation outputs. The
> 400-record final test was scored **once** in the original workflow, after the pipeline was frozen.
> It is consumed: it was not opened, reloaded or re-scored for this report. The locked V1 holdout
> file was never opened, read, copied or used at any point in this work. All numbers below are
> taken from the stored V2 result files named in each section, and cross-checked against
> `models/model_metadata.json`.

Three different kinds of results appear in this project. They are kept separate throughout:

1. **Predictive (model quality)** — final-test and cross-validation metrics (Section B).
2. **Functional / API tests** — whether the software returns correct shapes and rejects bad input (Section C).
3. **24-case demonstration check** — 24 hand-written synthetic cases (Sections B.3 and C.4).

---

## A. Project and model overview

### A.1 What the system does

A coaching institute receives more enquiries than counsellors can follow up carefully on the same
day. This system scores each enquiry — after the initial enquiry, first contact, and the
counselling/demo opportunity — for the probability that the student will join. Counsellors can then
work on the most likely joiners first. The score does not decide admission; it only sets the order
of follow-up work.

Each prediction returns:

- `probability_joined` — calibrated probability (0 to 1),
- `score` — 0 to 100 scale, `round(probability × 100)`,
- `predicted_class` — `Joined` / `Not Joined` at threshold 0.40,
- `priority` — High / Medium / Low,
- `reasons` — exactly three model-derived reasons (plus structured `reason_details`),
- `suggested_action` — Call today / Send fee details / Follow up in 3 days.

### A.2 Dataset

- **Size:** 2,000 synthetic enquiries, generated with seed `20270120`. The generated CSVs are
  local files under `data/` and are not published in this repository. No real student records are used.

- **Split:** stratified, split seed 42 — 1,600 development/training records
  and 400 final-test records (local files, not published).
- **Class balance:** joined rate 48.45% overall (48.44% train, 48.50% test).
  Test set: 194 joined, 206 not joined. Train set: 775 joined, 825 not joined.
- **Prediction point:** after enquiry, first contact and counselling/demo. Every input feature is
  known at that point; nothing is taken from after the admission decision.
- **Generation:** features are built in order (characteristics → behaviour → counselling), a joining
  probability is computed from a documented formula in `src/data/generator_config.json`, and the
  outcome is drawn once (Bernoulli). Latent variables (engagement, follow-up attempts) are never
  saved and never used as inputs.

### A.3 Model (verified from the saved artifact and metadata)

The saved artifact `models/v2_lead_scoring_model.joblib` was loaded and inspected for this report.
It is a `CalibratedClassifierCV` (cv=5) holding 5 calibrated pipelines. The inner classifier is
`LogisticRegression` with **C = 0.01**, matching `models/model_metadata.json`.

| Item | Value |
|---|---|
| Algorithm | Logistic Regression, tuned |
| Hyperparameter | `classifier__C = 0.01` |
| Calibration | Sigmoid (Platt), 5-fold cross-validation inside the artifact |
| Classification threshold | 0.40 |
| Preprocessing | Log response time replaces raw response time; one-hot for `course, source, location, budget_range, preferred_batch`; ordinal for `student_interest_level`; standard scaling for numeric/binary fields |
| Training rows | 1,600 development records |
| Model version | `v2-2000-lr-c001-sigmoid-thr040-20270120` (health endpoint: `v2-logistic-regression-c0.01-sigmoid`) |
| Artifact SHA-256 | `7bf4fa0f4721fa8dce3639caa9d6685e1d58212094f97a4aea38c33ebe2545d5` (unchanged) |

### A.4 Input features

Exactly ten approved features, in frozen order: `course`, `source`, `location`,
`response_time_minutes`, `follow_up_count`, `demo_attended`, `callback_requested`, `budget_range`,
`student_interest_level`, `preferred_batch`.

`enquiry_id` is an identifier only. `outcome` is the target only. Neither is accepted as an input;
the API rejects both with HTTP 422.

Supported values are fixed by one central config (`src/data/generator_config.json` via
`src/data/v2_config.py`): 7 courses, 6 sources, 6 locations, budget
(Below/Near/Above fees), interest (Low/Medium/High/Very High), batch
(Morning/Afternoon/Evening/Weekend), response time 0–10080 minutes, follow-ups 0–8 (whole number),
demo/callback 0 or 1.

### A.5 External LLM or paid API?

**No.** This project uses a traditional machine learning model (Logistic Regression), not an LLM.
No external LLM API is required for prediction. The inference code path (`src/prediction/`,
`src/api/`, `src/features/`) contains no external network calls; the model is loaded once at API
start-up and scores requests in memory.

---


> Published-repository note: the detailed result tables behind this report (raw metric CSV/JSON files, probability files and chart PNGs under `reports/eda/evaluation/`, `reports/model_comparison/`, `reports/tuning/` and `reports/feature_engineering/`) are intermediate evidence files kept locally and are not published. This report and the supporting Markdown reports contain the verified values taken from those files.

## B. Predictive model evaluation

### B.1 How the model was selected (development data only)

All model, feature, tuning, calibration and threshold choices used only the 1,600 development
records, with stratified 5-fold cross-validation. Preprocessing was refit inside each fold.

- **Benchmark (8 models, same preprocessing):** Logistic Regression won on ROC-AUC (0.8044 base),
  PR-AUC, Brier and log loss, ahead of SVM (0.8019), Gradient Boosting (0.7947), Random Forest
  (0.7903), HistGradientBoosting (0.7887), Extra Trees (0.7721), Decision Tree (0.6624) and
  Dummy (0.5000). Source: `reports/model_comparison/model_benchmark.md`.
- **Feature candidates:** seven derived candidates were tested. None was kept as an extra feature.
  Log response time was kept as a replacement for raw response time (+0.0039 ROC-AUC).
  Source: `reports/feature_engineering/feature_engineering_experiment.md`.
- **Tuning:** Logistic Regression kept C = 0.01. Tuned with log response time, development
  ROC-AUC was 0.8124. Source: `reports/tuning/tuning_and_calibration.md`.
- **Calibration:** sigmoid improved Brier (0.1771 vs 0.1787) and log loss (0.5311 vs 0.5363) in a
  nested development check, so sigmoid calibration was selected.
- **Threshold:** 0.40 gave the best F1 (0.7387) on development out-of-fold predictions.

Permutation importance on development folds ranks `student_interest_level` first (0.0943 ROC-AUC
drop), then `follow_up_count` (0.0318), `demo_attended` (0.0218), `response_time_minutes` (0.0196)
and `budget_range` (0.0107). `preferred_batch` and `course` contribute almost nothing in this
synthetic data. Importance shows what the model relies on; it does not prove causation.

### B.2 Final-test results (400 records, threshold 0.40, scored once)

**Headline figures for this assignment requirement:** Precision **0.7082**, Recall **0.8505**,
Accuracy 0.7575, ROC-AUC 0.8440, PR-AUC 0.8331, Brier score 0.1614, confusion matrix
TN 138, FP 68, FN 29, TP 165. All values are from the stored final-test outputs named below;
the test was scored once and was not re-run for this report.

Source: [Final evaluation](eda/evaluation/final_evaluation.md) cross-checked against
`models/model_metadata.json` (`previously_recorded_final_test_metrics`).

**Metadata path note:** the frozen metadata in `models/model_metadata.json` cites the
source as `reports/evaluation/final_evaluation.md`. That path is wrong: the actual
published file is [`reports/eda/evaluation/final_evaluation.md`](eda/evaluation/final_evaluation.md).
The recorded values in both places agree. The metadata file is a frozen project record
and was not modified for this correction.

| Metric | Value | Meaning for staff |
|---|---:|---|
| ROC-AUC | 0.8440 | Ranking quality: a random joiner is ranked above a random non-joiner about 84% of the time. 0.50 = chance. Does not use the threshold; it is not a percentage of correct answers. |
| PR-AUC | 0.8331 | Ranking quality for the Joined class. |
| Accuracy | 0.7575 | Share of all 400 test predictions that were correct at threshold 0.40. |
| Precision | 0.7082 | When the model says Joined, it is right about 71% of the time. About 29% of flagged leads do not join (false alarms staff must still spend time on). |
| Recall | 0.8505 | Of all actual joiners in the test, about 85% were flagged. Few joiners are missed. |
| F1-score | 0.7728 | One number balancing precision and recall. |
| Brier score | 0.1614 | Average squared error of the probability. Lower is better. Checks probability quality, not only the yes/no class. |
| Log loss | 0.4926 | Probability quality measure. Lower is better. |

Confusion matrix at threshold 0.40 (_rows = actual, columns = predicted_):

|  | Predicted Not Joined | Predicted Joined |
|---|---:|---:|
| **Actual Not Joined** (206) | TN 138 | FP 68 |
| **Actual Joined** (194) | FN 29 | TP 165 |

For reference only, at threshold 0.50 the same stored test scored: accuracy 0.7600,
precision 0.7402, recall 0.7784, F1 0.7588 (TN 153, FP 53, FN 43, TP 151).
ROC-AUC, PR-AUC, Brier and log loss do not change with the threshold.

**Plain-language reading:** at 0.40 the model finds most joiners (recall 0.8505) so few are missed,
but about 3 in 10 flagged leads do not join (precision 0.7082), so counsellors still spend time on
false alarms. A 400-record test is noisy; treat differences under about 0.02 ROC-AUC as weak
evidence.

#### Precision and recall in coaching-institute business terms (assignment requirement)

The two questions a counsellor team actually asks about a lead list are:

- **Precision — "Of the enquiries predicted as likely to join, how many actually joined?"**
  Precision = TP / (TP + FP) = 165 / (165 + 68) = 165 / 233 = **0.7082**.
  Plain meaning: out of every 100 enquiries the system flags as likely to join, about 71 actually
  join and about 29 do not. Those 29 are wasted first-call effort if staff treat the flag as a
  guarantee. Precision is the "how much can I trust this flagged list?" number. It answers the
  staffing question: *if I work only the flagged list first, what share of my calls reach a
  future joiner?*
- **Recall — "Of all enquiries that actually joined, how many did the model identify?"**
  Recall = TP / (TP + FN) = 165 / (165 + 29) = 165 / 194 = **0.8505**.
  Plain meaning: out of every 100 students who eventually join, the system flags about 85 of them
  as likely joiners at enquiry time; about 15 are missed (they look like low-priority leads).
  Recall is the "how many future joiners will we fail to prioritise?" number. Low recall means
  keen students wait in the general queue while staff work on less serious enquiries.

Why both numbers matter together: precision and recall trade off through the threshold. Lowering
the cut-off flags more leads (recall rises, precision falls — more missed joiners avoided, more
false alarms). Raising it flags fewer leads (precision rises, recall falls). The stored final test
shows this directly (Section B.2, reference row at 0.50: precision 0.7402, recall 0.7784).
Threshold 0.40 was kept because it gave the best F1 on development data and favours finding
joiners, which matches a counselling team's usual preference: a missed joiner is normally costlier
than one extra follow-up call. That is a business judgement, not a property of the model alone.
Accuracy (0.7575) averages correct calls over both classes and hides this trade-off, which is why
the assignment asks for precision and recall separately. ROC-AUC (0.8440) and PR-AUC (0.8331)
describe ranking quality across all thresholds; Brier score (0.1614) describes probability
quality. None of these replaces the precision/recall pair for day-to-day staffing decisions.

Worked staff example from the 400-record test at threshold 0.40: the flagged list has 233 leads
(TP 165 + FP 68). Working that list first reaches 165 of the 194 eventual joiners (85%), while
68 flagged leads (29% of the list) do not join. The unflagged 167 leads contain the remaining
29 joiners, so low-priority follow-up still matters — it is sequenced later, not dropped.

### B.3 Development cross-validation results (do not mix with B.2)

Source: local-only intermediate result files (`dev_state.json`, `cross_validation_results.csv`,
`final_test_results.json`), verified locally and summarised here. Those files are not
published; the published summary is [Final evaluation](eda/evaluation/final_evaluation.md).

| Result type | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tuned config, pooled out-of-fold @0.50 (1,600 dev rows) | 0.8124 | 0.8081 | 0.7438 | 0.7524 | 0.7019 | 0.7263 | 0.1787 |
| Base Logistic Regression, pooled out-of-fold @0.50 (1,600 dev rows) | 0.8044 | 0.7984 | 0.7275 | 0.7233 | 0.7084 | 0.7158 | 0.1803 |
| Tuned config @0.40, out-of-fold (1,600 dev rows) | — | — | — | 0.6843 | 0.8026 | 0.7387 | — |

Fold ROC-AUC values for the tuned configuration ranged from 0.7867 to 0.8473 across the 5 folds.
These development figures guided model choice. They are **not** final-test results.

### B.4 Class distribution

| Split | Joined | Not Joined | Total | Joined rate |
|---|---:|---:|---:|---:|
| Full dataset | 969 | 1,031 | 2,000 | 48.45% |
| Training/development | 775 | 825 | 1,600 | 48.44% |
| Final test | 194 | 206 | 400 | 48.50% |

The classes are roughly balanced, so accuracy is a reasonable summary here, but precision and
recall still matter more for staffing decisions (missed joiners vs wasted calls).

---

## C. API and functional test evaluation

### C.1 Test execution (actual run for this report)

Command:

```bash
PYTHONPATH=. uv run pytest tests -q
```

Actual result of the run made for this report: **91 passed, 0 failed, 0 skipped** (1 upstream
Starlette deprecation warning, unrelated to this project). The same 91-test suite also passes in
GitHub Actions CI on every push to `main`.

These tests check **software behaviour**: correct response shapes, score conversion, validation,
batch/single equivalence and config parity. They measure code correctness, not model quality.
Functional test pass rate must not be quoted as predictive accuracy.

### C.2 Coverage of the required areas

| Required area | Covered by | Result |
|---|---|---|
| Valid single enquiry prediction | `test_predict_success_real_model`, `test_normal_prediction` | Pass |
| Valid batch prediction | `test_api_batch`, `test_batch_matches_single` | Pass |
| Invalid course | `test_predict_unsupported_categories_422`, `test_unsupported_categories_rejected` | Pass (422) |
| Invalid source | `test_predict_unsupported_categories_422` (combined payload) | Pass (422) |
| Invalid location | `test_predict_unsupported_categories_422` (combined payload) | Pass (422) |
| Invalid numerical values | `test_negative_response_time_422`, `test_negative_follow_up_422`, `test_invalid_numeric_422`, `test_extreme_numbers_422`, `test_api_rejects_absurd_numbers`, `test_swagger_example_now_422` | Pass (422) |
| Missing required fields | `test_missing_field_422` | Pass (422) |
| Unexpected fields (`outcome`, `enquiry_id`) | `test_api_rejects_extra_fields` (both fields asserted 422) | Pass (422) |
| Invalid interest / binary flags | `test_invalid_interest_422`, `test_invalid_binary_422`, `test_invalid_demo_flag_422` | Pass (422) |
| Boundary values accepted | `test_boundary_values_200`, `test_all_supported_categories_200` | Pass (200) |
| Score within 0–100 and equal to `round(probability × 100)` | `test_predict_success_real_model`, `test_score_conversion` | Pass |
| Exactly three prediction reasons | `test_exactly_three_reasons`, `test_reasons_are_model_grounded`, `test_api_response_shape` | Pass |
| Suggested next-action validity | `test_next_action_rules` (8 parametrized probability cases: 0.95/0.60 Call today; 0.59/0.40 Send fee details; 0.39/0.25/0.24/0.0 Follow up in 3 days) | Pass |
| Model loading | `test_missing_model_raises`, `/health` reports `model_loaded: true` | Pass |
| API health endpoint | `test_health`, `test_root` | Pass |
| Batch input validation | `test_api_batch_invalid_422` (invalid row → 422; extra top-level field → 422) | Pass (422) |
| Empty batch handling | API: empty `enquiries` list → 422 (`min_length=1`), asserted in `test_api_batch_invalid_422`. Predictor level: `predict_batch([])` returns `[]`, asserted in `test_batch_empty_and_invalid` | Pass |
| Response structure and error handling | `test_api_response_shape`, `test_api_malformed_and_empty` (malformed/empty JSON → error, no stack traces) | Pass |
| CORS (local dev origins only) | `test_cors_allowed_origins_on_health`, `test_cors_allowed_origins_on_predict`, `test_cors_preflight_options`, `test_cors_disallowed_origin_no_header` | Pass |
| Frontend/backend config parity | `test_v2_config_audit.py` (9 tests), `test_v2_config.py` (19 tests) | Pass |

Total relevant test cases: **91** (requirement was at least 20). Passed: **91**. Failed: **0**.
Skipped: **0**.

### C.3 Live endpoint check made for this report

Using the frozen model through the FastAPI app (`TestClient` with lifespan, so the model loads
exactly as in production):

- `GET /health` → `{"status": "ok", "model_loaded": true, "threshold": 0.4, "model_version": "v2-logistic-regression-c0.01-sigmoid"}`
- `POST /predict` with a strong valid enquiry → HTTP 200, score 87, probability 0.8721,
  3 reasons, priority High, suggested action "Call today".
- `POST /predict` with an unsupported course → HTTP 422.
- `POST /predict` with an extra `outcome` field → HTTP 422.
- `POST /predict-batch` with 1 enquiry → HTTP 200. With an empty list → HTTP 422.

### C.4 The separate 24-case check (not predictive accuracy, not API pass rate)

24 hand-written synthetic cases (12 expected to join, 12 expected not to join; expected
outcomes are illustrative judgements, never passed to the model). The original experiment
files are local only (the `experiments/` folder is excluded from GitHub); the published
summary is [24-case evaluation](final_assignment_evaluation.md). Scored once with the frozen
model at threshold 0.40:

| Measure | Value |
|---|---:|
| Correct | 23 of 24 |
| Accuracy | 0.9583 |
| Precision | 1.0000 |
| Recall | 0.9167 |
| Confusion matrix | TN 12, FP 0, FN 1, TP 11 |

Source: [24-case evaluation](final_assignment_evaluation.md) (published standalone summary
with the case table), from the local experiment noted above (local only).
This is a small demonstration check on hand-written profiles. With 24 cases, one case changes
accuracy by about 4 percentage points. **0.9583 must not be presented as the model's predictive
accuracy.** The predictive accuracy figure is the final-test accuracy of 0.7575 in Section B.2.

---

## D. Lead-ranking evaluation

**Status: not available from stored V2 evaluation outputs. No values are reported or invented.**

What was checked:

- No stored Precision@10% / 20% / 30% or Recall@10% / 20% / 30% values exist in `reports/`,
  `src/` or `tests/` (searched for `precision@`, `recall@`, `ranking`).
- `src/data/generator_config.json` lists `"ranking_fractions_evaluated": [0.10, 0.20, 0.30]`, but
  no output file with those ranking-fraction results was found in the V2 report folders.
  (Two mentions of ranking metrics in older audit notes describe a superseded V1-era Gradient
  Boosting pipeline, not the final V2 model; they are not used here.)

What can be said from verified outputs:

- ROC-AUC 0.8440 and PR-AUC 0.8331 (final test) show the score ranks joiners above non-joiners
  better than chance. Ranking quality is therefore supported in general terms.
- At threshold 0.40 on the final test, the flagged group (165 TP + 68 FP = 233 of 400, i.e. the
  top 58.25% by score band) contained 165 of 194 actual joiners (recall 0.8505), and 70.82% of
  flagged leads actually joined (precision 0.7082). This is a threshold-band summary, **not** a
  Precision@k ranking fraction, and is not presented as one.
- The development threshold table (local-only intermediate file, not published) shows the same
  trade-off at several cut-offs. It is not a Precision@k table either.

To report true Precision@k / Recall@k, the saved final-test probabilities (a local-only
audit file, not published) would have to be ranked.
That calculation was **not** done for this report, because the final test is consumed and must not
be re-scored or re-used for new decisions. If the evaluator requires ranking fractions, they
should be computed once, documented as a derived summary of stored probabilities (not a new model
evaluation), or measured on future real data with a fresh untouched test set.

## E. Approximate cost per 100 requests

Verified from the code:

- Prediction uses the locally loaded scikit-learn model (`models/v2_lead_scoring_model.joblib`),
  loaded once at API start-up (`src/prediction/predictor.py`).
- No external LLM API and no paid third-party service is called during inference. The inference
  code path contains no external network calls (checked package names: no `requests`, `httpx`,
  OpenAI/Anthropic or socket usage in `src/prediction/`, `src/api/`, `src/features/`).
- No API keys or paid accounts are required to run predictions.

| Cost item | Per 100 prediction requests |
|---|---:|
| External inference / model API | ₹0 |
| Paid API calls | None |

**External API inference cost per 100 requests: ₹0.** No paid LLM and no external inference API
is required, because inference uses only the locally loaded Logistic Regression model (verified
above). This ₹0 figure is an API-inference cost only. It is not a measured infrastructure price:
electricity and any future hosting/server charges are separate running costs whose prices depend
on the chosen host, and no such price is claimed here without evidence.

Separate costs, not included above: electricity for the machine running the demo, and — only if
deployed later — server/hosting charges for running time (not per prediction in this design).
Source note: local experiment copy only.
Inference is local-only, so no external API cost arises.

## F. Limitations and assumptions

- **Synthetic data only.** The generator formula decides which features matter and how strongly.
  Real joining behaviour can differ, so real-world performance is unknown. The 0.8440 ROC-AUC
  describes performance on generated data, not on real students.
- **Hidden factors limit the ceiling.** In the generated data, a latent engagement term affects
  outcomes and is not available at prediction time. Real admissions will also depend on factors
  not in the ten features (finances, family decisions, competing offers, and so on).
- **Correlation is not causation.** Interest, demo attendance and other features are associated
  with joining in the generated data. That does not prove they cause joining.
- **Scores are estimates.** A High priority lead may still not join (68 such cases in the final
  test), and a Low priority lead may still join (29 cases). The score sets work order only.
- **Threshold and priority bands are business choices.** Threshold 0.40 was chosen for best F1 on
  development data. A different team capacity may need a different cut-off. Changing it needs
  re-validation on development/new data, never on the consumed test.
- **Counsellor judgement quality matters.** `student_interest_level` is recorded by the counsellor.
  If staff record it inconsistently in real use, performance can fall.
- **Small test set.** The 400-record final test is noisy; treat differences under about 0.02
  ROC-AUC as weak evidence. The 24-case check is far smaller.
- **Different institute, different results.** Course mix, fees, location and enquiry channels will
  differ in real use. Performance must be re-validated on historical admissions data from the
  actual institute before any real deployment.
- **Fixed supported values.** New courses, sources or locations return HTTP 422 until a new model
  is trained and validated with data containing them.
- **Not production-proven.** No live deployment, database, login, CRM integration or
  retraining/monitoring loop is implemented. The demo runs locally on localhost only.
- **Metadata path discrepancy:** the frozen `models/model_metadata.json` cites the
  final-evaluation source as `reports/evaluation/final_evaluation.md`. The actual published
  path is [`reports/eda/evaluation/final_evaluation.md`](eda/evaluation/final_evaluation.md).
  The values in both places agree. The metadata file was not modified (frozen project record).

## G. What is completed and what is not

### Implemented (verified in source code)

- Frozen Logistic Regression model (C = 0.01, sigmoid calibration, threshold 0.40) with log
  response-time preprocessing, loaded from `models/v2_lead_scoring_model.joblib`.
- Synthetic 2,000-record V2 dataset with documented generator (`src/data/generate_v2.py`,
  `generator_config.json`), stratified 1,600/400 split, train/test separation.
- Central V2 configuration (`src/data/v2_config.py`): feature schema, categories, codes and limits,
  shared by backend, API and frontend (frontend JSON is generated, with parity tests).
- FastAPI service: `GET /`, `GET /health`, `POST /predict`, `POST /predict-batch`, `GET /docs`.
- Prediction output: probability, 0–100 score, predicted class, High/Medium/Low priority,
  exactly three model-grounded reasons with structured details, suggested next action.
- Strict validation: missing/blank/unsupported categories, out-of-range or non-whole numbers,
  invalid flags, extra fields (including `outcome`/`enquiry_id`), and malformed JSON return
  HTTP 422. Values are never clipped or guessed. Local-only CORS, no wildcard origin.
- React + TypeScript dashboard: overview cards, two charts, search/filters, score-sorted table,
  lead detail, and a ten-field new-enquiry form. All scores come from the backend API
  (one batch request for the 50 synthetic sample leads); the final-test set is never used there.
- Evaluation assets: benchmark, feature-engineering, tuning/calibration/threshold reports;
  final-test evaluation (scored once); 24-case synthetic check; 91 automated tests; CI on GitHub.

### Not implemented

- Validation on real-world enquiry/admissions data.
- Production deployment (no live URL; local demo only).
- Database storage, user login, or CRM integration.
- Retraining/monitoring loop with real outcomes (drift checks, scheduled retraining).
- Support for new categories (new course/source/location) without retraining.
- Stored Precision@k / Recall@k ranking-fraction results (see Section D).
- Browser end-to-end (Playwright-style) automated tests; frontend is covered by the production
  build/type check in CI and manual browser verification during development.

### Future improvements with real data

- Collect real historical enquiry data with outcomes; validate calibration and threshold on it;
  retrain with a fresh untouched test set reserved before any tuning.
- Add ranking-fraction reporting (Precision@10/20/30%, Recall@10/20/30%) on a fresh test set.
- Deploy with HTTPS and environment-based configuration; add database and counsellor login.
- Integrate with the institute CRM so priority and suggested action appear in daily workflow.
- Monitor score distribution and outcome rates over time; retrain only after enough new labelled
  data arrives, with a new versioned model and full re-validation.

## H. Conclusion

- **Predictive performance (synthetic final test, threshold 0.40):** accuracy 0.7575,
  precision 0.7082, recall 0.8505, F1 0.7728, ROC-AUC 0.8440, PR-AUC 0.8331, Brier 0.1614.
  In plain terms: the model ranks joiners above non-joiners well and flags about 85% of joiners,
  at the cost of also flagging some non-joiners (about 29% of flagged leads in the test).
  These figures describe synthetic data generated from documented assumptions. They are not a
  guarantee of real-world performance.
- **API reliability:** strong for a demo. 91 of 91 automated tests pass (and pass in CI);
  invalid input is rejected cleanly with HTTP 422; responses contain no stack traces or paths;
  batch and single predictions agree exactly.
- **Lead prioritisation usefulness:** the dashboard sorts enquiries by score and shows the top
  three model reasons and a next action, which matches how counsellors would use the output.
  The 24-case hand-written check (23/24 correct) supports that the behaviour is sensible on
  illustrative profiles, but it is not evidence of real-world accuracy.
- **Deployment readiness:** **not production-ready.** It is a well-tested local demonstration on
  synthetic data. There is no deployment, database, login, CRM link, or monitoring/retraining loop.
- **What to improve with real data:** first validate on real historical admissions data (including
  calibration and threshold fit for the actual institute), then add ranking-fraction reporting,
  deployment hardening, and a monitored retraining process with a fresh untouched test set.

### Source index (where every number in this report came from)

Published sources (in this repository; clickable):

| Claim | Published source |
|---|---|
| Final-test metrics and confusion matrix | [Final evaluation](eda/evaluation/final_evaluation.md) |
| Model type, C, calibration, threshold, hashes, recorded test metrics | `models/model_metadata.json`; verified by loading `models/v2_lead_scoring_model.joblib` |
| Benchmark (8 models) | [Model benchmark](model_comparison/model_benchmark.md) |
| Feature candidates and permutation importance | [Feature engineering experiment](feature_engineering/feature_engineering_experiment.md) |
| Tuning, calibration choice, threshold choice | [Tuning and calibration](tuning/tuning_and_calibration.md) |
| API/functional tests (91) | `tests/` (run: `PYTHONPATH=. uv run pytest tests -q` -> 91 passed) |
| 24-case check | [24-case evaluation](final_assignment_evaluation.md) |
| Cost per 100 requests | Section E above; code check of inference path |

Local-only evidence files (verified locally, **not published**; the values above are taken
from them and cross-checked against the published sources):

| Claim | Local-only file |
|---|---|
| Final-test result tables | `final_test_results.json`, `final_test_results.csv` |
| Class distribution and split sizes | `data/splits/split_metadata.json` (under the excluded `/data/` folder) |
| Development cross-validation and threshold table | `dev_state.json`, `cross_validation_results.csv`, `threshold_results.csv` |
| 24-case experiment originals | `experiments/final_assignment_evaluation/` (the `experiments/` folder is excluded from GitHub) |
| Cost note original | `experiments/final_assignment_evaluation/COST_PER_100_REQUESTS.md` (local only) |

Frozen-file integrity for this report: model SHA-256, full-dataset SHA-256 and train SHA-256 were
re-checked and match `split_metadata.json` / `model_metadata.json` exactly. No model, data,
preprocessing, prediction or API code was changed. The consumed final test and the locked holdout
were not opened.

## I. What Would Change with Real-World Data?

> **Explicit statement:** the current model has been evaluated on synthetic data only. Its reported
> metrics (precision 0.7082, recall 0.8505, accuracy 0.7575, ROC-AUC 0.8440, PR-AUC 0.8331,
> Brier 0.1614) are **not guaranteed to transfer** to real coaching-institute enquiries, and no
> real-world performance figure is claimed anywhere in this project. The points below describe
> what would need to change, and what would need to be re-measured, before any real use.

### 1. Different enquiry distributions

The synthetic generator fixes the mix of courses, sources, locations, budgets and interest levels,
and makes the classes almost balanced (48.45% joined). Real institutes will differ: joining rates
are often far lower than 48%, one source (for example Walk-in or Referral) may dominate, a course
may be seasonal, and locations may cluster around one centre. A lower real joining rate alone
changes precision mechanically: with the same recall, a smaller share of flagged leads will be
true joiners, so precision falls even if ranking quality (ROC-AUC) stays similar. Prevalence must
be measured on real data before any threshold is trusted.

### 2. Missing, inconsistent and incorrect counsellor-entered data

The demo API rejects invalid input, but real CRM entry is messier than the generator:

- Response time and follow-up counts may be logged late, in different units, or only when staff
  remember. `follow_up_count` in this project means follow-ups that received a student reply —
  real teams may record attempts instead, silently changing the feature's meaning.
- `student_interest_level` is the strongest feature and is a counsellor judgement. Different
  counsellors will use the Low/Medium/High/Very High scale differently, and judgements made under
  time pressure will be noisy. If interest is recorded after the student hints at joining, it can
  also leak the outcome and inflate apparent performance.
- Demo attendance and callback requests may be recorded inconsistently across branches.
  Blank, default or copy-pasted values would need explicit handling rules (reject, ask again, or
  flag as unknown) decided with counsellors — the current strict 422 behaviour is safe for a demo
  but would need a designed fallback for real operations.

### 3. Changed feature relationships and student behaviour

In the generator, interest, demo attendance, follow-up replies, response speed and budget fit
carry signal by construction, and course/location/batch barely matter. Real behaviour may differ.

- Fees, scholarships, competitor offers, family decisions, academic fit and seat availability --
  none of which are model features -- often decide joining in reality.
- A feature that is predictive in one institute (for example a strong Referral source) may be
  weak in another. Relationships can also reverse: fast responses may matter less if counsellors
  already reply quickly to everyone.
- Because the generator includes a latent engagement term that no visible feature fully captures,
  even perfect real measurements would leave irreducible uncertainty. Expect real ROC-AUC to be
  different (often lower) once outcomes depend on unrecorded factors.

### 4. How precision, recall and overall performance could change

- **Precision** will move with the real joining rate and with how well the flagged list matches
  real joiners. It should be re-measured, not assumed near 0.7082.
- **Recall** depends on whether real joiners show the same early signals (quick replies, demo
  attendance, callbacks). If real joiners decide slowly, recall at the same threshold falls.
- **ROC-AUC / PR-AUC** may fall if real outcomes are noisier or driven by unrecorded factors.
- **Brier score / calibration** will drift if the real joining rate differs from the synthetic
  48.45%; probabilities may need recalibration even if ranking stays good.
- **Threshold:** 0.40 was tuned for synthetic F1. With real data the cut-off must be re-chosen
  from development (historical) data only, trading precision against recall for the team's real
  calling capacity.

### 5. Retraining and recalibration on representative historical data

Real use would require a new modelling cycle, not reuse of this frozen artifact:

1. Collect historical enquiries with known outcomes, sampled representatively (all branches,
   seasons and sources), with features recorded exactly as they were known at counselling time.
2. Audit the data first: duplicates, missing values, inconsistent category spellings, impossible
   numbers, and any fields recorded after the admission decision (leakage).
3. Reserve a fresh untouched test set before any tuning; do all model, threshold and calibration
   choices on training/development data with cross-validation, as was done here.
4. Compare candidate models and preprocessing on that data; keep the simplest model that validates
   well. Add new categories (new courses/sources/locations) only with training data that contains
   them, then update the central supported-value lists.
5. Recalibrate probabilities on real outcomes (for example sigmoid calibration, as used here) and
   re-choose the threshold for the institute's staffing capacity.
6. Version the new model and metadata, keep this synthetic-data model clearly labelled as such,
   and never mix metrics across the two.

### 6. Class imbalance and data drift

- If real joining is rare (for example 10-20% rather than 48%), accuracy becomes misleading and
  precision/recall/PR-AUC matter more. Training may need class-weighting or threshold adjustment,
  evaluated on a test set with the real prevalence.
- Drift is normal: new courses, fee changes, admission seasons, marketing campaigns and staff
  changes all shift distributions and relationships. Monitoring should track input distributions,
  score distributions, flagged-list precision and missed-joiner recall against fresh outcomes,
  with retraining triggered by measured degradation -- not on a fixed schedule alone.

### 7. Privacy, consent and data governance

Real enquiries contain personal data about students (and often minors). Before any real use:

- Collect only the fields needed for scoring, with a clear lawful basis/consent and a stated
  purpose; tell students how enquiry data is used.
- Store data securely with access limited to counselling staff; define retention and deletion;
  do not commit real enquiry data to GitHub or share it outside the institute.
- Check applicable Indian requirements (for example the DPDP Act, 2023) and institute policy for
  student data, including guardian consent where relevant, data-subject rights, and breach handling.
- Keep predictions advisory: a low score must not automatically reject or deprioritise a student
  unfairly. Log overrides so counsellor judgement remains part of the process.

### 8. Validation with counsellors before operational use

- Run a shadow period first: score enquiries but let counsellors work as usual, then compare
  flagged vs unflagged outcomes with the team.
- Review disagreements case by case (false alarms and missed joiners) to find recording problems
  and missing context before trusting the score.
- Confirm the three reason texts and next actions match counsellor workflow and language; adjust
  the business rules (priority bands, actions) with the team -- these are policy choices, not
  model outputs.
- Train staff on what the score is and is not (an estimate from past patterns, not a promise),
  and give them a simple way to report bad scores or bad data.
- Only then switch to score-ordered worklists, keeping a same-day path for walk-ins and urgent
  enquiries regardless of score.
