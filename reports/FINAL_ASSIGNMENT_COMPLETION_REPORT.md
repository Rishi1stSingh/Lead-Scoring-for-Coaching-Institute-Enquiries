# Final assignment completion report — 4ARKS AI-C

Date: 2026-12-15. Deadline context: Wednesday 16 December 2026, 11:59 PM IST.
This report separates three kinds of results. Never mix them:
(1) historical final-test results, (2) the new 24-case synthetic evaluation,
(3) API integration tests.

## 1. Original project status (before this work)

- Frozen V2 production model: Logistic Regression C=0.01, sigmoid calibration, threshold 0.40.
- Dataset: 2,000 synthetic records (seed 20270120), split 1,600 development / 400 final test (seed 42).
- Historical final-test results (scored once, consumed test): ROC-AUC 0.8440, PR-AUC 0.8331,
  accuracy 0.7575, precision 0.7082, recall 0.8505, Brier 0.1614, confusion TN 138, FP 68, FN 29, TP 165.
- Existing API: `/`, `/health`, `/predict` with the ten-feature schema, score already present,
  but reasons were simple value-based rules (not true model contributions) and returned 1–3 items.
- Existing tests: 27 passing (predictor + API).
- Cleanup manifest: 353 files, 213 protected. Git root is the home folder; the project is untracked.
- No React frontend existed. No small labelled evaluation set existed for the assignment requirement.

## 2. Gap audit

Missing or incomplete for the assignment:
1. Top three model-grounded reasons (existing reasons were rule guesses from raw values).
2. Exactly-three-reasons guarantee and structured reason details.
3. Stricter validation: extra fields (including `outcome`/`enquiry_id`) and absurd numbers were accepted.
4. Independent evaluation set of 20+ labelled synthetic cases.
5. Cost-per-100-requests documentation.
6. React + TypeScript dashboard (overview, table, filters, detail, new-enquiry form).
7. Interview-ready README sections and this completion report.

Already correct, left unchanged: model file, training pipeline, preprocessing, thresholds,
historical experiments (EXP-V2-001/002/003, EXP-GEN-001, EXP-LOG-001, EXP-DATA-001),
V1 baseline, archived 10,000-row experiment, existing notebooks and reports.

## 3. Changes implemented

### Backend (Phase 2)

- `src/prediction/predictor.py`: reasons now use true per-record contributions.
  For each calibrated logistic pipeline: transformed value × fitted coefficient, averaged
  across the five pipelines, grouped by original feature, ranked by absolute value.
  Top three are returned as plain-language strings plus `reason_details`
  (feature, label, value, direction, contribution, text). Fallback returns one neutral
  message with `explanation_available: false` if contributions cannot be computed.
  Score logic (`round(probability * 100)`) and next-action rules were kept; rules were documented.
- `src/api/main.py`: response adds `reason_details`, `priority` (High ≥ 0.60, Medium ≥ 0.40, else Low),
  `explanation_available`. Request model now forbids extra fields and caps
  `response_time_minutes` at 100000 and `follow_up_count` at 1000. Local-dev CORS for Vite origins.
  Health endpoint unchanged in shape (no path leak).
- Next-action business rules (not ML): ≥0.60 Call today; ≥0.40 Follow up this week;
  ≥0.25 Nurture with messages; <0.25 Low priority - nurture with messages.

### Evaluation and cost (Phase 3)

- `experiments/final_assignment_evaluation/manual_cases.py`: 24 hand-written synthetic cases
  (12 expected positive, 12 negative, including borderline profiles). Expected outcomes are
  illustrative judgements, never sent to the model.
- `run_evaluation.py`: scores the frozen model at threshold 0.40; writes
  `evaluation_results.csv`, `evaluation_metrics.json`, `EVALUATION_REPORT.md`.
- `export_sample_leads.py`: exports 50 dashboard sample leads (20 hand-written + 30 training rows).
- `COST_PER_100_REQUESTS.md`: external inference API cost ₹0 per 100 requests (local model, no paid API).

### Frontend (Phase 4)

New `frontend/` app: React + TypeScript + Vite + Tailwind + Axios + Recharts.

- `src/App.tsx`: header, API health pill, Dashboard / Add new enquiry tabs.
- Dashboard: four stat cards, priority pie chart, average-score-by-course bar chart,
  filters (search, course, source, priority, score range), table sorted by score descending,
  lead detail with probability, three reasons, next action and raw values.
- New-enquiry form: exactly the ten features, validation messages, loading/error/success states,
  result panel from the API. No prediction is calculated in the frontend.
- `frontend/README.md`: beginner file map and data-flow explanation for the interview.

### Documentation (Phase 6)

- `README.md`: appended final-assignment section (dashboard, score, explanations, rules,
  API reference, 24-case evaluation, cost, metric guide, setup, completed/not-completed,
  assumptions, walkthrough). Historical sections untouched.
- This report.

## 4. Files added or modified

Modified (2 production files + README):
- `src/prediction/predictor.py`
- `src/api/main.py`
- `README.md`

Added:
- `tests/test_final_assignment.py` (16 tests)
- `experiments/final_assignment_evaluation/` (`__init__.py`, `manual_cases.py`, `run_evaluation.py`,
  `export_sample_leads.py`, `evaluation_results.csv`, `evaluation_metrics.json`,
  `EVALUATION_REPORT.md`, `COST_PER_100_REQUESTS.md`)
- `frontend/` (package.json, vite/tsconfig/tailwind/postcss configs, index.html, .env.example,
  README.md, src/main.tsx, App.tsx, index.css, vite-env.d.ts, types/api.ts, services/api.ts,
  data/sampleLeads.ts, hooks/usePredictions.ts, components ×7, pages ×2)
- `reports/FINAL_ASSIGNMENT_COMPLETION_REPORT.md` (this file)
- `experiments/migration_archive/final_assignment_verify.py`, `final_assignment_verification.json`,
  `update_readme_final.py` (verification/documentation helpers)

Deleted: none. Moved: none.

## 5. API functionality completed

- `GET /health`: status, model_loaded, threshold 0.4, model_version. Verified live.
- `POST /predict`: probability, score 0–100, predicted_class, threshold, exactly three model
  reasons when available, `reason_details`, `priority`, `explanation_available`, `suggested_action`.
  Verified live with curl and through the dashboard form.
- Validation: missing/blank/negative/non-numeric/absurd/extra-field/malformed cases return 422
  with readable messages. No stack traces or filesystem paths in responses.

## 6. Frontend functionality completed

Verified live in the browser (backend 8000 + Vite 5173):
- Cards showed Total 50, High-priority 18, Average score 46, Historical joining rate 48% for the sample.
- Table sorted descending (#9001 score 94 first). Charts rendered.
- Detail for #9001: probability 93.8%, three Raises reasons, "Call today".
- New-enquiry submit returned score 71, probability 71.1%, three reasons, "Call today" from the API.
- Entering response time -5 showed "Response time cannot be negative." and did not call the API.
- Browser click automation on the tab/form buttons was unreliable in the test harness;
  the same flows were confirmed with direct DOM submit/click events plus network logs (all 200).

## 7. Evaluation results (new 24-case set only)

- Cases 24 (12 expected positive, 12 expected negative). Correct 23, incorrect 1.
- Accuracy 0.9583 · Precision 1.0000 · Recall 0.9167 · Threshold 0.40.
- Confusion matrix: TN 12, FP 0, FN 1, TP 11.
- This is a small hand-written synthetic check. It is not real-world validation and must not be
  quoted as production performance. Historical final-test metrics remain as in Section 1.

## 8. Test results

- Backend suite: 43 passed (27 original + 16 new), 1 upstream deprecation warning.
- Live API: health ok; valid predict returned score 85 with three reasons; invalid request returned 422.
- Frontend: `npm install` ok; `npm run build` succeeded (chunk-size warning only).
- Live integration: dashboard and form flows verified as in Section 6.

## 9. Cost estimate

External inference API cost per 100 requests: **₹0** (local scikit-learn model, no paid API, no LLM).
Excludes electricity, hosting and development time. See `COST_PER_100_REQUESTS.md`.

## 10. Known limitations

- Synthetic data only; real-world performance unknown.
- 24-case evaluation is illustrative; one case ≈ 4 accuracy points.
- Unknown new categories encode as all-zero (training behaviour); new courses need new training data.
- No deployment, no database, no login. Local demo only.
- Full browser-automation test suite was not added (manual browser verification was done instead).
- Project remains untracked under a home-folder Git root; no commit was made.

## 11. Protected-file integrity

`experiments/migration_archive/final_assignment_verification.json`:
213 protected files in the cleanup manifest; 212 opened and hashed (the V1 holdout was
deliberately NOT opened); 0 changed; 0 missing. The two edited production files
(predictor, API) were not in the protected set and are listed in Section 4.
The consumed final-test set was never opened, loaded or evaluated in this work.
No commits or pushes were made.

## 12. Remaining manual submission steps

1. Start both servers and do one full demo run-through (walkthrough in README).
2. Record the screen walkthrough if required by the assignment brief.
3. Review `frontend/README.md` so you can explain each file in the interview.
4. Decide on Git: initialise/commit this project folder separately if you want a clean repo
   (not done here; the current Git root is the home folder).
5. Submit before Wednesday 16 December 2026, 11:59 PM IST.
