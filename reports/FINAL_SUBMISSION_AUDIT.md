# Final submission audit — 4ARKS AI-C

Date: 2026-12-15. Deadline: Wednesday 16 December 2026, 11:59 PM IST.
Source of requirements: original assignment brief as provided by the candidate (text reproduced in the audit task). The confidential PDF itself was not published or committed by this audit.
Method: direct code/report inspection in this session + fresh safe test runs. Consumed datasets (`data/splits/final_test.csv`, V1 holdout) were **not** opened, loaded or rescored. No model retraining. No protected file modified. No commit/push.

Status key: **PASS** = verified in code/files this session. **PARTIAL** = done with a material caveat. **NOT VERIFIED** = not checked live / manual step remains. **FAIL** = verified missing/wrong.

## 1. Requirement checklist (from the brief)

### Mandatory

| # | Requirement | Status | Evidence |
|---|---|---|---|
| M1 | Synthetic dataset, exactly 2,000 enquiries, fields incl. course, source (Instagram/walk-in/referral…), response time, follow-ups, location, outcome joined/not | PASS | `data/raw/v2_enquiries.csv` = 2,001 lines incl. header (wc this session); `data/splits/split_metadata.json` n_records=2000, seeds 20270120/42, joined 48.45%; columns in metadata match brief fields + counselling extras. |
| M2 | Explain how dataset was generated | PASS | `src/data/generate_v2.py` (order: characteristics→behaviour→counselling→outcome prob→Bernoulli), `src/data/generator_config.json`, README dataset section, interview guide Ch.3. |
| M3 | Model scores each new enquiry 0–100 | PASS | `src/prediction/predictor.py`: `score = round(probability*100)`; `POST /predict` returns `score`. |
| M4 | Top 3 reasons for the score | PASS (with note) | `predictor.py` `_contributions()`/`_reasons_with_details()`: transformed value × coefficient, averaged over 5 calibrated pipelines, grouped by feature, top-3 by \|contribution\|. Note: fallback path returns 1 neutral message + `explanation_available:false` if structure unexpected — verified in code, not triggered in tests. |
| M5 | API endpoint: enquiry in → score, reasons, suggested next action | PASS | `src/api/main.py` `POST /predict` (`EnquiryRequest`→`PredictionResponse` incl. `suggested_action`), business rules in `predictor.py` `_suggested_action()`. |
| M6 | Suggested actions include call today / send fee details / follow up in 3 days (brief examples) | PARTIAL | Actual rules: ≥0.60 `Call today`; ≥0.40 `Follow up this week`; ≥0.25 `Nurture with messages`; <0.25 `Low priority - nurture with messages`. Intent matches (urgent/soon/nurture) but exact strings "send fee details" and "follow up in 3 days" are **not** used. Flagged, not silently changed (frozen-rule respect). See §6. |
| M7 | Evaluation set ≥20 test cases | PASS | 24 hand-written cases, `experiments/final_assignment_evaluation/manual_cases.py` (12 exp. positive / 12 negative). |
| M8 | Report accuracy (and precision/recall per Report section) | PASS | `EVALUATION_REPORT.md` + `evaluation_metrics.json`: accuracy 0.9583, precision 1.0000, recall 0.9167, TN12 FP0 FN1 TP11 @0.40 — clearly labelled small synthetic demo, not production performance. Historical V2 final-test precision/recall also reported in README/metadata (`0.7082 / 0.8505`). |
| M9 | Approximate cost per 100 requests | PASS | `COST_PER_100_REQUESTS.md`: ₹0 external inference API cost (local sklearn, no LLM/paid API); electricity/hosting/dev excluded explicitly. |
| M10 | Explain what would change with real data | PASS | README limitations/final-assignment sections; `FINAL_ASSIGNMENT_COMPLETION_REPORT.md` §10; guide Ch.15. |
| M11 | README: setup, model used, features done/not done, assumptions | PASS | `README.md` (incl. appended final-assignment section between markers; setup, score calc, explanation method, rules, API ref, eval, cost, metric guide, completed/not-completed, assumptions, walkthrough). |
| M12 | No real customer/personal data; mock data only | PASS | Synthetic generator only; no real-data files found in scope; dashboard labelled synthetic. |
| M13 | Never commit API keys/passwords; keep in .env + .env.example | PARTIAL | No secrets found (pattern scan this session, names only, clean). `.gitignore` ignores `.env`. `frontend/.env.example` exists. **No root `.env.example`** (backend needs none locally) — brief asks for one; see §6. No `.env` file present. |
| M14 | Assumptions written in README | PASS | README assumptions/limitations + prediction-point definition. |

### Optional (bonus)

| # | Item | Status | Evidence |
|---|---|---|---|
| O1 | Simple screen listing enquiries sorted by score | PASS | React dashboard: `frontend/src/pages/DashboardPage.tsx` default sort score descending; cards/charts/filters/table/detail/form. Build verified this session. Live browser re-verification this session: NOT VERIFIED (servers not restarted in this audit; prior live verification recorded in completion report). |

### Submission requirements (manual — cannot be verified from repo)

| # | Requirement | Status |
|---|---|---|
| S1 | Public GitHub repo link (or shared) | NOT VERIFIED — project is untracked under a home-folder Git root (`git status` → `?? ./` for this folder). Candidate must create/push a clean repo manually. No commit/push done here. |
| S2 | Live link or short demo if possible | NOT VERIFIED — no deployment claimed or verified. Local demo only. |
| S3 | 3–5 min screen-recording walkthrough (Loom/Drive, anyone-with-link) | NOT VERIFIED — manual step. Script provided (guide Ch.17 + README walkthrough). |
| S4 | Submit via Task Submission Form before 16 Dec 2026 11:59 PM IST; check links in incognito; task ID AI-C | NOT VERIFIED — manual step for candidate. |
| S5 | Confidentiality: do not share task publicly | PASS (this audit) — brief PDF not copied into repo; no public sharing done. |

### Quality expectations (rubric: Correct answers 10 / Quality 10 / Handles real life 10 / Explains choices 10 / Usefulness 10)

| Criterion | Assessment | Evidence |
|---|---|---|
| Works as asked (own eval set) | PASS on the 24-case demo set (23/24). Caveat: demo set is easy/hand-written; production truth remains the consumed synthetic final test (accuracy 0.7575). | `EVALUATION_REPORT.md`, `evaluation_metrics.json` (re-read this session). |
| Clean pipeline, sensible model | PASS | Frozen LR C=0.01 + sigmoid calibration, preprocessor inside pipeline (`preprocessing.py`), single predictor path, tests green. |
| Handles real life (bad output caught; cost known) | PASS | Strict validation (extra=forbid incl. outcome/id, ranges, 422s, generic 500s), health/503 model-missing handling, ₹0 cost note. Unknown-category all-zero behaviour documented. |
| Explains choices | PASS | README + completion report + new interview guide (17 chapters, 40 Q&A, script). |
| Usefulness | PASS (demo scope) | Dashboard + form + next-action rules usable locally; no DB/login/deployment (documented as not done). |

## 2. Verification table (Part 4 detail)

Result = this session's independent check unless noted as recorded evidence.

| Area | Check | Files | Method | Result |
|---|---|---|---|---|
| A Dataset | Exactly 2,000; split 1,600/400; seeds | `split_metadata.json`, `generate_v2.py` | Read metadata; `wc -l` raw=2001 lines, train=1601 lines (headers incl.). Final-test file **not** opened/counted by content. | PASS |
| A Dataset | No leakage by design | `generate_v2.py`, `predictor.py`, `main.py` | Code read: features before outcome; outcome/id rejected as inputs. | PASS |
| B Model | Artifact loads; frozen config | `predictor.py`, `model_metadata.json`, `train_v2.py` | Code read + 43 tests load/predict with artifact. Config: LR C=0.01, sigmoid, thr 0.40, log response. | PASS |
| B Model | Score conversion | `predictor.py` `predict_one()` | `round(p*100)`, clamp 0–1. | PASS |
| C Explanations | True contributions, top-3 | `predictor.py` `_contributions` | Code read; tests assert 3 reasons + ranking (suite green). | PASS |
| D Interest | Required counsellor input, labelled | `NewEnquiryForm.tsx`, `EnquiryRequest` | Label "Student Interest Level (Counsellor Assessment)" + helper text present; field required in schema; options Low/Medium/High/Very High. Not derived in backend. | PASS |
| E Demo | Trial class, not joining/payment | `generator_config.json` definition; frontend "Yes — attended" | Code/config read. | PASS |
| F API | Health/predict, validation, status codes | `main.py` | Code read + pytest API tests green this session. Live curl this session: NOT VERIFIED (no server restarted; prior live checks in completion report). | PASS (tests) / NOT VERIFIED (live) |
| G Next action | Rules vs brief examples | `predictor.py` `_suggested_action` | Code read. Wording differs from brief examples. Business rule labelled, not ML. | PARTIAL |
| H Eval 24 | ≥20 cases; metrics correct as recorded | `manual_cases.py`, `evaluation_metrics.json`, `EVALUATION_REPORT.md` | Files re-read; arithmetic consistent (23/24=0.9583; TP11 FN1 → recall 11/12=0.9167; FP0 → precision 1.0). Runner not re-executed in this audit (would re-score frozen model on demo cases only — safe, but not needed; recorded results verified). | PASS |
| I Cost | ₹0 external/100 | `COST_PER_100_REQUESTS.md`, `main.py` (no external calls) | Doc read; code has no LLM/HTTP inference calls. | PASS |
| J Frontend | Dashboard/form, no browser ML | `frontend/src/**` | Code read; `npm run build` PASS this session. Browser flows: prior verification only. | PASS (build) / NOT VERIFIED (live browser this session) |
| K Docs | README/frontend README/reports | `README.md`, `frontend/README.md`, completion report | Read this session. | PASS |
| L Testing | 43 backend tests; build | `tests/` | **Re-run this session:** `43 passed`. Frontend build **re-run: succeeded**. | PASS |

Historical metric sets (never mixed): V1 holdout ROC-AUC 0.6665 (`reports/final_holdout_evaluation.md`, historical report read; holdout file untouched) · V2 consumed final test (metadata/README recorded values only) · 24-case demo (above).

## 3. Tests and checks actually run in this audit (2026-12-15)

| Command | Result |
|---|---|
| `PYTHONPATH=. uv run pytest tests -q` | **43 passed**, 1 warning (upstream Starlette `httpx` deprecation in testclient import). |
| `npm run build --prefix frontend` | **Succeeded** (`tsc -b && vite build`); chunk-size >500 kB warning only. |
| `python -m experiments.migration_archive.final_assignment_verify` | **213 protected; 212 opened/hashed; 0 changed; 0 missing; holdout not opened** (`holdout_opened:false`). Exit 0. |
| Secrets pattern scan (names only, excl. .venv/node_modules/.git) | No matches. |
| `git status --short -- .` | `?? ./` — project untracked (Git root is home folder). No commit/push made. |
| Live API/browser in this session | NOT run (servers from earlier demo may still exist; not restarted/claimed here). Re-run before recording video. |

## 4. Protected-file and integrity verification

- Cleanup manifest: 353 files, 213 protected (`experiments/migration_archive/cleanup_preservation_manifest.json`, per completion report).
- This session: `final_assignment_verify` re-run → all 212 checkable protected files unchanged, 0 missing; V1 holdout deliberately excluded (`holdout_exists:true, holdout_opened:false`).
- Model artifact/metadata unchanged by this audit (read-only). Dataset regeneration/training/final-test scoring: none performed.

## 5. Security check

- No `.env` in repo root; `.gitignore` covers `.env`, caches, `.venv`. `frontend/.env.example` documents only `VITE_API_BASE_URL` (public local URL, no secret).
- No API keys found by pattern scan. API returns no stack traces/paths (code-read + tests).
- Demo binds 127.0.0.1; CORS local-dev only. No auth/DB (documented limitation, synthetic-only scope).

## 6. Remaining issues (read before submitting)

1. **PARTIAL M6 — next-action wording.** Brief examples: "call today, send fee details, follow up in 3 days". Implemented: `Call today / Follow up this week / Nurture with messages / Low priority - nurture with messages`. This audit did **not** change frozen production rules. If you want exact brief strings, that is a deliberate small change to `predictor.py` + tests + README — decide consciously; in interview explain mapping either way.
2. **PARTIAL M13 — root `.env.example` missing.** Backend needs no secrets locally; frontend example exists. Adding a root example (no-secrets note) is a safe manual fix if time permits.
3. **S1–S4 manual submission steps** (GitHub repo, demo/video links, form by 16 Dec 23:59 IST, incognito check) — NOT VERIFIED, candidate must do.
4. **Live re-verification before recording:** start API (8000) + frontend (5173), confirm health, one valid predict, one invalid (422), dashboard sorted table, form submit/defaults, interest helper text visible. Prior-session live results are recorded but stale for your recording.
5. **Chunk-size build warning** (>500 kB JS) — cosmetic; mention only if asked.
6. **`src/models/train.py` legacy import failure** noted in README (V1 leftover; use `train_v2.py`) — preserved history, not production path. Say so if asked.

## 7. Manual tasks checklist for the candidate

- [ ] Run pytest + frontend build (expect 43 passed / build ok).
- [ ] Start both servers; walk the demo once (README walkthrough steps 1–7).
- [ ] Record 3–5 min video (guide Ch.17 script); set link to anyone-with-link; test in incognito.
- [ ] Create clean public GitHub repo for this project folder **only** (current Git root is the home folder — do not push home). Ensure `.env` absent; brief PDF not included.
- [ ] Paste links into Task Submission Form, task ID **AI-C**, before **Wed 16 Dec 2026, 11:59 PM IST**. Submit once; "Updated submission" note if resubmitting.
- [ ] Study `interview_prep/PROJECT_WALKTHROUGH.md` Ch.16–17 aloud at least twice.

## 8. Deliverables of this audit

- `interview_prep/PROJECT_WALKTHROUGH.md` — 17-chapter beginner→interview guide (new).
- `reports/FINAL_SUBMISSION_AUDIT.md` — this report (new).
- No other files created/modified/deleted. Frontend `dist/` regenerated by the build check only.
