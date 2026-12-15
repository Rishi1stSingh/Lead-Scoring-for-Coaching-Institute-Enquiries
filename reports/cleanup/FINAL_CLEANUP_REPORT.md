# Final Cleanup Report — Preservation-First Cleanup (2026-12-15)

## 1. Initial repository condition

353 files audited (excluding `.venv`, caches). Production V2 used 2,000 records (seed 20270120; 1,600 train / 400 test), Logistic Regression C=0.01, sigmoid calibration, threshold 0.40. V1 preserved at `experiments/v1_original_baseline/`; EXP-V2-001/002/003 preserved; superseded 10,000-record primary archived. Git root is the user home folder; the project is untracked, so no Git rollback exists. Risks found: broken V1-era `src/models/train.py`, silent-overwrite generator, API health leaking a file path, unused `streamlit` dependency, placeholder `[project.scripts]` breaking `uv` rebuilds. Full detail: `INITIAL_REPOSITORY_AUDIT.md`.

## 2. Final repository structure

Unchanged top-level layout (no moves). Added: `reports/cleanup/` (audit, data audit, this report, changelog), `reports/eda/v2_eda_report.md`, three new V2 notebooks in `notebooks/`, verified backup `experiments/migration_archive/cleanup_backup_before_20261215/`, manifest and verification JSONs. Current structure was kept because it already separates production, experiments, data, reports and tests; moving files would break notebook and script paths for no gain.

## 3. Files moved

**None.** Every path stayed in place. This is deliberate: references (notebooks, reports, experiment scripts) point at current locations.

## 4. Files deleted

**None** (source, data, models, reports, notebooks, configs, tests). The only removal was the incomplete first backup folder created by this task itself (it copied into itself and grew to 2.2 GB); it was replaced by a correct, verified backup. No project file was deleted. Caches (`.venv`, `__pycache__`, `.pytest_cache`) were left in place and are git-ignored.

## 5. Files retained

All 353 audited files, including questionable root V1 leftovers (`src/models/train.py`, V1 generator files, `models/lead_scoring_model.joblib`, `data/enquiries.csv`, root V1 notebooks). Reason: the specification forbids deleting data, models, reports, tests or backups, and forbids guessing. They are now labelled in README/audit instead of removed.

## 6. Reason for every deletion

No project deletion occurred (see §4 for the one self-created backup retry).

## 7–11. Preservation verification

Verified by SHA-256 before/after (`cleanup_preservation_manifest.json` -> `cleanup_verification.json`, 213 protected files): **all protected files unchanged**, 0 missing. Covered: V1 baseline folder, EXP-V2-001/002/003, EXP-GEN-001/LOG-001/DATA-001 artifacts, 10,000-record archive, datasets, models, notebooks, reports. The V1 holdout was **never opened** (recorded hash only). The V2 final test was **not re-evaluated**; saved metrics were quoted only.

## 12. Notebook preservation and organisation

Preserved: `notebooks/01_eda.ipynb`, `notebooks/model_experiments.ipynb` (V1; also copied in the V1 archive) — untouched. Created (labelled as new documentation, not originals): `01_exploratory_data_analysis.ipynb` (train split only), `02_feature_engineering.ipynb` (every candidate with formula, availability, leak risk and saved result; `is_referred`/`is_social_media_lead` recorded as not evaluated in the primary V2 experiment — no result invented), `03_model_experiments.ipynb` (saved benchmark/tuning/calibration/threshold/importance + recorded test metrics, clearly labelled). All code cells executed successfully in validation; notebooks carry no saved outputs, so none are stale.

## 13. Pipeline improvements (behaviour-preserving)

- `src/data/generate_v2.py`: refuses to overwrite existing production files without `--force-overwrite`; validates exact row count, ten approved features, unique IDs, ranges before writing. Generator logic, seed and paths unchanged. **Not run with force.**
- `src/api/main.py`: `/health` no longer returns the internal `model_path`; returns `model_version` instead. Endpoints, validation and responses otherwise unchanged.
- `src/models/train.py`: header warning added (file kept, not fixed by guessing). Production trainer `train_v2.py` untouched. **No retraining; accepted model artifact untouched (hash verified).**
- Preprocessing/predictor: inspected, already correct (single pipeline, no id/target in features, fit inside folds). No change needed.

## 14. EDA improvements

`src/evaluation/eda.py` now also writes `reports/eda/v2_eda_report.md` (overview, numeric stats, category counts, train-only join rates, response-time groups, correlations, Cramer's V, small-group warning, leakage audit). Reran on train split only (exit 0). Legacy `eda_summary.md/json` and charts regenerated identically in content.

## 15. Documentation changes

README: added problem statement, Mermaid architecture, methodology, feature-importance section, calibration-context fix (Brier 0.1771 = nested check; test Brier 0.1614), generator overwrite warning, notebook/structure updates, stronger limits (synthetic, unknown real performance, ROC-AUC ≠ accuracy, needs real validation). `models/model_metadata.json`: added model/dataset version, test split size, recorded final-test metrics with source, calibration note. Model file itself untouched.

## 16. Requirements changes

Removed `streamlit` from `requirements.txt` and `pyproject.toml` (no file imports it). Kept `shap` (preserved research imports it). Fixed `pyproject.toml`: removed broken placeholder `[project.scripts]`, set `[tool.uv] package=false`, real description. This was required: after the streamlit edit, `uv run` tried to build the placeholder package and failed; tests pass after the fix. Python ≥3.13 documented. `.gitignore` updated (caches, venv, `.env`, logs only; no project content ignored). No commit/push performed.

## 17. Tests executed and results

- `uv run python -m pytest tests -q` → **27 passed** (1 unrelated Starlette deprecation warning). Log: `experiments/migration_archive/log_pytest_cleanup.txt`.
- Notebook validation (`run_notebook_cells.py`) → **all code cells in the 3 new notebooks OK**. V1 notebooks: valid JSON, no empty code cells, data path exists (not executed; preserved as-is).
- Generator guard: plain run exits 2 and refuses overwrite (verified). EDA rerun exit 0.

## 18. API verification

Live server on 127.0.0.1:8015: `/health` ok (threshold 0.4, model_version present, no path), valid `/predict` → probability 0.8721 (same as before cleanup — model unchanged), missing field → HTTP 422. Server stopped.

## 19. Model artifact verification

`models/v2_lead_scoring_model.joblib` hash unchanged (in protected set; `all_protected_unchanged: true`). Metadata still: Logistic Regression tuned C=0.01, sigmoid, threshold 0.4, 10 features, seed 20270120.

## 20. Remaining issues

- Root still holds labelled V1 leftovers (incl. broken `train.py`) by preservation policy. A future approved task could move them into the V1 archive and update references.
- V1 holdout itself is not inside `v1_original_baseline/` (copying would require opening it — forbidden). Documented in audit/README.
- `uv.lock` changed after the pyproject fix (dependency resolution without streamlit). Expected; see changelog.
- New notebooks have no saved cell outputs (by design, to avoid stale outputs); code was executed in validation with logs kept.

## 21. Actions deliberately not performed

No dataset regeneration. No retraining or model replacement. No final-test re-evaluation. No V1 holdout access. No file moves. No deletions. No feature changes. No commits/pushes. No fresh-environment install test (existing `uv` environment used; `uv run` verified after the pyproject fix).
