# Initial Repository Audit (Phase 0)

Date: 2026-12-15. Method: file inventory with SHA-256 for all files except the V1 holdout. The V1 holdout file `data/holdout_untouched.csv` was **not opened, read, or hashed**. Only its recorded hash from prior verified reports is cited (`1263ffd6...fe4`). File size was taken from directory metadata only. Inventory saved as `experiments/migration_archive/cleanup_inventory_before.json` (353 files).

## 1. Current structure

```
data/            V1 enquiries.csv (2000), V1 holdout (400, consumed, not opened);
                 raw/v2_enquiries.csv (2000), processed/train.csv (1600), splits/final_test.csv (400)
src/             data (V1 generator + V2 generator + config), features (V2 preprocessing;
                 V1 symbols were replaced in the migration), models (train.py=V1-era broken,
                 train_v2.py=production), evaluation/eda.py, prediction/predictor.py (V2),
                 api/main.py (V2), utils/metrics.py
models/          v2_lead_scoring_model.joblib (production), lead_scoring_model.joblib (V1 copy),
                 model_metadata.json (V2)
notebooks/       01_eda.ipynb, model_experiments.ipynb (V1, load data/enquiries.csv)
tests/           27 V2 tests (predictor + API)
reports/         eda, feature_engineering, model_comparison, tuning, evaluation,
                 robustness, project_comparison, EXP-GEN-001, feature_audit_next_phase,
                 (cleanup created by this task)
experiments/     v1_original_baseline (25 files), enhanced_lead_scoring_v2 (EXP-V2-001/002/003),
                 datasize_experiment (EXP-DATA-001 data/outputs), migration_archive
                 (hashes, backups, reports, 10000 archive, cleanup scripts)
requirements.txt pyproject.toml uv.lock .gitignore README.md
```

## 2. Production entry points

- Data generation: `uv run python -m src.data.generate_v2` (seed 20270120; **overwrites production data — do not run in cleanup**).
- EDA: `uv run python -m src.evaluation.eda` (train split only).
- Training: `src/models/train_v2.py --stage dev|importance|train-final|final`. Production model must not be retrained/overwritten in cleanup.
- Prediction: `LeadScoringPredictor` in `src/prediction/predictor.py`.
- API: `uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000` (`/health`, `/predict`).

## 3. V2 data flow

`src/data/generator_config.json` + `generate_v2.py` -> `data/raw/v2_enquiries.csv` (2,000; features first, Bernoulli outcome last; latent engagement/attempts never saved) -> stratified split seed 42 -> `data/processed/train.csv` (1,600) + `data/splits/final_test.csv` (400) + `split_metadata.json`.

## 4. V2 training flow

`train_v2.py` stages: `dev` (feature experiment, 8-model benchmark, tuning, calibration nested check, threshold on out-of-fold) -> `importance` (permutation) -> `train-final` (fit on 1,600, save `models/v2_lead_scoring_model.joblib` + `model_metadata.json`) -> `final` (score test once).

## 5. V2 evaluation flow

Dev scores in `reports/evaluation/`, `reports/model_comparison/`, `reports/tuning/`. Final test scored once (results preserved in `reports/evaluation/final_evaluation.md`); **not re-run in cleanup**.

## 6. API flow

FastAPI `src/api/main.py` loads `LeadScoringPredictor` at startup, validates with Pydantic (422 on missing/invalid), returns probability, score, class, threshold, reasons, suggested action. Never requires `enquiry_id`/`outcome`.

## 7. V1 preservation

`experiments/v1_original_baseline/` exists (25 files): data copy, notebooks, src (V1 api/data/features/models/prediction), tests, models/lead_scoring_model.joblib, reports (incl. `final_holdout_evaluation.md`), README + README_ORIGINAL. The consumed holdout itself was deliberately **not** copied there; it remains only at `data/holdout_untouched.csv` at root. **Gap to record:** spec asks to preserve "Original holdout artifact" in that folder; copying it would require reading it, which is forbidden. Decision: do not copy; document instead. All V1 files here are compared by hash before/after cleanup.

## 8. Existing experiments

- EXP-V2-001 (10,000 records, 8,000/2,000) under `experiments/enhanced_lead_scoring_v2/` — labelled larger-scale research, not primary.
- EXP-V2-002 (robustness audit + generated sensitivity datasets), EXP-V2-003 (5 seeds x 2,000) — nested under `experiments/enhanced_lead_scoring_v2/experiments/`.
- EXP-GEN-001 report at root `reports/` and in V1 archive; EXP-LOG-001 documented in prior reports; EXP-DATA-001 under `experiments/datasize_experiment/`.
- Superseded 10,000-record primary (seed 20270110) archived at `experiments/migration_archive/primary_10000_archive_20270110/`.
- Full migration backup at `experiments/migration_archive/backup_before_migration/`.

## 9. Notebooks

- `notebooks/01_eda.ipynb` and `notebooks/model_experiments.ipynb`: **V1 notebooks** (load `data/enquiries.csv`, 5 features). Identical copies exist in `experiments/v1_original_baseline/notebooks/` and `experiments/migration_archive/backup_before_migration/notebooks/`. Keep root copies labelled V1; do not rename (preserve). New V2 notebooks 01/02/03 will be added by this cleanup as clearly new documents of existing work.
- No notebooks exist in `experiments/enhanced_lead_scoring_v2/notebooks/` (folder absent). EXP-V2 work lives in scripts + reports.

## 10. Duplicate / redundant artifacts

Exact-duplicate groups (same SHA-256) are intentional preservation copies, e.g. V1 files appear 3x (root V1-era copies, `v1_original_baseline`, `backup_before_migration`). Root retains V1-era leftovers that must not be deleted blindly: `src/data/config.py`, `generate_features.py`, `save_dataset.py`, `src/models/train.py`, `models/lead_scoring_model.joblib`, `data/enquiries.csv`, root V1 notebooks, `reports/EXP-GEN-001...`, `reports/feature_audit_next_phase.md`, and V1 tests were replaced by V2 tests (originals preserved in the V1 archive). These root copies are protected by the "do not delete data/models/reports/tests" rule; action: label/keep, do not delete.

## 11. Files potentially safe to remove

**None approved for deletion.** Only `__pycache__/*.pyc`, `.pytest_cache`, `.venv` are regenerable caches (excluded from audit; covered by `.gitignore`). Even cache removal is optional; no source/data/report/notebook/model file is proven redundant-without-purpose. The one broken file (`src/models/train.py`, see §13) is preserved and labelled, not deleted.

## 12. Files that must be preserved

Everything under `experiments/`, all datasets, all models, all notebooks, all reports, configs, tests. Plus root V1 artifacts listed in §10.

## 13. Broken imports / references

- **`src/models/train.py` is broken:** it imports `FEATURE_COLUMNS, create_preprocessor` from `src/features/preprocessing.py`, but the V2 preprocessing module exports `BASE_FEATURES, build_pipeline` (migration replaced the V1 module). Importing `train.py` fails. This is a V1-era leftover; the preserved original lives in `experiments/v1_original_baseline/src/models/train.py` with its matching V1 preprocessing. Action: keep file, add a header warning + fix nothing (fixing would diverge from preserved original). Training entry point is `train_v2.py`.
- `shap` is imported only by preserved research code (`experiments/enhanced_lead_scoring_v2/src/feature_importance.py`, V1 predictor copies). Production winner is Logistic Regression; production code does not import shap. Keep `shap` in requirements because preserved research imports it.
- `streamlit`: no file imports it (checked `*.py`, `*.ipynb`, `*.md`). Candidate for removal from requirements only; no code depends on it.
- `pyproject.toml` `[project.scripts]` entry points to a non-existent module `lead_scoring_for_coaching_institute_enquiries:main` — harmless scaffold leftover; note, do not rely on it. Not changed (avoid churn) unless safe.
- Jupyter tooling (`nbformat`/`nbconvert`) is not installed; new notebooks will be built as valid `.ipynb` JSON and executed cell-by-cell by a validation script instead of nbconvert.

## 14. Risks

- Root contains both V1 and V2 artifacts; a reader may run the wrong trainer/generator. Mitigation: README + audit labels, header warnings, no deletions.
- `generate_v2.py` overwrites production data silently. Mitigation: add overwrite guard/confirmation flag **without running it**.
- API `/health` currently returns `model_path` (internal path). Spec says do not expose internal paths. Mitigation: remove that field (response-compatible; tests do not assert it).
- Git repo root is the user home folder; this project is entirely untracked. No Git rollback exists for this project. Mitigation: verified file backup (Phase 1) + hashes.
- The 400-record final test must not be reloaded for new analysis; cleanup EDA/notebooks use train split only and recorded saved metrics only.

## Classification counts (353 files)

V2 research 240 · Production 29 · V1 preservation 25 · Uncertain-preserve 43 (mostly reports/eda charts and root artifacts) · Documentation 11 · Tests 3 · Notebook/research 2. Full per-file list: `experiments/migration_archive/cleanup_inventory_before.json`; manifest: `experiments/migration_archive/cleanup_preservation_manifest.json`.
