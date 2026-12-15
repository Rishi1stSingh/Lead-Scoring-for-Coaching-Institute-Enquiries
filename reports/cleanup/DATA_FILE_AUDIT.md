# Data File Audit

Method: CSV row counts and headers read for all CSVs **except** `data/holdout_untouched.csv`, which was not opened (row count 400 and recorded hash are cited from prior verified reports only). No dataset was modified.

| Path | Rows | Columns | Purpose / user | Action |
|---|---:|---|---|---|
| `data/enquiries.csv` | 2,000 | 7 (V1: id, course, source, location, response, follow-up, outcome) | Original V1 dataset. Used by V1 archive + root V1 notebooks. | **Preserve** (production-path V1 artifact; copy in v1_original_baseline) |
| `data/holdout_untouched.csv` | 400 (recorded; not opened) | V1 holdout schema (recorded) | Consumed V1 holdout. Never reopen. | **Preserve, never open** |
| `data/raw/v2_enquiries.csv` | 2,000 | 12 (id + 10 features + outcome) | Current primary V2 dataset, seed 20270120. | **Keep (production)** |
| `data/processed/train.csv` | 1,600 | 12 | V2 development split. EDA/training/notebooks. | **Keep (production)** |
| `data/splits/final_test.csv` | 400 | 12 | V2 final test, already scored once. Do not reload for analysis. | **Keep; do not reopen for new analysis** |
| `data/splits/split_metadata.json` | — | — | Split sizes/seeds/hashes. | Keep |
| `experiments/v1_original_baseline/data/enquiries.csv` | 2,000 | 7 | V1 preservation copy. | Preserve |
| `experiments/enhanced_lead_scoring_v2/data/v2_enquiries.csv` | 10,000 | 12 | EXP-V2-001 research dataset (not primary). | Preserve |
| `experiments/enhanced_lead_scoring_v2/data/train.csv` / `test.csv` | 8,000 / 2,000 | 12 | EXP-V2-001 split. | Preserve |
| `experiments/enhanced_lead_scoring_v2/experiments/EXP-V2-002/data/*.csv` (12 files) | 10,000/8,000/2,000 each set | 12 | Interest-noise + budget-weak sensitivity datasets. | Preserve |
| `experiments/enhanced_lead_scoring_v2/experiments/EXP-V2-003` data (per seed) | 2,000 / 1,600 / 400 per seed | 12 | Sample-size study datasets. | Preserve |
| `experiments/datasize_experiment/data/*.csv` (5 files) | 2,000–20,000 | 7 (V1 schema) | EXP-DATA-001 size study. | Preserve |
| `experiments/datasize_experiment/outputs/metrics*.csv` | 5 rows | — | EXP-DATA-001 results. | Preserve |
| `experiments/migration_archive/...` (backup + 10,000 archive CSVs) | various | 7 or 12 | Migration backups/archives. | Preserve (existing backups are never deleted) |
| `reports/**/*.csv`, `feature_experiment_results.csv`, benchmarks, tuning, calibration, thresholds, probabilities | small | — | Saved experiment outputs (not input datasets). | Preserve |

**Redundant?** No CSV is proven an exact duplicate with no independent purpose: apparent duplicates are preservation/backup/archive copies with distinct roles. **Deleted: none.** If a future cleanup wants to drop anything, it must first prove no script, notebook, or report references it.
