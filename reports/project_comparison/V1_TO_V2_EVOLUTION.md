# V1 to V2 evolution

This report explains why the project moved from V1 to V2, what each version shows, and what the comparison can and cannot prove. V1 is preserved unchanged as a historical baseline under `experiments/v1_original_baseline/` (with its original data, generator, notebooks, model and reports). Its consumed holdout was never opened during the migration or this correction.

## V1: the original baseline

- Assignment: predict joining from five features available after first contact — `course`, `source`, `location`, `response_time_minutes`, `follow_up_count` — on 2,000 synthetic enquiries.
- Generator: a latent engagement factor drives response speed, reply behaviour and joining. Attempts are simulated internally; only replies are stored. The outcome is a Bernoulli draw from a logistic formula.
- Model: tuned Gradient Boosting with sigmoid calibration. Training cross-validation ROC-AUC 0.6690. One-time holdout ROC-AUC 0.6665, accuracy 0.6375.
- Findings: follow-up replies and fast response carry most of the visible signal. Course, source and location add little.
- Why V1 was limited: EXP-GEN-001 showed the visible-feature ceiling is about ROC-AUC 0.677 (accuracy about 63.6%) under the V1 generator assumptions. The rest is hidden engagement plus Bernoulli randomness. More data (EXP-DATA-001) added stability, not new signal. The five features simply do not contain enough information about the counsellor-stage behaviour that precedes joining.

## V2: the enriched design

- Why new features: at the counselling stage the institute already knows whether the student attended a demo, asked for a callback, what budget range they stated, how interested the counsellor judged them, and which batch they prefer. V2 adds exactly these five features, all recorded before the outcome.
- Dataset: the approved V2 generator (separate stages: characteristics → behaviour → counselling → outcome probability → Bernoulli outcome). Latent engagement is never a column. The **primary assignment dataset has exactly 2,000 records**. EXP-V2-001's 10,000-record dataset remains a separate larger-scale research experiment.
- Modelling (EXP-V2-001, preserved, 10,000 records): eight models benchmarked on development data; Logistic Regression won (out-of-fold ROC-AUC 0.8159 vs Gradient Boosting 0.8109). Tuning gain was negligible (C=0.01). Sigmoid calibration helped by a tiny amount there. Threshold 0.40 was chosen on development predictions. Final test (scored once): ROC-AUC 0.8084, accuracy 0.7185 at 0.40.
- Robustness (EXP-V2-002, preserved): even with much noisier interest recording, cross-validated ROC-AUC stayed near 0.81. Removing interest cost about 0.04 ROC-AUC; removing demo, callback or budget cost 0.003–0.010 each; removing all four counselling features fell back to about 0.70, the V1-feature level. Halving the budget effect cost only about 0.006 ROC-AUC.
- Sample size (EXP-V2-003, preserved): with 1,600 training records the model nearly matched 8,000 records. Training cross-validation showed a small cost of about 0.01 ROC-AUC; single 400-record tests were too noisy to measure it reliably.
- Primary pipeline (correction, 2,000 records): fresh data (seed 20270120), same ten features and protocol. Logistic Regression won again at this size (development ROC-AUC 0.8124 tuned; SVM 0.8019; Gradient Boosting 0.7947). The winner was verified by cross-validation at 2,000 records, not assumed from the 10,000-record run. Sigmoid calibration helped (Brier 0.1771 vs 0.1787 nested check). Threshold 0.40 from development data. Fresh final test (400 records) scored once: ROC-AUC 0.8440, PR-AUC 0.8331, accuracy 0.7575 at 0.40, Brier 0.1614. The earlier incorrect 10,000-record primary run is archived under `experiments/migration_archive/primary_10000_archive_20270110/`; its test was scored once and is not reused.

## Honest limitations of the comparison

- V1 and V2 use different synthetic generators. Their headline numbers are not a controlled head-to-head comparison on the same students.
- V2's improvement demonstrates the assumptions built into its generator — above all, that interest and other counselling signals are recorded honestly and carry real information. If real counsellor recording is noisy or biased, the gain will shrink (EXP-V2-002 bounds this risk).
- Neither version is validated on real institute data. Real-world performance requires training and testing on actual enquiry records with the same prediction point.
- Both generators keep hidden engagement and Bernoulli randomness, so a perfect score is impossible by design in both.
- At 2,000 records some course × source groups are small (16 of 42 under 30 records), so interaction features are risky.

## Where everything lives

- V1 baseline (unchanged): `experiments/v1_original_baseline/`
- EXP-V2-001/002/003 (unchanged; EXP-V2-001 is the 10,000-record research/scale experiment): `experiments/enhanced_lead_scoring_v2/`
- Primary V2 pipeline (exactly 2,000 records): `src/`, `data/`, `models/`, `reports/` at the repo root
- Migration and correction record: `experiments/migration_archive/`
