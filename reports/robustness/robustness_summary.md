# Robustness summary (references preserved experiments)

This folder does not duplicate the completed audits. It points to them so the main project stays clean.

- EXP-V2-002 (`experiments/enhanced_lead_scoring_v2/experiments/EXP-V2-002/reports/EXP-V2-002_robustness_audit.md`): interest-noise sensitivity (ROC-AUC stays near 0.81 even when interest recording noise doubles), feature ablation (removing all four counselling features falls to about 0.70), and budget sensitivity. All scores from training cross-validation; no test-driven decisions.
- EXP-V2-003 (`experiments/enhanced_lead_scoring_v2/experiments/EXP-V2-003/reports/EXP-V2-003_sample_size_study.md`): 1,600 training records nearly match 8,000; single small tests are too noisy to measure the small training-size effect.

Main-project takeaway: the V2 gain depends on honest counselling-stage recording. If interest or demo are recorded late or carelessly in real use, expect performance to move toward the V1-feature level (about 0.69–0.70 ROC-AUC in these synthetic tests).
