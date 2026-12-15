# Model benchmark — Primary V2 (2,000 records)

Method: eight models, same preprocessing, 5-fold cross-validation on the 1,600 development records only. Scores below are out-of-fold predictions. ROC-AUC is the main score. Full numbers: `benchmark_results.csv`, `benchmark_folds.csv`, `benchmark_cv_summary.csv`.

| Model | ROC-AUC | PR-AUC | Accuracy @0.50 | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8044 | 0.7984 | 0.7275 | 0.1803 | 0.5399 |
| SVM (RBF) | 0.8019 | 0.7884 | 0.7275 | 0.1813 | 0.5427 |
| Gradient Boosting | 0.7947 | 0.7881 | 0.7200 | 0.1852 | 0.5515 |
| Random Forest | 0.7903 | 0.7758 | 0.7281 | 0.1865 | 0.5668 |
| HistGradientBoosting | 0.7887 | 0.7853 | 0.7169 | 0.1958 | 0.5967 |
| Extra Trees | 0.7721 | 0.7551 | 0.7113 | 0.1958* | 0.5917 |
| Decision Tree | 0.6624 | 0.5931 | 0.6625 | 0.3375 | 6.9941 |
| Dummy (most frequent) | 0.5000 | 0.4844 | 0.5156 | 0.4844 | 10.0378 |

*See CSV for exact values.

## Finding

**Logistic Regression wins at 2,000 records as well** (ROC-AUC 0.8044 base; 0.8124 tuned with log response time). The winner was verified by cross-validation at this smaller size; it was not assumed from the 10,000-record run. SVM is close on ROC-AUC but worse on PR-AUC, Brier and log loss, and slower. Gradient Boosting is third.

This matches EXP-V2-003: with 1,600 training records, Logistic Regression nearly matches its 8,000-record performance. The small sample does not change the model ranking here.

Tuning is in `reports/tuning/tuning_and_calibration.md`.
