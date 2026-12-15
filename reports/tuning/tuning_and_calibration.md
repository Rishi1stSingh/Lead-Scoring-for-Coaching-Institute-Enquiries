# Tuning, calibration and threshold — Primary V2 (2,000 records)

All choices use the 1,600 development records only, with 5-fold cross-validation.

## Tuning

- Winner from the benchmark: Logistic Regression.
- Search: C in {0.01, 0.1, 1.0, 10.0}, scored by ROC-AUC. Best: **C=0.01**.
- Base (raw response): ROC-AUC 0.8044. Tuned with log response time: **ROC-AUC 0.8124, PR-AUC 0.8081**. Gain vs base: +0.0080 ROC-AUC. This is small but positive on both ROC-AUC and PR-AUC, so the tuned config is kept. The local tuning table is not published; the values are listed here.

## Calibration (nested check on development data)

| Method | ROC-AUC | Brier | Log loss |
|---|---:|---:|---:|
| Uncalibrated | 0.8124 | 0.1787 | 0.5363 |
| Sigmoid (nested check) | 0.8108 | 0.1771 | 0.5311 |
| Isotonic (nested check) | 0.8083 | 0.1783 | 0.5456 |

Sigmoid improves both Brier and log loss, so the final model uses **sigmoid calibration**. Isotonic does not improve log loss, so it is rejected. The local calibration table is not published; the values are listed here.

## Threshold (development out-of-fold predictions)

| Threshold | Precision | Recall | F1 | False alarms (FP) | Missed joiners (FN) |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.6273 | 0.8903 | 0.7360 | 410 | 85 |
| **0.40** | **0.6843** | **0.8026** | **0.7387** | **287** | **153** |
| 0.50 | 0.7442 | 0.7058 | 0.7245 | 188 | 228 |
| 0.60 | 0.7944 | 0.5884 | 0.6761 | 119 | 319 |
| 0.70 | 0.8372 | 0.4645 | 0.5975 | 70 | 415 |

Selected threshold: **0.40** (best F1 on development data). For staff: at 0.40 about 8 in 10 future joiners are flagged, and about 32% of flagged leads do not join. At 0.50 fewer false alarms, but more missed joiners (228 vs 153 missed on development data). The full local threshold table is not published; the values are listed here.
