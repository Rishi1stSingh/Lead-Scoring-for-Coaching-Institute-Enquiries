# Final evaluation — Primary V2 (2,000 records)

## Protocol

- Primary dataset: exactly 2,000 records, generator seed 20270120 (fresh, unused before this correction).
- Split: stratified, seed 42. Development: 1,600 records. Final test: 400 records.
- All model, feature, tuning, calibration and threshold choices used development cross-validation only.
- Final model: Logistic Regression (tuned, C=0.01), log response time replaces raw response time, sigmoid calibration, threshold 0.40. Trained on the 1,600 development records.
- Final test scored **once**, after the pipeline was frozen. No retuning used test results.

## Development out-of-fold (final config)

ROC-AUC 0.8124 · PR-AUC 0.8081 · Accuracy @0.50 0.7438 · Brier 0.1787 · Log loss 0.5363 (uncalibrated OOF; calibration chosen by nested check).

## Final test results (400 records, scored once)

| Threshold | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Brier | Log loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.40 (selected) | 0.8440 | 0.8331 | 0.7575 | 0.7082 | 0.8505 | 0.7728 | 0.1614 | 0.4926 |
| 0.50 | 0.8440 | 0.8331 | 0.7600 | 0.7402 | 0.7784 | 0.7588 | 0.1614 | 0.4926 |

Confusion matrix at 0.40: TN 138, FP 68, FN 29, TP 165. At 0.50: TN 153, FP 53, FN 43, TP 151. ROC-AUC and PR-AUC do not change with threshold. Brier and log loss describe probability quality and do not change with threshold.

## What this means for staff

At 0.40, about 85% of future joiners are flagged (recall 0.8505), so few joiners are missed. About 29% of flagged leads do not join (precision 0.7082). At 0.50, false alarms fall (53 vs 68) but missed joiners rise (43 vs 29).

## Error analysis

Subgroup errors on development out-of-fold predictions are in `error_subgroups_dev.csv`. Charts: `final_test_curves.png`, `final_test_calibration.png`, `final_test_confusion_matrix.png`. Test probabilities for audit: `final_test_probabilities.csv` (reporting only; not used for decisions).

## Note on the 400-record test

A 400-record test is noisy. Treat differences under about 0.02 ROC-AUC as weak evidence. The development cross-validation (1,600 records) is the main basis for model choice.
