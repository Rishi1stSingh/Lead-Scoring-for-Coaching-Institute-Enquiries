# Independent 24-case synthetic demonstration evaluation

> This is a small check on 24 hand-written synthetic cases. It is **not** the model's final-test
> result and it is **not** real-world validation. Do not quote its accuracy as model performance.
> The model's final-test result (400 synthetic records, scored once) is in
> [`reports/eda/evaluation/final_evaluation.md`](eda/evaluation/final_evaluation.md) and is
> summarised in [`reports/final_evaluation_report.md`](final_evaluation_report.md).

## What this is

- 24 synthetic enquiry cases were written by hand for this assignment.
- Expected outcomes: 12 expected to join, 12 expected not to join.
- Expected outcomes are illustrative judgements for each profile. They are not observed student outcomes.
- The expected outcome was never passed to the model.
- The frozen production model was used as saved (`models/v2_lead_scoring_model.joblib`).
  It was not retrained or tuned for this evaluation.
- Decision threshold: 0.40.
- This set is separate from the consumed 400-record final test. The final test was not opened or used.
- Run locally (original experiment files, not published on GitHub):

```bash
PYTHONPATH=. uv run python -m experiments.final_assignment_evaluation.run_evaluation
```

## Results

| Measure | Value |
|---|---:|
| Cases | 24 |
| Correct predictions | 23 |
| Incorrect predictions | 1 |
| Accuracy | 0.9583 |
| Precision | 1.0000 |
| Recall | 0.9167 |
| Confusion matrix | TN 12, FP 0, FN 1, TP 11 |

## How to read these numbers

- Accuracy: share of all 24 cases classified correctly at threshold 0.40.
- Precision: of the cases the model called Joined, the share whose expected outcome was Joined.
- Recall: of the cases expected to Join, the share the model found.
- With only 24 cases, one case changes accuracy by about 4 percentage points.
  Treat small differences as noise.
- The single error (case 17) is a hand-written "Joined" profile the model scored 37 / Not Joined
  (probability 0.3725, just below the 0.40 threshold). It shows the score is an estimate, not a rule.

## Case-by-case results (stored experiment output)

| Case | Expected | Predicted | Probability | Score | Correct |
|---:|---|---|---:|---:|:---:|
| 1 | Joined | Joined | 0.9383 | 94 | Yes |
| 2 | Joined | Joined | 0.8536 | 85 | Yes |
| 3 | Joined | Joined | 0.8821 | 88 | Yes |
| 4 | Joined | Joined | 0.9084 | 91 | Yes |
| 5 | Joined | Joined | 0.6845 | 68 | Yes |
| 6 | Joined | Joined | 0.7950 | 80 | Yes |
| 7 | Joined | Joined | 0.8657 | 87 | Yes |
| 8 | Joined | Joined | 0.5189 | 52 | Yes |
| 9 | Not Joined | Not Joined | 0.0287 | 3 | Yes |
| 10 | Not Joined | Not Joined | 0.0276 | 3 | Yes |
| 11 | Not Joined | Not Joined | 0.0389 | 4 | Yes |
| 12 | Not Joined | Not Joined | 0.0422 | 4 | Yes |
| 13 | Not Joined | Not Joined | 0.0902 | 9 | Yes |
| 14 | Not Joined | Not Joined | 0.0303 | 3 | Yes |
| 15 | Not Joined | Not Joined | 0.2068 | 21 | Yes |
| 16 | Not Joined | Not Joined | 0.1600 | 16 | Yes |
| 17 | Joined | Not Joined | 0.3725 | 37 | **No** |
| 18 | Not Joined | Not Joined | 0.2934 | 29 | Yes |
| 19 | Joined | Joined | 0.5173 | 52 | Yes |
| 20 | Not Joined | Not Joined | 0.1072 | 11 | Yes |
| 21 | Joined | Joined | 0.7316 | 73 | Yes |
| 22 | Not Joined | Not Joined | 0.0546 | 5 | Yes |
| 23 | Joined | Joined | 0.7077 | 71 | Yes |
| 24 | Not Joined | Not Joined | 0.0252 | 3 | Yes |

Source: the original experiment files are local only (the `experiments/` folder is excluded
from the public GitHub repo). This standalone copy is published so the repository is
self-contained; it is **not** the 400-record final-test result, which is in the
[Final evaluation report](final_evaluation_report.md).
