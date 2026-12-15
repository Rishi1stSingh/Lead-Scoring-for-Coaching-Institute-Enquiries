"""EDA for the primary V2 development data (train split only).

Run from repo root:
    uv run python -m src.evaluation.eda
Writes charts to reports/eda/, a machine summary to
reports/eda/eda_summary.json, and a human report to
reports/eda/v2_eda_report.md (plus the legacy eda_summary.md).
The final test split is never opened here.
"""
from __future__ import annotations
import sys

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    # Direct run: add the project root so `src...` imports work.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.v2_config import DERIVED as _V2_DERIVED
from src.features.preprocessing import BASE_FEATURES, INTEREST_CODES, BUDGET_CODES

ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
EDA_DIR = ROOT / "reports" / "eda"


def bar_chart(labels, values, title, xlabel, path, ylabel="Joining rate"):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([str(x) for x in labels], values)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def dist_chart(values, title, xlabel, path, bins=40):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(values, bins=bins)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Count")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def cramers_v(a, b):
    ct = pd.crosstab(a, b).values.astype(float)
    n = ct.sum(); exp = np.outer(ct.sum(1), ct.sum(0)) / n
    chi2 = (((ct - exp) ** 2) / exp).sum()
    r, k = ct.shape
    return float(np.sqrt((chi2 / n) / min(k - 1, r - 1)))


def main():
    df = pd.read_csv(TRAIN_PATH)
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"n_rows": int(len(df)), "n_cols": int(df.shape[1]),
               "columns": list(df.columns),
               "dtypes": {c: str(df[c].dtype) for c in df.columns},
               "missing": {c: int(df[c].isna().sum()) for c in df.columns},
               "joined_rate": float(df["outcome"].mean()),
               "joined_n": int(df["outcome"].sum()),
               "dup_full_rows": int(df.duplicated().sum()),
               "dup_ids": int(df["enquiry_id"].duplicated().sum()),
               "id_unique": bool(df["enquiry_id"].is_unique),
               "unique_counts": {c: int(df[c].nunique()) for c in df.columns}}
    num = df[["response_time_minutes", "follow_up_count"]]
    summary["numeric_summary"] = num.describe().round(2).to_dict()
    summary["numeric_skew"] = {c: float(df[c].skew()) for c in num.columns}
    summary["log_response_skew"] = float(np.log1p(df["response_time_minutes"]).skew())
    summary["invalid"] = {"response_le0": int((df["response_time_minutes"] <= 0).sum()),
                          "response_gt_10080": int((df["response_time_minutes"] > _V2_DERIVED["response_time_minutes_max"]).sum()),
                          "follow_outside_0_8": int(((df["follow_up_count"] < _V2_DERIVED["follow_up_count_min"]) | (df["follow_up_count"] > _V2_DERIVED["follow_up_count_max"])).sum())}
    rates = {}
    for col in ["source", "course", "location", "student_interest_level", "budget_range",
                "demo_attended", "callback_requested", "preferred_batch", "follow_up_count"]:
        g = df.groupby(col)["outcome"].agg(["mean", "count"])
        rates[col] = {str(k): {"rate": round(float(v["mean"]), 4), "n": int(v["count"])} for k, v in g.iterrows()}
        bar_chart([str(x) for x in g.index], g["mean"].values, f"Joining rate by {col}", col,
                  EDA_DIR / f"join_rate_by_{col}.png")
    summary["join_rates"] = rates
    vc = df["outcome"].value_counts()
    bar_chart(["Not Joined (0)", "Joined (1)"], [vc.get(0, 0), vc.get(1, 0)], "Target distribution",
              "outcome", EDA_DIR / "target_distribution.png", ylabel="Count")
    dist_chart(df["response_time_minutes"], "Response time distribution", "Minutes", EDA_DIR / "response_time_dist.png")
    dist_chart(np.log1p(df["response_time_minutes"]), "Log response time distribution", "log1p(minutes)", EDA_DIR / "log_response_time_dist.png")
    dist_chart(df["follow_up_count"], "Follow-up count distribution", "Replies", EDA_DIR / "follow_up_dist.png", bins=9)
    for col in ["course", "source", "location", "budget_range", "student_interest_level"]:
        vc2 = df[col].value_counts()
        bar_chart(list(vc2.index), vc2.values, f"Frequency by {col}", col,
                  EDA_DIR / f"freq_by_{col}.png", ylabel="Count")
    enc = df.copy()
    enc["interest_code"] = df["student_interest_level"].map(INTEREST_CODES)
    enc["budget_code"] = df["budget_range"].map(BUDGET_CODES)
    enc["log_response_time"] = np.log1p(df["response_time_minutes"])
    numcols = ["response_time_minutes", "log_response_time", "follow_up_count", "demo_attended",
               "callback_requested", "interest_code", "budget_code", "outcome"]
    corr = enc[numcols].corr().round(3)
    summary["corr_with_outcome"] = {c: float(corr.loc[c, "outcome"]) for c in numcols if c != "outcome"}
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(numcols)), numcols, rotation=35, ha="left")
    ax.set_yticks(range(len(numcols)), numcols)
    for i in range(len(numcols)):
        for j in range(len(numcols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Correlation heatmap (numeric + encoded ordinal)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(EDA_DIR / "correlation_heatmap.png", dpi=140); plt.close(fig)
    summary["cramers_v"] = {"course-source": cramers_v(df["course"], df["source"]),
                            "course-location": cramers_v(df["course"], df["location"]),
                            "source-location": cramers_v(df["source"], df["location"]),
                            "interest-demo": cramers_v(df["student_interest_level"], df["demo_attended"]),
                            "interest-callback": cramers_v(df["student_interest_level"], df["callback_requested"]),
                            "demo-callback": cramers_v(df["demo_attended"], df["callback_requested"])}
    # Interaction sample sizes (flag tiny groups; no modelling decision here).
    combo = df.groupby(["course", "source"]).size().reset_index(name="n")
    summary["min_course_source_combo_n"] = int(combo["n"].min())
    summary["max_course_source_combo_n"] = int(combo["n"].max())
    summary["small_combos_under_30"] = int((combo["n"] < 30).sum())
    write_report(df, summary, enc, combo)
    (EDA_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Combination counts were added above (leak-safe: counts only, no fitting).
    write_report(df, summary, enc, combo)
    (EDA_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ROOT / "reports" / "evaluation" / "eda_summary.json").parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(summary, indent=2, default=str)[:6000])
    print(f"EDA done: {EDA_DIR}")


def _fmt_rate(rates, col, key):
    d = rates.get(col, {})
    return f"{d[key]['rate']:.2%} (n={d[key]['n']})" if key in d else "NA"


def write_report(df, summary, enc, combo):
    """Write reports/eda/v2_eda_report.md (train split only)."""
    rates = summary["join_rates"]
    lines = []
    lines.append("# V2 EDA Report - Punjab Skills Academy (synthetic data)")
    lines.append("")
    lines.append("**Data used:** development/training split only (1,600 records, `data/processed/train.csv`). "
                 "The 400-record final test was not opened for this analysis. Full primary dataset: 2,000 records, seed 20270120. "
                 "All associations below are in synthetic data. They are not causal effects.")
    lines.append("")
    lines.append("## 1. Dataset overview")
    lines.append(f"- Records in this EDA: {summary['n_rows']}. Columns: {summary['n_cols']} (10 approved features + `enquiry_id` + `outcome`).")
    lines.append(f"- Approved features (config): {', '.join(BASE_FEATURES)}.")
    lines.append(f"- Identifier: `enquiry_id` (unique: {summary['id_unique']}; duplicate ids: {summary['dup_ids']}). Duplicate full rows: {summary['dup_full_rows']}.")
    lines.append(f"- Missing values per column: {summary['missing']}.")
    lines.append(f"- Target: `outcome`. Joined: {summary['joined_n']} ({summary['joined_rate']:.2%}). Not joined: {summary['n_rows']-summary['joined_n']} ({1-summary['joined_rate']:.2%}).")
    lines.append(f"- Invalid checks: {summary['invalid']}.")
    lines.append("")
    lines.append("## 2. Numerical features")
    ns = summary["numeric_summary"]
    for c in ["response_time_minutes", "follow_up_count"]:
        s = ns[c]
        lines.append(f"- `{c}`: mean {s['mean']:.2f}, median {s['50%']:.2f}, std {s['std']:.2f}, min {s['min']:.0f}, max {s['max']:.0f}, "
                     f"Q1 {s['25%']:.2f}, Q3 {s['75%']:.2f}; skew {summary['numeric_skew'][c]:.2f}. "
                     f"(Log response skew: {summary['log_response_skew']:.2f}.) Charts: `response_time_dist.png`, `log_response_time_dist.png`, `follow_up_dist.png`.")
    lines.append("")
    lines.append("## 3. Categorical features")
    for c in ["course", "source", "location", "budget_range", "student_interest_level", "preferred_batch", "demo_attended", "callback_requested"]:
        vc = df[c].value_counts(dropna=False)
        parts = ", ".join(f"{k}={int(v)} ({v/len(df):.1%})" for k, v in vc.items())
        lines.append(f"- `{c}` ({df[c].nunique()} categories): {parts}.")
    lines.append("Charts: `freq_by_course.png`, `freq_by_source.png`, `freq_by_location.png`, `freq_by_budget_range.png`, `freq_by_student_interest_level.png`.")
    lines.append("")
    lines.append("## 4. Outcome relationships (training data only; synthetic associations, not causal)")
    lines.append(f"- Interest: " + ", ".join(f"{i} {_fmt_rate(rates,'student_interest_level',i)}" for i in _V2_DERIVED["interest_order"]) + ".")
    lines.append(f"- Demo attended=1: {_fmt_rate(rates,'demo_attended','1')}; demo=0: {_fmt_rate(rates,'demo_attended','0')}.")
    lines.append(f"- Callback=1: {_fmt_rate(rates,'callback_requested','1')}; callback=0: {_fmt_rate(rates,'callback_requested','0')}.")
    lines.append(f"- Budget: " + ", ".join(f"{b} {_fmt_rate(rates,'budget_range',b)}" for b in _V2_DERIVED["budget_ranges"]) + ".")
    for col in ["source", "course", "location", "preferred_batch"]:
        items = sorted(rates[col].items(), key=lambda kv: -kv[1]['rate'])
        lines.append(f"- {col}: " + ", ".join(f"{k} {v['rate']:.1%} (n={v['n']})" for k, v in items) + ".")
    by_fu = rates["follow_up_count"]
    lines.append("- Follow-up replies: " + ", ".join(f"{k} replies {v['rate']:.1%} (n={v['n']})" for k, v in sorted(by_fu.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 99)) + ". Small counts at high replies - read with care.")
    rt = pd.cut(df["response_time_minutes"], bins=[-1, 15, 60, 240, 1440, 10**9], labels=["<=15m", "16-60m", "61-240m", "4-24h", ">24h"])
    g = df.groupby(rt, observed=True)["outcome"].agg(["mean", "count"])
    lines.append("- Response-time groups: " + ", ".join(f"{i} {row['mean']:.1%} (n={int(row['count'])})" for i, row in g.iterrows()) + ".")
    lines.append("Charts: `target_distribution.png`, `join_rate_by_*.png`, `correlation_heatmap.png`.")
    lines.append("")
    lines.append("## 5. Correlations and category links")
    lines.append(f"- Correlation with outcome: {summary['corr_with_outcome']}.")
    lines.append(f"- Cramer's V: {summary['cramers_v']}.")
    lines.append("")
    lines.append("## 6. Small groups - explicit warning")
    lines.append(f"- Course x source combinations: min n={summary['min_course_source_combo_n']}, max n={summary['max_course_source_combo_n']}; "
                 f"{summary['small_combos_under_30']} of {len(combo)} combinations have n<30. Do not trust join rates from those cells. "
                 "Interaction features need training-only cross-validation proof.")
    lines.append("")
    lines.append("## 7. Leakage and data-quality audit")
    lines.append("- `enquiry_id` is an identifier only. It is not in the model feature list (`BASE_FEATURES` in `src/features/preprocessing.py`).")
    lines.append("- `outcome` is the target only. The generator creates all features first, then the outcome probability, then draws the outcome. No feature is computed from the outcome.")
    lines.append("- No target-derived feature exists in the production schema. Candidate derived features tested in experiments were rejected (see `reports/feature_engineering/`), except log response time, which replaces raw response time and uses only the response-time input.")
    lines.append("- Preprocessing is fitted inside the scikit-learn pipeline on training data only (each CV fold refits). No fitted transformation uses final-test information.")
    lines.append("- Train/test overlap: splits are disjoint by construction (stratified split of unique ids 1-2000; verified 0 overlapping ids in CORRECTION_REPORT). This EDA opens the train split only.")
    lines.append("- Prediction-time availability: all ten features are recorded at/before the counselling/demo decision point (see README). No post-decision field is used.")
    lines.append("- The consumed V1 holdout was not opened. The V2 final test was not opened for this EDA.")
    lines.append("")
    lines.append("## 8. Findings and limits")
    lines.append("- Strongest associations: student interest, demo attendance, follow-up replies, fast response, callback, budget.")
    lines.append("- Weak: course, location, preferred batch. Their full-sample differences are small.")
    lines.append("- Limits: synthetic generator assumptions drive these patterns. Real coefficients are unknown. Do not read associations as causes. Do not trust tiny-group rates.")
    (EDA_DIR / "v2_eda_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
