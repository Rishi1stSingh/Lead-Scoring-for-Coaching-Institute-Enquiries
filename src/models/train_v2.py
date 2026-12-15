"""Train, tune, calibrate and evaluate the primary V2 model.

Stages (run from repo root):
    uv run python -m src.models.train_v2 --stage dev
    uv run python -m src.models.train_v2 --stage importance
    uv run python -m src.models.train_v2 --stage train-final
    uv run python -m src.models.train_v2 --stage final

Dev, importance, tuning, calibration and threshold selection use the
development (train) split only. The final test split is scored once
in the final stage, after the pipeline is frozen. The threshold is
chosen on development out-of-fold predictions.
"""
from __future__ import annotations
import sys

import argparse, time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay)
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

if __package__ in (None, ""):
    # Direct run: add the project root so `src...` imports work.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.v2_config import BIN_COLS, CAT_COLS, NUM_COLS
from src.features.preprocessing import BASE_FEATURES, build_pipeline, CANDIDATE_DEFINITIONS

# Validation groups imported from the authoritative config.
# The frozen stage code below intentionally uses BASE_FEATURES
# only; these names are not used to redefine the schema here.
from src.utils.metrics import CV, metric_row, save_json, sha256_file, versions

ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
TEST_PATH = ROOT / "data" / "splits" / "final_test.csv"
MODEL_PATH = ROOT / "models" / "v2_lead_scoring_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"
STATE_PATH = ROOT / "reports" / "evaluation" / "dev_state.json"
RNG = 42


def load_train():
    return pd.read_csv(TRAIN_PATH)


def load_test():
    return pd.read_csv(TEST_PATH)


def oof_predict(model, X, y):
    return cross_val_predict(model, X, y, cv=CV, method="predict_proba")[:, 1]


def fmt(m):
    return (f"ROC {m['roc_auc']:.4f} | PR {m['pr_auc']:.4f} | Acc {m['accuracy']:.4f} | "
            f"F1 {m['f1']:.4f} | Brier {m['brier']:.4f} | LogL {m['log_loss']:.4f}")


def base_models():
    return {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=RNG),
        "Random Forest": RandomForestClassifier(random_state=RNG),
        "Extra Trees": ExtraTreesClassifier(random_state=RNG),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RNG),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=RNG),
        "SVM (RBF)": SVC(probability=True, random_state=RNG),
    }


def run_feature_experiment(df):
    y = df["outcome"].values
    configs = [
        ("A_original_v2_raw", (), False, None),
        ("A_original_v2_log_replace", (), True, None),
        ("B_log_plus_budget_fit", ("budget_fit",), True, None),
        ("B_log_plus_engagement_score", ("engagement_score",), True, None),
        ("B_log_plus_speed_band", ("response_speed_category",), True, None),
        ("B_log_plus_followup_band", ("followup_intensity",), True, None),
        ("B_log_plus_course_source", ("course_source_interaction",), True, None),
        ("B_log_plus_interest_demo", ("interest_demo_interaction",), True, None),
        ("B_log_plus_all_selected", ("budget_fit", "engagement_score", "interest_demo_interaction"), True, None),
        ("C_v1_features_only_raw", (), False, ["course", "source", "location", "response_time_minutes", "follow_up_count"]),
        ("C_reduced_no_batch_no_course", (), True, [c for c in BASE_FEATURES if c not in ("preferred_batch", "course")]),
        ("C_reduced_no_interest", (), True, [c for c in BASE_FEATURES if c != "student_interest_level"]),
    ]
    rows = []
    colmap = {c: c for c in BASE_FEATURES}
    for name, feats, use_log, base_feats in configs:
        cols = list(BASE_FEATURES if base_feats is None else base_feats)
        pipe = build_pipeline(LogisticRegression(max_iter=1000), features=feats,
                              use_log_response=use_log, base_features=base_feats)
        t0 = time.time()
        p = oof_predict(pipe, df[cols], y)
        m = metric_row(y, p, name=name, runtime=round(time.time() - t0, 2))
        rows.append(m)
        print(name, fmt(m))
    return pd.DataFrame(rows)


def run_benchmark(df):
    y = df["outcome"].values
    rows = []
    # per-fold scores for mean/SD
    fold_rows = []
    for name, clf in base_models().items():
        pipe = build_pipeline(clone(clf))
        t0 = time.time()
        p = oof_predict(pipe, df[BASE_FEATURES], y)
        dt = round(time.time() - t0, 2)
        m = metric_row(y, p, name=name, runtime=dt)
        rows.append(m)
        # per-fold ROC/accuracy for SD reporting
        for i, (tri, vai) in enumerate(CV.split(df[BASE_FEATURES], y)):
            fp = clone(pipe); fp.fit(df[BASE_FEATURES].iloc[tri], y[tri])
            pv = fp.predict_proba(df[BASE_FEATURES].iloc[vai])[:, 1]
            fm = metric_row(y[vai], pv, name=name)
            fm["fold"] = i + 1
            fold_rows.append(fm)
        print("BENCH", name, fmt(m), f"({dt}s)")
    return pd.DataFrame(rows), pd.DataFrame(fold_rows)


def tune_winner(df, winner_name, use_log):
    y = df["outcome"].values
    dists = {
        "Logistic Regression": (LogisticRegression(max_iter=1000),
                                {"classifier__C": [0.01, 0.1, 1.0, 10.0]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=RNG),
            {"classifier__n_estimators": [100, 160, 220, 300],
             "classifier__learning_rate": [0.03, 0.05, 0.08, 0.12],
             "classifier__max_depth": [2, 3, 4],
             "classifier__min_samples_leaf": [5, 12, 20, 40],
             "classifier__min_samples_split": [10, 18, 30],
             "classifier__subsample": [0.7, 0.85, 1.0],
             "classifier__max_features": ["sqrt", "log2", None]}),
        "HistGradientBoosting": (HistGradientBoostingClassifier(random_state=RNG),
            {"classifier__learning_rate": [0.03, 0.05, 0.08, 0.12],
             "classifier__max_iter": [150, 250, 400],
             "classifier__max_depth": [2, 3, None],
             "classifier__min_samples_leaf": [10, 20, 40],
             "classifier__l2_regularization": [0.0, 0.1, 1.0]}),
        "Random Forest": (RandomForestClassifier(random_state=RNG, n_jobs=-1),
            {"classifier__n_estimators": [200, 400], "classifier__max_depth": [None, 8, 12],
             "classifier__min_samples_leaf": [1, 2, 5], "classifier__max_features": ["sqrt", "log2"]}),
        "Extra Trees": (ExtraTreesClassifier(random_state=RNG, n_jobs=-1),
            {"classifier__n_estimators": [200, 400], "classifier__max_depth": [None, 8, 12],
             "classifier__min_samples_leaf": [1, 2, 5], "classifier__max_features": ["sqrt", "log2"]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=RNG),
            {"classifier__max_depth": [3, 5, 8, None], "classifier__min_samples_leaf": [5, 20, 50]}),
    }
    if winner_name not in dists:
        return None, None, None, None
    clf, dist = dists[winner_name]
    pipe = build_pipeline(clf, use_log_response=use_log)
    search = RandomizedSearchCV(pipe, dist, n_iter=24, cv=CV, scoring="roc_auc", random_state=RNG, n_jobs=-1)
    search.fit(df[BASE_FEATURES], y)
    best = search.best_params_
    res = pd.DataFrame(search.cv_results_)
    keep = [c for c in res.columns if c.startswith("rank") or c.startswith("mean_test") or c.startswith("std_test")
            or c == "param_index" or c.startswith("param_")]
    (ROOT / "reports" / "tuning").mkdir(parents=True, exist_ok=True)
    res[keep].to_csv(ROOT / "reports" / "tuning" / "tuning_results.csv", index=False)
    fresh = build_pipeline(clone(clf), use_log_response=use_log)
    fresh.set_params(**best)
    p_tuned = oof_predict(fresh, df[BASE_FEATURES], y)
    m_tuned = metric_row(y, p_tuned, name=f"{winner_name} tuned")
    print("TUNED", fmt(m_tuned), best)
    return best, m_tuned, dist, search


def calibration_compare(df, factory, y, p_base):
    from sklearn.model_selection import StratifiedKFold
    rows = [metric_row(y, p_base, name="Uncalibrated")]
    curves = {}
    outer = StratifiedKFold(3, shuffle=True, random_state=42)
    for method in ["sigmoid", "isotonic"]:
        p_cal = np.zeros(len(y))
        for tri, vai in outer.split(df[BASE_FEATURES], y):
            cal = CalibratedClassifierCV(factory(), method=method, cv=3)
            cal.fit(df[BASE_FEATURES].iloc[tri], y[tri])
            p_cal[vai] = cal.predict_proba(df[BASE_FEATURES].iloc[vai])[:, 1]
        m = metric_row(y, p_cal, name=f"Calibrated {method} (nested check)")
        rows.append(m); curves[method] = p_cal
        print("CAL", fmt(m))
    return pd.DataFrame(rows), curves


def threshold_table(y, p):
    rows = []
    from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
    for t in [0.30, 0.40, 0.50, 0.60, 0.70]:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append({"threshold": t, "precision": float(precision_score(y, pred, zero_division=0)),
                     "recall": float(recall_score(y, pred, zero_division=0)),
                     "f1": float(f1_score(y, pred, zero_division=0)),
                     "fp": int(fp), "fn": int(fn), "n_high_priority": int(pred.sum()),
                     "frac_high_priority": float(pred.mean())})
    return pd.DataFrame(rows)


def dev_stage():
    df = load_train(); y = df["outcome"].values
    print("=== Feature experiment (Logistic Regression, 5-fold OOF, train only) ===")
    fe = run_feature_experiment(df)
    (ROOT / "reports" / "feature_engineering").mkdir(parents=True, exist_ok=True)
    fe.to_csv(ROOT / "reports" / "feature_engineering" / "feature_experiment_results.csv", index=False)
    print("=== Benchmark (original V2 features, raw response) ===")
    bench, fold_df = run_benchmark(df)
    (ROOT / "reports" / "model_comparison").mkdir(parents=True, exist_ok=True)
    bench.to_csv(ROOT / "reports" / "model_comparison" / "benchmark_results.csv", index=False)
    fold_df.to_csv(ROOT / "reports" / "model_comparison" / "benchmark_folds.csv", index=False)
    # CV mean/SD summary
    summ = fold_df.groupby("model").agg(
        roc_mean=("roc_auc", "mean"), roc_std=("roc_auc", "std"),
        pr_mean=("pr_auc", "mean"), pr_std=("pr_auc", "std"),
        acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        brier_mean=("brier", "mean"), brier_std=("brier", "std"),
        logloss_mean=("log_loss", "mean"), logloss_std=("log_loss", "std")).reset_index()
    summ.to_csv(ROOT / "reports" / "model_comparison" / "benchmark_cv_summary.csv", index=False)
    ranked = bench[bench["model"] != "Dummy (most frequent)"].sort_values(["roc_auc", "pr_auc"], ascending=False)
    winner = str(ranked.iloc[0]["model"])
    print("Winner base:", winner)
    use_log_final = bool(fe[fe["model"] == "A_original_v2_log_replace"].iloc[0]["roc_auc"] >
                         fe[fe["model"] == "A_original_v2_raw"].iloc[0]["roc_auc"])
    print("Use log in final:", use_log_final)
    print("=== Tuning winner ===")
    best_params, m_tuned, dist, _search = tune_winner(df, winner, use_log_final)
    base_row = bench[bench["model"] == winner].iloc[0].to_dict()
    use_tuned = False
    if m_tuned is not None:
        use_tuned = (m_tuned["roc_auc"] >= base_row["roc_auc"] - 0.002 and
                     m_tuned["pr_auc"] >= base_row["pr_auc"] - 0.005)
    print("Use tuned:", use_tuned, "best:", best_params)

    def get_clf():
        c = clone(base_models()[winner])
        if use_tuned and best_params:
            c.set_params(**{k.replace("classifier__", ""): v for k, v in best_params.items()})
        return c

    factory = lambda: build_pipeline(get_clf(), use_log_response=use_log_final)
    p_dev = oof_predict(factory(), df[BASE_FEATURES], y)
    m_dev = metric_row(y, p_dev, name=winner + (" tuned" if use_tuned else " base"))
    print("DEV OOF final config:", fmt(m_dev))
    print("=== Calibration (nested check) ===")
    cal_df, cal_curves = calibration_compare(df, factory, y, p_dev)
    cal_df.to_csv(ROOT / "reports" / "tuning" / "calibration_results.csv", index=False)
    cal_rows = cal_df.set_index("model")
    best_cal = "Uncalibrated"
    if "Calibrated sigmoid (nested check)" in cal_rows.index:
        s = cal_rows.loc["Calibrated sigmoid (nested check)"]
        if s["brier"] < cal_rows.loc["Uncalibrated", "brier"] and s["log_loss"] < cal_rows.loc["Uncalibrated", "log_loss"]:
            best_cal = "sigmoid"
    if best_cal == "Uncalibrated" and "Calibrated isotonic (nested check)" in cal_rows.index:
        s = cal_rows.loc["Calibrated isotonic (nested check)"]
        if s["brier"] < cal_rows.loc["Uncalibrated", "brier"] and s["log_loss"] < cal_rows.loc["Uncalibrated", "log_loss"]:
            best_cal = "isotonic"
    print("Chosen calibration:", best_cal)
    p_for_thresh = cal_curves.get(best_cal, p_dev) if best_cal != "Uncalibrated" else p_dev
    thr = threshold_table(y, p_for_thresh)
    thr.to_csv(ROOT / "reports" / "evaluation" / "threshold_results.csv", index=False)
    print(thr.to_string(index=False))
    chosen_t = float(thr.sort_values("f1", ascending=False).iloc[0]["threshold"])
    # per-fold CV for final config
    fold_rows = []
    for i, (tri, vai) in enumerate(CV.split(df[BASE_FEATURES], y)):
        pipe = factory(); pipe.fit(df[BASE_FEATURES].iloc[tri], y[tri])
        pv = pipe.predict_proba(df[BASE_FEATURES].iloc[vai])[:, 1]
        fold_rows.append(metric_row(y[vai], pv, name=f"fold{i+1}"))
    pd.DataFrame(fold_rows).to_csv(ROOT / "reports" / "evaluation" / "cross_validation_results.csv", index=False)
    state = {"winner": winner, "use_tuned": bool(use_tuned), "best_params": best_params,
             "search_space": {k: [str(v) for v in vs] for k, vs in dist.items()} if dist else None,
             "use_log_response": bool(use_log_final), "calibration": best_cal,
             "threshold": chosen_t, "dev_oof": m_dev,
             "base_row": {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in base_row.items()},
             "tuned_row": m_tuned}
    save_json(state, STATE_PATH)
    np.save(ROOT / "reports" / "evaluation" / "dev_oof_probs.npy", p_dev)
    print("DEV DONE:", state["winner"], "tuned", use_tuned, "cal", best_cal, "thr", chosen_t)


def importance_stage():
    import json
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    df = load_train(); y = df["outcome"].values; X = df[BASE_FEATURES]
    clf = clone(base_models()[state["winner"]])
    if state.get("use_tuned") and state.get("best_params"):
        clf.set_params(**{k.replace("classifier__", ""): v for k, v in state["best_params"].items()})
    proto = build_pipeline(clf, use_log_response=state["use_log_response"])
    drops = {f: [] for f in BASE_FEATURES}; fold_scores = []
    from sklearn.metrics import roc_auc_score
    for tri, vai in CV.split(X, y):
        pipe = clone(proto); pipe.fit(X.iloc[tri], y[tri])
        base = roc_auc_score(y[vai], pipe.predict_proba(X.iloc[vai])[:, 1]); fold_scores.append(base)
        rng = np.random.default_rng(123)
        for f in BASE_FEATURES:
            imp = []
            for _rep in range(5):
                Xp = X.iloc[vai].copy()
                Xp[f] = rng.permutation(Xp[f].values)
                imp.append(base - roc_auc_score(y[vai], pipe.predict_proba(Xp)[:, 1]))
            drops[f].append(float(np.mean(imp)))
    rows = [{"feature": f, "mean_roc_drop": float(np.mean(v)), "std": float(np.std(v))} for f, v in drops.items()]
    res = pd.DataFrame(rows).sort_values("mean_roc_drop", ascending=False)
    out = ROOT / "reports" / "feature_engineering"; out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(res["feature"][::-1], res["mean_roc_drop"][::-1])
    ax.set_xlabel("Mean ROC-AUC drop when shuffled (5-fold CV, 5 repeats)")
    ax.set_title("Permutation importance (raw columns, dev data)")
    fig.tight_layout(); fig.savefig(out / "permutation_importance.png", dpi=140); plt.close(fig)
    print(res.to_string(index=False)); print("fold ROC", [round(s, 4) for s in fold_scores])
    shap_note = "SHAP is used only for tree models. This winner is not a tree model, so SHAP is not applicable."
    if state["winner"] in ("Gradient Boosting", "Random Forest", "Extra Trees", "HistGradientBoosting", "Decision Tree"):
        shap_note = "Tree winner: see shap_importance.csv if created."
    (out / "importance_notes.md").write_text(
        f"# Feature importance notes\n\nWinner: {state['winner']}\n\n{shap_note}\n\n"
        "Importance shows predictive reliance, not causality. Permutation importance shuffles one raw column at a time inside each CV fold.\n", encoding="utf-8")


def build_final_from_state(state):
    clf = clone(base_models()[state["winner"]])
    if state.get("use_tuned") and state.get("best_params"):
        clf.set_params(**{k.replace("classifier__", ""): v for k, v in state["best_params"].items()})
    pipe = build_pipeline(clf, use_log_response=state["use_log_response"])
    if state["calibration"] in ("sigmoid", "isotonic"):
        pipe = CalibratedClassifierCV(pipe, method=state["calibration"], cv=5)
    return pipe


def train_final():
    import json
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    df = load_train(); y = df["outcome"].values
    model = build_final_from_state(state)
    t0 = time.time(); model.fit(df[BASE_FEATURES], y); train_s = round(time.time() - t0, 2)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    split_meta = json.loads((ROOT / "data" / "splits" / "split_metadata.json").read_text(encoding="utf-8"))
    meta = {"model_type": str(state["winner"]) + (" (tuned)" if state["use_tuned"] else " (base)"),
            "feature_names": BASE_FEATURES, "feature_order": BASE_FEATURES,
            "use_log_response_time": state["use_log_response"],
            "preprocessing": "OneHot(course,source,location,budget_range,preferred_batch); Ordinal(student_interest_level); StandardScaler(numeric)",
            "hyperparameters": state.get("best_params") if state["use_tuned"] else {},
            "calibration": state["calibration"], "threshold": state["threshold"],
            "training_rows": int(len(df)), "training_dataset": "data/processed/train.csv",
            "training_dataset_sha256": sha256_file(TRAIN_PATH),
            "full_dataset_sha256": sha256_file(ROOT / "data" / "raw" / "v2_enquiries.csv"),
            "training_seed": 42, "generator_seed": split_meta.get("random_seed"), "split_seed": split_meta.get("split_seed"),
            "n_records_primary": split_meta.get("n_records"), "n_test_rows": split_meta.get("n_test"),
            "versions": versions(), "training_date": datetime.now(timezone.utc).date().isoformat(),
            "train_runtime_s": train_s,
            "note": "Primary V2 model. Features are the ten approved V2 inputs. No identifier or target input."}
    save_json(meta, META_PATH)
    print("Final model trained and saved. Runtime", train_s)


def final_stage():
    import json
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    model = joblib.load(MODEL_PATH)
    test = load_test()
    p = model.predict_proba(test[BASE_FEATURES])[:, 1]
    y = test["outcome"].values
    rows = []
    for t in [0.40, 0.50, float(state["threshold"])]:
        rows.append(metric_row(y, p, threshold=t, name=f"Final test @ {t}"))
    res = pd.DataFrame(rows)
    out = ROOT / "reports" / "evaluation"; out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "final_test_results.csv", index=False)
    save_json({"rows": rows, "threshold": state["threshold"], "dev_oof": state["dev_oof"]},
              out / "final_test_results.json")
    print(res.to_string(index=False))
    # curves (reporting only)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    RocCurveDisplay.from_predictions(y, p, ax=axes[0]); axes[0].set_title("ROC curve (final test)")
    PrecisionRecallDisplay.from_predictions(y, p, ax=axes[1]); axes[1].set_title("Precision-recall curve (final test)")
    fig.tight_layout(); fig.savefig(out / "final_test_curves.png", dpi=140); plt.close(fig)
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(mean_pred, frac_pos, marker="o"); ax.plot([0, 1], [0, 1], "--")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Fraction joined")
    ax.set_title("Final test calibration (reporting only)")
    fig.tight_layout(); fig.savefig(out / "final_test_calibration.png", dpi=140); plt.close(fig)
    pred = (p >= float(state["threshold"])).astype(int)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax)
    ax.set_title(f"Confusion matrix @ {state['threshold']}")
    fig.tight_layout(); fig.savefig(out / "final_test_confusion_matrix.png", dpi=140); plt.close(fig)
    # error analysis on dev OOF (not final test) for subgroup patterns
    p_dev = np.load(out / "dev_oof_probs.npy")
    train = load_train()
    pred_dev = (p_dev >= float(state["threshold"])).astype(int)
    erows = []
    from sklearn.metrics import accuracy_score, precision_score, recall_score
    for col in ["course", "source", "location", "student_interest_level", "budget_range"]:
        for val, sub in train.assign(pred=pred_dev, p=p_dev).groupby(col):
            erows.append({"feature": col, "group": str(val), "n": int(len(sub)),
                          "joined_rate": float(sub["outcome"].mean()),
                          "accuracy": float(accuracy_score(sub["outcome"], sub["pred"])),
                          "precision": float(precision_score(sub["outcome"], sub["pred"], zero_division=0)) if sub["pred"].sum() else 0.0,
                          "recall": float(recall_score(sub["outcome"], sub["pred"], zero_division=0)) if sub["outcome"].sum() else 0.0,
                          "mean_pred": float(sub["p"].mean()),
                          "fp": int(((sub["pred"] == 1) & (sub["outcome"] == 0)).sum()),
                          "fn": int(((sub["pred"] == 0) & (sub["outcome"] == 1)).sum())})
    pd.DataFrame(erows).to_csv(out / "error_subgroups_dev.csv", index=False)
    # save test probabilities for audit (inside evaluation, not used for decisions)
    pd.DataFrame({"enquiry_id": test["enquiry_id"].values, "outcome": y, "prob_joined": p}).to_csv(
        out / "final_test_probabilities.csv", index=False)
    print("Final stage done. Test evaluated once.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["dev", "importance", "train-final", "final"])
    a = ap.parse_args()
    if a.stage == "dev":
        dev_stage()
    elif a.stage == "importance":
        importance_stage()
    elif a.stage == "train-final":
        train_final()
    else:
        final_stage()
