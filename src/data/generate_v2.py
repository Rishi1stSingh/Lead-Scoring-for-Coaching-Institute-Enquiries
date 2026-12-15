"""V2 data generator (primary pipeline).

SAFETY: main() overwrites the production dataset and splits. It now
refuses to overwrite existing output files unless --force-overwrite
is passed explicitly. Validation (exact row count, ten approved
features, unique ids) runs before any file is written. The current
primary dataset (seed 20270120) must not be regenerated casually.

This is a copy of the approved EXP-V2-001 generator with only the
file paths and the fresh-dataset seeds changed. Generation order is
unchanged: characteristics -> behaviour -> counselling -> outcome
probability -> Bernoulli outcome. Latent engagement and follow-up
attempts are never saved as columns.

Run from repo root:
    uv run python -m src.data.generate_v2 --force-overwrite
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    # Direct run: `python src/data/generate_v2.py`.
    # Add the project root so `src...` imports work.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data import v2_config as _vcfg
from src.data.v2_config import DERIVED as _V2_DERIVED

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT
CFG_PATH = ROOT / "src" / "data" / "generator_config.json"

# Fresh primary-pipeline seeds. The original EXP-V2-001 dataset used
# seeds 20261214 / 42 and is preserved under experiments/.
# Correction: the primary assignment dataset must be exactly 2,000
# records (1,600 train / 400 final test). The earlier 10,000-record
# primary run (seed 20270110) is archived under
# experiments/migration_archive/primary_10000_archive_20270110/.
FRESH_SEED = 20270120
PRIMARY_N_RECORDS = 2000
FRESH_SPLIT_SEED = 42

def load_config():
    return json.loads(CFG_PATH.read_text(encoding="utf-8"))

def generate_student_characteristics(rng, cfg):
    """Location, then course given location, then source given course. Returns dict of arrays."""
    n = cfg["n_records"]
    locations = rng.choice(cfg["locations"], size=n, p=cfg["location_weights"])
    courses = np.empty(n, dtype=object)
    for loc in cfg["locations"]:
        m = locations == loc
        dist = cfg["course_given_location"][loc]
        courses[m] = rng.choice(cfg["courses"], size=int(m.sum()), p=[dist[c] for c in cfg["courses"]])
    sources = np.empty(n, dtype=object)
    for co in cfg["courses"]:
        m = courses == co
        dist = cfg["source_given_course"][co]
        sources[m] = rng.choice(cfg["sources"], size=int(m.sum()), p=[dist[s] for s in cfg["sources"]])
    batches = rng.choice(_V2_DERIVED["preferred_batches"], size=n, p=cfg["counselling_features"]["preferred_batch"]["base_weights"])
    return {"location": locations, "course": courses, "source": sources, "preferred_batch": batches}

def generate_behaviour(rng, cfg, chars, engagement):
    """Response time (log-normal) and follow-up replies (Poisson attempts, Binomial replies)."""
    sources = chars["source"]
    rt = cfg["response_time"]; fu = cfg["follow_up"]
    mult = np.array([rt["source_median_multipliers"][s] for s in sources])
    median = rt["base_median_minutes"] * mult * np.exp(rt["engagement_effect_on_log_median"] * engagement)
    response = np.clip(np.rint(rng.lognormal(np.log(median), rt["sigma"])), 1, rt["clip_max_minutes"]).astype(int)
    att_mult = np.array([fu["attempt_source_multipliers"][s] for s in sources])
    attempts = np.minimum(rng.poisson(fu["attempt_base_mean"] * att_mult), fu["max_attempts"])
    base_p = np.array([fu["base_reply_probabilities"][s] for s in sources], dtype=float)
    logit = np.log(base_p / (1 - base_p)) + fu["engagement_effect_on_reply_logit"] * engagement
    reply_p = 1 / (1 + np.exp(-logit))
    follow = rng.binomial(attempts, reply_p)
    return {"response_time_minutes": response, "follow_up_count": follow.astype(int)}, attempts

def _prob_from_logit(x):
    return 1 / (1 + np.exp(-x))

def generate_counselling(rng, cfg, chars, behaviour, engagement):
    """Demo, callback, interest, budget. All recorded at counselling, before outcome."""
    n = cfg["n_records"]; cc = cfg["counselling_features"]
    src = chars["source"]
    d = cc["demo_attended"]
    demo_p = _prob_from_logit(d["baseline_logit"] + d["engagement_effect"] * engagement
                              + np.array([d["source_effects"][s] for s in src]))
    demo = (rng.random(n) < demo_p).astype(int)
    cb = cc["callback_requested"]
    cb_p = _prob_from_logit(cb["baseline_logit"] + cb["engagement_effect"] * engagement
                            + np.array([cb["source_effects"][s] for s in src]))
    callback = (rng.random(n) < cb_p).astype(int)
    # Interest: counsellor observes engagement cues + demo/callback behaviour, with noise.
    latent = 0.95 * engagement + 0.35 * demo + 0.25 * callback + rng.normal(0, 0.65, n)
    interests = _V2_DERIVED["interest_order"]
    interest = np.where(latent < cc["student_interest_level"]["cutpoints_on_latent"][0], interests[0],
                np.where(latent < cc["student_interest_level"]["cutpoints_on_latent"][1], interests[1],
                np.where(latent < 1.45, interests[2], interests[3])))
    # Budget vs course fee: affordability latent correlates with engagement but is distinct noise.
    aff = 0.55 * engagement + rng.normal(0, 1.0, n)
    q1, q2 = np.quantile(aff, [1/3, 2/3])
    aff_group = np.where(aff < q1, "low", np.where(aff < q2, "medium", "high"))
    weights = cc["budget_range"]["probability_weights_by_affordability"]
    cats = cc["budget_range"]["type"].split()[1].split("/")
    budget = np.empty(n, dtype=object)
    for g, w in weights.items():
        m = aff_group == g
        budget[m] = rng.choice(_V2_DERIVED["budget_ranges"], size=int(m.sum()), p=w)
    return {"demo_attended": demo, "callback_requested": callback,
            "student_interest_level": interest, "budget_range": budget}

def outcome_probability(cfg, chars, behaviour, counselling, engagement):
    """Logistic formula. Computed after all features; does not feed back into features."""
    om = cfg["outcome_model"]
    logit = (om["intercept"]
             + om["beta_response_per_log1p_hours"] * np.log1p(behaviour["response_time_minutes"] / 60.0)
             + om["beta_followup_per_reply"] * behaviour["follow_up_count"]
             + om["beta_demo"] * counselling["demo_attended"]
             + om["beta_callback"] * counselling["callback_requested"]
             + np.array([om["beta_interest"][v] for v in counselling["student_interest_level"]])
             + np.array([om["beta_budget"][v] for v in counselling["budget_range"]])
             + np.array([om["beta_source"][v] for v in chars["source"]])
             + np.array([om["beta_course"][v] for v in chars["course"]])
             + np.array([om["beta_location"][v] for v in chars["location"]])
             + om["engagement_effect"] * engagement)
    return _prob_from_logit(logit)

def sample_outcome(rng, p):
    return (rng.random(len(p)) < p).astype(int)

def generate_dataset(cfg):
    rng = np.random.default_rng(cfg["random_seed"])
    n = cfg["n_records"]
    engagement = rng.normal(0, 1, n)  # latent; never saved
    chars = generate_student_characteristics(rng, cfg)
    behaviour, attempts = generate_behaviour(rng, cfg, chars, engagement)
    counselling = generate_counselling(rng, cfg, chars, behaviour, engagement)
    p = outcome_probability(cfg, chars, behaviour, counselling, engagement)
    y = sample_outcome(rng, p)
    df = pd.DataFrame({
        "enquiry_id": np.arange(1, n + 1),
        "course": chars["course"], "source": chars["source"], "location": chars["location"],
        "response_time_minutes": behaviour["response_time_minutes"],
        "follow_up_count": behaviour["follow_up_count"],
        "demo_attended": counselling["demo_attended"],
        "callback_requested": counselling["callback_requested"],
        "budget_range": counselling["budget_range"],
        "student_interest_level": counselling["student_interest_level"],
        "preferred_batch": chars["preferred_batch"],
        "outcome": y,
    })
    return df

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_dataset(df, cfg):
    """Fail fast before writing anything. Never lets bad data reach disk."""
    approved = _vcfg.BASE_FEATURES
    assert len(df) == int(cfg["n_records"]), f"expected {cfg['n_records']} rows, got {len(df)}"
    assert [c for c in df.columns if c not in ("enquiry_id", "outcome")] == approved, "feature schema mismatch"
    assert df["enquiry_id"].is_unique, "enquiry_id must be unique"
    assert not df.isna().any().any(), "missing values found"
    assert set(df["outcome"].unique()) <= {0, 1}, "outcome must be 0/1"
    assert (df["response_time_minutes"] > 0).all(), "response_time_minutes must be > 0"
    assert df["follow_up_count"].between(_V2_DERIVED["follow_up_count_min"], _V2_DERIVED["follow_up_count_max"]).all(), "follow_up_count must be within the configured range"
    assert set(df["demo_attended"].unique()) <= {0, 1}, "demo_attended must be 0/1"
    assert set(df["callback_requested"].unique()) <= {0, 1}, "callback_requested must be 0/1"


def main():
    parser = argparse.ArgumentParser(description="Generate the primary V2 dataset (overwrites outputs only with --force-overwrite).")
    parser.add_argument("--force-overwrite", action="store_true",
                        help="required to overwrite existing production data files")
    args = parser.parse_args()
    outputs = [ROOT / "data" / "raw" / "v2_enquiries.csv",
               ROOT / "data" / "processed" / "train.csv",
               ROOT / "data" / "splits" / "final_test.csv"]
    existing = [str(p) for p in outputs if p.exists()]
    if existing and not args.force_overwrite:
        print("Refusing to overwrite existing dataset files:", existing, flush=True)
        print("Re-run with --force-overwrite only if regeneration is intentional.", flush=True)
        sys.exit(2)
    cfg = load_config()
    cfg = dict(cfg)
    cfg["random_seed"] = FRESH_SEED
    cfg["n_records"] = PRIMARY_N_RECORDS
    cfg["split_seed"] = FRESH_SPLIT_SEED
    df = generate_dataset(cfg)
    validate_dataset(df, cfg)
    raw_dir = ROOT / "data" / "raw"; raw_dir.mkdir(parents=True, exist_ok=True)
    split_dir = ROOT / "data" / "splits"; split_dir.mkdir(parents=True, exist_ok=True)
    full = raw_dir / "v2_enquiries.csv"; df.to_csv(full, index=False)
    train, test = train_test_split(df, test_size=0.20, random_state=cfg["split_seed"], stratify=df["outcome"])
    train = train.sort_values("enquiry_id"); test = test.sort_values("enquiry_id")
    proc_dir = ROOT / "data" / "processed"; proc_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(proc_dir / "train.csv", index=False)
    test.to_csv(split_dir / "final_test.csv", index=False)
    meta = {"n_records": int(cfg["n_records"]), "random_seed": cfg["random_seed"], "split_seed": cfg["split_seed"],
            "purpose": "Fresh primary V2 dataset (exactly 2,000 records) for the rebuilt pipeline. Independent of EXP-V2-001/002/003 data.",
            "columns": list(df.columns), "joined_rate_full": float(df["outcome"].mean()),
            "joined_rate_train": float(train["outcome"].mean()), "joined_rate_test": float(test["outcome"].mean()),
            "n_train": int(len(train)), "n_test": int(len(test)),
            "sha256": {"data/raw/v2_enquiries.csv": sha256_file(full), "data/processed/train.csv": sha256_file(proc_dir / "train.csv"),
                       "data/splits/final_test.csv": sha256_file(split_dir / "final_test.csv")},
            "note": "Latent engagement and follow-up attempts are not saved. Final test is evaluated once after the pipeline freeze."}
    (split_dir / "split_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta["sha256"]); print(f"rows full={len(df)} train={len(train)} test={len(test)}")
    print(f"joined full={meta['joined_rate_full']:.4f} train={meta['joined_rate_train']:.4f} test={meta['joined_rate_test']:.4f}")
    print(df.head(3).to_string(index=False))

if __name__ == "__main__":
    main()
