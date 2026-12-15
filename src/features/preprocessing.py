"""V2 preprocessing and candidate feature engineering.

The model uses exactly the ten approved V2 features. Candidate
derived features are added only by an explicit experiment. They are
made only from input columns. They never read the target.
Preprocessing is fitted inside each training fold.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

if __package__ in (None, ""):
    # Direct run: `python src/features/preprocessing.py`.
    # Add the project root so `src...` imports work.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data import v2_config as _cfg
from src.data.v2_config import DERIVED as _V2_DERIVED

# Public constants re-exported from the single authoritative schema
# in src/data/v2_config.py (backed by generator_config.json). They
# are the same list objects, never second copies.
BASE_FEATURES = _cfg.BASE_FEATURES
CAT_FEATURES = _cfg.CAT_FEATURES
ORD_FEATURES = _cfg.ORD_FEATURES
NUM_FEATURES = _cfg.NUM_FEATURES

COURSES = _V2_DERIVED["courses"]
SOURCES = _V2_DERIVED["sources"]
LOCATIONS = _V2_DERIVED["locations"]
BUDGET_RANGES = _V2_DERIVED["budget_ranges"]
PREFERRED_BATCHES = _V2_DERIVED["preferred_batches"]
INTEREST_ORDER = _V2_DERIVED["interest_order"]
INTEREST_CODES = _V2_DERIVED["interest_codes"]
BUDGET_CODES = _V2_DERIVED["budget_codes"]
CATEGORY_VALUES = _cfg.CATEGORY_VALUES
RESPONSE_TIME_MINUTES_MAX = _V2_DERIVED["response_time_minutes_max"]
FOLLOW_UP_COUNT_MAX = _V2_DERIVED["follow_up_count_max"]

CANDIDATE_DEFINITIONS = {
    "log_response_time": "log1p(response_time_minutes). It replaces raw response time and reduces the long right tail.",
    "response_speed_category": "Band of response time: <=15m, 16-60m, 61m-24h, >24h.",
    "followup_intensity": "Band of follow_up_count: 0, 1-2, 3+.",
    "budget_fit": "Number code for budget_range: " + ", ".join(f"{k}={v}" for k, v in BUDGET_CODES.items()) + ".",
    "engagement_score": "follow_up_count + 2*demo_attended + callback_requested + interest_code (" + ", ".join(f"{k}={v}" for k, v in INTEREST_CODES.items()) + ").",
    "course_source_interaction": "Combined category course|source.",
    "interest_demo_interaction": "Combined category student_interest_level|demo_attended.",
}


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """Add candidate columns. It has no fitted state."""

    def __init__(self, features=()):
        self.features = tuple(features)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        if "log_response_time" in self.features:
            df["log_response_time"] = np.log1p(df["response_time_minutes"].astype(float))
        if "response_speed_category" in self.features:
            rt = df["response_time_minutes"].astype(float)
            df["response_speed_category"] = np.select(
                [rt <= 15, rt <= 60, rt <= 1440],
                ["<=15m", "16-60m", "61m-24h"], default=">24h")
        if "followup_intensity" in self.features:
            f = df["follow_up_count"].astype(int)
            df["followup_intensity"] = np.select([f == 0, f <= 2], ["0", "1-2"], default="3+")
        if "budget_fit" in self.features:
            df["budget_fit"] = df["budget_range"].map(BUDGET_CODES).astype(float)
        if "engagement_score" in self.features:
            code = df["student_interest_level"].map(INTEREST_CODES).astype(float)
            df["engagement_score"] = (
                df["follow_up_count"].astype(float)
                + 2.0 * df["demo_attended"].astype(float)
                + df["callback_requested"].astype(float) + code)
        if "course_source_interaction" in self.features:
            df["course_source_interaction"] = df["course"].astype(str) + "|" + df["source"].astype(str)
        if "interest_demo_interaction" in self.features:
            df["interest_demo_interaction"] = (
                df["student_interest_level"].astype(str) + "|" + df["demo_attended"].astype(str))
        return df


def make_preprocessor(features=(), use_log_response=False, base_features=None):
    base = list(BASE_FEATURES if base_features is None else base_features)
    cats = [c for c in CAT_FEATURES if c in base]
    ords = [c for c in ORD_FEATURES if c in base]
    nums = [c for c in NUM_FEATURES if c in base]
    if use_log_response and "response_time_minutes" in nums:
        nums[nums.index("response_time_minutes")] = "log_response_time"
    eng_cat = [c for c in features if c in (
        "response_speed_category", "followup_intensity",
        "course_source_interaction", "interest_demo_interaction")]
    eng_num = [c for c in features if c in ("log_response_time", "budget_fit", "engagement_score")]
    # When use_log_response replaces the raw column, log_response_time is
    # already in nums. Do not add it a second time.
    transformers = []
    if cats or eng_cat:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cats + eng_cat))
    if ords:
        transformers.append(("ord", OrdinalEncoder(
            categories=[INTEREST_ORDER for _ in ords],
            handle_unknown="use_encoded_value", unknown_value=-1), ords))
    if nums or eng_num:
        transformers.append(("num", StandardScaler(), nums + eng_num))
    return ColumnTransformer(transformers, remainder="drop")


def build_pipeline(classifier, features=(), use_log_response=False, base_features=None):
    feats = tuple(features)
    if use_log_response and "log_response_time" not in feats:
        feats = feats + ("log_response_time",)
    steps = []
    if feats:
        steps.append(("fe", FeatureEngineeringTransformer(features=feats)))
    steps.append(("preprocessor", make_preprocessor(features, use_log_response, base_features)))
    steps.append(("classifier", classifier))
    return Pipeline(steps)
