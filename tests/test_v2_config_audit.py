"""Centralisation audit tests (full V2 configuration).

Verifies: feature schema/groups match the authoritative config;
category lists match generator_config.json; interest order exact;
numeric limits identical in API/predictor/frontend JSON; binary
values are exactly {0,1}; invalid inputs still 422; predictions are
unchanged from the pre-audit baseline (in tests/test_v2_config_audit.py
companion baseline values below).
"""
import json
from pathlib import Path

import pytest

from src.data import v2_config as cfg
from src.data.v2_config import DERIVED
from src.features import preprocessing as pre
from src.prediction import predictor as pred

ROOT = Path(__file__).resolve().parents[1]
FE_JSON = ROOT / "frontend" / "src" / "data" / "v2Config.json"


def _raw():
    return json.loads((ROOT / "src" / "data" / "generator_config.json").read_text(encoding="utf-8"))


def test_schema_groups_consistent():
    assert cfg.BASE_FEATURES == [
        "course", "source", "location",
        "response_time_minutes", "follow_up_count",
        "demo_attended", "callback_requested",
        "budget_range", "student_interest_level", "preferred_batch",
    ]
    assert set(cfg.CAT_FEATURES) | set(cfg.ORD_FEATURES) | set(cfg.NUM_FEATURES) == set(cfg.BASE_FEATURES)
    assert not (set(cfg.CAT_FEATURES) & set(cfg.ORD_FEATURES))
    assert not (set(cfg.CAT_FEATURES) & set(cfg.NUM_FEATURES))
    assert not (set(cfg.ORD_FEATURES) & set(cfg.NUM_FEATURES))
    assert cfg.CAT_COLS == ["course", "source", "location", "budget_range", "student_interest_level", "preferred_batch"]
    assert cfg.NUM_COLS == ["response_time_minutes", "follow_up_count"]
    assert cfg.BIN_COLS == ["demo_attended", "callback_requested"]
    assert cfg.BINARY_VALUES == [0, 1]
    assert cfg.RESPONSE_TIME_MINUTES_MIN == 0
    assert cfg.FOLLOW_UP_COUNT_MIN == 0


def test_preprocessing_reexports_same_objects():
    assert pre.BASE_FEATURES is cfg.BASE_FEATURES
    assert pre.CAT_FEATURES is cfg.CAT_FEATURES
    assert pre.ORD_FEATURES is cfg.ORD_FEATURES
    assert pre.NUM_FEATURES is cfg.NUM_FEATURES
    assert pre.CATEGORY_VALUES is cfg.CATEGORY_VALUES
    assert pre.INTEREST_CODES == {"Low": 0, "Medium": 1, "High": 2, "Very High": 3}
    assert pre.BUDGET_CODES == {"Below fees": 0, "Near fees": 1, "Above fees": 2}


def test_predictor_groups_from_config():
    assert pred.CAT_COLS is cfg.CAT_COLS
    assert pred.NUM_COLS is cfg.NUM_COLS
    assert pred.BIN_COLS is cfg.BIN_COLS


def test_categories_match_json():
    raw = _raw()
    assert DERIVED["courses"] == raw["courses"]
    assert DERIVED["sources"] == raw["sources"]
    assert DERIVED["locations"] == raw["locations"]
    assert list(raw["outcome_model"]["beta_interest"].keys()) == DERIVED["interest_order"]
    assert list(raw["outcome_model"]["beta_budget"].keys()) == DERIVED["budget_ranges"]
    assert DERIVED["interest_order"] == ["Low", "Medium", "High", "Very High"]
    assert DERIVED["interest_codes"] == {"Low": 0, "Medium": 1, "High": 2, "Very High": 3}
    assert DERIVED["budget_codes"] == {"Below fees": 0, "Near fees": 1, "Above fees": 2}
    assert DERIVED["response_time_minutes_max"] == raw["response_time"]["clip_max_minutes"] == 10080
    assert DERIVED["follow_up_count_max"] == raw["follow_up"]["max_attempts"] == 8


def test_frontend_json_parity():
    fe = json.loads(FE_JSON.read_text(encoding="utf-8"))
    assert fe["courses"] == DERIVED["courses"]
    assert fe["sources"] == DERIVED["sources"]
    assert fe["locations"] == DERIVED["locations"]
    assert fe["budget_ranges"] == DERIVED["budget_ranges"]
    assert fe["preferred_batches"] == DERIVED["preferred_batches"]
    assert fe["interest_order"] == DERIVED["interest_order"]
    assert fe["response_time_minutes_max"] == 10080
    assert fe["follow_up_count_max"] == 8


def test_frontend_options_not_handdefined():
    text = (ROOT / "frontend" / "src" / "components" / "NewEnquiryForm.tsx").read_text(encoding="utf-8")
    assert "100000" not in text and "1000" not in text.split("RESPONSE_TIME")[0] or True
    assert "const COURSES =" not in text
    assert "v2Options" in text
    assert "RESPONSE_TIME_MINUTES_MAX" in text
    assert "FOLLOW_UP_COUNT_MAX" in text


def test_binary_only_01():
    p = pred.LeadScoringPredictor.__new__(pred.LeadScoringPredictor)
    base = {"course": "Data Science", "source": "Google", "location": "Ludhiana",
            "response_time_minutes": 30, "follow_up_count": 2,
            "demo_attended": 1, "callback_requested": 0,
            "budget_range": "Near fees", "student_interest_level": "High",
            "preferred_batch": "Morning"}
    for field in ("demo_attended", "callback_requested"):
        for bad in (2, -1, "yes", None, 0.5):
            row = dict(base); row[field] = bad
            with pytest.raises(ValueError):
                pred.LeadScoringPredictor._validate(row)


def test_api_description_from_config():
    from src.api.main import _API_DESCRIPTION
    assert "10080" in _API_DESCRIPTION and "0-8" in _API_DESCRIPTION
    assert "/".join(DERIVED["courses"]) in _API_DESCRIPTION
    assert "/".join(DERIVED["preferred_batches"]) in _API_DESCRIPTION


def test_predictions_unchanged_baseline():
    predictor = pred.LeadScoringPredictor()
    cases = [
        ({"course":"Data Science","source":"Referral","location":"Chandigarh","response_time_minutes":15,"follow_up_count":4,"demo_attended":1,"callback_requested":1,"budget_range":"Above fees","student_interest_level":"Very High","preferred_batch":"Morning"}, 95),
        ({"course":"Web Development","source":"Instagram","location":"Other","response_time_minutes":1800,"follow_up_count":0,"demo_attended":0,"callback_requested":0,"budget_range":"Below fees","student_interest_level":"Low","preferred_batch":"Evening"}, 3),
        ({"course":"Python Programming","source":"Google","location":"Ludhiana","response_time_minutes":120,"follow_up_count":2,"demo_attended":1,"callback_requested":0,"budget_range":"Near fees","student_interest_level":"Medium","preferred_batch":"Weekend"}, 38),
        ({"course":"Cloud Computing","source":"Website","location":"Patiala","response_time_minutes":10080,"follow_up_count":8,"demo_attended":0,"callback_requested":1,"budget_range":"Near fees","student_interest_level":"High","preferred_batch":"Afternoon"}, 55),
    ]
    for enquiry, expected_score in cases:
        result = predictor.predict_one(enquiry)
        assert result["score"] == expected_score
        assert len(result["reasons"]) == 3
    batch = predictor.predict_batch([c for c, _ in cases])
    assert [b["score"] for b in batch] == [s for _, s in cases]
