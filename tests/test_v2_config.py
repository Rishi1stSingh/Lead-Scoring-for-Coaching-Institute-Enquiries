"""Generator-config centralisation tests.

Covers: preprocessing/API/predictor values all come from
src/data/generator_config.json; interest order is exact; limits are
10080 and 8; bad config fails clearly; loading works from another
working directory. Existing behaviour tests live in the other test
files and must keep passing unchanged.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.data.v2_config import (
    DERIVED,
    V2ConfigError,
    derived_values,
    load_v2_config,
)
from src.features.preprocessing import (
    BUDGET_RANGES,
    CATEGORY_VALUES,
    COURSES,
    FOLLOW_UP_COUNT_MAX,
    INTEREST_ORDER,
    LOCATIONS,
    PREFERRED_BATCHES,
    RESPONSE_TIME_MINUTES_MAX,
    SOURCES,
)

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "src" / "data" / "generator_config.json"


def _raw_config():
    return json.loads(CFG_PATH.read_text(encoding="utf-8"))


def test_all_category_lists_match_generator_config():
    cfg = _raw_config()
    assert COURSES == cfg["courses"]
    assert SOURCES == cfg["sources"]
    assert LOCATIONS == cfg["locations"]
    # Budget/batch live in the `type` text; split on "/" the same way
    # the generator reads them.
    budget = cfg["counselling_features"]["budget_range"]["type"].split(" ", 1)[1]
    assert BUDGET_RANGES == [v.strip() for v in budget.split("/")]
    batch = cfg["counselling_features"]["preferred_batch"]["type"].split(" ", 1)[1]
    assert PREFERRED_BATCHES == [v.strip() for v in batch.split("/")]
    assert CATEGORY_VALUES == {
        "course": COURSES,
        "source": SOURCES,
        "location": LOCATIONS,
        "budget_range": BUDGET_RANGES,
        "student_interest_level": INTEREST_ORDER,
        "preferred_batch": PREFERRED_BATCHES,
    }
    assert derived_values(cfg) == DERIVED


def test_interest_order_exact():
    assert INTEREST_ORDER == ["Low", "Medium", "High", "Very High"]
    cfg = _raw_config()
    assert list(cfg["outcome_model"]["beta_interest"].keys()) == INTEREST_ORDER


def test_numeric_limits_from_config():
    cfg = _raw_config()
    assert RESPONSE_TIME_MINUTES_MAX == cfg["response_time"]["clip_max_minutes"] == 10080
    assert FOLLOW_UP_COUNT_MAX == cfg["follow_up"]["max_attempts"] == 8


def test_api_and_predictor_use_same_values():
    from src.api.main import EnquiryRequest
    from src.prediction.predictor import LeadScoringPredictor

    # API schema limits are the config values.
    schema = EnquiryRequest.model_json_schema()["properties"]
    assert schema["response_time_minutes"]["maximum"] == RESPONSE_TIME_MINUTES_MAX
    assert schema["follow_up_count"]["maximum"] == FOLLOW_UP_COUNT_MAX

    # Predictor reads the same category dict object values.
    from src.features import preprocessing as pre
    from src.prediction import predictor as pred

    assert pred.CATEGORY_VALUES is pre.CATEGORY_VALUES
    assert pred.RESPONSE_TIME_MINUTES_MAX == RESPONSE_TIME_MINUTES_MAX
    assert pred.FOLLOW_UP_COUNT_MAX == FOLLOW_UP_COUNT_MAX
    assert hasattr(LeadScoringPredictor, "predict_one")


def test_missing_config_raises(tmp_path):
    with pytest.raises(V2ConfigError, match="not found"):
        load_v2_config(tmp_path / "nope.json")


def test_malformed_json_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(V2ConfigError, match="malformed"):
        load_v2_config(bad)


@pytest.mark.parametrize("mutate", [
    lambda c: c.pop("courses"),
    lambda c: c.pop("sources"),
    lambda c: c.pop("locations"),
    lambda c: c["response_time"].pop("clip_max_minutes"),
    lambda c: c["follow_up"].pop("max_attempts"),
    lambda c: c["counselling_features"]["budget_range"].pop("type"),
    lambda c: c["counselling_features"]["preferred_batch"].pop("type"),
    lambda c: c["counselling_features"]["student_interest_level"].pop("type"),
    lambda c: c["outcome_model"].pop("beta_interest"),
    lambda c: c["outcome_model"].pop("beta_budget"),
    lambda c: c.update(courses=[]),
    lambda c: c.update(courses=["A", "A"]),
])
def test_missing_or_bad_keys_raise(tmp_path, mutate):
    cfg = _raw_config()
    mutate(cfg)
    bad = tmp_path / "cfg.json"
    bad.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises((V2ConfigError, KeyError)):
        derived_values(load_v2_config(bad))


def test_interest_mismatch_raises():
    cfg = _raw_config()
    cfg["outcome_model"]["beta_interest"] = {
        "Low": 0.0, "High": 1.05, "Medium": 0.55, "Very High": 1.45,
    }
    with pytest.raises(V2ConfigError, match="Interest order mismatch"):
        derived_values(cfg)


def test_loads_from_other_working_directory(tmp_path):
    # Run a fresh interpreter with cwd outside the project. The config
    # path is resolved from the source file, so this must still work.
    code = (
        "from src.features.preprocessing import COURSES, RESPONSE_TIME_MINUTES_MAX\n"
        "assert RESPONSE_TIME_MINUTES_MAX == 10080\n"
        "assert 'Data Science' in COURSES\n"
        "print('ok-from-other-cwd')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=str(tmp_path),
        capture_output=True, text=True, timeout=120, env=env,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "ok-from-other-cwd" in r.stdout
