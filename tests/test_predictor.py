import pytest

from src.prediction.predictor import LeadScoringPredictor

BASE = {
    "course": "Python Programming",
    "source": "Referral",
    "location": "Chandigarh",
    "response_time_minutes": 15,
    "follow_up_count": 4,
    "demo_attended": 1,
    "callback_requested": 1,
    "budget_range": "Near fees",
    "student_interest_level": "High",
    "preferred_batch": "Morning",
}


@pytest.fixture(scope="module")
def predictor():
    return LeadScoringPredictor()


def test_normal_prediction(predictor):
    out = predictor.predict_one(BASE)
    assert 0.0 <= out["probability_joined"] <= 1.0
    assert out["score"] == int(round(out["probability_joined"] * 100))
    assert 0 <= out["score"] <= 100
    assert out["predicted_class"] in {"Joined", "Not Joined"}
    assert out["threshold"] == 0.4
    assert 1 <= len(out["reasons"]) <= 3
    assert all(isinstance(r, str) and r for r in out["reasons"])
    assert out["suggested_action"]


def test_strong_beats_weak(predictor):
    strong = {
        **BASE,
        "response_time_minutes": 8,
        "follow_up_count": 3,
        "student_interest_level": "Very High",
        "budget_range": "Above fees",
    }
    weak = {
        "course": "Web Development", "source": "Instagram", "location": "Ludhiana",
        "response_time_minutes": 1800, "follow_up_count": 0,
        "demo_attended": 0, "callback_requested": 0,
        "budget_range": "Below fees", "student_interest_level": "Low",
        "preferred_batch": "Evening",
    }
    assert predictor.predict_one(strong)["probability_joined"] > predictor.predict_one(weak)["probability_joined"]


@pytest.mark.parametrize("overrides", [
    {"response_time_minutes": 1, "follow_up_count": 0},
    {"response_time_minutes": 10080, "follow_up_count": 8},
    {"response_time_minutes": 0, "follow_up_count": 0},
])
def test_boundary_values(predictor, overrides):
    out = predictor.predict_one({**BASE, **overrides})
    assert 0.0 <= out["probability_joined"] <= 1.0


def test_unsupported_categories_rejected(predictor):
    # A new or wrong category must fail clearly. The model must not
    # quietly treat it as all-zero and still give a score.
    for bad in (
        {**BASE, "course": "string"},
        {**BASE, "source": "Unknown Source"},
        {**BASE, "location": "Nowhere"},
        {**BASE, "budget_range": "Free"},
        {**BASE, "preferred_batch": "Night"},
        {**BASE, "student_interest_level": "string"},
        {**BASE, "student_interest_level": "Very high"},
    ):
        with pytest.raises(ValueError):
            predictor.predict_one(bad)


@pytest.mark.parametrize("bad", [
    {**BASE, "response_time_minutes": -5},
    {**BASE, "response_time_minutes": 10081},
    {**BASE, "response_time_minutes": 100000},
    {**BASE, "follow_up_count": -1},
    {**BASE, "follow_up_count": 9},
    {**BASE, "follow_up_count": 1000},
    {**BASE, "course": ""},
    {**BASE, "source": "   "},
    {**BASE, "follow_up_count": "many"},
    {**BASE, "demo_attended": 2},
    {**BASE, "callback_requested": -1},
    {k: v for k, v in BASE.items() if k != "source"},
    {k: v for k, v in BASE.items() if k != "student_interest_level"},
    {**BASE, "outcome": 1},
    {**BASE, "enquiry_id": 123},
])
def test_invalid_inputs_raise(predictor, bad):
    with pytest.raises((ValueError, TypeError)):
        predictor.predict_one(bad)
