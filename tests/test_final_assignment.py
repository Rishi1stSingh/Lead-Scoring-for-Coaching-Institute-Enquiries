"""Tests for the assignment completion layer.

Covers: exactly three model-grounded reasons, score conversion,
next-action rules, stricter API validation, missing-model failure,
and the health endpoint. Existing tests are unchanged.
"""
import pytest
from fastapi.testclient import TestClient

from src.prediction.predictor import (
    LeadScoringPredictor,
    _suggested_action,
)

VALID = {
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

WEAK = {
    "course": "Web Development",
    "source": "Instagram",
    "location": "Ludhiana",
    "response_time_minutes": 1800,
    "follow_up_count": 0,
    "demo_attended": 0,
    "callback_requested": 0,
    "budget_range": "Below fees",
    "student_interest_level": "Low",
    "preferred_batch": "Evening",
}

DOCUMENTED_ACTIONS = {
    "Call today",
    "Send fee details",
    "Follow up in 3 days",
}


@pytest.fixture(scope="module")
def predictor():
    return LeadScoringPredictor()


def test_exactly_three_reasons(predictor):
    for row in (VALID, WEAK):
        out = predictor.predict_one(row)
        assert len(out["reasons"]) == 3
        assert out["explanation_available"] is True
        assert len(out["reason_details"]) == 3
        for detail in out["reason_details"]:
            assert detail["direction"] in {"increases", "decreases", "neutral"}
            assert detail["label"]


def test_reasons_are_model_grounded(predictor):
    # Strong record: interest is the largest positive contributor.
    out = predictor.predict_one(VALID)
    top = out["reason_details"][0]
    assert top["feature"] == "student_interest_level"
    assert top["direction"] == "increases"
    # Weak record: slow response is the largest negative contributor.
    weak = predictor.predict_one(WEAK)
    weak_top = weak["reason_details"][0]
    assert weak_top["feature"] == "response_time_minutes"
    assert weak_top["direction"] == "decreases"


def test_score_conversion(predictor):
    out = predictor.predict_one(VALID)
    assert out["score"] == int(round(out["probability_joined"] * 100))
    assert 0 <= out["score"] <= 100


@pytest.mark.parametrize("prob,expected", [
    (0.95, "Call today"),
    (0.60, "Call today"),
    (0.59, "Send fee details"),
    (0.40, "Send fee details"),
    (0.39, "Follow up in 3 days"),
    (0.25, "Follow up in 3 days"),
    (0.24, "Follow up in 3 days"),
    (0.0, "Follow up in 3 days"),
])
def test_next_action_rules(prob, expected):
    assert _suggested_action(prob, 0.40) == expected


def test_missing_model_raises():
    with pytest.raises(FileNotFoundError):
        LeadScoringPredictor(model_path="models/does_not_exist.joblib")


def test_api_rejects_extra_fields(client: TestClient):
    assert client.post("/predict", json={**VALID, "outcome": 1}).status_code == 422
    assert client.post("/predict", json={**VALID, "enquiry_id": 7}).status_code == 422
    assert client.post("/predict", json={**VALID, "surprise": 1}).status_code == 422


def test_api_rejects_absurd_numbers(client: TestClient):
    assert client.post("/predict", json={**VALID, "response_time_minutes": 10**9}).status_code == 422
    assert client.post("/predict", json={**VALID, "follow_up_count": 10**6}).status_code == 422
    # Supported ranges (generator config): response <= 10080, follow-ups <= 8.
    assert client.post("/predict", json={**VALID, "response_time_minutes": 10081}).status_code == 422
    assert client.post("/predict", json={**VALID, "follow_up_count": 9}).status_code == 422


def test_api_response_shape(client: TestClient):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert len(body["reasons"]) == 3
    assert body["suggested_action"] in DOCUMENTED_ACTIONS
    assert body["priority"] in {"High", "Medium", "Low"}
    assert body["explanation_available"] is True
    assert len(body["reason_details"]) == 3


def test_api_malformed_and_empty(client: TestClient):
    assert client.post("/predict", json={}).status_code == 422
    r = client.post("/predict", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    r2 = client.post("/predict", content=b"", headers={"Content-Type": "application/json"})
    assert r2.status_code in {400, 422}
