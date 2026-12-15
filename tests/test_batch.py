"""Batch prediction: must match single prediction exactly."""
import pytest
from fastapi.testclient import TestClient

from src.prediction.predictor import LeadScoringPredictor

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
    "course": "Web Development", "source": "Instagram", "location": "Ludhiana",
    "response_time_minutes": 1800, "follow_up_count": 0,
    "demo_attended": 0, "callback_requested": 0,
    "budget_range": "Below fees", "student_interest_level": "Low",
    "preferred_batch": "Evening",
}


@pytest.fixture(scope="module")
def predictor():
    return LeadScoringPredictor()


def test_batch_matches_single(predictor):
    rows = [VALID, WEAK, {**VALID, "course": "Data Science", "student_interest_level": "Low"}]
    singles = [predictor.predict_one(r) for r in rows]
    batch = predictor.predict_batch(rows)
    assert len(batch) == len(rows)
    for s, b in zip(singles, batch):
        assert b["probability_joined"] == s["probability_joined"]
        assert b["score"] == s["score"]
        assert b["predicted_class"] == s["predicted_class"]
        assert b["suggested_action"] == s["suggested_action"]
        assert b["reasons"] == s["reasons"]
        assert b["reason_details"] == s["reason_details"]
        assert b["features"] == s["features"]


def test_batch_empty_and_invalid(predictor):
    assert predictor.predict_batch([]) == []
    with pytest.raises(ValueError, match="Row 1"):
        predictor.predict_batch([VALID, {**VALID, "course": "string"}])


def test_api_batch(client: TestClient):
    r = client.post("/predict-batch", json={"enquiries": [VALID, WEAK]})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    single = client.post("/predict", json=VALID).json()
    assert body["predictions"][0]["probability_joined"] == single["probability_joined"]
    assert body["predictions"][0]["score"] == single["score"]
    assert body["predictions"][0]["reasons"] == single["reasons"]


def test_api_batch_invalid_422(client: TestClient):
    bad = {**VALID, "response_time_minutes": 100000}
    assert client.post("/predict-batch", json={"enquiries": [bad]}).status_code == 422
    assert client.post("/predict-batch", json={"enquiries": []}).status_code == 422
    assert client.post("/predict-batch", json={"enquiries": [VALID], "extra": 1}).status_code == 422
