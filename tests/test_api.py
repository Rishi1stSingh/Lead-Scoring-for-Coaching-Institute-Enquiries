from fastapi.testclient import TestClient

import importlib

import pytest

import src.api.main as api_main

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


def test_root(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    assert "name" in r.json()


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["threshold"] == 0.4


def test_predict_success_real_model(client: TestClient):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability_joined"] <= 1.0
    assert body["score"] == int(round(body["probability_joined"] * 100))
    assert body["predicted_class"] in {"Joined", "Not Joined"}
    assert body["threshold"] == 0.4
    assert 1 <= len(body["reasons"]) <= 3
    assert body["suggested_action"]


def test_predict_unsupported_categories_422(client: TestClient):
    # New rule: unsupported categories are rejected.
    # A test input like the literal word string must fail.
    payload = {**VALID, "course": "Unknown Course", "source": "Unknown", "location": "Nowhere"}
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_multiple_consecutive(client: TestClient):
    for _ in range(3):
        assert client.post("/predict", json=VALID).status_code == 200


def test_missing_field_422(client: TestClient):
    payload = {k: v for k, v in VALID.items() if k != "source"}
    assert client.post("/predict", json=payload).status_code == 422
    payload2 = {k: v for k, v in VALID.items() if k != "demo_attended"}
    assert client.post("/predict", json=payload2).status_code == 422


def test_negative_response_time_422(client: TestClient):
    assert client.post("/predict", json={**VALID, "response_time_minutes": -5}).status_code == 422


def test_negative_follow_up_422(client: TestClient):
    assert client.post("/predict", json={**VALID, "follow_up_count": -1}).status_code == 422


def test_invalid_demo_flag_422(client: TestClient):
    assert client.post("/predict", json={**VALID, "demo_attended": 2}).status_code == 422


def test_invalid_numeric_422(client: TestClient):
    assert client.post("/predict", json={**VALID, "response_time_minutes": "soon"}).status_code == 422


def test_extreme_numbers_422(client: TestClient):
    # Swagger example values must fail, not give score 100.
    assert client.post("/predict", json={**VALID, "response_time_minutes": 100000}).status_code == 422
    assert client.post("/predict", json={**VALID, "follow_up_count": 1000}).status_code == 422
    assert client.post("/predict", json={**VALID, "response_time_minutes": 10081}).status_code == 422
    assert client.post("/predict", json={**VALID, "follow_up_count": 9}).status_code == 422


def test_invalid_interest_422(client: TestClient):
    for bad in ("string", "Very high", "High ", ""):
        assert client.post("/predict", json={**VALID, "student_interest_level": bad}).status_code == 422


def test_invalid_binary_422(client: TestClient):
    for field in ("demo_attended", "callback_requested"):
        for bad in (2, -1, "yes"):
            assert client.post("/predict", json={**VALID, field: bad}).status_code == 422


def test_unsupported_categories_422(client: TestClient):
    cases = [
        ("course", "string"), ("source", "string"), ("location", "string"),
        ("budget_range", "string"), ("preferred_batch", "string"),
        ("course", "New Course 2027"), ("budget_range", "Free"),
    ]
    for field, bad in cases:
        r = client.post("/predict", json={**VALID, field: bad})
        assert r.status_code == 422, (field, bad)
        assert field in str(r.json())


def test_boundary_values_200(client: TestClient):
    # Limits from generator config: response 0-10080, follow-ups 0-8.
    for resp, follow in ((0, 0), (10080, 8), (1, 8), (10080, 0)):
        r = client.post("/predict", json={**VALID, "response_time_minutes": resp, "follow_up_count": follow})
        assert r.status_code == 200, (resp, follow, r.text)
        assert 0.0 <= r.json()["probability_joined"] <= 1.0


def test_all_supported_categories_200(client: TestClient):
    # Every allowed value in each list must work.
    from src.features.preprocessing import CATEGORY_VALUES
    for field, allowed in CATEGORY_VALUES.items():
        for value in allowed:
            r = client.post("/predict", json={**VALID, field: value})
            assert r.status_code == 200, (field, value, r.text)


def test_swagger_example_now_422(client: TestClient):
    payload = {**VALID,
               "follow_up_count": 1000,
               "response_time_minutes": 100000,
               "student_interest_level": "string",
               "course": "string", "source": "string", "location": "string",
               "budget_range": "string", "preferred_batch": "string"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert "score" not in r.json()


ALLOWED_ORIGINS = [
    "http://127.0.0.1:5174",
    "http://localhost:5174",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]


def test_cors_allowed_origins_on_health(client: TestClient):
    # Each development origin gets Access-Control-Allow-Origin back.
    for origin in ALLOWED_ORIGINS:
        r = client.get("/health", headers={"Origin": origin})
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == origin


def test_cors_allowed_origins_on_predict(client: TestClient):
    for origin in ALLOWED_ORIGINS:
        r = client.post("/predict", json=VALID, headers={"Origin": origin})
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == origin


def test_cors_preflight_options(client: TestClient):
    # Preflight must pass so the browser can send the real request.
    headers = {
        "Origin": "http://127.0.0.1:5174",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }
    r = client.options("/predict", headers=headers)
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "http://127.0.0.1:5174"
    assert "POST" in r.headers.get("access-control-allow-methods", "")
    # GET preflight on /health
    headers["Access-Control-Request-Method"] = "GET"
    r = client.options("/health", headers=headers)
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "http://127.0.0.1:5174"
    assert "GET" in r.headers.get("access-control-allow-methods", "")


def test_cors_disallowed_origin_no_header(client: TestClient):
    r = client.get("/health", headers={"Origin": "http://evil.example.com:5173"})
    assert r.status_code == 200
    assert "access-control-allow-origin" not in r.headers


PRODUCTION_ORIGINS = [
    "https://lead-scoring-for-coaching-institute.vercel.app",
    "https://lead-scoring-for-coaching-institute-enquiries-o5cdm6bha.vercel.app",
    "https://lead-scoring-for-coaching-institute-enquiries-ovmdwptf2.vercel.app",
]


def test_cors_exact_deployment_origin_ovmdwptf2(client: TestClient):
    # Regression test for the live Vercel deployment origin.
    origin = "https://lead-scoring-for-coaching-institute-enquiries-ovmdwptf2.vercel.app"
    r = client.options(
        "/predict-batch",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == origin
    assert "POST" in r.headers.get("access-control-allow-methods", "")
    assert "content-type" in r.headers.get("access-control-allow-headers", "").lower()
    h = client.get("/health", headers={"Origin": origin})
    assert h.status_code == 200
    assert h.headers.get("access-control-allow-origin") == origin


def test_cors_production_origins_on_predict(client: TestClient):
    # Deployed Vercel frontends must pass CORS on the real prediction routes.
    for origin in PRODUCTION_ORIGINS:
        r = client.post("/predict", json=VALID, headers={"Origin": origin})
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == origin
        b = client.post("/predict-batch", json={"enquiries": [VALID]}, headers={"Origin": origin})
        assert b.status_code == 200
        assert b.headers.get("access-control-allow-origin") == origin


def test_cors_production_origins_preflight(client: TestClient):
    for origin in PRODUCTION_ORIGINS:
        headers = {
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        }
        r = client.options("/predict-batch", headers=headers)
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == origin
        assert "POST" in r.headers.get("access-control-allow-methods", "")


def test_parse_cors_origins_multiple_and_whitespace():
    raw = " https://a.example.com , https://b.example.com ,, https://a.example.com "
    assert api_main.parse_cors_origins(raw) == [
        "https://a.example.com",
        "https://b.example.com",
    ]


def test_parse_cors_origins_ignores_wildcard():
    assert api_main.parse_cors_origins("*, https://a.example.com") == [
        "https://a.example.com"
    ]
    assert api_main.parse_cors_origins("*") == api_main.DEFAULT_PRODUCTION_ORIGINS
    assert api_main.parse_cors_origins(None) == api_main.DEFAULT_PRODUCTION_ORIGINS
    assert "*" not in api_main.get_allowed_origins("*")


def test_get_allowed_origins_keeps_dev_origins():
    origins = api_main.get_allowed_origins("https://a.example.com")
    assert "https://a.example.com" in origins
    for dev in api_main.DEV_ORIGINS:
        assert dev in origins


@pytest.fixture
def cors_env_client(monkeypatch):
    """Reload the API module with CORS_ORIGINS set to a controlled value."""
    def _make(raw: str | None) -> TestClient:
        if raw is None:
            monkeypatch.delenv("CORS_ORIGINS", raising=False)
        else:
            monkeypatch.setenv("CORS_ORIGINS", raw)
        importlib.reload(api_main)
        return TestClient(api_main.app)

    yield _make
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    importlib.reload(api_main)
    monkeypatch.undo()


def test_cors_origins_env_multiple_with_whitespace(cors_env_client):
    env = (
        " https://first.example.com , https://second.example.com , "
        "https://third.example.com "
    )
    c = cors_env_client(env)
    for origin in (
        "https://first.example.com",
        "https://second.example.com",
        "https://third.example.com",
    ):
        r = c.get("/health", headers={"Origin": origin})
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == origin
        pre = c.options(
            "/predict-batch",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert pre.status_code == 200
        assert pre.headers.get("access-control-allow-origin") == origin
        assert "POST" in pre.headers.get("access-control-allow-methods", "")
        assert "content-type" in pre.headers.get("access-control-allow-headers", "").lower()


def test_cors_env_exact_match_rejects_similar_origin(cors_env_client):
    c = cors_env_client("https://allowed.example.com")
    for bad in (
        "https://allowed.example.com.evil.com",
        "http://allowed.example.com",
        "https://sub.allowed.example.com",
        "https://unknown.example.com",
    ):
        r = c.get("/health", headers={"Origin": bad})
        assert r.status_code == 200
        assert "access-control-allow-origin" not in r.headers
        pre = c.options(
            "/predict-batch",
            headers={
                "Origin": bad,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert pre.status_code == 400
        assert "access-control-allow-origin" not in pre.headers


def test_cors_env_replaces_default_production_origins(cors_env_client):
    c = cors_env_client("https://only.example.com")
    r = c.get(
        "/health",
        headers={"Origin": "https://lead-scoring-for-coaching-institute.vercel.app"},
    )
    assert "access-control-allow-origin" not in r.headers
    r2 = c.get("/health", headers={"Origin": "https://only.example.com"})
    assert r2.headers.get("access-control-allow-origin") == "https://only.example.com"


def test_cors_env_still_allows_local_dev_origins(cors_env_client):
    c = cors_env_client("https://only.example.com")
    for origin in (
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:5174",
        "http://localhost:5174",
    ):
        pre = c.options(
            "/predict-batch",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert pre.status_code == 200
        assert pre.headers.get("access-control-allow-origin") == origin
