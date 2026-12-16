"""FastAPI application for V2 lead scoring.

Loads the V2 predictor once at startup. Request validation is done
with Pydantic. The API never requires enquiry_id or outcome.

Run from the project root:
    uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000

CORS: explicit allow-list of the production Vercel frontend origins and the
local React dev server origins. Production origins come from the comma-
separated CORS_ORIGINS environment variable. No wildcard, no credentials.
"""
from __future__ import annotations
import sys
import os
from pathlib import Path

import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

if __package__ in (None, ""):
    # Direct run: add the project root so `src...` imports work.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.features.preprocessing import (
    BUDGET_RANGES,
    COURSES,
    FOLLOW_UP_COUNT_MAX,
    INTEREST_ORDER,
    LOCATIONS,
    PREFERRED_BATCHES,
    RESPONSE_TIME_MINUTES_MAX,
    SOURCES,
)
from src.prediction.predictor import LeadScoringPredictor

logger = logging.getLogger(__name__)

# OpenAPI description built from the authoritative config values so
# the docs can never drift from the schema. Text is generated once
# at import from the same objects used by the Pydantic fields.
_API_DESCRIPTION = (
    "Predicts the probability that an enquiry joins. Synthetic-data "
    "V2 model. Accepted values only: course ("
    + "/".join(COURSES)
    + "), source ("
    + "/".join(SOURCES)
    + "), location ("
    + "/".join(LOCATIONS)
    + "), response_time_minutes 0-"
    + str(RESPONSE_TIME_MINUTES_MAX)
    + ", follow_up_count 0-"
    + str(FOLLOW_UP_COUNT_MAX)
    + " (whole number), demo_attended and callback_requested 0 or 1, "
    "budget_range ("
    + "/".join(BUDGET_RANGES)
    + "), student_interest_level ("
    + "/".join(INTEREST_ORDER)
    + "), preferred_batch ("
    + "/".join(PREFERRED_BATCHES)
    + "). Other values return 422. "
    "Use POST /predict-batch to score many rows in one request."
)


class EnquiryRequest(BaseModel):
    # Reject unknown fields, including outcome and enquiry_id.
    # Categories and limits come from generator_config.json via
    # preprocessing (loaded by src/data/v2_config.py). Invalid values
    # get HTTP 422. Nothing is clipped or silently changed.
    model_config = ConfigDict(extra="forbid")

    course: Literal[tuple(COURSES)] = Field(...)  # type: ignore[valid-type]
    source: Literal[tuple(SOURCES)] = Field(...)  # type: ignore[valid-type]
    location: Literal[tuple(LOCATIONS)] = Field(...)  # type: ignore[valid-type]
    response_time_minutes: float = Field(..., ge=0, le=RESPONSE_TIME_MINUTES_MAX)
    follow_up_count: int = Field(..., ge=0, le=FOLLOW_UP_COUNT_MAX)
    demo_attended: Literal[0, 1] = Field(...)
    callback_requested: Literal[0, 1] = Field(...)
    budget_range: Literal[tuple(BUDGET_RANGES)] = Field(...)  # type: ignore[valid-type]
    student_interest_level: Literal[tuple(INTEREST_ORDER)] = Field(...)  # type: ignore[valid-type]
    preferred_batch: Literal[tuple(PREFERRED_BATCHES)] = Field(...)  # type: ignore[valid-type]


class PredictionResponse(BaseModel):
    probability_joined: float
    score: int
    predicted_class: str
    threshold: float
    reasons: list[str]
    suggested_action: str
    # Structured form of the same three reasons, for the frontend.
    reason_details: list[dict[str, Any]] = []
    priority: str = ""
    explanation_available: bool = True


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enquiries: list[EnquiryRequest] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


def _to_response(result: dict[str, Any]) -> dict[str, Any]:
    prob = float(result["probability_joined"])
    return {
        "probability_joined": result["probability_joined"],
        "score": result["score"],
        "predicted_class": result["predicted_class"],
        "threshold": result["threshold"],
        "reasons": result["reasons"],
        "suggested_action": result["suggested_action"],
        "reason_details": result.get("reason_details", []),
        "priority": "High" if prob >= 0.6 else ("Medium" if prob >= result["threshold"] else "Low"),
        "explanation_available": result.get("explanation_available", True),
    }


predictor: LeadScoringPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = LeadScoringPredictor()
    logger.info("Predictor loaded from %s", predictor.model_path)
    yield


# Default production origins, used when CORS_ORIGINS is not set.
# Include: stable production domain and current Vercel deployment domains.
DEFAULT_PRODUCTION_ORIGINS = [
    "https://lead-scoring-for-coaching-institute.vercel.app",
    "https://lead-scoring-for-coaching-institute-enquiries-o5cdm6bha.vercel.app",
    "https://lead-scoring-for-coaching-institute-enquiries-ovmdwptf2.vercel.app",
]

# Local Vite dev server origins. Always allowed in addition to the
# production allowlist.
DEV_ORIGINS = [
    "http://127.0.0.1:5174",
    "http://localhost:5174",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]


def parse_cors_origins(raw: str | None) -> list[str]:
    """Parse comma-separated origins, trimming whitespace.

    Empty entries and wildcard "*" are ignored. When raw is None or has
    no valid origins, the default production origins are returned.
    """
    if raw is None:
        return list(DEFAULT_PRODUCTION_ORIGINS)
    origins: list[str] = []
    for part in raw.split(","):
        origin = part.strip()
        if not origin or origin == "*":
            continue
        if origin not in origins:
            origins.append(origin)
    return origins or list(DEFAULT_PRODUCTION_ORIGINS)


def get_allowed_origins(raw: str | None = None) -> list[str]:
    """Build the full CORS allowlist: configured production origins plus
    local dev origins. Never returns a wildcard origin."""
    env_value = os.environ.get("CORS_ORIGINS") if raw is None else raw
    origin_list = parse_cors_origins(env_value)
    for origin in DEV_ORIGINS:
        if origin not in origin_list:
            origin_list.append(origin)
    return origin_list


app = FastAPI(
    title="Lead Scoring API (V2) — Punjab Skills Academy",
    description=_API_DESCRIPTION,
    version="2.0.0",
    lifespan=lifespan,
)

# Explicit allow-list, never "*". Production origins come from the
# comma-separated CORS_ORIGINS environment variable (see README). Local Vite
# dev server origins are always added. OPTIONS preflight is handled by
# CORSMiddleware for the allowed methods below.
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)


def get_predictor() -> LeadScoringPredictor:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return predictor


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "name": "Lead Scoring API (V2) — Punjab Skills Academy",
        "version": "2.0.0",
        "description": "Score a coaching enquiry for joining probability using the ten V2 features.",
        "endpoints": ["/health", "/predict", "/predict-batch", "/docs"],
    }


@app.get("/health")
def health() -> dict[str, Any]:
    loaded = predictor is not None
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "threshold": predictor.threshold if loaded else None,
        "model_version": "v2-logistic-regression-c0.01-sigmoid" if loaded else None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(req: EnquiryRequest) -> dict[str, Any]:
    started = time.perf_counter()
    enquiry = req.model_dump()
    try:
        result = get_predictor().predict_one(enquiry)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from None
    logger.info("predict_ms=%.1f", (time.perf_counter() - started) * 1000)
    return _to_response(result)


@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest) -> dict[str, Any]:
    started = time.perf_counter()
    enquiries = [e.model_dump() for e in req.enquiries]
    try:
        results = get_predictor().predict_batch(enquiries)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        logger.exception("Batch inference failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from None
    logger.info("predict_batch count=%d ms=%.1f", len(results), (time.perf_counter() - started) * 1000)
    return {"predictions": [_to_response(r) for r in results], "count": len(results)}


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
