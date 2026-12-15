"""V2 prediction service.

Loads models/v2_lead_scoring_model.joblib. It never retrains.
Input is a dict with the ten approved V2 features. The identifier
and the target are never required as input.
Validation is strict. Categories must be in the supported lists
from src/features/preprocessing.py, which load them from
src/data/generator_config.json (single source of truth, via
src/data/v2_config.py). Numbers must be inside the supported
ranges from that config. Invalid values raise ValueError.
Nothing is clipped and no unknown category is silently accepted.

Reasons (assignment completion): for each calibrated logistic
pipeline, the contribution of a transformed feature is its scaled
value times its fitted coefficient. Contributions are averaged
across the five calibrated pipelines and grouped by original
feature. The three largest absolute contributions become reasons.
The sigmoid calibration step after this does not change the rank
of contributions; it only rescales the final probability.
"""
from __future__ import annotations
import sys

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    # Direct run: add the project root so `src...` imports work.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.v2_config import BIN_COLS, CAT_COLS, NUM_COLS
from src.features.preprocessing import (
    BASE_FEATURES,
    CATEGORY_VALUES,
    FOLLOW_UP_COUNT_MAX,
    RESPONSE_TIME_MINUTES_MAX,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "models" / "v2_lead_scoring_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"

# CAT_COLS / NUM_COLS / BIN_COLS are imported from
# src/data/v2_config.py (single source of truth), not defined here.


def _load_threshold():
    try:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        return float(meta.get("threshold", 0.4))
    except Exception:
        return 0.4


def _suggested_action(prob: float, threshold: float) -> str:
    # Business rule layer. This is not part of the ML model.
    # The three actions match the 4ARKS assignment examples.
    # Rule: prob >= 0.60 -> Call today; >= threshold (0.40) ->
    # Send fee details; below threshold -> Follow up in 3 days.
    # The probability comes from the model score. Staff set the
    # action from the score band only. No ML generates this text.
    if prob >= max(threshold, 0.6):
        return "Call today"
    if prob >= threshold:
        return "Send fee details"
    return "Follow up in 3 days"


class LeadScoringPredictor:
    """Load the saved V2 artifact once and score single enquiries."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, threshold: float | None = None):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
        self.model = joblib.load(self.model_path)
        self.threshold = float(threshold) if threshold is not None else _load_threshold()

    @staticmethod
    def _validate(enquiry: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(enquiry, dict):
            raise TypeError("Enquiry must be a dict with the ten V2 feature fields")
        missing = [c for c in BASE_FEATURES if c not in enquiry]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")
        extra = [c for c in enquiry if c in ("outcome", "enquiry_id")]
        if extra:
            raise ValueError(f"Do not send target or identifier fields: {extra}")
        row: dict[str, Any] = {}
        for col in CAT_COLS:
            value = enquiry[col]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{col} must be a non-empty string")
            value = value.strip()
            allowed = CATEGORY_VALUES[col]
            if value not in allowed:
                raise ValueError(
                    f"{col} must be one of {allowed}, got {value!r}"
                )
            row[col] = value
        for col in NUM_COLS:
            value = enquiry[col]
            if isinstance(value, bool) or value is None:
                raise ValueError(f"{col} must be a number")
            # follow_up_count must be a whole number, not 2.5 or "4".
            if col == "follow_up_count" and not (
                isinstance(value, int) or (isinstance(value, float) and value.is_integer())
            ):
                raise ValueError(f"{col} must be a whole number, got {value!r}")
            if col == "follow_up_count" and isinstance(value, str):
                raise ValueError(f"{col} must be a whole number, got {value!r}")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{col} must be a number, got {value!r}") from exc
            if not np.isfinite(number) or number < 0:
                raise ValueError(f"{col} must be finite and >= 0, got {value!r}")
            limit = (
                RESPONSE_TIME_MINUTES_MAX
                if col == "response_time_minutes"
                else FOLLOW_UP_COUNT_MAX
            )
            if number > limit:
                raise ValueError(
                    f"{col} must be <= {limit}, got {value!r}. "
                    "Values above the supported range are rejected, not clipped."
                )
            row[col] = int(number) if float(number).is_integer() else number
        for col in BIN_COLS:
            value = enquiry[col]
            if isinstance(value, bool):
                row[col] = int(value)
            elif isinstance(value, (int, float)) and float(value) in (0.0, 1.0):
                row[col] = int(value)
            elif isinstance(value, str) and value.strip() in ("0", "1"):
                row[col] = int(value.strip())
            else:
                raise ValueError(f"{col} must be 0 or 1, got {value!r}")
        return {col: row[col] for col in BASE_FEATURES}

    # Field -> human label for reasons. No raw internal names shown.
    _LABELS = {
        "course": "Chosen course",
        "source": "Enquiry source",
        "location": "Location",
        "response_time_minutes": "Response time",
        "follow_up_count": "Follow-up replies",
        "demo_attended": "Demo attendance",
        "callback_requested": "Callback requested",
        "budget_range": "Budget range",
        "student_interest_level": "Student interest",
        "preferred_batch": "Preferred batch",
    }

    def _display_value(self, field, value):
        if field == "demo_attended":
            return "attended a demo" if value == 1 else "did not attend a demo"
        if field == "callback_requested":
            return "requested a callback" if value == 1 else "did not request a callback"
        if field == "response_time_minutes":
            return f"{value:g} minutes" if float(value) != int(float(value)) else f"{int(float(value))} minutes"
        return str(value)

    def _contribution_matrix(self, frame):
        """Averaged contribution matrix for a whole frame, or None.

        Returns (matrix, fields) where matrix shape is
        (n_rows, n_features) and fields maps each column to its
        original feature. This mirrors _contributions exactly (same
        transforms, same averaging) but vectorised over rows instead
        of one row at a time. Returns None if any calibrated pipeline
        is missing or unusable, so callers fall back unchanged.
        """
        classifiers = getattr(self.model, "calibrated_classifiers_", None)
        if not classifiers:
            return None
        totals = None
        used = 0
        fields = None
        for calibrated in classifiers:
            pipe = getattr(calibrated, "estimator", None)
            if pipe is None or not hasattr(pipe, "named_steps"):
                continue
            steps = pipe.named_steps
            if not {"preprocessor", "classifier"} <= set(steps):
                continue
            pre = steps["preprocessor"]
            clf = steps["classifier"]
            coef = getattr(clf, "coef_", None)
            if coef is None:
                continue
            try:
                transformed_frame = frame
                if "fe" in steps:
                    transformed_frame = steps["fe"].transform(frame)
                matrix = pre.transform(transformed_frame)
                values = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
                names = pre.get_feature_names_out()
            except Exception:
                continue
            used += 1
            cols = []
            for name in names:
                tail = name.split("__", 1)[1] if "__" in name else name
                if tail.startswith("log_response_time"):
                    cols.append("response_time_minutes")
                else:
                    cols.append(next((f for f in BASE_FEATURES if tail == f or tail.startswith(f + "_")), tail))
            if fields is None:
                fields = cols
            contrib = np.asarray(values, dtype=float) * np.ravel(coef)
            totals = contrib if totals is None else totals + contrib
        if used == 0 or totals is None:
            return None
        return totals / used, fields

    def _contributions(self, row):
        """Average per-original-feature log-odds contributions.

        Returns {} if the saved model structure is not the expected
        CalibratedClassifierCV of pipelines. Callers then fall back
        to a neutral message instead of invented reasons.
        """
        classifiers = getattr(self.model, "calibrated_classifiers_", None)
        if not classifiers:
            return {}
        frame = pd.DataFrame([row], columns=BASE_FEATURES)
        totals: dict[str, float] = {}
        used = 0
        for calibrated in classifiers:
            pipe = getattr(calibrated, "estimator", None)
            if pipe is None or not hasattr(pipe, "named_steps"):
                continue
            steps = pipe.named_steps
            if not {"preprocessor", "classifier"} <= set(steps):
                continue
            pre = steps["preprocessor"]
            clf = steps["classifier"]
            coef = getattr(clf, "coef_", None)
            if coef is None:
                continue
            try:
                transformed_frame = frame
                if "fe" in steps:
                    transformed_frame = steps["fe"].transform(frame)
                matrix = pre.transform(transformed_frame)
                values = matrix.toarray()[0] if hasattr(matrix, "toarray") else np.asarray(matrix)[0]
                names = pre.get_feature_names_out()
            except Exception:
                continue
            used += 1
            for name, value, weight in zip(names, values, np.ravel(coef)):
                tail = name.split("__", 1)[1] if "__" in name else name
                if tail.startswith("log_response_time"):
                    field = "response_time_minutes"
                else:
                    field = next((f for f in BASE_FEATURES if tail == f or tail.startswith(f + "_")), tail)
                totals[field] = totals.get(field, 0.0) + float(value) * float(weight)
        if used == 0:
            return {}
        return {k: v / used for k, v in totals.items()}

    def _reasons_from_contribs(self, row, contributions):
        """Same top-three logic as _reasons_with_details, on given contribs."""
        fallback = "The score uses all ten enquiry features together; no single feature contribution could be isolated for this record."
        if not contributions:
            return [fallback], [], False
        ranked = sorted(contributions.items(), key=lambda kv: -abs(kv[1]))
        reasons: list[str] = []
        details: list[dict[str, Any]] = []
        for field, contribution in ranked:
            if len(reasons) == 3:
                break
            if abs(contribution) < 1e-9:
                continue
            label = self._LABELS.get(field, field)
            shown = self._display_value(field, row.get(field))
            direction = "increased" if contribution > 0 else "lowered"
            if field in ("demo_attended", "callback_requested"):
                text = f"{label}: the student {shown}; this {direction} the score."
            elif field == "response_time_minutes":
                text = f"{label} of {shown} {direction} the score."
            else:
                text = f"{label} ({shown}) {direction} the score."
            reasons.append(text)
            details.append({
                "feature": field,
                "label": label,
                "value": row.get(field),
                "direction": "increases" if contribution > 0 else "decreases",
                "contribution": round(float(contribution), 6),
                "text": text,
            })
        if not reasons:
            return [fallback], [], False
        while len(reasons) < 3:
            filler = "Other enquiry features also contributed to the score."
            reasons.append(filler)
            details.append({"feature": "", "label": "Other features", "value": None,
                            "direction": "neutral", "contribution": 0.0, "text": filler})
        return reasons[:3], details[:3], True

    def _reasons_with_details(self, row):
        """Return (plain reasons, structured details, available flag)."""
        try:
            contributions = self._contributions(row)
        except Exception:
            contributions = {}
        return self._reasons_from_contribs(row, contributions)

    def _reasons(self, row):
        reasons, _details, _available = self._reasons_with_details(row)
        return reasons

    def predict_one(self, enquiry: dict[str, Any]) -> dict[str, Any]:
        row = self._validate(enquiry)
        frame = pd.DataFrame([row], columns=BASE_FEATURES)
        proba = float(self.model.predict_proba(frame)[0, 1])
        proba = min(max(proba, 0.0), 1.0)
        score = int(round(proba * 100))
        label = "Joined" if proba >= self.threshold else "Not Joined"
        reasons, reason_details, explanation_available = self._reasons_with_details(row)
        return {
            "probability_joined": proba,
            "score": score,
            "predicted_class": label,
            "threshold": self.threshold,
            "reasons": reasons,
            "reason_details": reason_details,
            "explanation_available": explanation_available,
            "suggested_action": _suggested_action(proba, self.threshold),
            "features": row,
        }

    def predict_batch(self, enquiries):
        """Score many enquiries with one vectorised model pass.

        Validation is identical to predict_one (same _validate). Probabilities
        and reasons come from the same transforms and averaging as the single
        path, computed for all rows at once instead of row by row. Order is
        preserved. Any invalid row raises ValueError (index included) before
        any scoring, so a bad batch never returns partial results silently.
        """
        if enquiries is None:
            raise TypeError("Enquiries must be a list")
        items = list(enquiries)
        if not items:
            return []
        rows = []
        for i, enquiry in enumerate(items):
            try:
                rows.append(self._validate(enquiry))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Row {i}: {exc}") from exc
        frame = pd.DataFrame(rows, columns=BASE_FEATURES)
        probas = self.model.predict_proba(frame)[:, 1]
        matrix_fields = None
        try:
            matrix_fields = self._contribution_matrix(frame)
        except Exception:
            matrix_fields = None
        results = []
        for i, row in enumerate(rows):
            proba = float(min(max(probas[i], 0.0), 1.0))
            if matrix_fields is not None:
                matrix, fields = matrix_fields
                contributions: dict[str, float] = {}
                for j, field in enumerate(fields):
                    contributions[field] = contributions.get(field, 0.0) + float(matrix[i, j])
            else:
                try:
                    contributions = self._contributions(row)
                except Exception:
                    contributions = {}
            reasons, reason_details, available = self._reasons_from_contribs(row, contributions)
            results.append({
                "probability_joined": proba,
                "score": int(round(proba * 100)),
                "predicted_class": "Joined" if proba >= self.threshold else "Not Joined",
                "threshold": self.threshold,
                "reasons": reasons,
                "reason_details": reason_details,
                "explanation_available": available,
                "suggested_action": _suggested_action(proba, self.threshold),
                "features": row,
            })
        return results


def get_predictor(model_path: str | Path = DEFAULT_MODEL_PATH) -> LeadScoringPredictor:
    return LeadScoringPredictor(model_path)
