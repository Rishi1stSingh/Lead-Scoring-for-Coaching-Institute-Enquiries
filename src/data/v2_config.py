"""Shared loader for V2 generator configuration (single source of truth).

`src/data/generator_config.json` is the ONLY place that defines the
supported V2 feature categories, interest ordering and numeric limits.
Preprocessing, the predictor and the API all load those values from
here. Nothing in this module is duplicated by hand elsewhere.

- Path is resolved relative to this file, never the working directory,
  so the app works from any launch directory.
- Config is loaded once at module import (module-level load below).
- Missing file, malformed JSON, missing keys or wrong types raise a
  clear error immediately. There is no silent fallback to hardcoded
  lists.
"""
from __future__ import annotations

import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent / "generator_config.json"

# Required key paths, checked before any value is used.
_REQUIRED = [
    ("courses",),
    ("sources",),
    ("locations",),
    ("response_time", "clip_max_minutes"),
    ("follow_up", "max_attempts"),
    ("counselling_features", "budget_range", "type"),
    ("counselling_features", "preferred_batch", "type"),
    ("counselling_features", "student_interest_level", "type"),
    ("outcome_model", "beta_interest"),
    ("outcome_model", "beta_budget"),
]


class V2ConfigError(RuntimeError):
    """Raised when generator_config.json is missing or invalid."""


# --- Feature schema (authoritative, defined once here) ---
# The ten approved V2 base features, in frozen production order.
# Categories/limits below are derived from the JSON; the feature
# names/groups are the approved production schema and live here so
# preprocessing, training, prediction and validation cannot drift.
BASE_FEATURES = [
    "course", "source", "location",
    "response_time_minutes", "follow_up_count",
    "demo_attended", "callback_requested",
    "budget_range", "student_interest_level", "preferred_batch",
]
# Preprocessing groups: one-hot categoricals, ordinal, numeric
# (binary demo/callback are scaled as numeric in the pipeline).
CAT_FEATURES = ["course", "source", "location", "budget_range", "preferred_batch"]
ORD_FEATURES = ["student_interest_level"]
NUM_FEATURES = ["response_time_minutes", "follow_up_count", "demo_attended", "callback_requested"]
# Predictor/API validation groups: every categorical string field
# (including the ordinal interest level), the two count/minute
# numerics, and the two binary fields.
CAT_COLS = ["course", "source", "location", "budget_range", "student_interest_level", "preferred_batch"]
NUM_COLS = ["response_time_minutes", "follow_up_count"]
BIN_COLS = ["demo_attended", "callback_requested"]
BINARY_VALUES = [0, 1]
RESPONSE_TIME_MINUTES_MIN = 0
FOLLOW_UP_COUNT_MIN = 0


def _validate_schema() -> None:
    groups = [CAT_FEATURES, ORD_FEATURES, NUM_FEATURES]
    flat = [c for g in groups for c in g]
    if sorted(flat) != sorted(BASE_FEATURES) or len(flat) != len(set(flat)):
        raise V2ConfigError(
            f"CAT/ORD/NUM feature groups must partition BASE_FEATURES exactly once: {flat} vs {BASE_FEATURES}"
        )
    if set(CAT_COLS) != set(CAT_FEATURES) | set(ORD_FEATURES):
        raise V2ConfigError("CAT_COLS must be CAT_FEATURES plus ORD_FEATURES")
    if set(NUM_COLS) | set(BIN_COLS) != set(NUM_FEATURES) or set(NUM_COLS) & set(BIN_COLS):
        raise V2ConfigError("NUM_COLS and BIN_COLS must partition NUM_FEATURES")
    if [c for c in BASE_FEATURES if c in CAT_COLS] != CAT_COLS:
        raise V2ConfigError("CAT_COLS order must follow BASE_FEATURES order")
    if [c for c in BASE_FEATURES if c in NUM_COLS] != NUM_COLS:
        raise V2ConfigError("NUM_COLS order must follow BASE_FEATURES order")
    if [c for c in BASE_FEATURES if c in BIN_COLS] != BIN_COLS:
        raise V2ConfigError("BIN_COLS order must follow BASE_FEATURES order")


_validate_schema()


def _parse_type_list(type_text: str, key_path: str) -> list[str]:
    """Parse 'categorical Below fees / Near fees / Above fees' style text.

    The config stores budget/batch/interest values inside the `type`
    string. Splitting on '/' after removing the leading kind word
    gives the exact ordered list.
    """
    parts = type_text.split(" ", 1)
    if len(parts) != 2 or "/" not in parts[1]:
        raise V2ConfigError(
            f"Config key '{key_path}' must look like "
            f"'<kind> value1/value2/...', got: {type_text!r}"
        )
    values = [p.strip() for p in parts[1].split("/")]
    if not values or any(not v for v in values):
        raise V2ConfigError(f"Config key '{key_path}' has empty values: {type_text!r}")
    return values


def _check_str_list(values, key_path: str) -> list[str]:
    if not isinstance(values, list) or not values:
        raise V2ConfigError(f"Config key '{key_path}' must be a non-empty list, got: {values!r}")
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise V2ConfigError(f"Config key '{key_path}' must contain non-empty strings, got: {values!r}")
    if len(values) != len(set(values)):
        raise V2ConfigError(f"Config key '{key_path}' has duplicates: {values!r}")
    return list(values)


def load_v2_config(path: Path | str | None = None) -> dict:
    """Load and validate generator_config.json.

    Raises V2ConfigError with a clear message if the file is missing,
    malformed, incomplete or has wrong types. Never falls back.
    """
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    if not cfg_path.exists():
        raise V2ConfigError(f"V2 generator config not found: {cfg_path}")
    try:
        raw = cfg_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise V2ConfigError(f"Cannot read V2 generator config {cfg_path}: {exc}") from exc
    try:
        cfg = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise V2ConfigError(f"V2 generator config is malformed JSON ({cfg_path}): {exc}") from exc
    if not isinstance(cfg, dict):
        raise V2ConfigError(f"V2 generator config must be a JSON object, got: {type(cfg).__name__}")
    for keys in _REQUIRED:
        node = cfg
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                raise V2ConfigError(
                    f"V2 generator config missing required key: {'.'.join(keys)} ({cfg_path})"
                )
            node = node[key]
    return cfg


def derived_values(cfg: dict) -> dict:
    """Extract the authoritative validation values from a loaded config.

    Courses/sources/locations are flat lists in the JSON. Interest
    order comes from `beta_interest` keys (insertion order = Low,
    Medium, High, Very High in the file) and is cross-checked against
    the parsed `type` list so neither can drift silently.
    """
    courses = _check_str_list(cfg["courses"], "courses")
    sources = _check_str_list(cfg["sources"], "sources")
    locations = _check_str_list(cfg["locations"], "locations")

    interest_from_type = _parse_type_list(
        cfg["counselling_features"]["student_interest_level"]["type"],
        "counselling_features.student_interest_level.type",
    )
    interest_from_beta = list(cfg["outcome_model"]["beta_interest"].keys())
    if interest_from_type != interest_from_beta:
        raise V2ConfigError(
            "Interest order mismatch in generator_config.json: "
            f"type gives {interest_from_type}, beta_interest gives {interest_from_beta}"
        )
    interest_order = interest_from_beta

    budget_from_type = _parse_type_list(
        cfg["counselling_features"]["budget_range"]["type"],
        "counselling_features.budget_range.type",
    )
    budget_from_beta = list(cfg["outcome_model"]["beta_budget"].keys())
    if budget_from_type != budget_from_beta:
        raise V2ConfigError(
            "Budget range mismatch in generator_config.json: "
            f"type gives {budget_from_type}, beta_budget gives {budget_from_beta}"
        )
    budget_ranges = budget_from_type

    batches = _parse_type_list(
        cfg["counselling_features"]["preferred_batch"]["type"],
        "counselling_features.preferred_batch.type",
    )

    response_max = cfg["response_time"]["clip_max_minutes"]
    followup_max = cfg["follow_up"]["max_attempts"]
    if isinstance(response_max, bool) or not isinstance(response_max, (int, float)) or response_max <= 0:
        raise V2ConfigError(f"response_time.clip_max_minutes must be a positive number, got: {response_max!r}")
    if isinstance(followup_max, bool) or not isinstance(followup_max, int) or followup_max < 0:
        raise V2ConfigError(f"follow_up.max_attempts must be a non-negative integer, got: {followup_max!r}")

    return {
        "courses": courses,
        "sources": sources,
        "locations": locations,
        "interest_order": interest_order,
        "interest_codes": {v: i for i, v in enumerate(interest_order)},
        "budget_ranges": budget_ranges,
        "budget_codes": {v: i for i, v in enumerate(budget_ranges)},
        "preferred_batches": batches,
        "response_time_minutes_min": RESPONSE_TIME_MINUTES_MIN,
        "response_time_minutes_max": response_max,
        "follow_up_count_min": FOLLOW_UP_COUNT_MIN,
        "follow_up_count_max": followup_max,
        "binary_values": list(BINARY_VALUES),
    }


# Loaded once at import. Importing preprocessing (or the API) fails
# loudly here if the config is broken, instead of serving wrong rules.
GENERATOR_CONFIG = load_v2_config()
DERIVED = derived_values(GENERATOR_CONFIG)

# Convenience module-level values for consumers that just need the
# numbers without reaching into DERIVED (e.g. frontend parity checks).
COURSES = DERIVED["courses"]
SOURCES = DERIVED["sources"]
LOCATIONS = DERIVED["locations"]
BUDGET_RANGES = DERIVED["budget_ranges"]
PREFERRED_BATCHES = DERIVED["preferred_batches"]
INTEREST_ORDER = DERIVED["interest_order"]
INTEREST_CODES = DERIVED["interest_codes"]
BUDGET_CODES = DERIVED["budget_codes"]
CATEGORY_VALUES = {
    "course": COURSES,
    "source": SOURCES,
    "location": LOCATIONS,
    "budget_range": BUDGET_RANGES,
    "student_interest_level": INTEREST_ORDER,
    "preferred_batch": PREFERRED_BATCHES,
}
RESPONSE_TIME_MINUTES_MAX = DERIVED["response_time_minutes_max"]
FOLLOW_UP_COUNT_MAX = DERIVED["follow_up_count_max"]
