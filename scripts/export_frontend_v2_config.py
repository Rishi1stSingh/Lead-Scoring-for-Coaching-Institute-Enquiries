"""Export frontend V2 constants from the backend source of truth.

Run from repo root after any backend config change:
    uv run python scripts/export_frontend_v2_config.py

Reads src/data/v2_config.py (backed by generator_config.json) and
writes frontend/src/data/v2Config.json. The frontend imports that
JSON; it never hand-defines its own lists. A test
(tests/test_v2_config_audit.py) fails if the two drift.
"""
from __future__ import annotations
import sys

import json
from pathlib import Path

if __package__ in (None, ""):
    # Direct run: add the project root so `src...` imports work.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.v2_config import DERIVED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend" / "src" / "data" / "v2Config.json"


def main() -> None:
    payload = {
        "courses": DERIVED["courses"],
        "sources": DERIVED["sources"],
        "locations": DERIVED["locations"],
        "budget_ranges": DERIVED["budget_ranges"],
        "preferred_batches": DERIVED["preferred_batches"],
        "interest_order": DERIVED["interest_order"],
        "response_time_minutes_max": DERIVED["response_time_minutes_max"],
        "follow_up_count_max": DERIVED["follow_up_count_max"],
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
