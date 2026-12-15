import v2Config from "./v2Config.json";

// Frontend option lists and limits are GENERATED from the backend
// source of truth (src/data/v2_config.py -> generator_config.json).
// Regenerate with: uv run python scripts/export_frontend_v2_config.py
// A backend parity test fails the build if this JSON drifts.
// These lists are sorted for display only; order has no model effect.

export const COURSES: string[] = [...v2Config.courses].sort();
export const SOURCES: string[] = [...v2Config.sources].sort();
export const LOCATIONS: string[] = [...v2Config.locations].sort();
export const BUDGETS: string[] = [...v2Config.budget_ranges];
export const BATCHES: string[] = [...v2Config.preferred_batches].sort();
// Interest keeps its ordinal order (Low -> Very High). Never sort it.
export const INTERESTS: string[] = [...v2Config.interest_order];

export const RESPONSE_TIME_MINUTES_MAX = v2Config.response_time_minutes_max;
export const FOLLOW_UP_COUNT_MAX = v2Config.follow_up_count_max;
