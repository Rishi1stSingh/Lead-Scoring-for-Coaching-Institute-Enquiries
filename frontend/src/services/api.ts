import axios from "axios";
import type { EnquiryInput, Health, Prediction } from "../types/api";

// The API base URL is configured in ONE place: the VITE_API_URL environment
// variable (set in Vercel production to the Render backend URL).
// VITE_API_BASE_URL is still accepted for old local .env files.
// With no variable set, local development uses the FastAPI backend on
// localhost port 8000. A production build never falls back to localhost.
function resolveApiBase(): string {
  const raw =
    import.meta.env.VITE_API_URL ??
    import.meta.env.VITE_API_BASE_URL ??
    "";
  const base = String(raw).trim().replace(/\/+$/, "");
  if (base) return base;
  return import.meta.env.DEV ? "http://127.0.0.1:8000" : "";
}

const API_BASE = resolveApiBase();

const http = axios.create({ baseURL: API_BASE, timeout: 15000 });

/** Friendly error text. Never shows stack traces or server paths. */
export function apiErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    if (error.code === "ERR_NETWORK") {
      return "Cannot reach the API. Check your connection, then retry.";
    }
    if (error.code === "ECONNABORTED") {
      return "The API took too long to reply. Try again.";
    }
    const detail = (error.response?.data as { detail?: unknown } | undefined)?.detail;
    if (typeof detail === "string" && detail) return detail;
    if (Array.isArray(detail)) {
      // Pydantic validation errors: "field: message" lines.
      return detail
        .map((d) => {
          const item = d as { loc?: unknown[]; msg?: string };
          const field = Array.isArray(item.loc) ? String(item.loc[item.loc.length - 1]) : "";
          return field ? `${field}: ${item.msg ?? "invalid"}` : String(item.msg ?? "invalid");
        })
        .join("; ");
    }
    if (error.response?.status === 500) return "The server could not finish this prediction. Try again.";
    if (error.response?.status === 422) return "Some fields are invalid. Check the form and try again.";
    return "The request failed. Try again.";
  }
  return "Something went wrong. Try again.";
}

export async function fetchHealth(): Promise<Health> {
  const { data } = await http.get<Health>("/health");
  return data;
}

/** Score one enquiry. The argument must contain only the ten features. */
export async function predictEnquiry(input: EnquiryInput): Promise<Prediction> {
  const { data } = await http.post<Prediction>("/predict", input);
  return data;
}

const BATCH_TIMEOUT_MS = 15000;

/** Score many enquiries with ONE request. Returns predictions in input order.
 *  The dashboard uses this so 50 leads cost one round trip, not 50. */
export async function predictBatch(inputs: EnquiryInput[]): Promise<Prediction[]> {
  const { data } = await http.post<{ predictions: Prediction[]; count: number }>(
    "/predict-batch",
    { enquiries: inputs },
    { timeout: BATCH_TIMEOUT_MS },
  );
  return data.predictions;
}
