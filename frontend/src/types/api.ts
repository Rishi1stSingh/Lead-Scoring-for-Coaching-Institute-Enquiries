// Types that mirror the FastAPI schemas exactly.
// EnquiryInput = POST /predict request body (ten features, no ids).
// Prediction = POST /predict response body.

export interface EnquiryInput {
  course: string;
  source: string;
  location: string;
  response_time_minutes: number;
  follow_up_count: number;
  demo_attended: number; // 0 or 1
  callback_requested: number; // 0 or 1
  budget_range: string;
  student_interest_level: string;
  preferred_batch: string;
}

export interface ReasonDetail {
  feature: string;
  label: string;
  value: string | number | null;
  direction: "increases" | "decreases" | "neutral";
  contribution: number;
  text: string;
}

export interface Prediction {
  probability_joined: number; // 0..1, calibrated model output
  score: number; // 0..100, round(probability * 100)
  predicted_class: "Joined" | "Not Joined";
  threshold: number;
  reasons: string[];
  reason_details: ReasonDetail[];
  suggested_action: string;
  priority: string; // High / Medium / Low (from API)
  explanation_available: boolean;
}

export interface Health {
  status: string;
  model_loaded: boolean;
  threshold: number | null;
  model_version: string | null;
}

// One row shown in the dashboard table. The outcome is historical
// sample information only; it is never sent to the API as an input.
export interface SampleLead extends EnquiryInput {
  enquiry_id: number;
  outcome: number; // 0 or 1, historical — display only
  prediction?: Prediction | null;
}
