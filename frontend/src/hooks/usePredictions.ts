import { useCallback, useEffect, useRef, useState } from "react";
import { apiErrorMessage, predictBatch } from "../services/api";
import type { EnquiryInput, Prediction, SampleLead } from "../types/api";

// Strip display-only fields. The API accepts only the ten features;
// sending enquiry_id or outcome returns HTTP 422.
function toInput(lead: SampleLead): EnquiryInput {
  return {
    course: lead.course,
    source: lead.source,
    location: lead.location,
    response_time_minutes: lead.response_time_minutes,
    follow_up_count: lead.follow_up_count,
    demo_attended: lead.demo_attended,
    callback_requested: lead.callback_requested,
    budget_range: lead.budget_range,
    student_interest_level: lead.student_interest_level,
    preferred_batch: lead.preferred_batch,
  };
}

/**
 * Scores every sample lead once on load (small demo set, 50 rows).
 * If the API is down, predictions stay null and the UI shows the
 * error banner with a Retry button. Results are sorted by score.
 */
export function usePredictions(leads: SampleLead[]) {
  const [predictions, setPredictions] = useState<Map<number, Prediction>>(new Map());
  const [loading, setLoading] = useState(true);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const started = useRef(false);
  const startedAt = useRef(0);

  const run = useCallback(async () => {
    setLoading(true);
    setError(null);
    setElapsedMs(0);
    startedAt.current = Date.now();
    const tick = window.setInterval(() => setElapsedMs(Date.now() - startedAt.current), 250);
    try {
      // ONE batch request for all sample leads (real API results, same model).
      const results = await predictBatch(leads.map(toInput));
      setPredictions(new Map(results.map((p, i) => [leads[i].enquiry_id, p])));
    } catch (err) {
      setError(apiErrorMessage(err) + " Start the API on port 8000, then retry.");
    } finally {
      window.clearInterval(tick);
      setLoading(false);
    }
  }, [leads]);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    void run();
  }, [run]);

  const retry = useCallback(() => {
    started.current = false;
    void run();
  }, [run]);

  return { predictions, loading, error, retry, elapsedMs, total: leads.length };
}
