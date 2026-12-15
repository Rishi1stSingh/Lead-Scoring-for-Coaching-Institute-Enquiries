import { useState } from "react";
import { apiErrorMessage, predictEnquiry } from "../services/api";
import type { EnquiryInput, Prediction } from "../types/api";
import { BUDGETS, BATCHES, COURSES, FOLLOW_UP_COUNT_MAX, INTERESTS, LOCATIONS, RESPONSE_TIME_MINUTES_MAX, SOURCES } from "../data/v2Options";
import PriorityBadge from "./PriorityBadge";
import ScoreBadge from "./ScoreBadge";

const inputClass =
  "w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none";
const labelClass = "mb-1 block text-xs font-semibold text-slate-600";

function FieldError({ text }: { text?: string }) {
  if (!text) return null;
  return <p className="mt-1 text-xs font-medium text-red-600">{text}</p>;
}

/**
 * "Add new enquiry" form. It sends ONLY the ten predictive
 * features to POST /predict. No outcome, no enquiry_id.
 * The prediction always comes from the API — never calculated here.
 */
export default function NewEnquiryForm() {
  const [course, setCourse] = useState(COURSES[5]);
  const [source, setSource] = useState(SOURCES[3]);
  const [location, setLocation] = useState(LOCATIONS[1]);
  const [responseTime, setResponseTime] = useState("15");
  const [followUps, setFollowUps] = useState("2");
  const [demo, setDemo] = useState("1");
  const [callback, setCallback] = useState("0");
  const [budget, setBudget] = useState(BUDGETS[1]);
  const [interest, setInterest] = useState(INTERESTS[2]);
  const [batch, setBatch] = useState(BATCHES[2]);

  const [errors, setErrors] = useState<Record<string, string>>({});
  const [submitting, setSubmitting] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [success, setSuccess] = useState(false);

  function validate(): EnquiryInput | null {
    const next: Record<string, string> = {};
    const response = Number(responseTime);
    const follow = Number(followUps);
    if (responseTime.trim() === "" || Number.isNaN(response)) next.response = "Enter minutes as a number.";
    else if (response < 0) next.response = "Response time cannot be negative.";
    else if (response > RESPONSE_TIME_MINUTES_MAX) next.response = `Response time must be at most ${RESPONSE_TIME_MINUTES_MAX} minutes.`;
    if (followUps.trim() === "" || !Number.isInteger(follow)) next.followUps = "Enter a whole number.";
    else if (follow < 0) next.followUps = "Follow-up count cannot be negative.";
    else if (follow > FOLLOW_UP_COUNT_MAX) next.followUps = `Follow-up count must be at most ${FOLLOW_UP_COUNT_MAX}.`;
    setErrors(next);
    if (Object.keys(next).length > 0) return null;
    return {
      course, source, location,
      response_time_minutes: response,
      follow_up_count: follow,
      demo_attended: Number(demo),
      callback_requested: Number(callback),
      budget_range: budget,
      student_interest_level: interest,
      preferred_batch: batch,
    };
  }

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    setApiError(null);
    setResult(null);
    setSuccess(false);
    const payload = validate();
    if (!payload) return;
    setSubmitting(true);
    try {
      const prediction = await predictEnquiry(payload);
      setResult(prediction);
      setSuccess(true);
    } catch (err) {
      setApiError(apiErrorMessage(err));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <form onSubmit={onSubmit} className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm" noValidate>
        <h2 className="text-lg font-bold text-slate-900">Add a new enquiry</h2>
        <p className="mt-1 text-sm text-slate-500">
          All ten fields are sent to the API. The model scores the enquiry; this page never calculates a score itself.
        </p>
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <label>
            <span className={labelClass}>Course</span>
            <select className={inputClass} value={course} onChange={(e) => setCourse(e.target.value)}>
              {COURSES.map((c) => <option key={c}>{c}</option>)}
            </select>
          </label>
          <label>
            <span className={labelClass}>Source</span>
            <select className={inputClass} value={source} onChange={(e) => setSource(e.target.value)}>
              {SOURCES.map((s) => <option key={s}>{s}</option>)}
            </select>
          </label>
          <label>
            <span className={labelClass}>Location</span>
            <select className={inputClass} value={location} onChange={(e) => setLocation(e.target.value)}>
              {LOCATIONS.map((l) => <option key={l}>{l}</option>)}
            </select>
          </label>
          <label>
            <span className={labelClass}>Budget range</span>
            <select className={inputClass} value={budget} onChange={(e) => setBudget(e.target.value)}>
              {BUDGETS.map((b) => <option key={b}>{b}</option>)}
            </select>
          </label>
          <label>
            <span className={labelClass}>Response time (minutes)</span>
            <input className={inputClass} type="number" min={0} step="any" value={responseTime}
              onChange={(e) => setResponseTime(e.target.value)} />
            <FieldError text={errors.response} />
          </label>
          <label>
            <span className={labelClass}>Follow-up replies (count)</span>
            <input className={inputClass} type="number" min={0} step="1" value={followUps}
              onChange={(e) => setFollowUps(e.target.value)} />
            <FieldError text={errors.followUps} />
          </label>
          <label>
            <span className={labelClass}>Demo attended</span>
            <select className={inputClass} value={demo} onChange={(e) => setDemo(e.target.value)}>
              <option value="1">Yes — attended</option>
              <option value="0">No — did not attend</option>
            </select>
          </label>
          <label>
            <span className={labelClass}>Callback requested</span>
            <select className={inputClass} value={callback} onChange={(e) => setCallback(e.target.value)}>
              <option value="1">Yes — requested</option>
              <option value="0">No — not requested</option>
            </select>
          </label>
          <label>
            <span className={labelClass}>Student Interest Level (Counsellor Assessment)</span>
            <select className={inputClass} value={interest} onChange={(e) => setInterest(e.target.value)}>
              {INTERESTS.map((i) => <option key={i}>{i}</option>)}
            </select>
            <span className="mt-1 block text-xs leading-relaxed text-slate-500">
              Recorded by the counsellor during initial counselling, based on the student's questions, fee discussion and stated intent. Must be recorded before generating a prediction.
            </span>
          </label>
          <label>
            <span className={labelClass}>Preferred batch</span>
            <select className={inputClass} value={batch} onChange={(e) => setBatch(e.target.value)}>
              {BATCHES.map((b) => <option key={b}>{b}</option>)}
            </select>
          </label>
        </div>

        {apiError ? (
          <p className="mt-4 rounded-lg bg-red-50 p-3 text-sm font-medium text-red-700" role="alert">{apiError}</p>
        ) : null}

        <button
          type="submit"
          disabled={submitting}
          className="mt-5 w-full rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {submitting ? "Scoring…" : "Score this enquiry"}
        </button>
      </form>

      <div>
        {result ? (
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-lg font-bold text-slate-900">Prediction result</h3>
              <div className="flex items-center gap-2">
                <ScoreBadge score={result.score} />
                <PriorityBadge priority={result.priority} />
              </div>
            </div>
            {success ? <p className="mt-1 text-xs font-medium text-emerald-700">Prediction received from the API.</p> : null}
            <p className="mt-3 text-sm text-slate-600">
              Probability of joining: <strong className="text-slate-900">{(result.probability_joined * 100).toFixed(1)}%</strong>{" "}
              · Score: <strong className="text-slate-900">{result.score}/100</strong> · Class: {result.predicted_class}
            </p>
            <h4 className="mt-4 text-sm font-semibold uppercase tracking-wide text-slate-500">Why this score (top 3)</h4>
            <ul className="mt-2 space-y-2">
              {result.reason_details.map((r, i) => (
                <li key={i} className="text-sm text-slate-700">
                  <span className={`mr-2 rounded-full px-2 py-0.5 text-xs font-semibold ${
                    r.direction === "increases" ? "bg-emerald-100 text-emerald-800"
                    : r.direction === "decreases" ? "bg-red-100 text-red-800" : "bg-slate-100 text-slate-600"}`}>
                    {r.direction === "increases" ? "Raises" : r.direction === "decreases" ? "Lowers" : "Info"}
                  </span>
                  {r.text}
                </li>
              ))}
            </ul>
            <div className="mt-4 rounded-lg bg-indigo-50 p-3">
              <p className="text-xs font-semibold uppercase tracking-wide text-indigo-700">Suggested next action</p>
              <p className="mt-1 text-base font-bold text-indigo-900">{result.suggested_action}</p>
            </div>
          </section>
        ) : (
          <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-500">
            Fill the form and press “Score this enquiry”. The score, the three reasons and the next action will appear here.
          </div>
        )}
      </div>
    </div>
  );
}
