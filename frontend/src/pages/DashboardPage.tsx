import { useEffect, useMemo, useState } from "react";
import Charts from "../components/Charts";
import Filters, { type FilterState } from "../components/Filters";
import LeadDetail from "../components/LeadDetail";
import LeadTable from "../components/LeadTable";
import StatCard from "../components/StatCard";
import { SAMPLE_LEADS } from "../data/sampleLeads";
import { usePredictions } from "../hooks/usePredictions";

/** Dashboard overview: stat cards, charts, filters, table, detail. */
export default function DashboardPage() {
  const { predictions, loading, error, retry, elapsedMs, total: totalLeads } = usePredictions(SAMPLE_LEADS);
  const [filters, setFilters] = useState<FilterState>({
    search: "", course: "", source: "", priority: "", minScore: "", maxScore: "",
  });
  const [selectedId, setSelectedId] = useState<number | null>(null);

  // Keep the first (highest-scoring) lead selected by default.
  useEffect(() => {
    if (selectedId === null && predictions.size > 0) {
      const sorted = [...SAMPLE_LEADS].sort(
        (a, b) => (predictions.get(b.enquiry_id)?.score ?? -1) - (predictions.get(a.enquiry_id)?.score ?? -1),
      );
      if (sorted[0]) setSelectedId(sorted[0].enquiry_id);
    }
  }, [predictions, selectedId]);

  const courses = useMemo(() => Array.from(new Set(SAMPLE_LEADS.map((l) => l.course))).sort(), []);
  const sources = useMemo(() => Array.from(new Set(SAMPLE_LEADS.map((l) => l.source))).sort(), []);

  const visible = useMemo(() => {
    const search = filters.search.trim().toLowerCase();
    const min = filters.minScore === "" ? null : Number(filters.minScore);
    const max = filters.maxScore === "" ? null : Number(filters.maxScore);
    const rows = SAMPLE_LEADS.filter((lead) => {
      const pred = predictions.get(lead.enquiry_id);
      if (search && !`${lead.enquiry_id} ${lead.course} ${lead.location}`.toLowerCase().includes(search)) return false;
      if (filters.course && lead.course !== filters.course) return false;
      if (filters.source && lead.source !== filters.source) return false;
      if (filters.priority && pred?.priority !== filters.priority) return false;
      if (min !== null && (pred === undefined || pred.score < min)) return false;
      if (max !== null && (pred === undefined || pred.score > max)) return false;
      return true;
    });
    // Default sort: highest score first.
    return rows.sort(
      (a, b) => (predictions.get(b.enquiry_id)?.score ?? -1) - (predictions.get(a.enquiry_id)?.score ?? -1),
    );
  }, [filters, predictions]);

  const scored = SAMPLE_LEADS.map((l) => predictions.get(l.enquiry_id)).filter(Boolean);
  const total = SAMPLE_LEADS.length;
  const highCount = scored.filter((p) => p!.priority === "High").length;
  const avgScore = scored.length ? Math.round(scored.reduce((s, p) => s + p!.score, 0) / scored.length) : 0;
  const joined = SAMPLE_LEADS.filter((l) => l.outcome === 1).length;
  const joinRate = total ? Math.round((joined / total) * 100) : 0;

  const selectedLead = SAMPLE_LEADS.find((l) => l.enquiry_id === selectedId) ?? null;
  const selectedPrediction = selectedLead ? predictions.get(selectedLead.enquiry_id) ?? null : null;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Lead scoring dashboard</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-600">
          Scores come from the frozen V2 model behind the FastAPI backend. This page shows synthetic sample
          enquiries only (hand-written cases plus development training rows). It never uses the consumed final-test set.
        </p>
      </div>

      {loading ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-600">
          <p>Loading predictions from the API…</p>
          <p className="mt-1 text-xs text-slate-500">
            Scoring {totalLeads} sample enquiries in one batch request ({(elapsedMs / 1000).toFixed(1)}s). If the backend is not running, this will time out in 10 seconds.
          </p>
        </div>
      ) : null}

      {error ? (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-200 bg-red-50 p-4">
          <p className="text-sm font-medium text-red-800">{error}</p>
          <button onClick={retry} className="rounded-lg bg-red-600 px-4 py-2 text-sm font-semibold text-white hover:bg-red-700">
            Retry
          </button>
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard label="Total enquiries (sample)" value={loading ? "…" : String(total)} hint="Synthetic sample data" />
        <StatCard label="High-priority enquiries" value={loading ? "…" : String(highCount)} hint="Score ≥ 60" />
        <StatCard label="Average lead score" value={loading ? "…" : String(avgScore)} hint="Mean of sample scores" />
        <StatCard label="Historical joining rate" value={loading ? "…" : `${joinRate}%`} hint="Sample outcomes only — not a live rate" />
      </div>

      {!loading && !error ? <Charts leads={SAMPLE_LEADS} predictions={predictions} /> : null}

      <Filters filters={filters} onChange={setFilters} courses={courses} sources={sources} />

      <div className="grid gap-6 xl:grid-cols-5">
        <div className="xl:col-span-3">
          <LeadTable leads={visible} predictions={predictions} selectedId={selectedId} onSelect={setSelectedId} />
        </div>
        <div className="xl:col-span-2">
          <LeadDetail lead={selectedLead} prediction={selectedPrediction} />
        </div>
      </div>

      <p className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs leading-relaxed text-amber-900">
        Demo note: all rows are synthetic. “Historical joining rate” describes this sample only. The model was trained
        on synthetic data and is not validated on real students.
      </p>
    </div>
  );
}
