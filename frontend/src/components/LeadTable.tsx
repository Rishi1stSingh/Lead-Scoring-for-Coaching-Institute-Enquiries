import type { Prediction, SampleLead } from "../types/api";
import PriorityBadge from "./PriorityBadge";
import ScoreBadge from "./ScoreBadge";

interface Props {
  leads: SampleLead[]; // already filtered and sorted (score desc)
  predictions: Map<number, Prediction>;
  selectedId: number | null;
  onSelect: (id: number) => void;
}

/** Enquiry table. Rows without a prediction show an em dash. */
export default function LeadTable({ leads, predictions, selectedId, onSelect }: Props) {
  if (leads.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-500">
        No enquiries match these filters. Try clearing the search or widening the score range.
      </div>
    );
  }
  return (
    <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-sm">
      <table className="min-w-full text-left text-sm">
        <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-500">
          <tr>
            <th className="px-4 py-3">Enquiry ID</th>
            <th className="px-4 py-3">Course</th>
            <th className="px-4 py-3">Source</th>
            <th className="px-4 py-3">Location</th>
            <th className="px-4 py-3">Score</th>
            <th className="px-4 py-3">Priority</th>
            <th className="px-4 py-3">Suggested next action</th>
          </tr>
        </thead>
        <tbody>
          {leads.map((lead) => {
            const pred = predictions.get(lead.enquiry_id);
            const selected = lead.enquiry_id === selectedId;
            return (
              <tr
                key={lead.enquiry_id}
                onClick={() => onSelect(lead.enquiry_id)}
                className={`cursor-pointer border-t border-slate-100 hover:bg-indigo-50 ${selected ? "bg-indigo-50" : ""}`}
              >
                <td className="px-4 py-3 font-medium text-slate-900">#{lead.enquiry_id}</td>
                <td className="px-4 py-3">{lead.course}</td>
                <td className="px-4 py-3">{lead.source}</td>
                <td className="px-4 py-3">{lead.location}</td>
                <td className="px-4 py-3">{pred ? <ScoreBadge score={pred.score} /> : "—"}</td>
                <td className="px-4 py-3">{pred ? <PriorityBadge priority={pred.priority} /> : "—"}</td>
                <td className="px-4 py-3 text-slate-600">{pred ? pred.suggested_action : "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
