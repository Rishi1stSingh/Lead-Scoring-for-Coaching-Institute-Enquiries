import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Prediction, SampleLead } from "../types/api";

interface Props {
  leads: SampleLead[];
  predictions: Map<number, Prediction>;
}

const PRIORITY_COLORS: Record<string, string> = { High: "#dc2626", Medium: "#f59e0b", Low: "#94a3b8" };

/**
 * Two simple charts over the sample leads:
 * 1) count by priority, 2) average score by course.
 * Both read only from API predictions (score from probability).
 */
export default function Charts({ leads, predictions }: Props) {
  const priorityData = ["High", "Medium", "Low"].map((name) => ({
    name,
    count: leads.filter((l) => predictions.get(l.enquiry_id)?.priority === name).length,
  }));

  const byCourse = new Map<string, { total: number; n: number }>();
  for (const lead of leads) {
    const pred = predictions.get(lead.enquiry_id);
    if (!pred) continue;
    const cur = byCourse.get(lead.course) ?? { total: 0, n: 0 };
    cur.total += pred.score;
    cur.n += 1;
    byCourse.set(lead.course, cur);
  }
  const courseData = Array.from(byCourse.entries())
    .map(([course, v]) => ({ course, avg: Math.round(v.total / Math.max(v.n, 1)) }))
    .sort((a, b) => b.avg - a.avg);

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="text-sm font-semibold text-slate-900">Sample leads by priority</h3>
        <p className="text-xs text-slate-500">High ≥ 60 · Medium ≥ 40 (threshold) · Low below threshold</p>
        <div className="mt-2 h-56">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Tooltip />
              <Pie data={priorityData} dataKey="count" nameKey="name" outerRadius={80} label={({ name, value }: { name?: string; value?: number }) => `${name ?? ""}: ${value ?? 0}`}>
                {priorityData.map((d) => (
                  <Cell key={d.name} fill={PRIORITY_COLORS[d.name]} />
                ))}
              </Pie>
            </PieChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="text-sm font-semibold text-slate-900">Average score by course (sample)</h3>
        <p className="text-xs text-slate-500">Mean API score over the displayed synthetic sample leads.</p>
        <div className="mt-2 h-56">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={courseData} margin={{ left: 0, right: 8, top: 8, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="course" tick={{ fontSize: 11 }} interval={0} angle={-20} textAnchor="end" height={55} />
              <YAxis domain={[0, 100]} />
              <Tooltip />
              <Bar dataKey="avg" fill="#4f46e5" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  );
}
