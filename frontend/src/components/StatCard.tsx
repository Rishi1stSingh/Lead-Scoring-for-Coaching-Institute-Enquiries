interface Props {
  label: string;
  value: string;
  hint?: string;
}

/** One headline number on the dashboard overview. */
export default function StatCard({ label, value, hint }: Props) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">{label}</p>
      <p className="mt-1 text-3xl font-bold text-slate-900">{value}</p>
      {hint ? <p className="mt-1 text-xs text-amber-700">{hint}</p> : null}
    </div>
  );
}
