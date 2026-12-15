/** Score pill: green when high, amber in the middle, slate when low. */
export default function ScoreBadge({ score }: { score: number }) {
  const style =
    score >= 60 ? "bg-emerald-100 text-emerald-800" : score >= 40 ? "bg-amber-100 text-amber-800" : "bg-slate-100 text-slate-700";
  return (
    <span className={`inline-flex min-w-11 items-center justify-center rounded-full px-2.5 py-0.5 text-sm font-bold ${style}`}>
      {score}
    </span>
  );
}
