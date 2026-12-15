const STYLES: Record<string, string> = {
  High: "bg-red-100 text-red-800",
  Medium: "bg-amber-100 text-amber-800",
  Low: "bg-slate-100 text-slate-700",
};

/** Small coloured pill for High / Medium / Low priority. */
export default function PriorityBadge({ priority }: { priority: string }) {
  const style = STYLES[priority] ?? STYLES.Low;
  return (
    <span className={`inline-flex rounded-full px-2.5 py-0.5 text-xs font-semibold ${style}`}>
      {priority}
    </span>
  );
}
