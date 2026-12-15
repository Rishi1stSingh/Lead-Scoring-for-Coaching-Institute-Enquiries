export interface FilterState {
  search: string;
  course: string;
  source: string;
  priority: string;
  minScore: string;
  maxScore: string;
}

interface Props {
  filters: FilterState;
  onChange: (next: FilterState) => void;
  courses: string[];
  sources: string[];
}

const inputClass =
  "w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none";

/** Search box plus course, source, priority and score-range filters. */
export default function Filters({ filters, onChange, courses, sources }: Props) {
  const set = (patch: Partial<FilterState>) => onChange({ ...filters, ...patch });
  return (
    <div className="grid grid-cols-1 gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:grid-cols-2 lg:grid-cols-6">
      <label className="lg:col-span-2">
        <span className="mb-1 block text-xs font-semibold text-slate-600">Search ID, course, location</span>
        <input
          className={inputClass}
          placeholder="e.g. 12 or Python"
          value={filters.search}
          onChange={(e) => set({ search: e.target.value })}
        />
      </label>
      <label>
        <span className="mb-1 block text-xs font-semibold text-slate-600">Course</span>
        <select className={inputClass} value={filters.course} onChange={(e) => set({ course: e.target.value })}>
          <option value="">All courses</option>
          {courses.map((c) => (
            <option key={c} value={c}>{c}</option>
          ))}
        </select>
      </label>
      <label>
        <span className="mb-1 block text-xs font-semibold text-slate-600">Source</span>
        <select className={inputClass} value={filters.source} onChange={(e) => set({ source: e.target.value })}>
          <option value="">All sources</option>
          {sources.map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>
      </label>
      <label>
        <span className="mb-1 block text-xs font-semibold text-slate-600">Priority</span>
        <select className={inputClass} value={filters.priority} onChange={(e) => set({ priority: e.target.value })}>
          <option value="">All priorities</option>
          <option>High</option>
          <option>Medium</option>
          <option>Low</option>
        </select>
      </label>
      <div className="grid grid-cols-2 gap-2">
        <label>
          <span className="mb-1 block text-xs font-semibold text-slate-600">Min score</span>
          <input className={inputClass} type="number" min={0} max={100} placeholder="0"
            value={filters.minScore} onChange={(e) => set({ minScore: e.target.value })} />
        </label>
        <label>
          <span className="mb-1 block text-xs font-semibold text-slate-600">Max score</span>
          <input className={inputClass} type="number" min={0} max={100} placeholder="100"
            value={filters.maxScore} onChange={(e) => set({ maxScore: e.target.value })} />
        </label>
      </div>
    </div>
  );
}
