import { useEffect, useState } from "react";
import { fetchHealth } from "./services/api";
import DashboardPage from "./pages/DashboardPage";
import NewEnquiryPage from "./pages/NewEnquiryPage";

type Page = "dashboard" | "new";

/**
 * App shell: header with API health pill and two tabs
 * (Dashboard / Add new enquiry). Routing is simple state —
 * no router library is needed for this two-page demo.
 */
export default function App() {
  const [page, setPage] = useState<Page>("dashboard");
  const [apiOk, setApiOk] = useState<boolean | null>(null);

  useEffect(() => {
    let alive = true;
    fetchHealth()
      .then((h) => { if (alive) setApiOk(h.model_loaded); })
      .catch(() => { if (alive) setApiOk(false); });
    return () => { alive = false; };
  }, []);

  const tabClass = (active: boolean) =>
    `rounded-lg px-4 py-2 text-sm font-semibold ${active ? "bg-indigo-600 text-white" : "bg-white text-slate-700 hover:bg-slate-100 border border-slate-300"}`;

  return (
    <div className="min-h-screen bg-slate-100">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div>
            <p className="text-base font-bold text-slate-900">Punjab Skills Academy</p>
            <p className="text-xs text-slate-500">Lead Scoring Dashboard · synthetic demo data</p>
          </div>
          <div className="flex items-center gap-3">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
                apiOk === null ? "bg-slate-100 text-slate-600" : apiOk ? "bg-emerald-100 text-emerald-800" : "bg-red-100 text-red-800"
              }`}
            >
              <span className={`h-2 w-2 rounded-full ${apiOk ? "bg-emerald-600" : apiOk === null ? "bg-slate-400" : "bg-red-600"}`} />
              {apiOk === null ? "API: checking…" : apiOk ? "API connected" : "API offline"}
            </span>
            <nav className="flex gap-2">
              <button className={tabClass(page === "dashboard")} onClick={() => setPage("dashboard")}>Dashboard</button>
              <button className={tabClass(page === "new")} onClick={() => setPage("new")}>Add new enquiry</button>
            </nav>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6">
        {page === "dashboard" ? <DashboardPage /> : <NewEnquiryPage />}
      </main>

      <footer className="border-t border-slate-200 bg-white py-4 text-center text-xs text-slate-500">
        Frozen V2 model (Logistic Regression C=0.01, sigmoid, threshold 0.40) · Synthetic data only · No real student data
      </footer>
    </div>
  );
}
