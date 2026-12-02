import { useEffect, useState } from "react";
import { Activity, Gauge, Grid3x3, LayoutDashboard, ShieldCheck } from "lucide-react";
import { api, type Experiments, type Overview } from "./api";
import OverviewPage from "./pages/Overview";
import ScorePage from "./pages/Score";
import ExperimentsPage from "./pages/Experiments";
import OperationsPage from "./pages/Operations";

const PAGES = [
  { id: "overview", label: "Tổng quan", icon: LayoutDashboard },
  { id: "score", label: "Chấm điểm hồ sơ", icon: Gauge },
  { id: "experiments", label: "Kịch bản × phương pháp", icon: Grid3x3 },
  { id: "operations", label: "Vận hành & công bằng", icon: Activity },
] as const;
type PageId = (typeof PAGES)[number]["id"];

const current = (): PageId => {
  const id = window.location.hash.slice(1);
  return (PAGES.some((p) => p.id === id) ? id : "overview") as PageId;
};

export default function App() {
  const [page, setPage] = useState<PageId>(current);
  const [overview, setOverview] = useState<Overview | null>(null);
  const [experiments, setExperiments] = useState<Experiments | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const onHash = () => setPage(current());
    window.addEventListener("hashchange", onHash);
    api.overview().then(setOverview).catch((e) => setError(e.message));
    api.experiments().then(setExperiments).catch((e) => setError(e.message));
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[248px_1fr]">
      <aside className="border-b border-line bg-surface lg:sticky lg:top-0 lg:h-screen lg:border-b-0 lg:border-r">
        <div className="flex items-center gap-2.5 px-5 py-5">
          <div className="grid size-9 place-items-center rounded-xl bg-brand text-white">
            <ShieldCheck size={20} strokeWidth={2.2} />
          </div>
          <div>
            <div className="text-[14px] font-semibold leading-tight">BAF Fraud Demo</div>
            <div className="text-[12px] text-ink-3">Nhóm 7 · DS317.R11</div>
          </div>
        </div>
        <nav className="flex gap-1 overflow-x-auto px-3 pb-3 lg:flex-col lg:pb-0">
          {PAGES.map(({ id, label, icon: Icon }) => (
            <a key={id} href={`#${id}`}
              className={`flex shrink-0 items-center gap-2.5 rounded-lg px-3 py-2 text-[13.5px] font-medium transition ${
                page === id ? "bg-brand-soft text-brand" : "text-ink-2 hover:bg-page hover:text-ink"}`}>
              <Icon size={17} strokeWidth={2} />
              {label}
            </a>
          ))}
        </nav>
        <p className="mt-auto hidden px-5 pt-8 text-[12px] leading-relaxed text-ink-3 lg:block">
          Dữ liệu: Bank Account Fraud (Feedzai, NeurIPS 2022) – Base, 1 triệu hồ sơ mở tài khoản.
        </p>
      </aside>

      <main className="mx-auto w-full max-w-[1280px] px-5 py-7 lg:px-10">
        {page === "overview" && <OverviewPage overview={overview} experiments={experiments} error={error} />}
        {page === "score" && <ScorePage overview={overview} />}
        {page === "experiments" && <ExperimentsPage data={experiments} error={error} />}
        {page === "operations" && <OperationsPage overview={overview} experiments={experiments} error={error} />}
      </main>
    </div>
  );
}

export function PageHeader({ eyebrow, title, children }: { eyebrow: string; title: string; children?: React.ReactNode }) {
  return (
    <div className="mb-7">
      <div className="text-[12.5px] font-semibold uppercase tracking-wider text-brand">{eyebrow}</div>
      <h1 className="mt-1.5 text-[26px] font-semibold tracking-tight text-ink">{title}</h1>
      {children && <p className="mt-2 max-w-3xl text-[14.5px] leading-relaxed text-ink-2">{children}</p>}
    </div>
  );
}
