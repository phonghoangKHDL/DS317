import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Search, RotateCcw, Undo2, FlaskConical } from "lucide-react";
import { review, type Action, type CaseDetail, type Driver, type Level, type Queue } from "../api";
import { FEATURE_LABELS, FIELD_GROUPS, label } from "../labels";
import { Loading, Segmented } from "../components/ui";
import { ACTIONS, ActionBadge, LevelBadge, storedThreshold } from "./shared";

type LevelFilter = "all" | Level;
type StatusFilter = "pending" | "done" | "all";

const BINARY = new Set(["email_is_free", "phone_home_valid", "phone_mobile_valid", "has_other_cards",
  "foreign_request", "keep_alive_session"]);
const MISSING_WHEN_NEGATIVE = new Set(["prev_address_months_count", "current_address_months_count",
  "bank_months_count", "session_length_in_minutes", "device_distinct_emails_8w"]);

/** Raw dataset value → text an analyst can read. */
export function showValue(feature: string, raw: string | number | null | undefined): string {
  if (raw === null || raw === undefined || raw === "") return "không có";
  const n = Number(raw);
  if (BINARY.has(feature) && !Number.isNaN(n)) return n === 1 ? "Có" : "Không";
  if (MISSING_WHEN_NEGATIVE.has(feature) && n < 0) return "không khai báo";
  if (feature === "intended_balcon_amount" && n < 0) return "không khai báo";
  if (feature === "income" || feature === "name_email_similarity")
    return n.toLocaleString("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (!Number.isNaN(n) && typeof raw !== "boolean" && String(raw).trim() !== "")
    return Number.isInteger(n) ? n.toLocaleString("vi-VN") : n.toLocaleString("vi-VN", { maximumFractionDigits: 2 });
  return String(raw);
}

const pct1 = (v: number) => `${(v * 100).toLocaleString("vi-VN", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}%`;

export default function QueuePage() {
  const [threshold] = useState(storedThreshold);
  const [queue, setQueue] = useState<Queue | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [level, setLevel] = useState<LevelFilter>("all");
  const [status, setStatus] = useState<StatusFilter>("pending");
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const [demo, setDemo] = useState(false);

  const load = useCallback(() => review.queue(threshold).then(setQueue).catch((e) => setError(e.message)), [threshold]);
  useEffect(() => { load(); }, [load]);

  const visible = useMemo(() => (queue?.cases ?? []).filter((c) =>
    (level === "all" || c.level === level) &&
    (status === "all" || (status === "done") === Boolean(c.decision)) &&
    (!query || c.id.toLowerCase().includes(query.trim().toLowerCase()))), [queue, level, status, query]);

  // keep a valid selection when filters change
  useEffect(() => {
    if (!visible.length) { setSelected(null); return; }
    if (!selected || !visible.some((c) => c.id === selected)) setSelected(visible[0].id);
  }, [visible, selected]);

  if (!queue) return <Loading error={error} />;

  const onDecided = async (id: string, action: Action | null, note: string) => {
    const index = visible.findIndex((c) => c.id === id);
    await review.decide(id, action, note);
    const next = await review.queue(threshold);
    setQueue(next);
    // auto-advance to the next pending case in the same list
    if (action && status === "pending") {
      const after = visible.slice(index + 1).concat(visible.slice(0, index)).find((c) => !c.decision && c.id !== id);
      setSelected(after?.id ?? null);
    }
  };

  const { day } = queue;
  const counts = { critical: 0, high: 0, review: 0 } as Record<Level, number>;
  queue.cases.forEach((c) => { counts[c.level] += 1; });

  return (
    <div className="space-y-5">
      <Kpis queue={queue} threshold={threshold} />

      <div className="flex flex-wrap items-center gap-3">
        <Segmented value={status} onChange={setStatus} options={[
          { value: "pending", label: `Chờ xử lý · ${day.pending}` },
          { value: "done", label: `Đã xử lý · ${day.decided}` },
          { value: "all", label: "Tất cả" },
        ]} />
        <Segmented value={level} onChange={setLevel} options={[
          { value: "all", label: "Mọi mức" },
          { value: "critical", label: `Rất cao · ${counts.critical}` },
          { value: "high", label: `Cao · ${counts.high}` },
          { value: "review", label: `Cần xem · ${counts.review}` },
        ]} />
        <label className="flex min-w-48 flex-1 items-center gap-2 rounded-lg bg-surface px-3 py-1.5 ring-1 ring-black/[0.1] focus-within:ring-2 focus-within:ring-brand">
          <Search className="size-4 text-ink-3" />
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Tìm mã hồ sơ, ví dụ HS-7000123"
            className="w-full bg-transparent text-[13px] outline-none placeholder:text-ink-3" />
        </label>
        <label className="flex cursor-pointer items-center gap-2 text-[13px] text-ink-2" title="Hiện nhãn thật của dữ liệu – chỉ dùng khi trình bày đồ án">
          <input type="checkbox" checked={demo} onChange={(e) => setDemo(e.target.checked)} className="accent-brand" />
          <FlaskConical className="size-4" /> Hiện đáp án (demo)
        </label>
        <button onClick={async () => { if (confirm("Xoá toàn bộ quyết định đã lưu trong ngày?")) { await review.reset(); load(); } }}
          className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[13px] text-ink-2 hover:bg-black/[0.04] hover:text-ink">
          <RotateCcw className="size-3.5" /> Làm lại từ đầu
        </button>
      </div>

      <div className="grid gap-5 lg:grid-cols-[minmax(300px,380px)_minmax(0,1fr)]">
        <CaseList cases={visible} selected={selected} onSelect={setSelected} />
        {selected
          ? <CaseView key={selected} id={selected} threshold={threshold} demo={demo} onDecided={onDecided}
              onMove={(step) => {
                const i = visible.findIndex((c) => c.id === selected);
                const target = visible[i + step];
                if (target) setSelected(target.id);
              }} />
          : <div className="grid h-72 place-items-center rounded-2xl bg-surface text-[14px] text-ink-2 ring-1 ring-black/[0.06]">
              {status === "pending" && day.pending === 0 ? "Đã xử lý hết hàng đợi hôm nay 🎉" : "Không có hồ sơ nào khớp bộ lọc."}
            </div>}
      </div>
    </div>
  );
}

function Kpis({ queue, threshold }: { queue: Queue; threshold: number | undefined }) {
  const { day } = queue;
  const done = day.flagged ? day.decided / day.flagged : 0;
  return (
    <div className="grid gap-3 sm:grid-cols-3">
      <Kpi label="Hồ sơ nộp trong ngày" value={day.n.toLocaleString("vi-VN")}
        hint="Ngày mô phỏng, lấy ngẫu nhiên từ tháng 7" />
      <Kpi label="Bị mô hình giữ lại" value={day.flagged.toLocaleString("vi-VN")}
        hint={<>{pct1(day.flagged / day.n)} số hồ sơ · ngưỡng {threshold ? "tuỳ chỉnh" : "mặc định"} {(queue.threshold * 100).toLocaleString("vi-VN", { maximumFractionDigits: 2 })}%</>} />
      <div className="rounded-2xl bg-surface px-5 py-4 ring-1 ring-black/[0.06]">
        <div className="text-[12px] font-medium uppercase tracking-wide text-ink-3">Đã xử lý</div>
        <div className="mt-2 text-[28px] font-semibold leading-none text-ink tabular">
          {day.decided.toLocaleString("vi-VN")}<span className="text-[16px] font-medium text-ink-3"> / {day.flagged.toLocaleString("vi-VN")}</span>
        </div>
        <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-page" role="progressbar" aria-valuenow={Math.round(done * 100)} aria-valuemin={0} aria-valuemax={100}>
          <div className="h-full rounded-full bg-brand transition-all" style={{ width: `${done * 100}%` }} />
        </div>
        <div className="mt-2 flex flex-wrap gap-1.5 text-[12.5px] leading-snug text-ink-2">
          {(Object.keys(ACTIONS) as Action[]).map((a) => day.by_action[a] > 0 &&
            <span key={a} className="tabular">{ACTIONS[a].short}: {day.by_action[a]}</span>)}
          {day.decided === 0 && "Chưa xử lý hồ sơ nào"}
        </div>
      </div>
    </div>
  );
}

function Kpi({ label: l, value, hint }: { label: string; value: string; hint: React.ReactNode }) {
  return (
    <div className="rounded-2xl bg-surface px-5 py-4 ring-1 ring-black/[0.06]">
      <div className="text-[12px] font-medium uppercase tracking-wide text-ink-3">{l}</div>
      <div className="mt-2 text-[28px] font-semibold leading-none text-ink tabular">{value}</div>
      <div className="mt-2 text-[12.5px] leading-snug text-ink-2">{hint}</div>
    </div>
  );
}

function CaseList({ cases, selected, onSelect }: {
  cases: Queue["cases"]; selected: string | null; onSelect: (id: string) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    ref.current?.querySelector<HTMLElement>(`[data-id="${selected}"]`)?.scrollIntoView({ block: "nearest" });
  }, [selected]);
  return (
    <div className="overflow-hidden rounded-2xl bg-surface ring-1 ring-black/[0.06]">
      <div className="border-b border-line px-4 py-2.5 text-[12px] font-medium text-ink-3">
        {cases.length} hồ sơ · xếp theo mức rủi ro giảm dần
      </div>
      <div ref={ref} className="max-h-[calc(100vh-290px)] min-h-72 overflow-y-auto">
        {cases.map((c) => (
          <button key={c.id} data-id={c.id} onClick={() => onSelect(c.id)}
            className={`block w-full border-b border-line/70 px-4 py-3 text-left transition last:border-b-0 ${
              c.id === selected ? "bg-brand-soft/70 shadow-[inset_3px_0_0_var(--color-brand)]" : "hover:bg-page"}`}>
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-[13px] font-medium text-ink">{c.id}</span>
              <span className="text-[13px] font-semibold text-ink tabular">{pct1(c.probability)}</span>
            </div>
            <div className="mt-1.5 flex items-center gap-1.5">
              <LevelBadge level={c.level} compact />
              {c.decision && <ActionBadge action={c.decision.action} />}
              <span className="ml-auto text-[12px] text-ink-3 tabular">{c.submitted_at}</span>
            </div>
            {c.reasons[0] && (
              <div className="mt-1.5 truncate text-[12px] text-ink-2">
                {c.reasons.map((r) => label(r)).join(" · ")}
              </div>
            )}
          </button>
        ))}
      </div>
    </div>
  );
}

function CaseView({ id, threshold, demo, onDecided, onMove }: {
  id: string; threshold: number | undefined; demo: boolean;
  onDecided: (id: string, action: Action | null, note: string) => Promise<void>;
  onMove: (step: number) => void;
}) {
  const [detail, setDetail] = useState<CaseDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    review.case(id, threshold).then((d) => { setDetail(d); setNote(d.decision?.note ?? ""); })
      .catch((e) => setError(e.message));
  }, [id, threshold]);

  const decide = useCallback(async (action: Action | null) => {
    setBusy(true);
    try { await onDecided(id, action, action ? note : ""); } finally { setBusy(false); }
    if (!action) setDetail((d) => d && { ...d, decision: null });
  }, [id, note, onDecided]);

  // keyboard: A/V/R decide, J/K or ↓/↑ move — ignored while typing a note
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement || e.ctrlKey || e.metaKey) return;
      const k = e.key.toLowerCase();
      const action = (Object.keys(ACTIONS) as Action[]).find((a) => ACTIONS[a].key.toLowerCase() === k);
      if (action && !busy) { e.preventDefault(); decide(action); }
      if (k === "j" || e.key === "ArrowDown") { e.preventDefault(); onMove(1); }
      if (k === "k" || e.key === "ArrowUp") { e.preventDefault(); onMove(-1); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [decide, onMove, busy]);

  if (!detail) return <div className="rounded-2xl bg-surface ring-1 ring-black/[0.06]"><Loading error={error} /></div>;

  const up = detail.drivers.filter((d) => d.contribution > 0);
  const down = detail.drivers.filter((d) => d.contribution < 0);

  return (
    <div className="space-y-4">
      {/* header */}
      <section className="rounded-2xl bg-surface p-6 ring-1 ring-black/[0.06]">
        <div className="flex flex-wrap items-start justify-between gap-6">
          <div>
            <div className="flex items-center gap-2">
              <h2 className="font-mono text-[20px] font-semibold text-ink">{detail.id}</h2>
              <LevelBadge level={detail.level} />
            </div>
            <p className="mt-1.5 text-[13px] text-ink-2">
              Nộp lúc {detail.submitted_at} · {detail.age} tuổi · kênh {detail.source === "INTERNET" ? "Internet" : "Tele-app"} · thiết bị {detail.device_os}
            </p>
          </div>
          <div className="text-right">
            <div className="text-[12px] font-medium uppercase tracking-wide text-ink-3">Xác suất gian lận</div>
            <div className="mt-1 text-[34px] font-semibold leading-none text-ink tabular">{pct1(detail.probability)}</div>
            <div className="mt-1.5 text-[12.5px] text-ink-2">gấp <b className="text-ink">{detail.risk_ratio.toLocaleString("vi-VN", { maximumFractionDigits: 1 })}</b> lần ngưỡng giữ lại</div>
          </div>
        </div>
        {demo && (
          <div className={`mt-4 rounded-lg px-3 py-2 text-[13px] font-medium ${
            detail.label ? "bg-critical-soft text-critical-ink" : "bg-good-soft text-good-ink"}`}>
            Đáp án trong dữ liệu: {detail.label ? "hồ sơ GIAN LẬN" : "hồ sơ hợp lệ"}
          </div>
        )}
      </section>

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_300px]">
        {/* reasons */}
        <section className="rounded-2xl bg-surface p-6 ring-1 ring-black/[0.06]">
          <h3 className="text-[15px] font-semibold text-ink">Vì sao hồ sơ bị giữ lại?</h3>
          <p className="mt-1 text-[13px] text-ink-2">Những đặc điểm đẩy điểm rủi ro lên (đỏ) hoặc kéo xuống (xanh) nhiều nhất, theo SHAP của mô hình.</p>
          <ReasonBars title="Làm tăng rủi ro" drivers={up} max={Math.max(...detail.drivers.map((d) => Math.abs(d.contribution)))} />
          {down.length > 0 && <ReasonBars title="Làm giảm rủi ro" drivers={down} max={Math.max(...detail.drivers.map((d) => Math.abs(d.contribution)))} />}
        </section>

        {/* decision */}
        <section className="h-fit rounded-2xl bg-surface p-5 ring-1 ring-black/[0.06] xl:sticky xl:top-20">
          <h3 className="text-[15px] font-semibold text-ink">Quyết định</h3>
          {detail.decision ? (
            <div className="mt-3 space-y-2 text-[13px] text-ink-2">
              <div className="flex items-center gap-2"><ActionBadge action={detail.decision.action} /> lúc {detail.decision.at}</div>
              {detail.decision.note && <p className="rounded-lg bg-page px-3 py-2 text-ink">{detail.decision.note}</p>}
              <button disabled={busy} onClick={() => decide(null)}
                className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-ink-2 hover:bg-black/[0.04] hover:text-ink">
                <Undo2 className="size-3.5" /> Huỷ quyết định
              </button>
            </div>
          ) : (
            <>
              <textarea value={note} onChange={(e) => setNote(e.target.value)} rows={3} maxLength={500}
                placeholder="Ghi chú cho hồ sơ (không bắt buộc)"
                className="mt-3 w-full resize-none rounded-lg bg-page px-3 py-2 text-[13px] outline-none ring-1 ring-black/[0.08] focus:ring-2 focus:ring-brand" />
              <div className="mt-3 space-y-2">
                {(Object.keys(ACTIONS) as Action[]).map((a) => {
                  const { label: l, key, icon: Icon, tone } = ACTIONS[a];
                  return (
                    <button key={a} disabled={busy} onClick={() => decide(a)}
                      className={`flex w-full items-center gap-2 rounded-lg px-3 py-2 text-[13.5px] font-medium transition disabled:opacity-50 ${tone}`}>
                      <Icon className="size-4" strokeWidth={2.4} /> {l}
                      <kbd className="ml-auto rounded bg-surface/80 px-1.5 text-[11px] font-semibold ring-1 ring-black/[0.08]">{key}</kbd>
                    </button>
                  );
                })}
              </div>
            </>
          )}
          <p className="mt-4 text-[11.5px] leading-relaxed text-ink-3">Phím tắt: A / V / R để quyết định, J / K hoặc ↓ / ↑ để chuyển hồ sơ.</p>
        </section>
      </div>

      {/* full record */}
      <section className="rounded-2xl bg-surface p-6 ring-1 ring-black/[0.06]">
        <h3 className="text-[15px] font-semibold text-ink">Thông tin hồ sơ</h3>
        <div className="mt-4 grid gap-x-8 gap-y-5 md:grid-cols-2">
          {FIELD_GROUPS.map((g) => (
            <div key={g.title}>
              <div className="mb-1.5 text-[12px] font-semibold uppercase tracking-wide text-ink-3">{g.title}</div>
              <dl className="divide-y divide-line/70">
                {g.fields.map((f) => {
                  const flagged = up.some((d) => d.feature === f);
                  return (
                    <div key={f} className="flex items-baseline justify-between gap-4 py-1.5 text-[13px]">
                      <dt className={flagged ? "font-medium text-critical-ink" : "text-ink-2"}>{FEATURE_LABELS[f] ?? f}</dt>
                      <dd className="text-right text-ink tabular">{showValue(f, detail.record[f])}</dd>
                    </div>
                  );
                })}
              </dl>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

function ReasonBars({ title, drivers, max }: { title: string; drivers: Driver[]; max: number }) {
  if (!drivers.length) return null;
  const up = drivers[0].contribution > 0;
  return (
    <div className="mt-4">
      <div className="mb-1.5 text-[12px] font-semibold uppercase tracking-wide text-ink-3">{title}</div>
      <ul className="space-y-1.5">
        {drivers.map((d) => (
          <li key={d.feature} className="grid grid-cols-[minmax(0,1fr)_minmax(80px,38%)] items-center gap-3 text-[13px]">
            <span className="truncate text-ink">
              {label(d.feature)} <span className="text-ink-2">= {showValue(d.feature, d.value)}</span>
            </span>
            <span className="h-1.5 rounded-full bg-page">
              <span className={`block h-full rounded-full ${up ? "bg-critical" : "bg-brand"}`}
                style={{ width: `${Math.max(4, (Math.abs(d.contribution) / max) * 100)}%` }} />
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}
