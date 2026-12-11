import { useEffect, useRef, type ReactNode } from "react";
import * as echarts from "echarts";

export function Card({ title, subtitle, action, children, className = "" }: {
  title?: ReactNode; subtitle?: ReactNode; action?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`rounded-2xl bg-surface ring-1 ring-black/[0.06] shadow-[0_1px_2px_rgba(0,0,0,0.04)] ${className}`}>
      {(title || action) && (
        <header className="flex items-start justify-between gap-4 px-6 pt-5">
          <div>
            {title && <h2 className="text-[15px] font-semibold text-ink">{title}</h2>}
            {subtitle && <p className="mt-1 text-[13px] leading-relaxed text-ink-2">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      <div className="px-6 pb-6 pt-4">{children}</div>
    </section>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: ReactNode }) {
  return (
    <div className="rounded-2xl bg-surface px-5 py-4 ring-1 ring-black/[0.06]">
      <div className="text-[12px] font-medium uppercase tracking-wide text-ink-3">{label}</div>
      <div className="mt-2 text-[28px] font-semibold leading-none text-ink">{value}</div>
      {hint && <div className="mt-2 text-[12.5px] leading-snug text-ink-2">{hint}</div>}
    </div>
  );
}

export function Segmented<T extends string>({ value, options, onChange }: {
  value: T; options: { value: T; label: string }[]; onChange: (v: T) => void;
}) {
  return (
    <div className="inline-flex rounded-lg bg-page p-0.5 ring-1 ring-black/[0.06]">
      {options.map((o) => (
        <button key={o.value} onClick={() => onChange(o.value)}
          className={`rounded-md px-3 py-1.5 text-[13px] font-medium transition ${
            value === o.value ? "bg-surface text-ink shadow-sm ring-1 ring-black/[0.06]" : "text-ink-2 hover:text-ink"}`}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Select({ value, onChange, children, className = "" }: {
  value: string; onChange: (v: string) => void; children: ReactNode; className?: string;
}) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)}
      className={`rounded-lg bg-surface px-3 py-1.5 text-[13px] text-ink ring-1 ring-black/[0.1] outline-none focus:ring-2 focus:ring-brand ${className}`}>
      {children}
    </select>
  );
}

export function Loading({ error }: { error?: string | null }) {
  return (
    <div className="grid h-64 place-items-center text-[14px] text-ink-2">
      {error ? <span className="text-critical-ink">Không tải được dữ liệu: {error}</span> : "Đang tải…"}
    </div>
  );
}

/** Thin ECharts wrapper with shared axis/tooltip styling. */
export function Chart({ option, height = 320 }: { option: echarts.EChartsCoreOption; height?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);
  useEffect(() => {
    if (!ref.current) return;
    chart.current = echarts.init(ref.current, undefined, { renderer: "svg" });
    const observer = new ResizeObserver(() => chart.current?.resize());
    observer.observe(ref.current);
    return () => { observer.disconnect(); chart.current?.dispose(); };
  }, []);
  useEffect(() => {
    chart.current?.setOption({ ...BASE_OPTION, ...option }, true);
  }, [option]);
  return <div ref={ref} style={{ height }} className="w-full" />;
}

export const INK = { primary: "#191919", secondary: "#666666", grid: "#e7e7e7", axis: "#c2c2c2" };
export const SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
export const SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
export const DIVERGING = { neg: "#dc3c3d", mid: "#efefef", pos: "#1b64be" };

const BASE_OPTION = {
  textStyle: { fontFamily: "Inter, system-ui, Segoe UI, sans-serif", color: INK.secondary },
  tooltip: {
    backgroundColor: "#ffffff", borderColor: "rgba(11,11,11,0.10)", borderWidth: 1,
    padding: [8, 12], textStyle: { color: INK.primary, fontSize: 12.5 },
    extraCssText: "box-shadow:0 6px 24px rgba(0,0,0,0.08);border-radius:10px;",
  },
  animationDuration: 400,
};

export const axisStyle = {
  axisLine: { lineStyle: { color: INK.axis } },
  axisTick: { show: false },
  axisLabel: { color: INK.secondary, fontSize: 12 },
  splitLine: { lineStyle: { color: INK.grid } },
  nameTextStyle: { color: INK.secondary, fontSize: 12 },
};

export function PageHeader({ eyebrow, title, children }: { eyebrow: string; title: string; children?: ReactNode }) {
  return (
    <div className="mb-7">
      <div className="text-[12.5px] font-semibold uppercase tracking-wider text-brand">{eyebrow}</div>
      <h1 className="mt-1.5 text-[26px] font-semibold tracking-tight text-ink">{title}</h1>
      {children && <p className="mt-2 max-w-3xl text-[14.5px] leading-relaxed text-ink-2">{children}</p>}
    </div>
  );
}
