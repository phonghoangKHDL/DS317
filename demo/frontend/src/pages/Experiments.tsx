import { useMemo, useState } from "react";
import { Trophy } from "lucide-react";
import type { ExperimentRow, Experiments } from "../api";
import { Card, Chart, DIVERGING, INK, Loading, SEQ_BLUE, Segmented, Select, axisStyle } from "../components/ui";
import { METRICS, methodLabel, num, pct } from "../labels";
import { PageHeader } from "../components/ui";

const SUITE_ORDER = ["lightgbm", "xgboost", "lsr", "losses", "meta"];

type Cell = { mean: number; sd: number; n: number };

function aggregate(rows: ExperimentRow[], metric: string) {
  const groups = new Map<string, number[]>();
  for (const r of rows) {
    const v = (r as unknown as Record<string, number | null>)[metric];
    if (v === null || v === undefined || Number.isNaN(v)) continue;
    const key = `${r.method}|${r.version}`;
    groups.set(key, [...(groups.get(key) ?? []), v]);
  }
  const out = new Map<string, Cell>();
  for (const [key, xs] of groups) {
    const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
    const sd = Math.sqrt(xs.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, xs.length - 1));
    out.set(key, { mean, sd, n: xs.length });
  }
  return out;
}

export default function ExperimentsPage({ data, error }: { data: Experiments | null; error: string | null }) {
  const [month, setMonth] = useState<"7" | "6">("7");
  const [metricKey, setMetricKey] = useState("ap");
  const [pairIndex, setPairIndex] = useState(0);

  const metric = METRICS.find((m) => m.key === metricKey)!;
  const fmt = (x: number) => (metric.format === "pct" ? pct(x) : num(x));

  const view = useMemo(() => {
    if (!data) return null;
    const rows = data.rows.filter((r) => String(r.month) === month);
    const cells = aggregate(rows, metricKey);
    const suiteOf = new Map(rows.map((r) => [r.method, r.suite]));
    const methods = [...suiteOf.keys()].sort((a, b) =>
      SUITE_ORDER.indexOf(suiteOf.get(a)!) - SUITE_ORDER.indexOf(suiteOf.get(b)!) || a.localeCompare(b));
    const versions = data.expected_versions;
    const best = new Map<string, { method: string; cell: Cell }>();
    for (const v of versions) {
      for (const m of methods) {
        const c = cells.get(`${m}|${v}`);
        if (!c) continue;
        const cur = best.get(v);
        if (!cur || (metric.higherBetter ? c.mean > cur.cell.mean : c.mean < cur.cell.mean)) best.set(v, { method: m, cell: c });
      }
    }
    return { cells, methods, versions, best, suiteOf };
  }, [data, month, metricKey, metric.higherBetter]);

  if (!data || !view) return <Loading error={error} />;
  const { cells, methods, versions, best, suiteOf } = view;
  // Clip the colour scale to the 10th–100th percentile so a few outliers (e.g. LRE)
  // don't flatten every other cell into the same dark step; outliers saturate light.
  const values = [...cells.values()].map((c) => c.mean).sort((a, b) => a - b);
  const quantile = (q: number) => values[Math.min(values.length - 1, Math.floor(q * values.length))];
  const [lo, hi] = metric.higherBetter ? [quantile(0.1), values.at(-1)!] : [values[0], quantile(0.9)];

  const cellData = versions.flatMap((v, x) => methods.map((m, y) => {
    const c = cells.get(`${m}|${v}`);
    if (!c) return { value: [x, y, null], itemStyle: { color: "#f3f3f3" }, label: { color: INK.secondary } };
    const t = Math.min(1, Math.max(0, (c.mean - lo) / (hi - lo || 1)));
    const dark = metric.higherBetter ? t > 0.55 : t < 0.45;
    return { value: [x, y, c.mean], label: { color: dark ? "#ffffff" : INK.primary } };
  }));

  const heatmap = {
    grid: { left: 8, right: 16, top: 40, bottom: 8, containLabel: true },
    tooltip: {
      formatter: (p: { value: [number, number, number | null] }) => {
        const [x, y] = p.value;
        const c = cells.get(`${methods[y]}|${versions[x]}`);
        if (!c) return `<b>${methodLabel(methods[y])}</b> · ${versions[x]}<br/>Chưa có kết quả`;
        return `<b>${methodLabel(methods[y])}</b> · ${versions[x]}<br/>${metric.label}: <b>${fmt(c.mean)}</b>` +
          `<br/>Độ lệch giữa ${c.n} seed: ±${fmt(c.sd)}`;
      },
    },
    xAxis: { type: "category", position: "top", data: versions, ...axisStyle, axisLine: { show: false },
      axisLabel: { color: INK.primary, fontSize: 13, fontWeight: 600 } },
    yAxis: { type: "category", inverse: true, data: methods.map(methodLabel), ...axisStyle, axisLine: { show: false } },
    visualMap: { show: false, min: lo, max: hi, inRange: { color: metric.higherBetter ? SEQ_BLUE : [...SEQ_BLUE].reverse() } },
    series: [{
      type: "heatmap",
      data: cellData,
      itemStyle: { borderColor: "#ffffff", borderWidth: 2, borderRadius: 4 },
      label: {
        show: true, fontSize: 11.5,
        formatter: (p: { value: [number, number, number | null] }) => {
          const [x, y, v] = p.value;
          if (v === null) return "—";
          const isBest = best.get(versions[x])?.method === methods[y];
          return `${isBest ? "★ " : ""}${metric.format === "pct" ? pct(v, 0) : num(v)}`;
        },
      },
      emphasis: { itemStyle: { borderColor: INK.primary, borderWidth: 1.5 } },
    }],
  };

  const pair = data.pairs[pairIndex];
  const pairRows = methods.map((m) => {
    const a = cells.get(`${m}|${pair.a}`), b = cells.get(`${m}|${pair.b}`);
    return a && b ? { method: m, a: a.mean, b: b.mean, delta: b.mean - a.mean } : null;
  }).filter((x): x is NonNullable<typeof x> => x !== null).sort((x, y) => y.delta - x.delta);
  const better = pairRows.filter((r) => (metric.higherBetter ? r.delta > 0 : r.delta < 0)).length;

  const pairChart = {
    grid: { left: 8, right: 64, top: 8, bottom: 8, containLabel: true },
    tooltip: {
      formatter: (p: { dataIndex: number }) => {
        const r = pairRows[p.dataIndex];
        return `<b>${methodLabel(r.method)}</b><br/>${pair.a}: ${fmt(r.a)}<br/>${pair.b}: ${fmt(r.b)}` +
          `<br/>Chênh lệch: <b>${r.delta > 0 ? "+" : ""}${fmt(r.delta)}</b>`;
      },
    },
    xAxis: { type: "value", ...axisStyle },
    yAxis: { type: "category", inverse: true, data: pairRows.map((r) => methodLabel(r.method)), ...axisStyle, axisLine: { show: false } },
    series: [{
      type: "bar", barWidth: 12,
      data: pairRows.map((r) => {
        const good = metric.higherBetter ? r.delta > 0 : r.delta < 0;
        return { value: r.delta, itemStyle: { color: good ? DIVERGING.pos : DIVERGING.neg,
          borderRadius: r.delta > 0 ? [0, 4, 4, 0] : [4, 0, 0, 4] } };
      }),
      label: { show: true, position: "right", fontSize: 11, color: INK.secondary,
        formatter: (p: { value: number }) => `${p.value > 0 ? "+" : ""}${metric.format === "pct" ? pct(p.value) : num(p.value, 4)}` },
      markLine: { symbol: "none", silent: true, lineStyle: { color: INK.axis, type: "solid" }, data: [{ xAxis: 0 }], label: { show: false } },
    }],
  };

  return (
    <>
      <PageHeader eyebrow="Kết quả thực nghiệm" title="Kịch bản xử lý × phương pháp">
        Mỗi phiên bản dữ liệu là một tổ hợp kịch bản xử lý giá trị thiếu và mất cân bằng lớp. 22 phương pháp được chạy
        trên từng phiên bản (3 seed) để trả lời: phương pháp nào phù hợp với phiên bản dữ liệu nào?
      </PageHeader>

      <div className="mb-6 flex flex-wrap items-center gap-3">
        <Segmented value={month} onChange={setMonth}
          options={[{ value: "7", label: "Tháng 7 · đánh giá" }, { value: "6", label: "Tháng 6 · xác thực" }]} />
        <Select value={metricKey} onChange={setMetricKey}>
          {METRICS.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}
        </Select>
      </div>

      <div className="mb-6 grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        {versions.map((v) => {
          const s = data.scenarios[v];
          const has = data.versions.includes(v);
          const b = best.get(v);
          return (
            <div key={v} className={`rounded-xl p-3.5 ring-1 ${has ? "bg-surface ring-black/[0.06]" : "bg-page ring-dashed ring-black/[0.1]"}`}>
              <div className="flex items-center justify-between">
                <span className="text-[15px] font-semibold">{v}</span>
                {!has && <span className="rounded bg-[#fff4d6] px-1.5 py-0.5 text-[11px] font-medium text-[#8a5a00]">chưa có</span>}
              </div>
              <div className="mt-1.5 text-[12px] leading-snug text-ink-2">{s.missing}</div>
              <div className="text-[12px] leading-snug text-ink-2">
                {s.imbalance}{s.ratio ? ` · d = ${s.ratio.toLocaleString("vi-VN")}` : ""}
              </div>
              {b && (
                <div className="mt-2.5 border-t border-line pt-2 text-[12px]">
                  <div className="flex items-center gap-1 text-ink-3"><Trophy size={12} /> Tốt nhất</div>
                  <div className="font-medium text-ink">{methodLabel(b.method)}</div>
                  <div className="tabular text-ink-2">{fmt(b.cell.mean)}</div>
                </div>
              )}
            </div>
          );
        })}
      </div>

      <Card title={`${metric.label} trung bình 3 seed · tháng ${month}`}
        subtitle={<>Màu đậm hơn = tốt hơn. ★ = phương pháp tốt nhất của phiên bản đó. Rê chuột để xem độ lệch giữa các seed.
          Phương pháp được nhóm theo họ: {SUITE_ORDER.map((s) => data.suites[s]).join(" · ")}.</>}>
        <Chart option={heatmap} height={Math.max(420, methods.length * 27 + 60)} />
      </Card>

      <Card className="mt-6" title="So sánh từng cặp kịch bản"
        subtitle="Mỗi cặp chỉ khác nhau một quyết định xử lý dữ liệu, nên chênh lệch cho biết tác động của riêng quyết định đó."
        action={
          <Select value={String(pairIndex)} onChange={(v) => setPairIndex(Number(v))}>
            {data.pairs.map((p, i) => <option key={i} value={i}>{p.a} → {p.b} · {p.question}</option>)}
          </Select>}>
        {pairRows.length ? (
          <>
            <p className="mb-3 text-[13.5px] text-ink-2">
              <b className="text-ink">{pair.b}</b> tốt hơn <b className="text-ink">{pair.a}</b> ở{" "}
              <b className="text-ink">{better}/{pairRows.length}</b> phương pháp.{" "}
              <span className="text-brand">Xanh</span> = {pair.b} tốt hơn, <span className="text-critical-ink">đỏ</span> = {pair.a} tốt hơn.
            </p>
            <Chart option={pairChart} height={pairRows.length * 24 + 30} />
          </>
        ) : (
          <p className="text-[13.5px] text-ink-2">Chưa đủ kết quả cho cặp này (thiếu {[pair.a, pair.b].filter((v) => !data.versions.includes(v)).join(", ")}).</p>
        )}
      </Card>

      <Card className="mt-6" title="Bảng số liệu" subtitle="Cùng dữ liệu với heatmap, dạng bảng để tra cứu.">
        <div className="overflow-auto">
          <table className="w-full text-[12.5px] tabular">
            <thead className="text-left text-ink-2">
              <tr><th className="py-2 pr-3 font-medium">Phương pháp</th><th className="py-2 pr-3 font-medium">Họ</th>
                {versions.map((v) => <th key={v} className="py-2 pr-3 text-right font-medium">{v}</th>)}</tr>
            </thead>
            <tbody>
              {methods.map((m) => (
                <tr key={m} className="border-t border-line">
                  <td className="py-1.5 pr-3 font-medium">{methodLabel(m)}</td>
                  <td className="py-1.5 pr-3 text-ink-2">{data.suites[suiteOf.get(m)!]}</td>
                  {versions.map((v) => {
                    const c = cells.get(`${m}|${v}`);
                    const isBest = best.get(v)?.method === m;
                    return <td key={v} className={`py-1.5 pr-3 text-right ${isBest ? "font-semibold text-brand" : ""}`}>{c ? fmt(c.mean) : "—"}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
