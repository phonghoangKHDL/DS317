import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, Check } from "lucide-react";
import { review, type ThresholdCurve } from "../api";
import { Chart, INK, Loading, SERIES, axisStyle } from "../components/ui";
import { storeThreshold, storedThreshold } from "./shared";

const pct = (v: number, d = 1) => `${(v * 100).toLocaleString("vi-VN", { maximumFractionDigits: d })}%`;

export default function ThresholdPage() {
  const [data, setData] = useState<ThresholdCurve | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [index, setIndex] = useState(0);
  const [saved, setSaved] = useState(storedThreshold);

  useEffect(() => {
    review.curve().then((d) => {
      setData(d);
      const target = storedThreshold() ?? d.default_threshold;
      setIndex(nearest(d, target));
    }).catch((e) => setError(e.message));
  }, []);

  const option = useMemo(() => data && chartOption(data, index), [data, index]);
  if (!data || !option) return <Loading error={error} />;

  const p = data.curve[index];
  const perDay = Math.round(p.alert_rate * data.daily_applications);
  const tooLoose = p.fpr > data.max_fpr;
  const isDefault = index === nearest(data, data.default_threshold);
  const active = saved ?? data.default_threshold;
  // the default point of the slider means "use the default threshold" (curve points are only close to it)
  const chosen = isDefault ? undefined : p.threshold;
  const shown = chosen ?? data.default_threshold;

  return (
    <div className="space-y-5">
      <section className="rounded-2xl bg-surface p-6 ring-1 ring-black/[0.06]">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-[15px] font-semibold text-ink">Kéo để chọn số hồ sơ bị giữ lại mỗi ngày</h2>
            <p className="mt-1 text-[13px] text-ink-2">
              Giữ nhiều thì bắt được nhiều gian lận hơn nhưng nhân viên phải xem nhiều hơn và làm phiền nhiều khách hàng thật hơn.
            </p>
          </div>
          <div className="text-[12.5px] text-ink-3">
            Đang áp dụng: <b className="text-ink">{pct(active, 2)}</b>{saved === undefined && " (mặc định)"}
          </div>
        </div>
        <input type="range" min={0} max={data.curve.length - 1} value={index}
          onChange={(e) => setIndex(Number(e.target.value))} className="mt-5 w-full accent-brand" />
        <div className="mt-1 flex justify-between text-[12px] text-ink-3">
          <span>Giữ ít</span><span>Giữ nhiều</span>
        </div>

        <div className="mt-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <Big label="Hồ sơ bị giữ mỗi ngày" value={`≈ ${perDay.toLocaleString("vi-VN")}`}
            hint={`${pct(p.alert_rate)} trên ~${data.daily_applications.toLocaleString("vi-VN")} hồ sơ/ngày`} />
          <Big label="Gian lận bắt được" value={pct(p.recall, 0)} hint="trên tổng số hồ sơ gian lận" />
          <Big label="Khách thật bị giữ nhầm" value={pct(p.fpr)} warn={tooLoose}
            hint={tooLoose ? `Vượt mức cho phép ${pct(data.max_fpr, 0)}` : `Trong mức cho phép ${pct(data.max_fpr, 0)}`} />
          <Big label="Trong 100 hồ sơ bị giữ" value={`${Math.round(p.precision * 100)} gian lận`}
            hint={`${100 - Math.round(p.precision * 100)} còn lại là khách thật`} />
        </div>

        <div className="mt-5 flex flex-wrap items-center gap-3">
          <button onClick={() => { storeThreshold(chosen); setSaved(chosen); }}
            disabled={chosen === saved}
            className="inline-flex items-center gap-1.5 rounded-lg bg-brand px-4 py-2 text-[13.5px] font-medium text-white hover:brightness-110 disabled:opacity-40">
            <Check className="size-4" /> Áp dụng cho hàng đợi (ngưỡng {pct(shown, 2)}{isDefault && " – mặc định"})
          </button>
          {!isDefault && (
            <button onClick={() => setIndex(nearest(data, data.default_threshold))}
              className="rounded-lg px-3 py-2 text-[13px] text-ink-2 hover:bg-black/[0.04] hover:text-ink">Về ngưỡng mặc định</button>
          )}
          {tooLoose && (
            <span className="inline-flex items-center gap-1.5 text-[13px] text-critical-ink">
              <AlertTriangle className="size-4" /> Ngưỡng này giữ nhầm quá nhiều khách hàng thật
            </span>
          )}
        </div>
      </section>

      <section className="rounded-2xl bg-surface p-6 ring-1 ring-black/[0.06]">
        <h2 className="text-[15px] font-semibold text-ink">Đánh đổi giữa khối lượng công việc và gian lận bắt được</h2>
        <p className="mt-1 text-[13px] text-ink-2">
          Ước lượng trên dữ liệu tháng 6 (tập kiểm định), quy đổi về một ngày ~{data.daily_applications.toLocaleString("vi-VN")} hồ sơ.
          Vùng đỏ nhạt: giữ nhầm quá {pct(data.max_fpr, 0)} khách thật.
        </p>
        <Chart option={option} height={340} />
      </section>
    </div>
  );
}

function nearest(d: ThresholdCurve, threshold: number) {
  let best = 0;
  d.curve.forEach((p, i) => { if (Math.abs(p.threshold - threshold) < Math.abs(d.curve[best].threshold - threshold)) best = i; });
  return best;
}

function chartOption(d: ThresholdCurve, index: number) {
  const perDay = (r: number) => r * d.daily_applications;
  const points = d.curve.filter((p) => perDay(p.alert_rate) >= 1);
  const limit = d.curve.find((p) => p.fpr > d.max_fpr);
  const cur = d.curve[index];
  const def = d.curve[nearest(d, d.default_threshold)];
  return {
    grid: { left: 56, right: 24, top: 24, bottom: 48 },
    tooltip: {
      trigger: "axis",
      formatter: (items: { data: [number, number, number] }[]) => {
        const [x, recall, fpr] = items[0].data;
        return `≈ ${Math.round(x).toLocaleString("vi-VN")} hồ sơ bị giữ/ngày<br/>Bắt được <b>${pct(recall, 0)}</b> gian lận<br/>Giữ nhầm ${pct(fpr)} khách thật`;
      },
    },
    xAxis: {
      type: "log", name: "Hồ sơ bị giữ mỗi ngày (thang log)", nameLocation: "middle", nameGap: 30,
      min: 1, max: d.daily_applications, ...axisStyle, splitLine: { show: false },
    },
    yAxis: {
      type: "value", min: 0, max: 1, name: "Gian lận bắt được", ...axisStyle,
      axisLabel: { ...axisStyle.axisLabel, formatter: (v: number) => pct(v, 0) },
    },
    series: [{
      type: "line", showSymbol: false, smooth: false, lineStyle: { width: 2.5, color: SERIES[0] },
      data: points.map((p) => [perDay(p.alert_rate), p.recall, p.fpr]),
      markArea: limit ? {
        silent: true, itemStyle: { color: "rgba(220,60,61,0.07)" },
        data: [[{ xAxis: perDay(limit.alert_rate) }, { xAxis: d.daily_applications }]],
      } : undefined,
      markPoint: {
        symbolSize: 12, label: { show: true, position: "top", color: INK.primary, fontSize: 12, fontWeight: 600 },
        data: [
          { name: "Mặc định", coord: [perDay(def.alert_rate), def.recall], symbol: "circle",
            itemStyle: { color: "#fff", borderColor: INK.secondary, borderWidth: 2 },
            label: { formatter: "Mặc định", position: "bottom", color: INK.secondary, fontWeight: 400 } },
          { name: "Đang chọn", coord: [perDay(cur.alert_rate), cur.recall], symbol: "circle",
            itemStyle: { color: SERIES[0], borderColor: "#fff", borderWidth: 2 }, label: { formatter: "Đang chọn" } },
        ],
      },
    }],
  };
}

function Big({ label, value, hint, warn = false }: { label: string; value: string; hint: string; warn?: boolean }) {
  return (
    <div className={`rounded-xl px-4 py-3.5 ring-1 ${warn ? "bg-critical-soft ring-critical/30" : "bg-page ring-black/[0.05]"}`}>
      <div className="text-[12px] font-medium uppercase tracking-wide text-ink-3">{label}</div>
      <div className={`mt-1.5 text-[24px] font-semibold leading-none tabular ${warn ? "text-critical-ink" : "text-ink"}`}>{value}</div>
      <div className={`mt-1.5 flex items-center gap-1 text-[12.5px] ${warn ? "text-critical-ink" : "text-ink-2"}`}>
        {warn && <AlertTriangle className="size-3.5" />}{hint}
      </div>
    </div>
  );
}
