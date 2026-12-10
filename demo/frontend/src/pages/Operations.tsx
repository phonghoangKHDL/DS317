import { useMemo } from "react";
import type { Experiments, Overview } from "../api";
import { Card, Chart, INK, Loading, SERIES, Stat, axisStyle } from "../components/ui";
import { int, label, num, pct } from "../labels";
import { PageHeader } from "../components/ui";

export default function OperationsPage({ overview, experiments, error }: {
  overview: Overview | null; experiments: Experiments | null; error: string | null;
}) {
  const fairness = useMemo(() => {
    if (!experiments) return null;
    const rows = experiments.rows.filter((r) => r.month === 7);
    return experiments.expected_versions.map((v) => {
      const xs = rows.filter((r) => r.version === v);
      const mean = (k: "older_fpr" | "younger_fpr") => xs.length ? xs.reduce((a, r) => a + r[k], 0) / xs.length : null;
      return { version: v, older: mean("older_fpr"), younger: mean("younger_fpr") };
    });
  }, [experiments]);

  if (!overview) return <Loading error={error} />;
  const m7 = overview.months["7"];
  const test = overview.metrics.test;
  const perHundred = (m7.caught / m7.alerts) * 100;

  const pr = {
    grid: { left: 8, right: 24, top: 16, bottom: 8, containLabel: true },
    tooltip: { trigger: "axis", axisPointer: { type: "line", lineStyle: { color: INK.axis } },
      formatter: (ps: { value: [number, number] }[]) => `Recall ${pct(ps[0].value[0])}<br/>Precision ${pct(ps[0].value[1])}` },
    xAxis: { type: "value", name: "Recall (tỷ lệ gian lận bắt được)", nameLocation: "middle", nameGap: 28, min: 0, max: 1, ...axisStyle,
      axisLabel: { ...axisStyle.axisLabel, formatter: (v: number) => pct(v, 0) } },
    yAxis: { type: "value", name: "Precision", min: 0, max: 1, ...axisStyle,
      axisLabel: { ...axisStyle.axisLabel, formatter: (v: number) => pct(v, 0) } },
    series: [
      { type: "line", showSymbol: false, lineStyle: { width: 2, color: SERIES[0] },
        areaStyle: { color: "rgba(37,125,224,0.08)" },
        data: overview.pr_curve_test.map((p) => [p.recall, p.precision]) },
      { type: "scatter", symbolSize: 12, itemStyle: { color: INK.primary, borderColor: "#fff", borderWidth: 2 },
        data: [[test.recall_frozen_threshold, test.precision_frozen_threshold]],
        label: { show: true, position: "top", distance: 10, color: INK.primary, fontSize: 12, fontWeight: 600,
          formatter: `Ngưỡng đã khóa\nrecall ${pct(test.recall_frozen_threshold, 0)} · precision ${pct(test.precision_frozen_threshold, 0)}` } },
    ],
  };

  const ageGroups = [`Dưới ${overview.older_age} tuổi`, `Từ ${overview.older_age} tuổi`];
  const ageChart = {
    grid: { left: 8, right: 16, top: 36, bottom: 8, containLabel: true },
    legend: { top: 0, left: 0, icon: "roundRect", itemWidth: 12, itemHeight: 12, textStyle: { color: INK.secondary } },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow", shadowStyle: { color: "rgba(0,0,0,0.03)" } },
      valueFormatter: (v: number) => pct(v, 2) },
    xAxis: { type: "category", data: ageGroups, ...axisStyle },
    yAxis: { type: "value", ...axisStyle, axisLabel: { ...axisStyle.axisLabel, formatter: (v: number) => pct(v, 0) } },
    series: (["6", "7"] as const).map((m, i) => ({
      name: `Tháng ${m}`, type: "bar", barWidth: 28, barGap: "15%",
      itemStyle: { color: SERIES[i], borderRadius: [4, 4, 0, 0] },
      label: { show: true, position: "top", color: INK.secondary, fontSize: 11.5, formatter: (p: { value: number }) => pct(p.value, 1) },
      data: [overview.months[m].fpr_younger, overview.months[m].fpr_older],
      markLine: i === 0 ? { symbol: "none", silent: true, lineStyle: { color: INK.axis, type: "dashed" },
        label: { formatter: "giới hạn 5%", position: "insideEndTop", color: INK.secondary, fontSize: 11 },
        data: [{ yAxis: overview.max_fpr }] } : undefined,
    })),
  };

  const fairChart = fairness && {
    grid: { left: 8, right: 16, top: 36, bottom: 8, containLabel: true },
    legend: { top: 0, left: 0, icon: "roundRect", itemWidth: 12, itemHeight: 12, textStyle: { color: INK.secondary } },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow", shadowStyle: { color: "rgba(0,0,0,0.03)" } },
      valueFormatter: (v: number | null) => (v === null ? "chưa có" : pct(v, 2)) },
    xAxis: { type: "category", data: fairness.map((f) => f.version), ...axisStyle },
    yAxis: { type: "value", ...axisStyle, axisLabel: { ...axisStyle.axisLabel, formatter: (v: number) => pct(v, 0) } },
    series: [
      { name: ageGroups[0], type: "bar", barWidth: 16, itemStyle: { color: SERIES[0], borderRadius: [4, 4, 0, 0] }, data: fairness.map((f) => f.younger) },
      { name: ageGroups[1], type: "bar", barWidth: 16, itemStyle: { color: SERIES[1], borderRadius: [4, 4, 0, 0] }, data: fairness.map((f) => f.older) },
    ],
  };

  const top = overview.importance.slice(0, 12);
  const total = overview.importance.reduce((a, r) => a + r.gain, 0);
  const importance = {
    grid: { left: 8, right: 48, top: 8, bottom: 8, containLabel: true },
    tooltip: { formatter: (p: { dataIndex: number }) => `<b>${label(top[p.dataIndex].feature)}</b><br/>${pct(top[p.dataIndex].gain / total)} tổng gain` },
    xAxis: { type: "value", show: false },
    yAxis: { type: "category", inverse: true, data: top.map((r) => label(r.feature)), ...axisStyle, axisLine: { show: false } },
    series: [{ type: "bar", barWidth: 12, itemStyle: { color: SERIES[0], borderRadius: [0, 4, 4, 0] },
      data: top.map((r) => r.gain / total),
      label: { show: true, position: "right", color: INK.secondary, fontSize: 11.5, formatter: (p: { value: number }) => pct(p.value, 0) } }],
  };

  return (
    <>
      <PageHeader eyebrow="Giá trị nghiệp vụ" title="Vận hành & công bằng">
        Quy đổi điểm số mô hình sang khối lượng công việc của bộ phận rà soát, và kiểm tra mô hình có cảnh báo nhầm
        một nhóm khách hàng nhiều hơn nhóm khác hay không.
      </PageHeader>

      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <Stat label="Hồ sơ tháng 7" value={int(m7.n)} hint={<>{int(m7.fraud)} gian lận ({pct(m7.fraud / m7.n, 2)})</>} />
        <Stat label="Cần rà soát" value={int(m7.alerts)} hint={<>≈ {int(Math.round(m7.alerts / 30))} hồ sơ mỗi ngày</>} />
        <Stat label="Gian lận chặn được" value={int(m7.caught)} hint={<>bỏ sót {int(m7.missed)} hồ sơ</>} />
        <Stat label="Hiệu quả rà soát" value={`${num(perHundred, 0)} / 100`} hint="cảnh báo là gian lận thật" />
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-2">
        <Card title="Đánh đổi recall – precision (tháng 7)"
          subtitle="Hạ ngưỡng thì bắt thêm gian lận nhưng nhiều cảnh báo nhầm hơn. Điểm đen là ngưỡng đã khóa ở tháng 6.">
          <Chart option={pr} height={320} />
        </Card>
        <Card title="Tỷ lệ cảnh báo nhầm theo nhóm tuổi"
          subtitle="FPR trên khách hàng hợp lệ của mô hình demo. Khách từ 50 tuổi bị cảnh báo nhầm nhiều hơn rõ rệt.">
          <Chart option={ageChart} height={320} />
          <p className="mt-2 text-[12.5px] text-ink-2">
            Tháng 7: nhóm từ {overview.older_age} tuổi bị cảnh báo nhầm gấp{" "}
            <b className="text-ink">{num(m7.fpr_older / m7.fpr_younger, 1)} lần</b> nhóm trẻ hơn.
          </p>
        </Card>
      </div>

      <div className="mt-6 grid gap-6 xl:grid-cols-2">
        <Card title="Chênh lệch theo tuổi qua các kịch bản dữ liệu"
          subtitle="FPR tháng 7, trung bình trên mọi phương pháp và seed của từng phiên bản. Không kịch bản xử lý nào xóa được chênh lệch.">
          {fairChart ? <Chart option={fairChart} height={300} /> : <Loading error={error} />}
        </Card>
        <Card title="Đặc trưng quan trọng nhất" subtitle="Tỷ trọng gain của LightGBM trong mô hình demo.">
          <Chart option={importance} height={300} />
        </Card>
      </div>

      <Card className="mt-6" title="Bảng vận hành theo tháng">
        <table className="w-full text-[13px] tabular">
          <thead className="text-left text-ink-2">
            <tr>{["Tháng", "Hồ sơ", "Gian lận", "Cảnh báo", "Bắt được", "Bỏ sót", "Cảnh báo nhầm", "FPR < 50 tuổi", "FPR ≥ 50 tuổi"]
              .map((h) => <th key={h} className="py-2 pr-4 font-medium">{h}</th>)}</tr>
          </thead>
          <tbody>
            {(["6", "7"] as const).map((m) => {
              const r = overview.months[m];
              return (
                <tr key={m} className="border-t border-line">
                  <td className="py-2 pr-4 font-medium">{m} {m === "6" ? "(xác thực)" : "(đánh giá)"}</td>
                  <td className="py-2 pr-4">{int(r.n)}</td><td className="py-2 pr-4">{int(r.fraud)}</td>
                  <td className="py-2 pr-4">{int(r.alerts)}</td><td className="py-2 pr-4">{int(r.caught)}</td>
                  <td className="py-2 pr-4">{int(r.missed)}</td><td className="py-2 pr-4">{int(r.false_alerts)}</td>
                  <td className="py-2 pr-4">{pct(r.fpr_younger, 2)}</td><td className="py-2 pr-4">{pct(r.fpr_older, 2)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </Card>
    </>
  );
}
