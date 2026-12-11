import { ArrowRight } from "lucide-react";
import type { Experiments, Overview } from "../api";
import { Card, Loading, Stat } from "../components/ui";
import { int, num, pct } from "../labels";
import { PageHeader } from "../components/ui";

const STEPS = [
  { title: "Dữ liệu gốc", body: "BAF Base: 1.000.000 hồ sơ, 30 đặc trưng, ~1,1% gian lận." },
  { title: "Kịch bản xử lý", body: "Giá trị thiếu × mất cân bằng lớp → 6 phiên bản V1–V6." },
  { title: "22 phương pháp SOTA", body: "LightGBM, XGBoost, các loss, meta-weighting, LSR · 3 seed." },
  { title: "Chọn ở tháng 6", body: "Khóa cấu hình và ngưỡng cảnh báo FPR ≤ 5%." },
  { title: "Đánh giá tháng 7", body: "Tháng chưa từng thấy – điểm báo cáo cuối." },
];

export default function OverviewPage({ overview, experiments, error }: {
  overview: Overview | null; experiments: Experiments | null; error: string | null;
}) {
  if (!overview) return <Loading error={error} />;
  const test = overview.metrics.test;
  const m7 = overview.months["7"];
  const baseRate = m7.fraud / m7.n;

  return (
    <>
      <PageHeader eyebrow="Phát hiện gian lận mở tài khoản ngân hàng" title="Tổng quan">
        Mỗi hồ sơ mở tài khoản trực tuyến được chấm điểm rủi ro. Hồ sơ vượt ngưỡng được chuyển cho bộ phận
        phòng chống gian lận rà soát, với ràng buộc không cảnh báo nhầm quá 5% khách hàng hợp lệ.
      </PageHeader>

      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <Stat label="AP tháng 7" value={num(test.ap)}
          hint={<>gấp {num(test.ap / baseRate, 0)} lần chọn ngẫu nhiên ({pct(baseRate, 2)})</>} />
        <Stat label="Bắt được gian lận" value={pct(test.recall_frozen_threshold)}
          hint={<>{int(m7.caught)} / {int(m7.fraud)} hồ sơ gian lận tháng 7</>} />
        <Stat label="Cảnh báo nhầm" value={pct(test.fpr_frozen_threshold)}
          hint={<>trên hồ sơ hợp lệ · giới hạn {pct(overview.max_fpr, 0)}</>} />
        <Stat label="Hồ sơ cần rà soát" value={int(m7.alerts)}
          hint={<>{pct(test.alert_rate_frozen_threshold)} tổng số hồ sơ tháng 7</>} />
      </div>

      <Card className="mt-6" title="Chia dữ liệu theo thời gian"
        subtitle="Mô hình chỉ học từ quá khứ và được đánh giá trên tháng tương lai – như khi ngân hàng triển khai thật.">
        <Timeline overview={overview} />
      </Card>

      <Card className="mt-6" title="Quy trình thực nghiệm">
        <ol className="grid gap-3 md:grid-cols-5">
          {STEPS.map((s, i) => (
            <li key={s.title} className="relative rounded-xl bg-page p-4 ring-1 ring-black/[0.04]">
              <div className="text-[12px] font-semibold text-brand">Bước {i + 1}</div>
              <div className="mt-1 text-[14px] font-semibold text-ink">{s.title}</div>
              <p className="mt-1.5 text-[12.5px] leading-relaxed text-ink-2">{s.body}</p>
              {i < STEPS.length - 1 && (
                <ArrowRight size={16} className="absolute -right-3 top-1/2 hidden -translate-y-1/2 text-ink-3 md:block" />
              )}
            </li>
          ))}
        </ol>
      </Card>

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Card title="Mô hình trong demo">
          <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-2.5 text-[13.5px]">
            <dt className="text-ink-2">Mô hình</dt><dd className="font-medium">LightGBM không trọng số</dd>
            <dt className="text-ink-2">Kịch bản dữ liệu</dt><dd className="font-medium">V1 – giữ nguyên ô thiếu, không tăng cường</dd>
            <dt className="text-ink-2">Ngưỡng cảnh báo</dt><dd className="font-medium tabular">{num(overview.threshold, 4)} (chọn ở tháng 6)</dd>
            <dt className="text-ink-2">AP tháng 6 / 7</dt><dd className="font-medium tabular">{num(overview.metrics.validation.ap)} / {num(test.ap)}</dd>
            <dt className="text-ink-2">ROC-AUC tháng 7</dt><dd className="font-medium tabular">{num(test.roc_auc)}</dd>
            <dt className="text-ink-2">Thời gian huấn luyện</dt><dd className="font-medium tabular">{num(overview.fit_seconds, 1)} giây · seed {overview.seed}</dd>
          </dl>
          <p className="mt-4 text-[12.5px] leading-relaxed text-ink-3">
            Chọn vì thuộc nhóm AP cao nhất trong khảo sát (LightGBM/XGBoost ≈ 0,21–0,22 ở tháng 7) và nhanh, dễ giải thích.
          </p>
        </Card>
        <Card title="Kết quả khảo sát nhóm">
          {experiments ? (
            <div className="space-y-3 text-[13.5px] leading-relaxed text-ink-2">
              <p>
                Đã có <b className="text-ink">{experiments.versions.length}/{experiments.expected_versions.length}</b> phiên bản dữ liệu
                ({experiments.versions.join(", ")}) · <b className="text-ink">{int(experiments.rows.length)}</b> lượt đánh giá.
              </p>
              {experiments.expected_versions.filter((v) => !experiments.versions.includes(v)).map((v) => (
                <p key={v} className="rounded-lg bg-page px-3 py-2 text-[12.5px]">
                  {v} chưa có kết quả – thả file <code>{v}_bi_metrics.csv</code> vào <code>demo/data/bi_metrics/</code> rồi tải lại trang.
                </p>
              ))}
              <a href="#experiments" className="inline-flex items-center gap-1 font-medium text-brand hover:underline">
                Xem phương pháp nào hợp kịch bản nào <ArrowRight size={14} />
              </a>
            </div>
          ) : <Loading error={error} />}
        </Card>
      </div>
    </>
  );
}

function Timeline({ overview }: { overview: Overview }) {
  const segments = [
    { key: "train" as const, label: "Huấn luyện", note: "kịch bản xử lý áp dụng tại đây", tone: "bg-brand text-white" },
    { key: "validation" as const, label: "Xác thực", note: "chọn cấu hình & ngưỡng", tone: "bg-[#84b9f3] text-ink" },
    { key: "test" as const, label: "Đánh giá", note: "điểm báo cáo cuối", tone: "bg-[#cce3fd] text-ink" },
  ];
  return (
    <div>
      <div className="flex gap-0.5 overflow-hidden rounded-xl">
        {segments.map((s) => {
          const part = overview.split[s.key];
          return (
            <div key={s.key} style={{ flex: part.months.length }} className={`${s.tone} min-w-[170px] px-4 py-3.5`}>
              <div className="text-[13.5px] font-semibold">{s.label}</div>
              <div className="text-[12px] opacity-80">
                Tháng {part.months.length > 1 ? `${part.months[0]}–${part.months.at(-1)}` : part.months[0]}
              </div>
            </div>
          );
        })}
      </div>
      <div className="mt-3 flex gap-0.5">
        {segments.map((s) => {
          const part = overview.split[s.key];
          return (
            <div key={s.key} style={{ flex: part.months.length }} className="min-w-[170px] px-1 text-[12.5px] text-ink-2">
              <div className="tabular"><b className="text-ink">{int(part.n)}</b> hồ sơ · {int(part.fraud)} gian lận</div>
              <div className="text-ink-3">{s.note}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
