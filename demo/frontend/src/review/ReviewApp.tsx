import { useEffect, useState } from "react";
import { ExternalLink, FilePlus2, Inbox, ShieldCheck, SlidersHorizontal } from "lucide-react";
import { api, type Overview } from "../api";
import { PageHeader } from "../components/ui";
import ScorePage from "../pages/Score";
import QueuePage from "./QueuePage";
import ThresholdPage from "./ThresholdPage";

const PAGES = [
  { id: "queue", label: "Hàng đợi rà soát", icon: Inbox },
  { id: "new", label: "Chấm hồ sơ mới", icon: FilePlus2 },
  { id: "threshold", label: "Ngưỡng cảnh báo", icon: SlidersHorizontal },
] as const;
type PageId = (typeof PAGES)[number]["id"];

const current = (): PageId => {
  const id = window.location.hash.slice(1);
  return (PAGES.some((p) => p.id === id) ? id : "queue") as PageId;
};

export default function ReviewApp() {
  const [page, setPage] = useState<PageId>(current);
  const [overview, setOverview] = useState<Overview | null>(null);

  useEffect(() => {
    const onHash = () => setPage(current());
    window.addEventListener("hashchange", onHash);
    api.overview().then(setOverview).catch(() => undefined);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-line bg-surface/90 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] items-center gap-6 px-6">
          <div className="flex items-center gap-2.5 py-3">
            <div className="grid size-8 place-items-center rounded-lg bg-brand text-white"><ShieldCheck className="size-4.5" /></div>
            <div className="leading-tight">
              <div className="text-[14px] font-semibold text-ink">Rà soát hồ sơ mở tài khoản</div>
              <div className="text-[11.5px] text-ink-3">Phòng chống gian lận · bản demo Nhóm 7</div>
            </div>
          </div>
          <nav className="flex flex-1 gap-1 self-stretch">
            {PAGES.map(({ id, label, icon: Icon }) => (
              <a key={id} href={`#${id}`}
                className={`flex items-center gap-2 border-b-2 px-3 text-[13.5px] font-medium transition ${
                  page === id ? "border-brand text-brand" : "border-transparent text-ink-2 hover:text-ink"}`}>
                <Icon className="size-4" /> {label}
              </a>
            ))}
          </nav>
          <a href="/" className="hidden items-center gap-1.5 text-[12.5px] text-ink-2 hover:text-ink md:flex">
            Báo cáo đồ án <ExternalLink className="size-3.5" />
          </a>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] px-6 py-7">
        {page === "queue" && (
          <>
            <PageHeader eyebrow="Ca làm việc hôm nay" title="Hồ sơ cần rà soát">
              Mô hình LightGBM chấm điểm mọi hồ sơ ngay khi nộp và giữ lại những hồ sơ vượt ngưỡng. Mỗi hồ sơ bị giữ cần nhân viên
              duyệt, yêu cầu xác minh thêm hoặc từ chối.
            </PageHeader>
            <QueuePage />
          </>
        )}
        {page === "new" && <ScorePage overview={overview} />}
        {page === "threshold" && (
          <>
            <PageHeader eyebrow="Cấu hình" title="Ngưỡng cảnh báo">
              Ngưỡng quyết định hồ sơ nào bị giữ lại để rà soát. Ngưỡng mặc định được chọn trên tháng 6 sao cho tỉ lệ giữ nhầm khách thật
              không quá 5%.
            </PageHeader>
            <ThresholdPage />
          </>
        )}
      </main>
    </div>
  );
}
