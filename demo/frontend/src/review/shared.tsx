import { AlertOctagon, AlertTriangle, Eye, Check, HelpCircle, X } from "lucide-react";
import type { Action, Level } from "../api";

/** Threshold chosen on the "Ngưỡng cảnh báo" page, shared with the queue through localStorage. */
const KEY = "ds317.review.threshold";
export const storedThreshold = (): number | undefined => {
  const v = Number(localStorage.getItem(KEY));
  return v > 0 && v < 1 ? v : undefined;
};
export const storeThreshold = (v: number | undefined) =>
  v === undefined ? localStorage.removeItem(KEY) : localStorage.setItem(KEY, String(v));

export const LEVELS: Record<Level, { label: string; icon: typeof Eye; chip: string; dot: string }> = {
  critical: { label: "Rất cao", icon: AlertOctagon, chip: "bg-critical-soft text-critical-ink", dot: "bg-critical" },
  high: { label: "Cao", icon: AlertTriangle, chip: "bg-[#fff4d6] text-[#8a5a00]", dot: "bg-warning" },
  review: { label: "Cần xem", icon: Eye, chip: "bg-brand-soft text-brand", dot: "bg-brand" },
};

export const ACTIONS: Record<Action, { label: string; short: string; key: string; icon: typeof Check; tone: string; chip: string }> = {
  approve: { label: "Duyệt mở tài khoản", short: "Đã duyệt", key: "A", icon: Check,
    tone: "bg-good-soft text-good-ink ring-1 ring-good/25 hover:ring-good/60", chip: "bg-good-soft text-good-ink" },
  verify: { label: "Yêu cầu xác minh", short: "Chờ xác minh", key: "V", icon: HelpCircle,
    tone: "bg-[#fff4d6] text-[#8a5a00] ring-1 ring-warning/40 hover:ring-warning", chip: "bg-[#fff4d6] text-[#8a5a00]" },
  reject: { label: "Từ chối", short: "Đã từ chối", key: "R", icon: X,
    tone: "bg-critical-soft text-critical-ink ring-1 ring-critical/25 hover:ring-critical/60", chip: "bg-critical-soft text-critical-ink" },
};

export function LevelBadge({ level, compact = false }: { level: Level; compact?: boolean }) {
  const { label, icon: Icon, chip } = LEVELS[level];
  return (
    <span className={`inline-flex items-center gap-1 rounded-md font-medium ${chip} ${
      compact ? "px-1.5 py-0.5 text-[11.5px]" : "px-2 py-1 text-[12.5px]"}`}>
      <Icon className={compact ? "size-3" : "size-3.5"} strokeWidth={2.4} />{label}
    </span>
  );
}

export function ActionBadge({ action }: { action: Action }) {
  const { short, icon: Icon, chip } = ACTIONS[action];
  return (
    <span className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11.5px] font-medium ${chip}`}>
      <Icon className="size-3" strokeWidth={2.6} />{short}
    </span>
  );
}
