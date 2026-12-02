export type MonthSummary = {
  n: number; fraud: number; alerts: number; caught: number; missed: number;
  false_alerts: number; fpr_older: number; fpr_younger: number;
};
export type SplitMetrics = {
  ap: number; roc_auc: number; recall_at_fpr5_curve: number; recall_frozen_threshold: number;
  fpr_frozen_threshold: number; precision_frozen_threshold: number; alert_rate_frozen_threshold: number;
};
export type Overview = {
  model: string; seed: number; fit_seconds: number; threshold: number; max_fpr: number;
  older_age: number;
  split: Record<"train" | "validation" | "test", { months: number[]; n: number; fraud: number }>;
  metrics: Record<"validation" | "test", SplitMetrics>;
  months: Record<"6" | "7", MonthSummary>;
  pr_curve_test: { recall: number; precision: number }[];
  importance: { feature: string; gain: number }[];
};
export type Field =
  | { name: string; type: "categorical"; options: string[]; default: string }
  | { name: string; type: "integer" | "number"; min: number; max: number; default: number; missing_code: boolean };
export type Driver = { feature: string; value: string | null; contribution: number };
export type Prediction = {
  probability: number; alert: boolean; risk_ratio: number; base_logit: number; drivers: Driver[];
};
export type Sample = Record<string, string | number | boolean> & {
  application_id: string; fraud_bool: number; model_alert: boolean;
};
export type ExperimentRow = {
  version: string; suite: string; method: string; split: "validation" | "test"; seed: number;
  month: number; candidate: number; ap: number; roc_auc: number; recall_at_fpr5_curve: number;
  recall_frozen_threshold: number; fpr_frozen_threshold: number; precision_frozen_threshold: number;
  alert_rate_frozen_threshold: number; older_fpr: number; younger_fpr: number;
  older_tpr: number; younger_tpr: number; fpr_gap_older_minus_younger: number; fpr_ratio_min_max: number;
};
export type Scenario = { missing: string; imbalance: string; ratio: number | null };
export type Experiments = {
  versions: string[]; expected_versions: string[]; rows: ExperimentRow[];
  scenarios: Record<string, Scenario>; pairs: { a: string; b: string; question: string }[];
  suites: Record<string, string>;
};
export type CsvResult = {
  threshold: number;
  summary: { n: number; alerts: number; fraud?: number; caught?: number; false_alerts?: number };
  rows: (Prediction & { id: string; label: number | null })[];
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail ?? `Lỗi ${response.status}`);
  return body as T;
}

export const api = {
  overview: () => request<Overview>("/overview"),
  schema: () => request<{ fields: Field[] }>("/schema"),
  samples: () => request<{ rows: Sample[] }>("/samples"),
  experiments: () => request<Experiments>("/experiments"),
  predict: (records: Record<string, unknown>[]) =>
    request<{ threshold: number; results: Prediction[] }>("/predict", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ records }),
    }),
  predictCsv: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<CsvResult>("/predict-csv", { method: "POST", body: form });
  },
};
