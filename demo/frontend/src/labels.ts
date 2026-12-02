export const FEATURE_LABELS: Record<string, string> = {
  income: "Thu nhập (phân vị)",
  name_email_similarity: "Độ giống tên – email",
  prev_address_months_count: "Số tháng ở địa chỉ trước",
  current_address_months_count: "Số tháng ở địa chỉ hiện tại",
  customer_age: "Tuổi khách hàng",
  days_since_request: "Số ngày từ lúc gửi yêu cầu",
  intended_balcon_amount: "Số tiền chuyển ban đầu",
  payment_type: "Loại thanh toán",
  zip_count_4w: "Số hồ sơ cùng mã bưu chính (4 tuần)",
  velocity_6h: "Tốc độ hồ sơ (6 giờ)",
  velocity_24h: "Tốc độ hồ sơ (24 giờ)",
  velocity_4w: "Tốc độ hồ sơ (4 tuần)",
  bank_branch_count_8w: "Số hồ sơ cùng chi nhánh (8 tuần)",
  date_of_birth_distinct_emails_4w: "Số email cùng ngày sinh (4 tuần)",
  employment_status: "Tình trạng việc làm",
  credit_risk_score: "Điểm rủi ro tín dụng",
  email_is_free: "Email miễn phí",
  housing_status: "Tình trạng nhà ở",
  phone_home_valid: "SĐT nhà hợp lệ",
  phone_mobile_valid: "SĐT di động hợp lệ",
  bank_months_count: "Số tháng có tài khoản ngân hàng trước",
  has_other_cards: "Có thẻ khác cùng ngân hàng",
  proposed_credit_limit: "Hạn mức tín dụng đề xuất",
  foreign_request: "Yêu cầu từ nước ngoài",
  source: "Kênh nộp hồ sơ",
  session_length_in_minutes: "Thời lượng phiên (phút)",
  device_os: "Hệ điều hành thiết bị",
  keep_alive_session: "Giữ phiên đăng nhập",
  device_distinct_emails_8w: "Số email trên thiết bị (8 tuần)",
  device_fraud_count: "Số lần gian lận của thiết bị",
};

export const FIELD_GROUPS: { title: string; fields: string[] }[] = [
  { title: "Khách hàng", fields: ["customer_age", "income", "employment_status", "housing_status",
    "credit_risk_score", "proposed_credit_limit", "has_other_cards"] },
  { title: "Địa chỉ & ngân hàng", fields: ["prev_address_months_count", "current_address_months_count",
    "bank_months_count", "zip_count_4w", "bank_branch_count_8w"] },
  { title: "Liên hệ", fields: ["name_email_similarity", "email_is_free", "phone_home_valid",
    "phone_mobile_valid", "date_of_birth_distinct_emails_4w"] },
  { title: "Phiên nộp hồ sơ", fields: ["payment_type", "intended_balcon_amount", "days_since_request",
    "velocity_6h", "velocity_24h", "velocity_4w", "source", "foreign_request",
    "session_length_in_minutes", "device_os", "keep_alive_session",
    "device_distinct_emails_8w", "device_fraud_count"] },
];

export const METHOD_LABELS: Record<string, string> = {
  lgbm_none: "LightGBM",
  lgbm_balanced: "LightGBM · class weight",
  ce: "MLP · Cross-entropy",
  balanced: "MLP · CE cân bằng lớp",
  focal: "MLP · Focal loss",
  cb_ce: "MLP · Class-balanced CE",
  cb_focal: "MLP · Class-balanced Focal",
  drw: "MLP · DRW",
  norm_ce: "MLP · Normalized CE",
  ldam_drw: "MLP · LDAM-DRW",
  ce_batch256: "MLP · CE batch 256",
  lre: "MLP · Learning to Reweight",
  mwn: "MLP · Meta-Weight-Net",
  xgb_none: "XGBoost",
  xgb_weighted: "XGBoost · weighted",
  xgb_focal: "XGBoost · focal",
  lsr_lgbm_none: "LSR · LightGBM",
  lsr_lgbm_balanced: "LSR · LightGBM cân bằng",
  lsr_lgbm_weighted: "LSR · LightGBM weighted",
  lsr_nn_none: "LSR · MLP",
  lsr_nn_balanced: "LSR · MLP cân bằng",
  lsr_nn_weighted: "LSR · MLP weighted",
};

export const METRICS: { key: string; label: string; higherBetter: boolean; format: "num" | "pct" }[] = [
  { key: "ap", label: "Average Precision (AP)", higherBetter: true, format: "num" },
  { key: "roc_auc", label: "ROC-AUC", higherBetter: true, format: "num" },
  { key: "recall_at_fpr5_curve", label: "Recall @ FPR 5%", higherBetter: true, format: "pct" },
  { key: "precision_frozen_threshold", label: "Precision tại ngưỡng", higherBetter: true, format: "pct" },
  { key: "fpr_ratio_min_max", label: "Tỷ số FPR hai nhóm tuổi (1 = công bằng)", higherBetter: true, format: "num" },
];

export const label = (feature: string) => FEATURE_LABELS[feature] ?? feature;
export const methodLabel = (method: string) => METHOD_LABELS[method] ?? method;
export const pct = (x: number, d = 1) => `${(x * 100).toLocaleString("vi-VN", { maximumFractionDigits: d, minimumFractionDigits: d })}%`;
export const num = (x: number, d = 3) => x.toLocaleString("vi-VN", { maximumFractionDigits: d, minimumFractionDigits: d });
export const int = (x: number) => x.toLocaleString("vi-VN");
