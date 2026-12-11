# DS317 · Dashboard BI — Đánh trọng số mẫu trong phát hiện gian lận mở tài khoản (BAF)

`bi_dashboard.html` là một file HTML tự chứa: mở thẳng bằng trình duyệt, không cần server hay mạng. Nút **In / Lưu PDF** in cả 4 trang.

## Bố cục

Hàng KPI cố định ở đầu mọi trang (tháng 7, mô hình V1 · LightGBM không trọng số, ngưỡng chốt ở tháng 6 với FPR ≤ 5%, trung bình 3 seed):

| KPI | Cách tính |
|---|---|
| Tỉ lệ gian lận | Số hồ sơ gian lận tháng 7 ÷ số hồ sơ tháng 7 |
| TPR | Phần trăm vụ gian lận tháng 7 bị giữ ở ngưỡng chốt (`recall_frozen_threshold`) |
| FPR | Phần trăm khách hợp lệ tháng 7 bị giữ ở ngưỡng chốt (`fpr_frozen_threshold`) |
| Thiệt hại tránh được (ròng) | Số vụ bắt được × thiệt hại mỗi vụ − số hồ sơ bị giữ × chi phí rà soát. Hai đơn giá là **giả định** (mặc định 5.000.000 ₫ và 50.000 ₫), sửa được ở trang 4 |

Mỗi trang trả lời một câu hỏi, tiêu đề trang là câu trả lời:

| Trang | Câu hỏi | Biểu đồ |
|---|---|---|
| 1. Bài toán & dữ liệu | Vì sao bài toán khó? | Tỉ lệ gian lận theo tháng; tỉ lệ ô trống theo biến; bảng 6 kịch bản V1–V6 |
| 2. Có vs không trọng số | Đánh trọng số mẫu có giúp không? | Biểu đồ quả tạ có/không trọng số theo họ mô hình (lọc phiên bản, AP hoặc TPR); bảng chênh lệch V1–V6 |
| 3. Công bằng theo nhóm tuổi | Mô hình có đối xử khác theo tuổi không? | FPR và TPR theo nhóm tuổi; tỉ lệ FPR giữa hai nhóm khi có/không trọng số |
| 4. Vận hành & khuyến nghị | Mỗi ngày rà soát bao nhiêu hồ sơ, đặt ngưỡng ở đâu? | Đường đánh đổi TPR theo số hồ sơ/ngày (thanh trượt, giả định chi phí); 5 khuyến nghị kèm số liệu |

Quy ước màu dùng chung: xanh dương = không trọng số, cam = có trọng số, xanh ngọc = dưới 50 tuổi, tím = từ 50 tuổi, xám = số liệu mô tả. Xanh lá/đỏ chỉ dùng cho trạng thái tốt/xấu và luôn đi kèm ▲/▼/✓/⚠. Biểu đồ nào cũng có bảng số liệu đi kèm.

"Tăng rõ" và "giảm rõ" nghĩa là chênh lệch lớn hơn độ lệch chuẩn gộp của 3 seed; nhỏ hơn thì ghi ≈.

## Chạy lại

Yêu cầu Python 3.10+ và `pandas`:

```powershell
python bi/build_bi.py --data bi/data_versions --out bi
```

Script kiểm tra số liệu (792 dòng, đủ 3 seed, khớp `metrics_summary.csv` và `validation_leaders.csv` đến `1e-9`, cấu hình chọn nằm trong 1 độ lệch chuẩn của cấu hình tốt nhất tháng 6), rồi ghi `bi_dashboard.html` và `leaders.csv`. Hai lần chạy liên tiếp cho ra file giống hệt nhau. Nếu chỉ cập nhật `bi_metrics.csv` mà chưa tạo lại file đối chiếu, thêm `--skip-ref-check`.

## Cấu trúc thư mục

```text
bi/
├── build_bi.py                 # Đọc, kiểm tra, tổng hợp số liệu và dựng dashboard
├── dashboard_template.html     # Giao diện (HTML/CSS/JS thuần, biểu đồ SVG tự vẽ)
├── bi_dashboard.html           # Sản phẩm: dashboard tự chứa
├── leaders.csv                 # Cấu hình đứng đầu tháng 6 của từng phiên bản
├── data_versions/              # Kết quả V1–V6 (792 dòng) và file đối chiếu
├── eda/                        # Tỉ lệ gian lận theo tháng, ô trống theo biến
└── ops/
    ├── threshold_curve_month6.csv   # Đường cong ngưỡng tháng 6 của mô hình demo
    └── threshold_curve_month6.json  # Nguồn gốc: V1 · lgbm_none, seed 42, ngưỡng chốt, kết quả tháng 7
```

Đường cong ở `ops/` được xuất từ `demo/backend/artifacts/meta.json` (do `demo/backend/train_model.py` sinh ra). Khi huấn luyện lại mô hình demo, xuất lại hai file này.
