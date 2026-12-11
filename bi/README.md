# DS317 · Dashboard BI — Phương pháp nào tốt nhất cho phiên bản dữ liệu nào

Thư mục này chứa mã nguồn, dữ liệu đầu vào (CSV) và sản phẩm dashboard BI tự chứa của nhóm 7 (DS317) trên bộ dữ liệu Bank Account Fraud (BAF Base).

## Sản phẩm chính

- `bi_dashboard.html` — Trang web BI tự chứa gồm 3 tab (**1. Giới thiệu dữ liệu**, **2. Phương pháp đã dùng**, **3. Kết quả & Xếp hạng**). Mở trực tiếp bằng trình duyệt, không cần server.
- `leaders.csv` — Bảng tổng hợp đầy đủ 6 phiên bản V1–V6 (phương pháp đứng đầu tháng 6, đồng hạng, AP tháng 6/7 trung bình & độ lệch chuẩn, ROC-AUC, recall, FPR, precision, chênh lệch FPR theo tuổi, hạng 2 tháng 6 và phân tích hậu kiểm).
- `build_bi.py` — Script Python tính toán theo đúng quy tắc chọn tháng 6 / báo cáo tháng 7 (gộp 3 seed trước khi nối, xử lý đồng hạng `1e-9`, tự kiểm tra khớp `validation_leaders.csv` và `metrics_summary.csv` đến `1e-9`).

## Chạy lại khi cập nhật dữ liệu

Yêu cầu Python 3.10+ và `pandas`:

```powershell
python bi/build_bi.py --data bi/data_versions --out bi
```

Nếu chỉ cập nhật riêng `bi_metrics.csv` mà chưa tạo lại `validation_leaders.csv` / `metrics_summary.csv`, thêm cờ `--skip-ref-check`.

## Cấu trúc thư mục

```text
bi/
├── build_bi.py            # Script build & tự kiểm tra
├── bi_dashboard.html      # Dashboard BI tự chứa (3 tab)
├── leaders.csv            # Bảng tổng hợp đầy đủ 6 phiên bản
├── data_versions/         # Dữ liệu kết quả V1–V6 (792 dòng) & đối chiếu
└── eda/                   # Số liệu EDA (tỷ lệ gian lận theo tháng, biến thiếu)
```

