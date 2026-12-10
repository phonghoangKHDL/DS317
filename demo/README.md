# Demo web – Phát hiện gian lận mở tài khoản (BAF)

Web demo của nhóm 7 DS317.R11: backend **FastAPI** chấm điểm hồ sơ bằng LightGBM, frontend **React + Vite + Tailwind + ECharts**.

| Trang | Nội dung |
|---|---|
| Tổng quan | Bài toán, cách chia tháng 0–5 / 6 / 7, quy trình thực nghiệm, KPI của mô hình demo |
| Chấm điểm hồ sơ | Chọn hồ sơ thật tháng 7 hoặc tự sửa từng trường → xác suất gian lận, quyết định cảnh báo, giải thích SHAP. Tab CSV chấm cả danh sách |
| Kịch bản × phương pháp | Heatmap 22 phương pháp × V1–V6, so sánh từng cặp kịch bản, bảng số liệu |
| Vận hành & công bằng | Số hồ sơ phải rà soát, đường recall–precision, FPR theo nhóm tuổi, đặc trưng quan trọng |

### App rà soát hồ sơ (`/app.html`)

Ứng dụng cho nhân viên phòng chống gian lận, chạy trên một **ngày mô phỏng**: 3.228 hồ sơ (1/30 tháng 7, chọn ngẫu nhiên với seed 42) được chấm điểm khi khởi động backend.

| Trang | Nội dung |
|---|---|
| Hàng đợi rà soát | Hồ sơ vượt ngưỡng, xếp theo rủi ro (Rất cao ≥ 4×, Cao ≥ 2×, Cần xem ≥ 1× ngưỡng). Xem lý do (SHAP), toàn bộ thông tin hồ sơ, rồi **Duyệt / Yêu cầu xác minh / Từ chối** kèm ghi chú. Phím tắt A/V/R, J/K. Quyết định lưu ở `demo/backend/artifacts/decisions.json`; nút "Làm lại từ đầu" xoá hết. Ô "Hiện đáp án" bật nhãn thật để trình bày |
| Chấm hồ sơ mới | Chấm một hồ sơ nhập tay hoặc file CSV (dùng lại trang Chấm điểm) |
| Ngưỡng cảnh báo | Kéo chọn số hồ sơ bị giữ/ngày, xem recall, tỉ lệ giữ nhầm (cảnh báo nếu > 5%), precision ước lượng trên tháng 6; áp dụng ngưỡng mới cho hàng đợi (lưu trong trình duyệt) |

## Chạy

Cần Python 3.11+, Node 20+ và `Base.csv` của BAF. Chạy từ thư mục gốc repo.

```powershell
# 1. Backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r demo/backend/requirements.txt
.\.venv\Scripts\python.exe demo/backend/train_model.py --data data/raw/Base.csv   # ~10 giây, ghi demo/backend/artifacts/

# 2. Frontend (build một lần)
cd demo/frontend; npm install; npm run build; cd ../..

# 3. Mở http://localhost:8000 (báo cáo) hoặc http://localhost:8000/app.html (app rà soát)
.\.venv\Scripts\python.exe -m uvicorn app:app --app-dir demo/backend --port 8000
```

Khi sửa giao diện, chạy thêm `npm run dev` trong `demo/frontend` và mở http://localhost:5173 (tự reload, gọi API ở cổng 8000).

## Cập nhật kết quả thực nghiệm

Trang *Kịch bản × phương pháp* đọc mọi file `V*_bi_metrics.csv` trong `demo/data/bi_metrics/` mỗi lần tải trang. Thêm phiên bản mới (ví dụ `V5_bi_metrics.csv`) chỉ cần chép file vào thư mục đó rồi bấm F5, không cần build lại. Có thể trỏ sang thư mục khác bằng biến môi trường `BI_METRICS_DIR`.

## Mô hình demo

LightGBM không trọng số (`lgbm_none`) trên kịch bản V1, dùng đúng `clean_features`, `TREE_PARAMETERS`, `select_threshold` và `evaluate` trong `src/baf.py`. Huấn luyện trên tháng 0–5, chọn ngưỡng ở tháng 6 sao cho FPR ≤ 5%, đánh giá tháng 7 (seed 42): AP tháng 6 = 0,181, tháng 7 = 0,213, khớp với `V1_bi_metrics.csv`.
