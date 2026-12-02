# Demo web – Phát hiện gian lận mở tài khoản (BAF)

Web demo của nhóm 7 DS317.R11: backend **FastAPI** chấm điểm hồ sơ bằng LightGBM, frontend **React + Vite + Tailwind + ECharts**.

| Trang | Nội dung |
|---|---|
| Tổng quan | Bài toán, cách chia tháng 0–5 / 6 / 7, quy trình thực nghiệm, KPI của mô hình demo |
| Chấm điểm hồ sơ | Chọn hồ sơ thật tháng 7 hoặc tự sửa từng trường → xác suất gian lận, quyết định cảnh báo, giải thích SHAP. Tab CSV chấm cả danh sách |
| Kịch bản × phương pháp | Heatmap 22 phương pháp × V1–V6, so sánh từng cặp kịch bản, bảng số liệu |
| Vận hành & công bằng | Số hồ sơ phải rà soát, đường recall–precision, FPR theo nhóm tuổi, đặc trưng quan trọng |

## Chạy

Cần Python 3.11+, Node 20+ và `Base.csv` của BAF. Chạy từ thư mục gốc repo.

```powershell
# 1. Backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r demo/backend/requirements.txt
.\.venv\Scripts\python.exe demo/backend/train_model.py --data data/raw/Base.csv   # ~10 giây, ghi demo/backend/artifacts/

# 2. Frontend (build một lần)
cd demo/frontend; npm install; npm run build; cd ../..

# 3. Mở http://localhost:8000
.\.venv\Scripts\python.exe -m uvicorn app:app --app-dir demo/backend --port 8000
```

Khi sửa giao diện, chạy thêm `npm run dev` trong `demo/frontend` và mở http://localhost:5173 (tự reload, gọi API ở cổng 8000).

## Cập nhật kết quả thực nghiệm

Trang *Kịch bản × phương pháp* đọc mọi file `V*_bi_metrics.csv` trong `demo/data/bi_metrics/` mỗi lần tải trang. Thêm phiên bản mới (ví dụ `V5_bi_metrics.csv`) chỉ cần chép file vào thư mục đó rồi bấm F5, không cần build lại. Có thể trỏ sang thư mục khác bằng biến môi trường `BI_METRICS_DIR`.

## Mô hình demo

LightGBM không trọng số (`lgbm_none`) trên kịch bản V1, dùng đúng `clean_features`, `TREE_PARAMETERS`, `select_threshold` và `evaluate` trong `src/baf.py`. Huấn luyện trên tháng 0–5, chọn ngưỡng ở tháng 6 sao cho FPR ≤ 5%, đánh giá tháng 7 (seed 42): AP tháng 6 = 0,181, tháng 7 = 0,213, khớp với `V1_bi_metrics.csv`.
