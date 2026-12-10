# Đặc tả pilot CCRW‑E trên V1

Nguồn thiết kế là mục 6.2, 7.1–7.3 và 8 của thuyết minh, cùng Phụ lục D.3–D.4 trong hai bản Word đang lưu tại repo local. [Cấu hình pilot V1](../notebooks/data_versions/ccrw_e_v1_config.json) ghi các tham số cho bước tích hợp runner.

## Dữ liệu và mô hình

- V1 đọc `data/raw/Base.csv`, giữ nguyên dữ liệu đầu vào và không tăng cường. Dùng tháng 0–5 để huấn luyện, tháng 6 để chọn cấu hình và tháng 7 để đánh giá phát triển sau khi khóa. Đây là pilot trên Base theo cách chia của đợt V1–V6. Lịch D1–D3 và đánh giá BAF Variant I–V trong thuyết minh vẫn là quy trình riêng.
- Dùng cùng tập huấn luyện chính của V1 đã chuẩn bị, sau khi giữ riêng 128 hồ sơ mỗi lớp từ tháng 5 với seed 317. Đối chiếu định danh hàng trước khi tái sử dụng phân vùng. Hiện bảng kiểm kê V1 có 794.733 hồ sơ huấn luyện chính, 256 hồ sơ tham chiếu, 108.168 hồ sơ tháng 6 và 96.843 hồ sơ tháng 7.
- Với cả ba nhánh U, CW và CCRW‑E, dùng cùng tiền xử lý và cấu hình LightGBM của Phụ lục D.3. Tiền xử lý bộ phân loại chính được fit trên tập huấn luyện chính. Ma trận đã chuẩn hóa trên toàn bộ tập huấn luyện chỉ dùng được cho bộ phân loại chính. Domain classifier cần học lại tiền xử lý trong từng fold.

## Công thức và chẩn đoán

1. Trong mỗi lớp `y`, đặt `D = 1` cho hồ sơ tháng 5, còn lại `D = 0`. Chia ba fold phân tầng theo `D` với seed 317. Với mỗi fold, fit tiền xử lý và logistic L2 trên hai fold còn lại, rồi lấy xác suất ngoài mẫu `u_i` của fold giữ lại. Dùng đặc trưng hồ sơ theo quy tắc làm sạch BAF. Tháng và nhãn chỉ dùng để tạo `D` và tách lớp. Loại định danh hàng khỏi đầu vào mô hình.
2. Tính `pi_y,fold` là tỷ lệ `D = 1` trong phần fit của fold, rồi tính `r_i = clip(u_i / pi_y,fold, 0.1, min(10, 1 / pi_y,fold))`. Báo số hồ sơ theo lớp, fold và `D`, AUC và Brier ngoài mẫu so với mốc `pi_y,fold`, phân vị tỷ số, tỷ lệ bị chặn ở hai đầu. Dùng lại tỷ số OOF khi thử các cặp ngưỡng ESS.
3. Với mỗi lớp, đặt `s_i = r_i ^ gamma_y` và tính `ESS(s) = sum(s)^2 / sum(s^2)`. Tìm bằng chia đôi số mũ lớn nhất trong `[0,1]` sao cho `ESS(s) / n_y >= rho_y`. Dùng `gamma_y = 1` nếu đã đạt ngưỡng tại đầu mút này, kể cả khi mọi tỷ số bằng nhau.
4. Với `eta_y = n_y / n`, dùng `a_1 = q / eta_1`, `a_0 = (1 - q) / eta_0` và `w_i = a_y * s_i / mean_y(s)`. Kiểm tra trọng số hữu hạn và dương, tổng trọng số lớp gian lận bằng `n*q`, tổng trọng số lớp hợp lệ bằng `n*(1-q)` và trung bình toàn tập bằng 1. Ghi số mũ, ESS/n và tỷ phần trọng số theo nhóm tuổi trong từng lớp.

## Thứ tự chọn

- **U** dùng trọng số 1. **CW** thử `q` là tỷ lệ gian lận của tập huấn luyện chính, 0,1, 0,25 và 0,5. Dùng lại kết quả U cho ứng viên tỷ lệ gian lận. Chọn `q` theo AP không trọng số tháng 6 ở seed 42.
- Giữ cùng `q` cho **CCRW‑E** và thử năm cặp ESS (hợp lệ, gian lận) trong cấu hình. Dùng lại CW cho cặp (1, 1). Chọn theo AP tháng 6 ở seed 42.
- Với ứng viên có AP cách AP cao nhất không quá `1e-6`, Phụ lục D.3 ưu tiên ESS thực đạt cao hơn. Pilot dùng giá trị nhỏ hơn trong hai tỷ lệ ESS/n để xếp ưu tiên khi cần gộp thành một số, sau đó chọn ứng viên đứng trước trong lưới nếu vẫn bằng nhau. Đây là quy ước triển khai cho pilot.
- Chạy lại cấu hình đã chọn với seed 317 và 2026. Lưu cấu hình, số cây và ngưỡng cảnh báo theo AP và FPR xác thực. Chốt ngưỡng theo quy tắc FPR ≤ 5% trên tháng 6 trước khi đánh giá tháng 7. CW trong pilot được huấn luyện cùng cấu hình mô hình với CCRW‑E và làm mốc so sánh trực tiếp.

REC, PERM và các kiểm tra cơ chế trong thuyết minh thuộc các lượt sau pilot.

## Chạy từ repo root

Kiểm tra nhanh trên 2.048 hồ sơ giả lập. Runner kiểm tra luồng cả ba seed LightGBM với tối đa 30 cây và lưu riêng kết quả có nhãn `SYNTHETIC`.

```powershell
python scripts/baf_ccrw_e.py smoke
```

Để chạy pilot thật khi đến bước 3, đặt BAF Base vào `data/raw/Base.csv` rồi chạy lệnh dưới đây. Runner giữ nguyên giá trị thiếu theo biểu diễn V1 cho LightGBM. Logistic điền trung vị riêng trong mỗi fold.

```powershell
python scripts/baf_ccrw_e.py fit
```

Mỗi lượt tạo một thư mục mới trong `results/ccrw_e/v1_pilot/`. Xem `domain_diagnostics.json` cho OOF, `weight_diagnostics.csv` cho trọng số và ESS, `validation_candidates.csv` cho bước chọn cấu hình và `validation_runs.csv` cho kết quả tháng 6. `FROZEN.json` ghi cấu hình, mô hình và ngưỡng xác thực đã khóa. Runner ở bước này dừng sau tháng 6.

Khi đã khóa pilot thật, truyền đường dẫn thư mục lượt fit vào trình đánh giá tháng 7.

```powershell
python scripts/evaluate_ccrw_e.py "results/ccrw_e/v1_pilot/fit_<id>"
```

Trình đánh giá dùng bộ tiền xử lý, số cây và ngưỡng của từng mô hình đã khóa từ tháng 6. Kết quả ghi vào `evaluation/` bên trong thư mục lượt fit, gồm `test_runs.csv` theo seed, `test_summary.csv` gộp seed và `test_deltas_by_seed.csv` cho chênh lệch CCRW‑E trừ CW theo seed. AP được tính từ điểm dự đoán tháng 7. Recall và FPR tại ngưỡng khóa cho biết hiệu quả của ngưỡng tháng 6 khi áp dụng sang tháng 7. FPR thực tế tháng 7 có thể lệch mức 5% dùng để chọn ngưỡng ở tháng 6.

## Khảo sát độ nhạy trên D1–D3

```powershell
python scripts/tune_ccrw_e.py --smoke
python scripts/tune_ccrw_e.py
```

Đợt khảo sát giữ `q = 0,10` từ pilot V1 và so sánh CW với bốn cấu hình CCRW‑E. Hai yếu tố được thay đổi là `k_recent` (1 hoặc 2 tháng cuối của tập huấn luyện) và cặp ESS (0,70; 0,85) hoặc (1,00; 0,85). Cặp thứ hai giữ trọng số trong lớp hợp lệ đồng đều. Mỗi cấu hình dùng cùng ba seed, phân vùng và tham số LightGBM.

| Cửa sổ | Huấn luyện | Xác thực | Đánh giá tháng kế tiếp |
|---|---|---|---|
| D1 | 0–2 | 3 | 4 |
| D2 | 0–3 | 4 | 5 |
| D3 | 0–4 | 5 | 6 |

Mỗi cửa sổ giữ riêng 128 hồ sơ mỗi lớp từ tháng cuối huấn luyện, với seed 317. Runner xếp hạng theo AP xác thực trung bình qua ba seed và ba cửa sổ, sau đó lưu `TUNING_LOCK.json` trước khi chấm CW và cấu hình CCRW‑E đứng đầu trên tháng kế tiếp. Xem `validation_ranking.csv` và `next_month_summary.csv` trong `results/ccrw_e/rolling/`. Các cửa sổ có tháng chồng giữa xác thực và đánh giá, và `q` đã được chọn ở pilot trước. Kết quả dùng để khảo sát độ nhạy. Lượt này dùng dữ liệu đến tháng 6.
