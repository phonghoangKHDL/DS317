# Số liệu báo cáo DS317

## Kết quả chính trên BAF Base

| Nội dung | Tệp |
|---|---|
| Phân bố lớp theo tháng | [CSV](eda/class_by_month.csv) |
| Giá trị thiếu theo biến sau áp dụng quy ước BAF | [CSV](eda/missing_by_feature.csv) |
| Tổng quan dữ liệu và biểu đồ giá trị thiếu | [PNG](eda/base_overview.png) |
| Tình trạng bàn giao V1–V6 | [CSV](data_versions/coverage.csv) |
| Số hồ sơ trong từng phân vùng đã kiểm chứng | [CSV](data_versions/partition_counts.csv) |
| Số hồ sơ đích sau tăng cường của V1–V6 | [CSV](data_versions/train_sampling_targets.csv) |
| Số liệu cho BI theo từng seed | [CSV](data_versions/bi_metrics.csv) |
| Trung bình và độ lệch chuẩn qua ba seed | [CSV](data_versions/metrics_summary.csv) |
| AP tháng 6 và tháng 7 của các cấu hình đứng đầu xác thực | [CSV](data_versions/validation_leaders.csv) · [PNG](data_versions/validation_leaders.png) |

BAF Base có 1.000.000 hồ sơ, trong đó 11.029 hồ sơ gian lận (1,1029%). Tỷ lệ gian lận là 1,3405% ở tháng 6 và 1,4746% ở tháng 7. Theo quy ước làm sạch dùng trong mã, hai biến có tỷ lệ thiếu cao nhất là `intended_balcon_amount` (74,2523%) và `prev_address_months_count` (71,2920%).

Bảng BI đã xác minh có **792 dòng** của V1–V6, đủ 22 cấu hình × 3 seed × 2 tháng cho mỗi phiên bản. V2, V3, V4 và V6 dùng CSV bàn giao. Bảng `partition_counts.csv` dùng kiểm kê phân vùng lưu tại máy của V1 và V5. Bảng `train_sampling_targets.csv` ghi riêng các số đếm suy ra từ quy tắc tăng cường cho V2, V3, V4 và V6. Trong số liệu theo seed, tháng 6 dùng chọn cấu hình, tháng 7 dùng đánh giá các cấu hình đã khóa. `ap_mean` là trung bình AP qua ba seed và `ap_std` là độ lệch chuẩn mẫu.

Biểu đồ chọn một cấu hình theo thứ tự bảng để trình bày khi có đồng hạng AP tháng 6. CSV đi kèm giữ tất cả cấu hình đồng hạng và AP tháng 7 tương ứng.

## CCRW‑E là thực nghiệm bổ sung

| Nội dung | Tệp |
|---|---|
| Pilot V1 tháng 6 và tháng 7 theo seed | [Tháng 6](ccrw_e/pilot_month_6.csv) · [Tháng 7](ccrw_e/pilot_month_7.csv) |
| So sánh các lựa chọn trọng số qua D1–D3 | [Xác thực](ccrw_e/rolling_validation.csv) · [Tháng kế tiếp](ccrw_e/rolling_next_month.csv) |
| TP, FP, FN, TN theo nhóm hồ sơ và seed | [CSV](ccrw_e/error_slices_by_seed.csv) |
| Hồ sơ chỉ một trong hai phương pháp CW và CCRW‑E cảnh báo | [CSV](ccrw_e/alert_disagreements_by_seed.csv) |
| Recall và FPR theo nhóm ở tháng 7 | [PNG](ccrw_e/error_slices.png) |

Trên V1 tháng 7, AP trung bình của CW là **0,214023**, so với **0,211397** của CCRW‑E. Bản CCRW‑E dùng hai tháng gần nhất tốt nhất trong lưới khảo sát D1–D3 vẫn có AP thấp hơn CW ở 9/9 cặp cửa sổ–seed trên tháng kế tiếp. Các kết quả CCRW‑E dùng LightGBM chung trong pilot và được báo cáo cùng đối chứng CW của pilot.

### Phân tích lỗi tháng 7

Mỗi phương pháp dùng ngưỡng cảnh báo riêng đã chốt từ tháng 6. Các số trong bảng là trung bình ba seed trên cùng tập hồ sơ.

| Nhóm | Hồ sơ gian lận | Recall CW | Recall CCRW‑E | FPR CW | FPR CCRW‑E |
|---|---:|---:|---:|---:|---:|
| Toàn bộ | 1.428 | 53,48% | 48,46% | 4,04% | 3,33% |
| Dưới 50 tuổi | 1.010 | 46,86% | 41,16% | 3,17% | 2,49% |
| Từ 50 tuổi | 418 | 69,46% | 66,11% | 9,94% | 9,04% |
| Có ít nhất một ô thiếu | 1.418 | 53,86% | 48,80% | 4,30% | 3,54% |
| Không có ô thiếu | 10 | 0,00% | 0,00% | 0,08% | 0,08% |

Trung bình mỗi seed, **98** hồ sơ gian lận chỉ CW cảnh báo và **26,33** hồ sơ gian lận chỉ CCRW‑E cảnh báo. Số cảnh báo sai giảm khoảng **676,67** hồ sơ mỗi seed, đồng thời số gian lận phát hiện giảm khoảng **71,67**. Mức giảm recall lớn hơn ở nhóm dưới 50 tuổi, khoảng **5,71 điểm phần trăm**, so với **3,35 điểm phần trăm** ở nhóm từ 50 tuổi.

Nhóm không có ô thiếu chỉ có 10 hồ sơ gian lận. Kết quả theo ô thiếu và theo tuổi mang tính mô tả. Các nhóm tuổi và nhóm thiếu có thể chồng nhau. So sánh tại ngưỡng khóa phản ánh hai mức cảnh báo khác nhau. AP dùng thêm điểm dự đoán toàn bộ để đánh giá chất lượng xếp hạng.

## Tái tạo bộ số liệu

Trình xuất dùng `Base.csv` đúng SHA-256, CSV bàn giao chế độ `full` và điểm dự đoán đã lưu. Lệnh chỉ đọc các kết quả, tính lại thống kê và biểu đồ. Tệp [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json) ghi nguồn và mã băm để đối chiếu trên máy có dữ liệu.

```powershell
python -B scripts/build_report_artifacts.py `
  --pilot results/ccrw_e/v1_pilot/fit_20261208_205114_d30afbb5 `
  --rolling results/ccrw_e/rolling/tune_20261208_211051_dad5787a
```

Khi có CSV bàn giao còn thiếu, đặt `Vn_bi_metrics.csv` vào `results/data_versions_team/full/Vn/` rồi xuất lại. Trình xuất kiểm tra schema, seed, cấu hình đã khóa và mã băm phân vùng trước khi gộp. Sau khi clone, có thể xem ngay các số liệu tổng hợp trong thư mục này.
