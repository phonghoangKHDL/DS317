# Thực nghiệm phiên bản tiền xử lý trên BAF

Pipeline này tạo sáu phiên bản của BAF Base và gọi lại các hàm huấn luyện trong `src/gru.py`. Đây là đợt khảo sát phiên bản dữ liệu trước khi triển khai CCRW-E. Điểm vào là `scripts/baf_variants.py`.

## Thiết kế

| Mã | Xử lý giá trị thiếu | Tăng cường | Tỷ lệ đích d |
|---|---|---|---:|
| V1 | Giữ trạng thái thiếu | Không | — |
| V2 | Điền trung vị | Không | — |
| V3 | Giữ trạng thái thiếu | ROS | 0,10 |
| V4 | Điền trung vị | ROS | 0,10 |
| V5 | Điền trung vị | SMOTENC | 0,10 |
| V6 | Điền trung vị | SMOTENC | 0,05 |

Tỷ lệ d là số hồ sơ gian lận chia cho số hồ sơ hợp lệ sau tăng cường. Số hồ sơ gian lận đích được làm tròn lên. Nếu tập huấn luyện đã đạt hoặc vượt tỷ lệ đích, bước tăng cường giữ nguyên tập đó. V3 và V4 dùng cùng cách chọn hồ sơ để lặp. V4 và V5 đối chiếu ROS với SMOTENC tại cùng tỷ lệ đích. V5 và V6 đối chiếu hai mức của SMOTENC.

Mã thiếu được chuyển thành giá trị thiếu bằng hàm hiện có trong `baf.py`. Trong V1 và V3, LightGBM và XGBoost dùng giá trị thiếu trực tiếp. MLP và nhánh LSR nhận mã số cố định cho ô thiếu để đầu vào hữu hạn. Mã này được gán sau chuẩn hóa hoặc biến đổi phân vị, với chính sách giống nhau trong từng nhóm đối chiếu. V2, V4, V5 và V6 tính trung vị và tham số biến đổi từ dữ liệu huấn luyện thật.

SMOTENC làm việc trước mã hóa one-hot, xử lý cột phân loại, tuổi và cột nhị phân dưới dạng phân loại trong bước sinh mẫu. Các mẫu mới được đánh dấu trong cache và có mã tháng -1 vì chúng không có tháng phát sinh thực. ROS giữ lại chỉ số gốc của hồ sơ được lặp. Cả hai chỉ thay đổi tập huấn luyện chính.

Tháng 0–5 dùng cho huấn luyện, tháng 6 cho xác thực và tháng 7 cho đánh giá. Tập tham chiếu của LRE và MWN được tách từ hồ sơ thật tháng 5, 128 hồ sơ mỗi lớp ở chế độ full, và giữ nguyên giữa các phiên bản. Pipeline kiểm mã hàng, nhãn, tháng, tuổi và tỷ lệ lớp của các tập trước khi chạy. Tăng cường chỉ được áp dụng cho tập huấn luyện chính.

## Chạy bằng notebook

Chọn kernel đã cài `requirements.txt`. Các notebook tự tìm thư mục repo khi mở từ `BAF_project/` hoặc từ thư mục con. Thiết lập chung nằm ở [notebooks/data_versions/config.json](../notebooks/data_versions/config.json), mặc định dùng `data/raw/Base.csv`, chế độ `full` và tất cả nhóm phương pháp. Đường dẫn tương đối trong file này tính từ thư mục gốc repo.

Sáu thành viên làm V1–V6, mỗi người một phiên bản. Thành viên thứ bảy thu bảng chung và làm demo BI.

1. Chạy `notebooks/data_versions/<Vn>/01_prepare_data.ipynb`. V1 chỉ đọc Base.csv gốc và in thống kê theo tập. Lần đầu chạy phương pháp trên V1, runner tạo mảng mô hình dùng chung từ raw. V2–V6 tạo mảng đã xử lý và in đường dẫn `results/data_versions_team/full/<Vn>/prepared/data/<Vn>/` cùng thống kê trước/sau. Notebook phương pháp dùng lại các mảng đó.
2. Với mỗi notebook 02–18 trong [reproduction/methods/](../notebooks/reproduction/methods/), điền một ô `DATA_VERSION` rồi Run All. Các notebook phương pháp có thể chạy độc lập sau 01. Mỗi phương pháp khóa ứng viên bằng AP tháng 6 tại seed đầu, sau đó chạy cấu hình đã chọn qua các seed. Thư mục mặc định là `results/data_versions_team/full/<Vn>/methods/<phương pháp>/` và chứa `FROZEN.json`, `validation_runs.csv`, `validation_ranking.csv` và CSV bàn giao.
3. Khi cần điểm tháng 7, giữ đúng phiên bản và môi trường. Nếu mở kernel mới, chạy ô cấu hình và khởi tạo. Đặt `EVALUATE_MONTH_7 = True` và chạy riêng ô cuối. Bước này dùng lựa chọn đã khóa và bổ sung kết quả tháng 7 vào CSV bàn giao.
4. Người làm BI mở [19_compare_versions.ipynb](../notebooks/data_versions/19_compare_versions.ipynb) sau khi nhận CSV.

| Nhóm | Notebook trong `notebooks/reproduction/methods/` (tên file trước `.ipynb`) |
|---|---|
| LightGBM | `02_lgbm_none`, `03_lgbm_balanced` |
| Losses | `04_ce`, `05_balanced`, `06_focal`, `07_cb_ce`, `08_cb_focal`, `09_drw`, `10_norm_ce`, `11_ldam_drw` |
| Meta weighting | `12_ce_batch256`, `13_lre`, `14_mwn` |
| Imbalance-XGBoost | `15_xgb_none`, `16_xgb_weighted`, `17_xgb_focal` |
| LSR | `18_lsr` dùng chung mô hình phụ cho sáu cấu hình MLP/LightGBM, xuất riêng CSV theo từng cấu hình |

Ví dụ V4, chạy [V4/01_prepare_data.ipynb](../notebooks/data_versions/V4/01_prepare_data.ipynb), mở [02_lgbm_none.ipynb](../notebooks/reproduction/methods/02_lgbm_none.ipynb), đặt `DATA_VERSION = "V4"` và Run All. Xem AP và cấu hình đã khóa trong `results/data_versions_team/full/V4/methods/lgbm_none/`. Sau bước đánh giá tháng 7 tùy chọn, bàn giao `V4_lgbm_none.csv`. Lặp bước phương pháp cho những notebook còn lại với cùng V4. Tiền tố số dùng để sắp notebook. Mã phương pháp dùng để đặt tên thư mục và CSV.

Có thể chạy nhanh trên Base với `mode: "pilot"` và `suites: ["lightgbm"]`. Đặt biến môi trường `BAF_DATA_VERSIONS_CONFIG` trước khi mở kernel nếu cần cấu hình riêng, ví dụ `notebooks/data_versions/config.local.json`. Dùng cùng mode, nhóm phương pháp và phiên bản code cho CSV gộp. Khi thay đổi cấu hình của lượt đã tạo trong cùng chế độ, đặt `output_root` mới.

## Bàn giao cho BI

Mỗi người gửi CSV `Vn_<phương pháp>.csv`. Người làm BI dùng cùng cấu hình chung, tạo `results/data_versions_team/full/bi_inbox/` và chép các CSV vào đó. Sau đó chạy [19_compare_versions.ipynb](../notebooks/data_versions/19_compare_versions.ipynb). Notebook cũng đọc được bảng kết quả có sẵn trên cùng máy. Với `pilot` hoặc `synthetic`, dùng thư mục theo mode tương ứng.

- `validation_ranking_all.csv` xếp theo AP trung bình tháng 6, kèm độ lệch chuẩn và số seed. Khi so phiên bản, đối chiếu trong cùng phương pháp và xem số phương pháp đã có của từng phiên bản.
- `bi_metrics.csv` có một dòng cho mỗi phiên bản, nhóm, phương pháp, tập và seed, kèm tháng, ứng viên, AP, ROC-AUC, các chỉ số ở ngưỡng khóa, FPR/TPR theo nhóm tuổi, độ chênh và tỷ số FPR. Ô trống giữ nguyên khi chỉ số thiếu hoặc không tính được. Nhóm tuổi là dưới 50 và từ 50 trở lên.
- Bước gộp kiểm mode, dữ liệu nguồn, phân vùng xác thực/đánh giá, cấu hình huấn luyện và các dòng trùng. Hàng tháng 7 phải có hàng tháng 6 cùng phương pháp, seed và ứng viên.

## Tệp giữ lại

- Các notebook `02_run_sota.ipynb` của luồng chạy batch được giữ local ở `notebooks/data_versions/legacy_batch/`. Các notebook tái lập lịch sử ở [notebooks/reproduction/history/](../notebooks/reproduction/history/) và minh chứng cũ dùng để đối chiếu.
- Raw, cache tiền xử lý, checkpoint, log và kết quả làm việc ghi trong các thư mục local theo `.gitignore`. Lượt lưu trong `results/` có các ngoại lệ cho minh chứng lịch sử.
- Hai bản Word local chứa thông tin thành viên và mã số sinh viên, cần xác nhận phạm vi chia sẻ trước khi thêm vào kho công khai.
- Giữ `epochs.csv.tmp` trong lượt kiểm tra cũ `original_checks_582e4a8ada1a` và các `__pycache__/` trong snapshot `evidence/src/`. Cần kiểm tra phạm vi manifest trước khi dọn riêng các thư mục minh chứng.

## Chạy bằng PowerShell

Mở PowerShell tại thư mục gốc dự án. Đặt Base.csv của BAF tại `data/raw/Base.csv` hoặc thêm `--data "đường dẫn tới Base.csv"`. Chế độ pilot và full kiểm tra SHA-256 của Base giống đợt khảo sát cũ.

```powershell
$Python = 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe'
& $Python -m pip install -r requirements.txt
& $Python -m pip check
& $Python -B scripts/baf_variants.py fit --mode pilot --suites lightgbm --device cpu --output results/data_versions_pilot_no_standalone_ldam
```

Lệnh pilot chạy LightGBM không trọng số và có trọng số lớp trên cả sáu phiên bản, với mẫu nhỏ hơn và ngân sách rút gọn. Bảng xếp hạng của lượt chạy mới nằm ở `results/data_versions_pilot_no_standalone_ldam/validation_ranking.csv`. Thêm `--versions V1 V2 V4 V5` nếu muốn chọn một phần. Có thể dùng `prepare` thay `fit` nếu chỉ cần tạo cache và kiểm tra số hàng. Khi chuyển từ prepare sang fit, giữ cùng lựa chọn phiên bản, nhóm phương pháp và thư mục kết quả.

Lượt chạy đầy đủ dùng các phương pháp đã tái triển khai và đối chứng cùng mô hình. Khi cần XGBoost với loss tùy chỉnh hoặc LSR, bước `fit` tự lấy và kiểm tra mã tác giả theo khóa nguồn của dự án. Cần Git và mạng ở lần tải đầu. LSR có thêm các mô hình phụ nên cần nhiều thời gian và dung lượng đĩa hơn. Có thể chạy từng nhóm vào thư mục riêng, chẳng hạn `--suites losses meta` hoặc `--suites lsr`.

```powershell
$Run = 'results/data_versions_full_no_standalone_ldam'
& $Python -B scripts/baf_variants.py fit --mode full --suites all --device auto --output $Run
& $Python -B scripts/baf_variants.py evaluate --mode full --suites all --device auto --output $Run
```

Dùng thư mục mới cho phase này vì manifest của các lượt cũ ghi hash runner trước khi lọc LDAM. Dùng cùng tùy chọn và thư mục cho cả `fit` và `evaluate`. `fit` chốt cấu hình theo AP xác thực và ghi `FROZEN.json`. `evaluate` dùng cấu hình và ngưỡng đã khóa để tính kết quả trên tháng 7.

| Nhóm | Các cấu hình |
|---|---|
| `lightgbm` | LightGBM không trọng số và cân bằng lớp |
| `losses` | CE, balanced, Focal, CB-CE, CB-Focal, DRW, norm-CE, LDAM–DRW |
| `meta` | CE cùng batch size 256, LRE, MWN |
| `xgboost` | XGBoost không trọng số, weighted loss, focal loss |
| `lsr` | MLP và LightGBM, mỗi mô hình có đối chứng không trọng số, cân bằng lớp và trọng số LSR |

Với `--suites all`, mỗi phiên bản V1–V6 có **22 cấu hình phương pháp** trước khi chọn siêu tham số theo AP. Phase này bỏ LDAM độc lập và giữ LDAM–DRW vì phương pháp kết hợp có áp dụng trọng số lớp theo giai đoạn. Notebook tái lập và kết quả LDAM độc lập của phase trước tiếp tục dùng định nghĩa chung trong `src/gru.py`.

ROS nằm ở bước tạo phiên bản. Kết quả RUS của đợt khảo sát trước vẫn được đối chiếu ở notebook 19. Chọn từng cấu hình bằng AP xác thực ở seed đầu tiên, sau đó xếp hạng theo AP trung bình ở các seed đã chạy. Tháng 7 của Base từng được quan sát trong khảo sát trước, nên kết quả trên đó được dùng làm kết quả phát triển.

## Tệp kết quả

- `data_summary.csv` ghi số hồ sơ thật, số hồ sơ được thêm và tỷ lệ lớp theo phiên bản, tập dữ liệu.
- `partition_audit.json` ghi số lượng và hash mã hàng, nhãn, tháng và tuổi theo phiên bản. Hash của validation, test và tập tham chiếu phải giống nhau giữa các phiên bản.
- `validation_runs.csv` và `validation_ranking.csv` ghi kết quả xác thực.
- `FROZEN.json` ghi cấu hình được chọn và danh sách mô hình đã chốt.
- `evaluation/test_summary.csv` ghi AP, ROC-AUC, tỷ lệ phát hiện tại FPR 5%, độ đo ở ngưỡng đã khóa và FPR theo tuổi. Thứ tự dòng theo xếp hạng xác thực.
- `evaluation/scores/` lưu điểm cùng mã hàng để đối chiếu lại kết quả.
