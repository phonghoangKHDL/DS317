# DS317 — Đánh trọng số mẫu trên BAF

Dự án so sánh các phương pháp xử lý mất cân bằng lớp trên sáu phiên bản của bộ dữ liệu Bank Account Fraud (BAF). Mỗi người phụ trách một phiên bản chạy **01 → 02–18**. Người tổng hợp kết quả chạy **19**.

**Xem số liệu để viết báo cáo:** [bảng kết quả, EDA và biểu đồ](results/report/README.md). Bản tổng hợp có đầy đủ sáu phiên bản V1–V6. CCRW‑E được lưu như thực nghiệm bổ sung trên V1, kèm phân tích lỗi.

**Cùng viết báo cáo:** [bàn giao, rà soát thuyết minh và chia đầu việc](docs/REPORT_HANDOFF.md) · [khung LaTeX tách chương](docs/report_outline/README.md).

**Demo web và dashboard:** [hướng dẫn chạy, so sánh V1–V6 và rà soát hồ sơ](demo/README.md).

## Cây thư mục dùng để chạy

```text
DS317/
├── data/
│   └── raw/                    # Đặt Base.csv gốc tại đây
├── notebooks/
│   ├── data_versions/
│   │   ├── config.json         # Đường dẫn dữ liệu, chế độ chạy và nơi lưu kết quả
│   │   ├── V1/ … V6/           # Mỗi thư mục có 01_prepare_data.ipynb
│   │   └── 19_compare_versions.ipynb  # Gộp CSV cho BI
│   └── reproduction/
│       └── methods/            # 17 notebook phương pháp, đánh số 02–18
├── scripts/                    # Chạy pipeline và nối notebook với mã dùng chung
├── src/                        # Đọc dữ liệu, mô hình và logic huấn luyện
├── supplement/                 # Tiền xử lý V1–V6 và tính chỉ số
├── results/
│   ├── report/                 # Số liệu, biểu đồ và phân tích lỗi để viết báo cáo
│   ├── data_versions_team/     # Đầu ra huấn luyện V1–V6 trên máy chạy
│   └── ccrw_e/                 # Đầu ra CCRW-E trên máy chạy
├── docs/                       # Thiết kế thực nghiệm và hướng dẫn chi tiết
├── references/                 # Tài liệu tham khảo
└── requirements.txt           # Các gói Python cần cài
```

## 1. Clone và cài môi trường

Cần Git và Python 3.11 trở lên. Ví dụ dưới đây dùng PowerShell trên Windows. Nếu dùng VS Code, cài hai extension **Python** và **Jupyter**.

```powershell
git clone https://github.com/phonghoangKHDL/DS317.git
cd DS317
py -3.11 -m venv .venv
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install --upgrade pip
```

Nếu chạy CPU trên Windows, cài PyTorch bằng lệnh dưới. Nếu dùng GPU NVIDIA, lấy lệnh cài CUDA phù hợp với máy và thay `pip3` bằng `& $Python -m pip`. [Bộ chọn cài đặt PyTorch](https://pytorch.org/get-started/locally/)

```powershell
# Chỉ dùng lệnh này khi chọn CPU trên Windows.
& $Python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
```

Sau khi cài PyTorch, cài các gói còn lại vào cùng môi trường.

```powershell
& $Python -m pip install -r requirements.txt
& $Python -m pip check
```

Mở thư mục `DS317` trong VS Code và chọn kernel Python **.venv** khi mở notebook. Nếu đã có môi trường chạy dự án, chọn kernel của môi trường đó. Lần đầu chạy XGBoost và LSR cần kết nối mạng để lấy mã nguồn đã khóa theo commit.

## 2. Đặt dữ liệu đầu vào

Tải **Base.csv** từ bộ BAF của Feedzai và đặt vào thư mục có sẵn `data/raw/`. Mọi thành viên dùng cùng file gốc ở `data/raw/Base.csv`. [Tải BAF trên Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)

Có thể kiểm tra SHA-256 bằng PowerShell từ gốc repo.

```powershell
Get-FileHash data/raw/Base.csv -Algorithm SHA256
```

Hash của bản dùng trong đồ án là `7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809`.

## 3. Chuẩn bị dữ liệu rồi chạy phương pháp

1. **Chạy notebook 01 của phiên bản được giao.** Mở `notebooks/data_versions/<Vn>/01_prepare_data.ipynb` và bấm **Run All**. V1 đọc và kiểm tra `Base.csv`. Runner tạo cache V1 ở lần đầu chạy phương pháp. V2–V6 tạo dữ liệu đã xử lý ở bước 01 và in số hồ sơ từng lớp.
2. **Chạy notebook 02–18.** Đặt `DATA_VERSION` trong ô đầu của từng notebook rồi bấm **Run All**. Ví dụ, người làm V4 chạy notebook 01 trong thư mục V4, rồi đặt `DATA_VERSION = "V4"` trong notebook 02 và các notebook còn lại. Người làm V1 giữ `DATA_VERSION = "V1"`. Các notebook phương pháp dùng chung dữ liệu đã chuẩn bị. [Ví dụ bước 01 của V4](notebooks/data_versions/V4/01_prepare_data.ipynb) · [Notebook 02](notebooks/reproduction/methods/02_lgbm_none.ipynb) · [Thư mục notebook phương pháp](notebooks/reproduction/methods/)

Notebook **02–03** chạy LightGBM, **04–11** chạy nhóm loss gồm LDAM–DRW, **12–14** chạy CE batch 256 và meta-weighting, **15–17** chạy XGBoost, còn **18** chạy LSR. Chạy đủ 02–18 để có **22 cấu hình** cho phiên bản của mình.

Cấu hình mặc định dùng `mode: "full"` và `suites: ["all"]`. Cả nhóm giữ cùng commit và cấu hình khi chạy để gộp bảng kết quả. [Cấu hình chung](notebooks/data_versions/config.json) · [Thiết kế từng phiên bản](docs/DATA_VERSIONS.md)

## 4. AP tháng 6 và AP tháng 7

| Dữ liệu | Vai trò | Dùng kết quả thế nào |
|---|---|---|
| **Tháng 0–5** | Huấn luyện | Mô hình học từ dữ liệu giai đoạn này. Pipeline tính tham số tiền xử lý và áp dụng tăng cường trên tập huấn luyện. |
| **Tháng 6** | Xác thực (`validation`) | Chọn cấu hình và ngưỡng cảnh báo cho từng phương pháp. Dùng AP tháng 6 để xếp hạng xác thực. |
| **Tháng 7** | Đánh giá (`test`) | Đo AP và các chỉ số của mô hình đã chốt trên dữ liệu tháng kế tiếp. Dùng điểm này cho bảng kết quả đánh giá cuối. |

1. **Lượt đầu, giữ `EVALUATE_MONTH_7 = False` và Run All.** Với từng phương pháp, notebook chọn ứng viên theo AP tháng 6 ở seed đầu, chạy cấu hình đã chọn qua các seed và lưu lựa chọn vào `FROZEN.json`. Xem AP trung bình tháng 6 trong `validation_ranking.csv`.
2. **Sau khi nhóm đã tổng hợp AP tháng 6 của V1–V6, chạy đánh giá tháng 7.** Để có bảng so sánh đầy đủ, chạy bước này trên cả 17 notebook phương pháp của mỗi phiên bản. Trên máy đã huấn luyện, đặt `EVALUATE_MONTH_7 = True` và chạy riêng ô cuối. Nếu mở kernel mới, chạy ô cấu hình và ô khởi tạo trước. Notebook dùng mô hình và ngưỡng đã khóa để ghi `evaluation/test_summary.csv` và bổ sung các dòng tháng 7 vào CSV bàn giao. Giữ nguyên cấu hình đã chốt khi đọc kết quả tháng 7.

## 5. Gộp kết quả cho BI

Mỗi thành viên gửi các file `Vn_<phương pháp>.csv` trong `results/data_versions_team/full/<Vn>/methods/`. Ví dụ CSV LightGBM của V4 nằm ở `results/data_versions_team/full/V4/methods/lgbm_none/V4_lgbm_none.csv`.

Người làm BI chép các CSV vào `results/data_versions_team/full/bi_inbox/` rồi chạy **Run All** notebook 19. [19_compare_versions.ipynb](notebooks/data_versions/19_compare_versions.ipynb)

Nếu đã có một CSV gộp theo phiên bản, đặt `Vn_bi_metrics.csv` tại `results/data_versions_team/full/Vn/`. Notebook 19 cũng đọc cách bàn giao này.

- `results/data_versions_team/full/validation_ranking_all.csv` chứa xếp hạng AP tháng 6.
- `results/data_versions_team/full/bi_metrics.csv` chứa kết quả theo phiên bản, phương pháp và seed, kèm chỉ số theo nhóm tuổi. Lọc `split = validation` và `month = 6` để xem điểm xác thực. Lọc `split = test` và `month = 7` để xem điểm đánh giá sau khi đã chạy ô cuối.

## 6. Tìm số liệu và minh chứng

- [Bộ số liệu báo cáo](results/report/README.md) tập trung EDA, các CSV V1–V6 đã xác minh và phân tích lỗi CCRW‑E. [Tình trạng bàn giao theo phiên bản](results/report/data_versions/coverage.csv).
- **Ngoại lai và làm giàu đặc trưng.** Thực nghiệm riêng trên BAF Base, so sánh dữ liệu gốc với dữ liệu thêm đặc trưng từ phân cụm, điểm ngoại lai và hồi quy. Số liệu lấy từ báo cáo nguồn của nhóm, đang chờ đối chiếu với mã và đầu ra gốc. [Minh chứng và tình trạng tái lập](docs/REPORT_HANDOFF.md#minh-chứng-chất-lượng-dữ-liệu-và-làm-giàu-đặc-trưng) · [Chương 3 — Dữ liệu](docs/report_outline/chapters/03-du-lieu.tex) · [Chương 5 — Kết quả](docs/report_outline/chapters/05-ket-qua.tex).
- [Bản đồ tệp dự án](docs/PROJECT_MAP.md) chỉ vị trí của notebook, kết quả, biểu đồ cũ và đầu ra giữ trên máy.
