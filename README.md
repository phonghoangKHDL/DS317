# DS317 — Đánh trọng số mẫu trên BAF

Đồ án xử lý mất cân bằng dữ liệu Bank Account Fraud: class/cost weighting, chọn trọng số bằng validation và chuyển giao các cơ chế weighting từ paper sang BAF.

**Kết quả:** [bảng tổng hợp](results/advisor_combined/RESEARCH_TABLE.md) · [phương pháp/protocol](docs/RESEARCH_METHODS.md) · [phạm vi kiểm chứng](docs/advisor/IMPLEMENTATION_SCOPE.md).

## Cấu trúc

| Thư mục | Vai trò |
|---|---|
| `notebooks/baselines/` | Baseline 01–03 và khảo sát class weighting 09 |
| `notebooks/setup/` | Notebook 11 chuẩn bị campaign cho nhóm tái lập |
| `notebooks/reproduction/history/` | Notebook đã tái lập, gồm GRU/Feedzai, các phương pháp trọng số và bảng kết quả cũ |
| `notebooks/reproduction/methods/` | Notebook theo phương pháp cho đợt V1–V6 |
| `notebooks/data_versions/` | Chuẩn bị V1–V6, cấu hình chung và gộp CSV cho BI |
| `src/`, `supplement/` | Dữ liệu, mô hình, weighting và tổng hợp kết quả |
| `results/` | Bảng, cấu hình, lựa chọn đã khóa, score/nhãn để kiểm chứng |
| `docs/`, `references/` | Protocol, khảo sát, source lock, giấy phép và hướng dẫn chi tiết |
| `scripts/` | Verifier kết quả và pipeline khảo sát sáu phiên bản dữ liệu BAF |

Dataset, model, cache, full proof và log/worker notebook lặp giữ local. Các báo cáo quản trị và profile cài trùng đã gỡ khỏi main; người clone dùng requirements.txt và README này. Giữ lịch sử Git và bản đầy đủ tại máy.

## Clone và cài đặt

Người clone mới dùng **một file `requirements.txt`** cho luồng chính. File này chứa các gói dữ liệu, weighting, XGBoost, notebook/plot và PyTorch; không còn phải chọn giữa requirements thường và research.

Cần Git và Python3.11 trở lên. Ví dụ dưới đây dùng Python3.11 trên Windows; Linux/macOS dùng `python3.11 -m venv .venv` và `.venv/bin/python` thay đường dẫn interpreter.

```powershell
git clone https://github.com/phonghoangKHDL/DS317.git
cd DS317
py -3.11 -m venv .venv
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install --upgrade pip
```

Chọn **một** cách cài PyTorch trong chính môi trường mới:

- **CPU:** dùng lệnh dưới trên Windows/Linux. Các notebook GRU và SmallCNN tự chọn CPU khi kernel không thấy CUDA. Các lượt huấn luyện full, đặc biệt GRU và LSR, có thể chạy nhiều giờ. Trên macOS, cài Torch từ PyPI.
- **NVIDIA GPU:** lấy lệnh Windows/Linux, Pip, Python, CUDA phù hợp máy từ [bộ chọn chính thức của PyTorch](https://pytorch.org/get-started/locally/). Dùng `$Python -m pip` thay `pip3` trong lệnh đó. Không chọn CUDA theo máy tác giả nếu driver/máy của bạn khác.

```powershell
# Chỉ chạy dòng này khi chọn CPU.
& $Python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu

# Sau khi đã chọn CPU hoặc CUDA, cài phần còn lại bằng cùng một file.
& $Python -m pip install -r requirements.txt
& $Python -m pip check
& $Python -B scripts/verify_repository.py --imports
```

`requirements.txt` chấp nhận Torch2.x đã cài, gồm bản CPU/CUDA; không dùng `--upgrade` khi muốn giữ phiên bản đó. Các bước trên dành cho **venv mới**. Môi trường `ml-gpu` cũ có manifest/source lock riêng, không cần cài lại. Máy tác giả đã dùng Python3.14.3, Torch2.14.1+cu130/CUDA13.0; [snapshot môi trường lịch sử](docs/repository/ENVIRONMENT.json) dùng để truy nguồn, không phải file cài cho mọi máy.

Verifier kiểm size/SHA-256 theo Git index, notebook,14 kiểm tra selector của20,75 score BAF,30 bộ dự đoán nhỏ và bảng tổng hợp. Nó không train, tải dữ liệu, chạy HPO hay bootstrap. `--output` phải nằm ngoài working copy. Chỉ xem báo cáo có thể mở CSV/notebook có output ngay; không cần train.

Cache tải gói mặc định nằm trong `.cache/baf-research/` của repo. Có thể đặt `BAF_CACHE_ROOT` trước khi mở kernel nếu muốn lưu cache tải gói ở nơi khác. Notebook 07, 08 và 11 lấy mã tác giả theo commit đã khóa. Notebook 08 tự chuẩn bị Optuna/Aequitas trong thư mục riêng `external/feedzai08_runtime/packages`.

Mở thư mục `DS317` bằng VS Code, chọn kernel `.venv` vừa tạo. Nếu Jupyter không thấy kernel:

```powershell
& $Python -m ipykernel install --user --name ds317-baf --display-name "DS317 BAF"
```

## Dữ liệu

Tải **Base.csv** từ [BAF trên Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) theo [nguồn Feedzai](https://github.com/feedzai/bank-account-fraud). Tạo thư mục `data/raw/` trong bản clone rồi đặt file ở `data/raw/Base.csv`. Git bỏ qua dữ liệu và thông tin xác thực cục bộ. Bản dùng trong đồ án có 1.000.000 hồ sơ, gồm 11.029 hồ sơ gian lận. Kiểm tra SHA-256 như dưới đây.

```text
7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809
```

Kiểm bằng `Get-FileHash data/raw/Base.csv -Algorithm SHA256`. Notebook20 tự tải MNIST/CIFAR-10 có kiểm MD5 vào `data/external/advisor`. Không cần các dataset để kiểm chứng score đã lưu.

## Khảo sát sáu phiên bản dữ liệu theo nhóm

Sáu thành viên phụ trách mỗi người một phiên bản V1–V6. Thành viên thứ bảy nhận CSV để dựng demo BI. Các máy dùng cùng [config.json](notebooks/data_versions/config.json) và bản mã nguồn. Mặc định dữ liệu đặt ở `data/raw/Base.csv`, chế độ là `full` và tất cả nhóm phương pháp được bật.

| Thứ tự | Notebook | Cách chạy |
|---|---|---|
| **01** | `notebooks/data_versions/<Vn>/01_prepare_data.ipynb` | Run All cho phiên bản của mình. V1 đọc Base.csv gốc. V2–V6 in đường dẫn cache và số hồ sơ từng lớp trước và sau xử lý. |
| **02–18** | [notebooks/reproduction/methods/](notebooks/reproduction/methods/) | Trong từng notebook, đặt `DATA_VERSION` rồi Run All để khóa cấu hình theo AP tháng 6 vào `FROZEN.json`. Các phương pháp 02–18 có thể chạy độc lập sau 01. |
| **19** | [19_compare_versions.ipynb](notebooks/data_versions/19_compare_versions.ipynb) | Người làm BI chép các CSV `Vn_<phương pháp>.csv` vào `results/data_versions_team/full/bi_inbox/` rồi chạy 19 để xuất `validation_ranking_all.csv` và `bi_metrics.csv`. |

Trong nhóm 02–18, **02–03** là LightGBM, **04–11** là nhóm loss, **12–14** là CE batch 256 và meta-weighting, **15–17** là XGBoost, **18** là LSR. Notebook 11 của đợt V1–V6 chạy LDAM–DRW. Minh chứng LDAM độc lập thuộc đợt tái lập trước.

Ví dụ V4, chạy [V4/01_prepare_data.ipynb](notebooks/data_versions/V4/01_prepare_data.ipynb) rồi mở [02_lgbm_none.ipynb](notebooks/reproduction/methods/02_lgbm_none.ipynb), đặt `DATA_VERSION = "V4"` và Run All. Khi cần đánh giá tháng 7, bật `EVALUATE_MONTH_7 = True` và chạy riêng ô cuối sau khi đã khóa cấu hình. Lấy CSV bàn giao từ `results/data_versions_team/full/V4/methods/lgbm_none/`. Tên thư mục kết quả và CSV dùng mã phương pháp, ví dụ `V4_lgbm_none.csv`.

Với V1, chạy [V1/01_prepare_data.ipynb](notebooks/data_versions/V1/01_prepare_data.ipynb) để kiểm tra Base.csv. Sau đó mở [02_lgbm_none.ipynb](notebooks/reproduction/methods/02_lgbm_none.ipynb), giữ `DATA_VERSION = "V1"` và Run All. Lần chạy phương pháp đầu tiên sẽ tạo cache mô hình từ raw. Chạy tiếp 03–18 với cùng V1 và lấy các CSV `V1_<phương pháp>.csv` từ `results/data_versions_team/full/V1/methods/`.

Kiểm tra đã chạy gồm 17 notebook phương pháp, đủ 22 cấu hình xác thực V4 trên dữ liệu giả lập, và bước gộp 19. Notebook 02 cũng đã được kiểm tra với pilot V4 trên BAF thật qua ba seed.

Xem [thiết kế V1–V6, danh sách notebook và ví dụ chạy V4](docs/DATA_VERSIONS.md).

## Thứ tự notebook của đợt tái lập trước

Mở notebook từ thư mục gốc repo hoặc từ thư mục con trong `notebooks/`, chọn kernel của môi trường đã cài rồi bấm **Run All** theo nhánh dưới đây. Các notebook tự tìm dữ liệu và kết quả của bước trước. Dùng cùng môi trường và thiết bị cho các bước của một nhánh. Kiểm tra dung lượng trống trước khi chạy full vì feature cache, checkpoint và proof đều được ghi vào `results/`.

| Thứ tự notebook | Vị trí | Nội dung |
|---|---|---|
| 01 → 02 → 03 | [baselines/](notebooks/baselines/) | Baseline LR/LightGBM → cost weighting → so sánh hai lượt vừa chạy |
| 04 | [history/](notebooks/reproduction/history/) | GRU pilot, dùng để kiểm tra luồng |
| 05 → 06 | [history/](notebooks/reproduction/history/) | GRU full seed 1234 → thêm seed 317 và 2026 trong cùng môi trường |
| 07 | [history/](notebooks/reproduction/history/) | Chạy GRU nguồn với 10 trial HPO và fixed recipe. Khuyến nghị GPU |
| 08 | [history/](notebooks/reproduction/history/) | Chạy benchmark Feedzai trên Base với 100 trial. Top-five test dùng để mô tả |
| 09 | [baselines/](notebooks/baselines/) | Chọn none/balanced/tuned trên validation tháng 6 rồi đánh giá tháng 7 |
| **11 → 12 → 13 → 14 → 15 → 16 → 17 → 18 → 19 → 21** | [11 chuẩn bị](notebooks/setup/11_BAF_research_prepare.ipynb), [12–21 tái lập](notebooks/reproduction/history/) | Tạo cache, chạy bốn nhóm phương pháp, đánh giá, kiểm chứng score và gộp bảng cuối |
| 20 | [history/](notebooks/reproduction/history/) | Chạy độc lập để kiểm công thức và kiểm tra CB/LRE/MWN trên MNIST/CIFAR-10 |

**Chạy lại đợt tái lập trước.** Các notebook 03/06 dùng lượt 01/02/05 đã kiểm chứng. Notebook 11 của đợt này tạo campaign và feature cache trong `results/reproduction/` theo source, phiên bản thư viện và thiết bị. Từ 12 đến 19, các bước liên quan tự dùng cùng campaign. Notebook 21 kiểm tra tập test và lấy kết quả 18/19 thuộc đúng campaign trước khi ghép. Notebook sẽ báo số bước cần chạy nếu thiếu kết quả.

**Kiểm chứng kết quả đã công bố.** Trên clone chưa tạo campaign, có thể Run All riêng notebook 17 hoặc 21 với score có sẵn. Bảng tạo lại nằm ở `results/reproduction/published/`. Các bảng và snapshot của lượt cũ vẫn ở những đường dẫn bên dưới.

**Độ tái lập.** Luồng mới giữ split, seed và ngân sách của quy trình khảo sát. Manifest ghi source, cấu hình và môi trường để đối chiếu từng lượt. Kết quả huấn luyện có thể lệch giữa CPU/CUDA và các phiên bản thư viện. Muốn so khớp với một lượt lịch sử, đối chiếu manifest, source snapshot và môi trường của lượt đó.

## File đưa lên GitHub

- Đưa lên notebook 01 của cả sáu phiên bản, notebook 02–18, notebook 19 và `notebooks/data_versions/config.json`. Kèm mã trong `src/`, `supplement/`, các script chạy và kiểm chứng, `requirements.txt`, `README.md`, `.gitignore` và `.gitattributes`.
- Giữ các notebook tái lập lịch sử, bảng và minh chứng chính thức đang được Git theo dõi. Đưa kèm hướng dẫn, cấu hình nguồn, tài liệu tham khảo, giấy phép và `THIRD_PARTY_NOTICES.md`.
- Giữ trên máy `Base.csv`, dữ liệu đã sinh, model, checkpoint, cache, log, kết quả pilot/smoke, `legacy_batch/` và hai bản Word có thông tin sinh viên. Các đường dẫn local này được `.gitignore` bảo vệ.

## Nơi xem kết quả

- `results/advisor_combined/`: bảng cuối27 nhóm/81 dòng seed, gồm75 score duy nhất và6 dòng meta tái dùng.
- `results/advisor_step1/`: bảng/audit60 score nghiên cứu gốc.
- `results/research_campaigns/weighting_research_20261028_214637_b9a2294e/`: config, FROZEN, validation summary, selected records; `evaluation/` giữ score/nhãn, bảng paper và bootstrap đã chạy.
- `results/advisor_runs/`: đối chứng CE/sampling và hai run SmallCNN CPU/CUDA riêng biệt,15 bộ dự đoán mỗi run.
- `results/runs/`, `results/comparisons/`: benchmark lịch sử và snapshot source cần thiết.

Manifest lịch sử lưu nguyên đường dẫn và hash tại thời điểm chạy. Một số checkpoint và cache được giữ local. Để huấn luyện trên clone mới, dùng hướng dẫn tạo campaign hoặc luồng V1–V6 ở trên.

Chỉ so weighting trong cùng backbone/protocol. Tháng7 đã xem khi phát triển, nên là development test; SD seed không thay CI test. Bootstrap gốc không tự bao phủ18/19. Image-paper là BAF adaptation, LSR có budget giới hạn/chung auxiliary seed42, SmallCNN20 không tái lập đầy đủ paper. Chưa chạy CCRW-E/P hoặc cải tiến đề xuất. Xem [nguồn và giấy phép](THIRD_PARTY_NOTICES.md).
