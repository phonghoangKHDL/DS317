# Bản đồ tệp dự án DS317

## Điểm vào theo công việc

| Việc | Vị trí |
|---|---|
| Cài đặt, tải Base, chạy theo thứ tự | [README](../README.md) |
| Thiết kế V1–V6 | [DATA_VERSIONS.md](DATA_VERSIONS.md) |
| Chuẩn bị từng bộ dữ liệu | [notebooks/data_versions](../notebooks/data_versions/) |
| Chạy phương pháp và đối chứng | [notebooks/reproduction/methods](../notebooks/reproduction/methods/) |
| Gộp CSV bàn giao | [Notebook 19](../notebooks/data_versions/19_compare_versions.ipynb) |
| Xem EDA, biểu đồ, số liệu và phân tích lỗi | [results/report](../results/report/README.md) |
| Chia phần viết và dùng khung LaTeX | [REPORT_HANDOFF.md](REPORT_HANDOFF.md) · [Khung báo cáo](report_outline/README.md) |
| Tái tạo bảng và biểu đồ từ kết quả gốc | [scripts/build_report_artifacts.py](../scripts/build_report_artifacts.py) |
| Xem thiết kế và lệnh CCRW‑E | [CCRW_E_V1_PILOT.md](CCRW_E_V1_PILOT.md) |
| Tra cứu phương pháp, tài liệu gốc và giấy phép | [references](../references/) · [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) |

## Minh chứng từ các đợt trước

- [notebooks/baselines](../notebooks/baselines/) chứa khảo sát class weighting, cost weighting và các so sánh ban đầu. Output và hình nhúng vẫn nằm trong notebook.
- [notebooks/setup](../notebooks/setup/) và [notebooks/reproduction/history](../notebooks/reproduction/history/) chứa bước chuẩn bị và notebook tái lập từ các đợt trước, gồm minh chứng LDAM độc lập.
- [Biểu đồ thử nghiệm chọn trọng số lớp](../results/runs/weighting_study_20261028_090757_5132feb0/test_comparison.png) và [biểu đồ recall/công bằng Feedzai](../results/runs/feedzai_base_original_20261028_003248_73856e42/base_recall_fairness.png) giữ cùng lượt chạy đã tạo chúng.
- Các thư mục `results/advisor_*`, `results/research_campaigns`, `results/research_data`, `results/comparisons` và `results/runs` giữ các bảng, score và manifest của đợt trước. Giữ nguyên đường dẫn và byte vì bộ kiểm tra minh chứng và notebook lịch sử dùng trực tiếp các tệp này. [Trình kiểm tra repository](../scripts/verify_repository.py)

## Tệp trên máy chạy

`data/raw/Base.csv`, cache từ tiền xử lý, dự đoán theo mã hàng, mô hình đã fit, thư mục mã nguồn tải từ tác giả, gói proof đầy đủ và hai bản Word nằm trong phạm vi lưu local theo `.gitignore`. Các lượt BAF thật dùng cho báo cáo nằm trong `results/data_versions_team/full` và `results/ccrw_e`. [Bảng nguồn và hash](../results/report/SOURCE_MANIFEST.json)

Các lượt smoke và pilot cũ đã dùng để kiểm tra đường chạy được lưu ngoài `BAF_project` cùng bảng chuyển tệp. Các tệp tạm có hash tham chiếu từ minh chứng lịch sử vẫn nằm ở vị trí manifest chỉ định.
