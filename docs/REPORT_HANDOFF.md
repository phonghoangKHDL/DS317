# Bàn giao viết báo cáo DS317

Mở [khung LaTeX tách chương](report_outline/README.md) và dùng [bộ số liệu báo cáo đã kiểm tra](../results/report/README.md). Mỗi người viết phần được giao và ghi nguồn cho bảng, hình, số liệu. Hai người viết Chương 5 soạn theo từng nhóm mục rồi ghép chung. Người tổng hợp biên dịch `main.tex` để kiểm tra tham chiếu, bảng, hình và tài liệu tham khảo.

## Đối chiếu thuyết minh và phụ lục

| Vị trí | Tình trạng và cách đưa vào báo cáo |
|---|---|
| Thuyết minh, mục 5–6. Phụ lục, mục G | Thiết kế sáu phiên bản và phân vùng vẫn khớp. V1–V6 là sáu cách xử lý cùng BAF Base. Tháng 0–5 huấn luyện, tháng 6 chọn và khóa, tháng 7 đánh giá. Tăng cường chỉ trên tập huấn luyện. Bảng hiện có 792 dòng từ 6 phiên bản, 22 cấu hình, 3 seed và 2 tháng. Số 25 cấu hình ở phần mở đầu thuộc khảo sát lịch sử. |
| Thuyết minh, mục 4, 7–8. Phụ lục, mục D–E | Giữ CCRW‑E là phương pháp đề xuất trong hồ sơ thiết kế. Báo cáo cuối trình bày kết quả đã chạy ở phạm vi pilot V1 và kiểm tra độ nhạy D1–D3. AP tháng 7 của CCRW‑E là 0,211397 so với CW là 0,214023. Cấu hình CCRW‑E tốt nhất trong lưới độ nhạy có AP thấp hơn CW ở cả 9 cặp cửa sổ và seed trên tháng kế tiếp. |
| Thuyết minh, mục 8.4. Phụ lục, mục E | Đánh giá mở rộng trên BAF Variant I–V theo kế hoạch, các đối chứng REC/PERM và kiểm định H1–H3 đầy đủ chưa có minh chứng trong bộ kết quả hiện tại. Giữ trạng thái kế hoạch. Mốc 0,005 AP là mục tiêu dự kiến cho thiết kế mở rộng. |
| Phụ lục, mục A.2, A.6 và E.1 | Hai CI của A.2, ba CI của A.6 và nguồn SE/MDE của E.1 đang chờ đối chiếu. Khi viết kết luận, không dùng chúng như kết quả đã xác minh. AP, SD và chênh lệch AP có nguồn có thể báo riêng. |
| Thuyết minh, mục 9 và 11. Phụ lục, mục G | Đã gộp đủ số liệu BI. [Demo web và dashboard](../demo/README.md) đang được hoàn thiện. Người phụ trách BI viết theo phiên bản thực tế và có thể đổi bố cục, thứ tự mục và nội dung minh họa. Bảng kết quả dùng AP tháng 6 để xếp hạng, hiện điểm tháng 7 của đúng cấu hình đã chốt. |

Số mẫu tăng cường của V1 và V5 đối chiếu được với kiểm kê phân vùng local. Số tương ứng của V2, V3, V4 và V6 trong bảng chỉ tiêu được tính từ quy tắc pipeline. Tháng 7 của Base là đánh giá phát triển đã được quan sát. Hai bản Word giữ vai trò hồ sơ thiết kế và có thông tin thành viên, nên chia sẻ nội bộ khi cần.

## Minh chứng chất lượng dữ liệu và làm giàu đặc trưng

- **Chương 3:** Dùng `Nhom7_DS317.R11_BaoCaoChatLuongDuLieu.pdf` làm nguồn cho sáu chiều chất lượng dữ liệu. Ghi riêng ô trống trực tiếp và giá trị thiếu theo mã sentinel. Mô tả đặc trưng từ cụm, điểm ngoại lai (IQR, Isolation Forest, LOF) và giá trị dự đoán, phần dư hồi quy. Điểm ngoại lai là tín hiệu để đối chiếu trên hồ sơ. Ghi riêng quy tắc kiểm tra giá trị ngoài miền ở phần EDA.
- **Chương 5:** Dùng Bảng 9–10 trong `Nhom7_Bao_cao_Gom_nhom_Ngoai_lai_Lam_giau_du_lieu.docx` cho thực nghiệm làm giàu dữ liệu trên Base. Theo báo cáo nguồn, LightGBM đạt AP tháng 7 là 0,2097 với Raw và 0,2145 với Raw + ngoại lai. Logistic Regression đạt 0,1813 với Raw và 0,1973 khi dùng cả ba nhóm đặc trưng. Trình bày so sánh đặc trưng thành bảng riêng bên cạnh V1–V6 và CCRW‑E. Khi trích dẫn CI, nêu giới hạn so sánh nhiều cấu hình và tình trạng kiểm chứng nguồn.
- **Tái lập thực nghiệm làm giàu:** Đã tìm thấy báo cáo nguồn trên Drive nhóm. Chưa tìm thấy `01_unsupervised_enrichment.py`, `02_raw_vs_enriched.py` và đầu ra gốc trong bộ bàn giao. Bổ sung mã chạy, cấu hình và bảng kết quả gốc sau khi đối chiếu được với số liệu trong báo cáo. Bản Word và PDF của nhóm dùng kênh chia sẻ nội bộ.

## Chia phần viết cho bảy người

Nhóm điền tên người phụ trách và hạn bàn giao vào [bảng phân công LaTeX](report_outline/frontmatter.tex). Người đang làm BI nhận đầu việc số 7.

| Người phụ trách | Phần viết | Sản phẩm bàn giao |
|---|---|---|
| 1. Nhóm trưởng | Chương 1, Chương 7 và bản ghép cuối | Bối cảnh, mục tiêu, kết luận, phần đầu, nhật ký thay đổi và bản báo cáo đã đối chiếu số liệu |
| 2. Khảo sát | Chương 2 | Bảng công trình liên quan, cơ chế các họ phương pháp và trích dẫn |
| 3. Dữ liệu | Chương 3 | Từ điển, EDA, sáu chiều chất lượng, tiền xử lý, V1–V6 và cách tạo đặc trưng làm giàu |
| 4. Phương pháp | Chương 4 | Sơ đồ thực nghiệm, phân vùng, mô hình, cấu hình, seed, độ đo và quy tắc khóa |
| 5. Kết quả chính | Chương 5, phần V1–V6 và làm giàu dữ liệu | Bảng AP tháng 6 và 7, độ ổn định qua seed, chỉ số theo tuổi và so sánh Raw với Raw + làm giàu |
| 6. Thực nghiệm bổ sung và lỗi | Chương 5, phần CCRW‑E, phân tích lỗi và bàn luận nghiệp vụ | Bảng pilot, độ nhạy, TP/FP/FN/TN theo nhóm và nhận xét về đánh đổi |
| 7. Người đang làm BI | Chương 6. Phối hợp với nhóm trưởng ở các mục triển khai và giám sát | Bố cục Chương 6 theo dashboard thực tế, nguồn dữ liệu và KPI, hình giao diện cuối, luồng sử dụng và kịch bản demo đã kiểm tra |

Chương 6 là khung tạm thời. Trong lúc demo đang làm, người phụ trách có thể gộp, tách, đổi thứ tự các mục và chọn lại màn hình minh họa. Khi chốt bản báo cáo, mô tả theo chức năng đã chạy và ghi trạng thái cho các phần đang hoàn thiện.

Các phần còn cần xác nhận minh chứng gồm mã và đầu ra gốc của thực nghiệm làm giàu, tương quan và quan trọng thuộc tính nếu đưa vào kết luận, cùng kết quả chạy demo chấm trực tiếp. Hướng dẫn chạy, nhật ký và bảng chi tiết nằm trong các chương theo bố cục nhóm đang dùng.

## Phạm vi tệp trên GitHub

Giữ toàn bộ tệp đang theo dõi của repo, gồm mã, notebook, tài liệu tham khảo, giấy phép và minh chứng lịch sử. Bổ sung bộ CSV và hình tổng hợp ở [results/report](../results/report/README.md), runner CCRW‑E, tài liệu bàn giao và khung LaTeX tách chương. Dữ liệu raw, cache, checkpoint, kết quả theo mã hàng, gói ZIP, PDF dựng và các bản Word có thông tin thành viên dùng kênh nội bộ.
