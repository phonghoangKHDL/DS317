# Bàn giao viết báo cáo DS317

Mở [khung LaTeX tách chương](report_outline/README.md) và dùng [bộ số liệu báo cáo đã kiểm tra](../results/report/README.md). Mỗi người viết trực tiếp file chương được giao. Người tổng hợp biên dịch `main.tex` ở thư mục khung trước khi ghép hình, bảng và tài liệu tham khảo.

## Đối chiếu thuyết minh và phụ lục

| Vị trí | Tình trạng và cách đưa vào báo cáo |
|---|---|
| Thuyết minh, mục 5–6. Phụ lục, mục G | Thiết kế sáu phiên bản và phân vùng vẫn khớp. V1–V6 là sáu cách xử lý cùng BAF Base. Tháng 0–5 huấn luyện, tháng 6 chọn và khóa, tháng 7 đánh giá. Tăng cường chỉ trên tập huấn luyện. Bảng hiện có 792 dòng từ 6 phiên bản, 22 cấu hình, 3 seed và 2 tháng. Số 25 cấu hình ở phần mở đầu thuộc khảo sát lịch sử. |
| Thuyết minh, mục 4, 7–8. Phụ lục, mục D–E | Giữ CCRW‑E là phương pháp đề xuất trong hồ sơ thiết kế. Báo cáo cuối trình bày kết quả đã chạy ở phạm vi pilot V1 và kiểm tra độ nhạy D1–D3. AP tháng 7 của CCRW‑E là 0,211397 so với CW là 0,214023. Cấu hình CCRW‑E tốt nhất trong lưới độ nhạy có AP thấp hơn CW ở cả 9 cặp cửa sổ và seed trên tháng kế tiếp. |
| Thuyết minh, mục 8.4. Phụ lục, mục E | Đánh giá mở rộng trên BAF Variant I–V theo kế hoạch, các đối chứng REC/PERM và kiểm định H1–H3 đầy đủ chưa có minh chứng trong bộ kết quả hiện tại. Giữ trạng thái kế hoạch. Mốc 0,005 AP là mục tiêu dự kiến cho thiết kế mở rộng. |
| Phụ lục, mục A.2, A.6 và E.1 | Hai CI của A.2, ba CI của A.6 và nguồn SE/MDE của E.1 đang chờ đối chiếu. Khi viết kết luận, không dùng chúng như kết quả đã xác minh. AP, SD và chênh lệch AP có nguồn có thể báo riêng. |
| Thuyết minh, mục 9 và 11. Phụ lục, mục G | Đã gộp đủ số liệu BI. Repo có [mã dashboard, demo chấm điểm và màn rà soát hồ sơ](../demo/README.md). Người phụ trách BI sẽ viết phần đó và cung cấp ảnh, kịch bản chạy, số liệu kiểm tra. Bảng kết quả dùng AP tháng 6 để xếp hạng, hiện điểm tháng 7 của đúng cấu hình đã chốt. |

Số mẫu tăng cường của V1 và V5 đối chiếu được với kiểm kê phân vùng local. Số tương ứng của V2, V3, V4 và V6 trong bảng chỉ tiêu được tính từ quy tắc pipeline. Tháng 7 của Base là đánh giá phát triển đã được quan sát. Hai bản Word giữ vai trò hồ sơ thiết kế và có thông tin thành viên, nên chia sẻ nội bộ khi cần.

## Chia phần viết cho bảy người

Phân công dưới đây theo vai trò. Nhóm điền tên người phụ trách và hạn bàn giao trong [bảng phân công LaTeX](report_outline/frontmatter.tex). Người đang làm BI đã được giao phần BI.

| Người phụ trách | Phần viết | Sản phẩm bàn giao |
|---|---|---|
| Nhóm trưởng hoặc người tích hợp | Chương 1, Chương 7 và phần đầu | Bối cảnh, mục tiêu, kết luận, danh mục, nhật ký thay đổi và bản ghép cuối |
| Người phụ trách khảo sát | Chương 2 | Bảng công trình liên quan, cơ chế từng họ phương pháp và trích dẫn |
| Người phụ trách dữ liệu | Chương 3 | Từ điển, EDA, chất lượng dữ liệu, tiền xử lý và V1–V6 |
| Người phụ trách pipeline | Chương 4 | Sơ đồ thực nghiệm, cách chia, seed, cấu hình, độ đo và quy tắc khóa |
| Người phụ trách bảng kết quả chính | Chương 5, phần V1–V6 | Bảng AP tháng 6 và tháng 7, độ ổn định qua seed và chỉ số theo tuổi |
| Người phụ trách CCRW‑E và phân tích lỗi | Chương 5, phần thực nghiệm bổ sung, lỗi và bàn luận nghiệp vụ | Bảng pilot, độ nhạy, TP/FP/FN/TN theo nhóm và nhận xét về đánh đổi |
| Người đang làm BI | Chương 6, phần dashboard BI và luồng sử dụng, phối hợp với nhóm trưởng ở các mục triển khai còn lại | Dashboard, ảnh giao diện, định nghĩa KPI, nguồn CSV và kịch bản trình bày. Nếu có demo chấm trực tiếp, ghi rõ hiện vật đã chạy. |

Các phần còn cần xác nhận minh chứng trước khi gọi là hoàn tất gồm BT3 và so sánh làm giàu dữ liệu, tương quan và quan trọng thuộc tính nếu đưa vào kết luận, cùng kết quả chạy demo chấm trực tiếp. Hướng dẫn chạy, nhật ký và bảng chi tiết nằm trong các chương theo bố cục nhóm đang dùng.

## Phạm vi tệp trên GitHub

Giữ toàn bộ tệp đang theo dõi của repo, gồm mã, notebook, tài liệu tham khảo, giấy phép và minh chứng lịch sử. Bổ sung bộ CSV và hình tổng hợp ở [results/report](../results/report/README.md), runner CCRW‑E, tài liệu bàn giao và khung LaTeX tách chương. Dữ liệu raw, cache, checkpoint, kết quả theo mã hàng, gói ZIP, PDF dựng và các bản Word có thông tin thành viên dùng kênh nội bộ.
