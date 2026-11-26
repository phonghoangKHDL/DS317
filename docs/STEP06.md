# Bước 06 — hoàn thiện GRU 3 seed

Chuẩn bị theo [README](../README.md) rồi chạy hết notebook 05. Mở notebook 06
bằng cùng môi trường và thiết bị, chọn Run All. Notebook tự lấy lượt 05 đã
qua audit từ `results/reproduction/`.

Seed mới317/2026, mỗi seed2loss ×8epoch:32epoch mới, dự trù45phút fit theo lượt đo vừa rồi.
Tổng hợp cả1234 thành3seed,48epoch,6checkpoint,12prediction. Mean/std nằm trong operating_points.csv
của proof. Std là sample standard deviation, không phải khoảng tin cậy. Seed thay đổi khởi tạo và
minibatch, split vẫn cố định42. Không chọn cấu hình/seed theo random test.

Audit cho ghép các seed rời nhau khi dữ liệu, row IDs, split, preprocessing,
Python, thư viện, thiết bị và mọi cấu hình ngoài seed đều khớp. Mỗi run giữ
source snapshot và hash. Ghép seed dùng `allow_seed_extension=True`.

Proof verify.ipynb được thực thi từ kết quả lưu trên đĩa, không phải bản sao giao diện chưa lưu.
Không cần Ctrl+S trước export. Sau khi xong, lưu notebook06 và gửi notebook cùng ZIP proof mới.

Không ghép random-split GRU với temporal LightGBM. Cấu hình tác giả giữ preprocessing outer80%,
có feature inner validation; random split gồm tháng7. Không chạy lại HPO10 trial.
