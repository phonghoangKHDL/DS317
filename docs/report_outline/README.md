# Dàn ý báo cáo DS317

Chọn `main.tex` trong thư mục này làm tệp chính. Để làm chung trên Prism hoặc Overleaf, nhập **cả thư mục** để giữ các đường dẫn `\input`.

- `chapters/01-tong-quan.tex` đến `chapters/07-ket-luan.tex` chứa đề mục và ghi chú của từng chương. Mỗi nhóm sửa trực tiếp file chương được giao.
- `frontmatter.tex` chứa bìa, mục lục, danh mục và bảng phân công. Nếu dùng logo UIT chính thức, đặt `logo-uit.png` cạnh `main.tex`.
- `preamble.tex` chứa định dạng chung và công tắc ghi chú. Đổi `\shownotestrue` thành `\shownotesfalse` để ẩn gợi ý viết.
- `references.tex` chứa mục tài liệu tham khảo.

Trên máy, chạy `xelatex main.tex` hai lần từ thư mục này để cập nhật mục lục. File `outline_only.tex` ở thư mục cha là lối biên dịch tương thích từ bố cục cũ.
