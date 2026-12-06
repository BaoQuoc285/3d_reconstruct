# Luật cho Claude Code

Người dùng viết tiếng Việt. Trả lời ngắn, mỗi ý một dòng, dùng thuật ngữ kỹ thuật trực tiếp, không ví von.
Khi giải thích khái niệm: nói mục đích trước, rồi mới tới công thức.

## Đọc trước khi code
`PLAN.md`, `docs/DESIGN.md`, `docs/DATA.md`, `docs/COLAB.md`.

## Trung thực về kết quả
- Chỉ báo số do code đã chạy in ra. Không ước đoán, không điền số từ paper vào chỗ kết quả của mình.
- Không đạt tiêu chí thì báo không đạt, kèm số. Không nới ngưỡng, không bỏ sample, không sửa metric để đạt.
- Dùng ground truth ở đâu thì ghi rõ trong report. Code pipeline không được đọc `gt/`, trừ chế độ `--oracle`.

## Không bịa API
- Repo bên ngoài: clone về, đọc README và script inference, rồi mới viết wrapper.
- Ghi commit hash đã dùng vào `third_party.lock`.
- Chỗ nào tài liệu ghi **CẦN XÁC MINH** thì xác minh bằng code hoặc đọc source trước khi dựa vào.
- Tài liệu này sai so với source thì tin source, rồi báo người dùng.

## Dừng lại hỏi người dùng khi
- Cần đăng nhập, chấp nhận license hoặc điều khoản dataset, hoặc thao tác tốn tiền ngoài plan.
- Cần GPU H100. (A100: người dùng đã chọn dùng từ 2026-12-06.)
- Phải đổi thiết kế (đổi model, đổi metric, đổi tiêu chí đạt).

## Bí mật
Không in, không commit, không ghi vào log token Hugging Face hay credential Google.

## Chi phí Colab
- Xong việc thì `colab stop -s paper`. Kiểm tra bằng `colab sessions`.
- Mặc định `--gpu A100` (người dùng chọn 2026-12-06; M0 đã chạy bằng L4). Chỉ truyền giá trị `--gpu` hợp lệ: giá trị lạ bị âm thầm chuyển thành A100.
- Không chạy `repl`, `console`, `auth`, `drivemount` dạng tương tác.

## Code
- Python package `artrec/`, test bằng `pytest`.
- Logic hình học chạy và test được trên CPU local bằng dữ liệu giả lập nhỏ. Chỉ phần model mới cần Colab.
- Mỗi stage: đọc file vào, ghi file ra, chạy lại độc lập được, lưu config và seed cạnh output.
- Mỗi milestone ghi `reports/M<n>.md`: đã làm gì, số đo, hình kiểm tra, việc còn mở.
