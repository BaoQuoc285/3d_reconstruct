# Articulated 3D từ video RGB-D

**Trạng thái:** M0 xong (`reports/M0.md`). Code M1–M8 đã viết và test trên dữ liệu giả lập, chưa chạy trên dữ liệu thật, chưa chạy model (`reports/CODE_STATUS.md`). Lệnh chạy: `docs/RUNBOOK.md`.

## Bài toán
- **Input:** RGB `I_t`, depth `D_t` (mét, đã align với RGB), intrinsics `K`, prompt chỉ vật.
- **Output:** camera pose, mask part theo frame, loại khớp, trục `u`, pivot `p`, trạng thái `q_t`, mesh từng part, `model.urdf`.
- **Không training.** Chỉ dùng checkpoint pretrained, RANSAC, ICP và tối ưu riêng cho từng video.

![Pipeline](docs/pipeline.png)

Nhãn T0–T4 trên hình là thứ tự test. Ảnh nhỏ trong hình là minh họa giả lập.

## Tài liệu
| File | Nội dung |
| --- | --- |
| `CLAUDE.md` | Luật làm việc cho Claude Code |
| `PLAN.md` | Milestone, việc cần làm, tiêu chí đạt |
| `docs/DESIGN.md` | Khối, công thức, quy ước tọa độ, format file |
| `docs/DATA.md` | Dataset và cách lấy |
| `docs/COLAB.md` | Chạy trên Colab bằng `google-colab-cli` |
| `docs/RUNBOOK.md` | Lệnh chạy từng milestone |
| `reports/CODE_STATUS.md` | Tình trạng code, phát hiện cần quyết |

## Việc bạn phải tự làm (Claude Code không làm thay)
- [ ] Máy local là Linux hoặc macOS. `google-colab-cli` không chạy trên Windows (Windows thì dùng WSL, chưa kiểm tra).
- [ ] Đăng nhập Google cho CLI (xem `docs/COLAB.md`).
- [ ] Có gói Colab cho phép GPU L4 hoặc A100.
- [ ] Đăng nhập Hugging Face, chấp nhận điều khoản dataset `3dlg-hcvc/video2articulation` (CC BY-NC 4.0, phi thương mại).
- [ ] Tải object tương ứng từ PartNet-Mobility (https://sapien.ucsd.edu/downloads) sau khi chấp nhận điều khoản. Cần cho mesh ground truth.
- [ ] Đọc license của Hunyuan3D-Omni, Hunyuan3D-2.1, Hunyuan3D-Part trước khi tải weights.

## Cách bắt đầu
Giải nén vào một thư mục trống, mở Claude Code tại đó, gửi:

> Đọc CLAUDE.md, PLAN.md và docs/. Làm milestone M0 rồi M1. Dừng sau mỗi milestone, báo số đo được và chờ tôi đồng ý.
