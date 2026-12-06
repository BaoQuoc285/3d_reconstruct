# Chạy trên Colab bằng google-colab-cli

- Repo: https://github.com/googlecolab/google-colab-cli (đọc thêm `AGENTS.md` và `skills/colab-operator/` trong đó).
- Chỉ hỗ trợ Linux và macOS.
- Lệnh dưới đây lấy từ bản tóm tắt README. Chạy `colab --help` để đối chiếu.

## Cài và đăng nhập (người dùng làm)
```bash
uv tool install google-colab-cli      # hoặc: pip install google-colab-cli
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
colab sessions                        # kiểm tra đăng nhập
```

## Vòng làm việc
```bash
colab new -s paper --gpu A100
colab status -s paper

# colab exec -f chỉ gửi nội dung 1 file, nên phải upload cả package
tar czf /tmp/code.tgz --exclude=.git --exclude=data --exclude=outputs .
colab upload -s paper /tmp/code.tgz /content/code.tgz
colab exec -s paper -f scripts/colab/unpack.py

colab exec -s paper -f scripts/colab/run_stage.py
colab download -s paper /content/out.tgz ./outputs/out.tgz
colab stop -s paper
```

## Lưu ý
- Thư mục làm việc mặc định là `/content`. Coi như mất hết sau `colab stop`; tải output về trước.
- Biến trong kernel được giữ giữa các lần `exec` của cùng session.
- Job dài (cài đặt, tải dataset): chạy bằng subprocess nền, ghi log ra file, rồi `exec` script nhỏ để xem log. Giới hạn thời gian của `exec` không được công bố.
- GPU hợp lệ: T4, L4, G4, H100, A100. Giá trị lạ bị chuyển thành A100.
- Lỗi 400 khi `colab new`: thường là thiếu quota. Báo người dùng.
- `drivemount` cần người thao tác. Không gọi từ agent.

## Python và môi trường
- `requirements.txt` của Omni ghim `numpy==1.24.4`, `torchaudio==2.5.1+cu124`; repo ghi đã test với Python 3.10.
- Python mặc định của Colab có thể mới hơn (in ra ở M0). Nếu khác 3.10, tạo venv riêng:
```bash
pip install uv
uv venv /content/env_omni --python 3.10
```
- Mỗi model một venv, gọi qua subprocess, trao đổi bằng file. Tránh xung đột dependency.

## Token Hugging Face
- Người dùng tự tạo token chỉ có quyền đọc và đưa lên VM (ví dụ upload file token tới `/root/.cache/huggingface/token`).
- Không ghi token vào code, log, notebook xuất ra. Xóa file trước khi chia sẻ log.

## VRAM
| Model | VRAM | Nguồn |
| --- | --- | --- |
| Hunyuan3D-Omni | 10 GB | README repo |
| Hunyuan3D-2.1 (shape) | khoảng 10 GB | README repo |
| X-Part, SAM 3.1, WAFT, TAPIP3D | chưa kiểm tra | đo ở milestone tương ứng |

Dùng A100 (người dùng chọn 2026-12-06). A100 tốn compute unit hơn L4: `colab usage` để xem số dư, nhớ `colab stop` khi xong.
