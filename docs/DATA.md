# Dataset

Thông tin dưới đây đọc từ trang web và source qua bản tóm tắt tự động. Kiểm tra lại trên file thật.

## iTACO synthetic (làm trước)
- https://huggingface.co/datasets/3dlg-hcvc/video2articulation (gated, CC BY-NC 4.0)
- Code tham chiếu: https://github.com/3dlg-hcvc/video2articulation (`data.py`)

| File trong `view_0/` | Nội dung |
| --- | --- |
| `rgb/*.jpg` | 640 x 480 |
| `depth/*.npz` | key `a`, `uint16`, milimét (đã xác minh, `reports/M1.md`) |
| `segment/` | mask theo actor |
| `intrinsics.npy` | K 3 x 3 |
| `camera_pose.npy` | T x 7: xyz + quaternion (w, x, y, z) |
| `sample_rgb/` | tên file cho biết frame được dùng |

| File ở cấp object / joint | Nội dung |
| --- | --- |
| `actor_pose.pkl` | pose actor, id part chuyển động |
| `gt_joint_value.npy`, `qpos.npy` | trạng thái khớp theo frame |
| `new_partnet_mobility_dataset_correct_intr_meta.json` (gốc dataset / repo) | trục, vị trí, giới hạn khớp |

- Mesh ground truth: `partnet-mobility-v0/<obj_id>/mobility.urdf`, tải riêng từ SAPIEN.
- `data.py` đổi camera sang hệ "object label" (`precompute_camera2label`). Đọc kỹ và dùng lại cùng phép đổi.
- `data.py` tham chiếu `self.view_dir` chưa được gán: đã xác minh là bug thật (adapter không dùng data.py).
- Đã xác minh trên 2 sample (`reports/M1.md`): `segment` là `uint8` (không có `-1`), nhãn `1` là nền; `actor_pose` đủ số frame; `qpos.npy` là `(T, số khớp)`; trục meta json cùng hệ label với camera sau adapter.
- Cấu trúc trong tar: `sim_data/partnet_mobility/<Cat>/<id>/joint_<j>_bg/view_<n>/`, có `joint_id_list.txt`, `meta.json`. File split: `partnet_mobility_data_split.yaml` (key `test`, `train`, `validation`).

### Lấy 1–2 sample
`origin_data` gồm 5 phần nén, tổng khoảng 47.6 GB (4 x 10.7 + 4.76). Không tải riêng từng sample được.
Cách ít tốn đĩa trên Colab: nối stream các phần và chỉ giải nén đường dẫn cần.
```bash
BASE=https://huggingface.co/datasets/3dlg-hcvc/video2articulation/resolve/main/sim_data
for i in 0 1 2 3 4; do
  curl -sfL -H "Authorization: Bearer $HF_TOKEN" "$BASE/origin_data.tar.gz.part0000$i" || exit 1
done | tar -xz --wildcards '*Microwave/7265/*'
```
- Chạy vẫn phải truyền gần hết 47.6 GB. Gộp mọi đường dẫn cần vào một lần chạy.
- CẦN XÁC MINH đường dẫn bên trong tar.
- Giải nén xong thì nén phần đã lấy và `colab download` về để lần sau khỏi tải lại.

## iTACO real (M8)
- RGB 960 x 720 (cao x rộng theo data.py), depth `prompt_depth_video/*.npy`, K trong `metadata.json` (key `K`, phải transpose), `cam2world.npy`.
- Không có ground truth đầy đủ: chỉ đánh giá định tính.
- Người dùng đã có bản riêng trong Google Drive, thư mục `itaco/real_data/`.

## RBO (M8)
- Paper: https://arxiv.org/pdf/1806.06465
- `camera_rgb/*.png`, `camera_depth_registered/*.txt` (mét), `camera_*_camera_info.csv` (distortion Plumb Bob).
- Ground truth: `rb-poses_array.csv`, `<object>_joint_states.csv`, mesh `.dae`, URDF.
- CẦN XÁC MINH: đơn vị và thứ tự quaternion. Cần undistort và đồng bộ timestamp.
