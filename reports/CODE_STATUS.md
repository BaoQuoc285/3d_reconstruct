# Tình trạng code M1–M8 (2026-12-05)

**Chưa chạy trên dữ liệu thật, chưa chạy model nào.** Theo yêu cầu: code xong để người dùng duyệt rồi mới chạy Colab.
Các milestone M1–M8 vì vậy chưa có report `M<n>.md` (report cần số đo thật).
Mọi số dưới đây đo trên scene giả lập (`artrec/synth.py`: tủ hộp 0.4 m, cửa xoay hoặc ngăn kéo, camera di chuyển,
ảnh 72x96 đến 96x128), chỉ để kiểm công thức.

## Đã implement
| Phần | File | Kiểm bằng |
| --- | --- | --- |
| Hình học: SE3, chiếu, khớp, screw, ICP sim3, RANSAC, FPS | `artrec/geometry/` | `tests/test_geometry.py` |
| Format scene/ gt/ out/, mesh PLY/OBJ | `artrec/scene.py`, `artrec/meshio.py` | các test |
| M1 adapter iTACO sim, kiểm chiếu lại | `artrec/adapters/itaco_sim.py` | view giả theo đúng quy ước iTACO |
| M1 mesh GT từ URDF (yourdfpy, trimesh) | `artrec/adapters/itaco_gt_mesh.py` | **chưa test** (cần PartNet-Mobility) |
| M8 adapter iTACO real, RBO (undistort, đồng bộ) | `artrec/adapters/itaco_real.py`, `rbo.py` | **chưa test** |
| M2 state fusion, free space, evaluator, kiểm mesh GT | `artrec/recon/state_fusion.py`, `geometry/visibility.py`, `eval/` | `tests/test_m2_synth.py` |
| M3/M4 input model, căn mét 5 cách, sai scale/tâm | `artrec/recon/gen_input.py`, `align.py` | `tests/test_m3_m6_synth.py` |
| M5 tách part nearest, box cho X-Part, gán part về box | `artrec/recon/part_split.py` | như trên |
| M6 lọc free space, va chạm, TSDF, merge, URDF + FK | `artrec/recon/merge.py`, `export/urdf.py` | như trên |
| M7 fb check, camera RANSAC, residual, track, nhóm, factor graph, BIC, covariance | `artrec/motion/` | `tests/test_m7_synth.py` |
| CLI 19 stage, run.py E2E | `artrec/cli.py`, `run.py` | `tests/test_cli_e2e_synth.py` |
| Wrapper model (venv riêng) | `scripts/models/run_*.py` | **chưa chạy** |
| Cài đặt Colab, lấy dữ liệu M1 | `scripts/colab/setup_models.sh`, `get_itaco_sim.py` | **chưa chạy** |

`pytest`: 52 passed (WSL, Python 3.12, 3 phút 56 giây). Cũng pass trên Windows Python 3.13.

## Số đo trên scene giả lập (từ test và lệnh chẩn đoán đã chạy)
- M1: adapter đảo đúng quy ước: trục khớp fit lại sai < 1e-6 rad; kiểm chiếu lại đạt (12/12 cặp < 1 cm), trung vị 2.9 mm
  ở ảnh 80x60 (lấy pixel gần nhất trên mặt nghiêng).
- M2 free space theo đúng định nghĩa A6, mesh GT base bị báo vi phạm: 23.6% (96x72), 5.1% (192x144), 2.3% (320x240), 1.0% (640x480).
- M5 baseline nearest: 85% vertex đúng nhãn (cửa đóng che mặt base, mặt bị che gán nhầm thành cửa).
- M7.3 residual 2D: precision 1.0, recall 0.52 với cửa; recall 0 với ngăn kéo trượt về phía camera.
- M7.5 ablation (cửa, track nối từ flow): sai camera max 0.68° (đủ factor), 0.72° (bỏ depth), 0.28° (bỏ track),
  0.31° (chỉ flow), 0.12° (cố định camera). Trục khớp 0.25°–1.17°, pivot 2.6–9.9 mm.
- M7 đầy đủ: cả cửa và ngăn kéo đúng loại khớp, 1 part, trục < 3°.

## Phát hiện cần người dùng quyết
1. **B1 residual flow chỉ 2D**: bỏ sót chuyển động dọc tia nhìn (ngăn kéo hướng về camera: moving map rỗng). Đề xuất thêm
   residual depth (3D) vào moving map. Là đổi thiết kế nên chưa làm.
2. **A6 báo nhầm ở biên**: có tùy chọn `free_space.min_filter_px` (tắt mặc định). Bật hay không ảnh hưởng metric
   "vi phạm free space".
3. **BIC với outlier**: `motion.factor_graph.bic_cost: robust` (tắt mặc định).
4. **Va chạm M6**: mặc định bỏ phần base sinh bị part động quét qua (`collision.remove: base`).
5. Các điểm khác so với DESIGN: xem `docs/DESIGN.md`, mục "Bổ sung khi implement".

## Còn mở / CẦN XÁC MINH khi chạy
- Đơn vị depth float của iTACO sim; ý nghĩa `segment == -1` (adapter gán nhãn 255 và ghi số pixel vào `gt/meta.json`);
  độ dài `actor_pose` bằng số frame; `qpos.npy` theo frame hay 1 dòng; trục trong meta json có cùng hệ label không
  (adapter so và ghi lại).
- Hệ trục mesh Omni so với point cloud điều kiện (M3, dùng setup C).
- WAFT: config nào khớp checkpoint a1 (wrapper dừng nếu thiếu key).
- Lệnh cài từng venv (`setup_models.sh`): chép từ README, các bước ghi "KIỂM KHI CHẠY" là suy luận.
- RBO: camera có đứng yên không; trục GT từ `rb_poses_array.csv` cần biến đổi camera->mocap (`tf.csv`), chưa làm.
- iTACO baseline (M8) chưa có script so sánh.
