# Thiết kế

## Format file
```
scene/  rgb/000000.png
        depth/000000.npy     # float32, mét, align với RGB
        meta.json            # K, width, height, fps, prompt
        gt/                  # chỉ evaluator và chế độ --oracle đọc
out/    camera.npy           # T x 4 x 4, world -> camera
        labels/              # nhãn part theo frame
        joints.json  mesh/  model.urdf  metrics.json
```

## Quy ước
- Camera nội bộ theo OpenCV: x phải, y xuống, z ra trước. Adapter chịu trách nhiệm đổi quy ước.
- `C_t`: world -> camera. Đơn vị mét, radian.
- Phần 1: mọi part chuyển động nối thẳng vào base.

## Mô hình khớp
Mục đích: ép chuyển động của part đúng một bậc tự do.
```
A_rev(q) = [ R(u,q) , (I - R(u,q)) p ]
A_pri(q) = [ I      , q u ]
```
`u`: vector đơn vị của trục, `p`: một điểm trên trục.

## A. Dựng 3D (M2–M6)

### A1. State fusion
Mục đích: ảnh và point cloud điều kiện phải mô tả cùng một hình dạng.
`t_ref`: frame ảnh tham chiếu, `q_ref = q(t_ref)`, `X`: điểm back-project trong hệ camera.
```
x_ref = A_i(q_ref - q_t) C_t^-1 X
```
Part tĩnh: `A_i` là identity.

### A2. Chuẩn hóa cho Omni
Mục đích: dùng cùng phép chuẩn hóa như `inference.py` của repo Omni.
```
x_n = (1.96 / L_max) (x - c)
```
`c`: tâm bounding box, `L_max`: cạnh lớn nhất. Script gốc dùng mọi vertex của file đưa vào; mình downsample 2048 điểm (farthest point sampling) trước, theo mức paper nêu (512 / 1024 / 2048). Lưu `c`, `L_max`.
Rủi ro: point cloud thiếu mặt sau thì `c` lệch, nên phải ICP lại.
Ảnh: RGB tại `t_ref`, đã tách nền bằng mask vật. **CẦN XÁC MINH** cách pipeline tiền xử lý ảnh.

### A3. Hunyuan3D-Omni
- Repo: https://github.com/Tencent-Hunyuan/Hunyuan3D-Omni (repo ghi 10 GB VRAM).
- Tham số trong script mẫu: 50 steps, octree_resolution 512, guidance_scale 4.5, seed 1234.
- Paper chỉ minh họa định tính cho điều kiện point cloud. Vì vậy M3 phải đo.
- Baseline: https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1

### A4. Căn mét
Đảo chuẩn hóa, rồi tinh chỉnh `s, R, t` bằng ICP. Bản có xét visibility: chỉ ghép điểm đo với phần mesh nhìn thấy được từ camera tương ứng.

### A5. X-Part
- Repo: https://github.com/Tencent-Hunyuan/Hunyuan3D-Part (thư mục `XPart/`).
- Input: mesh toàn vật + box từng part. Giao diện **CẦN XÁC MINH**.

### A6. Free space
Mục đích: camera đã nhìn xuyên qua một chỗ thì chỗ đó không có bề mặt.
```
v_t = C_t A_i(q_t - q_ref) v
loại v nếu tồn tại t: z(v_t) < D_t(pi(K v_t)) - tau
```
Chỉ xét khi `v_t` chiếu vào trong ảnh và depth hợp lệ (> 0). `tau = 0.02` m (config).
Ví dụ: D = 1.50, z = 1.20, tau = 0.02. Vì 1.20 < 1.48 nên loại.

### A7. Va chạm và merge
- Va chạm: với mọi `q_t`, đo tỉ lệ điểm của part động nằm trong thể tích base. Dung sai trong config.
- Merge: TSDF từng part ở hệ canonical (voxel 5 mm). Bề mặt sinh chỉ giữ nếu cách bề mặt đo > 1 cm và qua kiểm tra A6.
- URDF: giới hạn khớp = khoảng `q` đã quan sát. Không có mass, friction.

### Metric (evaluator)
- Lấy mẫu bề mặt ground truth từng part tại `q_ref`.
- Điểm **thấy**: tồn tại frame t mà điểm chiếu vào ảnh, thuộc mask vật và |z - D| < 2 cm. Còn lại là **không thấy**.
- Báo (mm): GT->pred trên vùng thấy; GT->pred trên vùng không thấy; pred->GT toàn bộ.
- Vi phạm free space: tỉ lệ vertex sinh ra bị điều kiện A6 loại.

## B. Ước lượng chuyển động (M7)

### B1. Residual flow
Mục đích: tách chuyển động do camera khỏi chuyển động của part.
```
X = D_t(x) K^-1 x~
f_ego = pi(K T_{t->t'} X) - x
r = f_obs - f_ego
s = r^T Sigma_r^-1 r
```
Ví dụ: fx = 600, Z = 1 m, camera dịch phải 1 cm: f_ego = -6 px. Đo f_obs = +9 px thì r = 15 px.

### B2. Camera init, part grouping
- Camera: RANSAC SE(3) từ tương ứng 3D trên nền (flow + depth), ngoài mask vật và tay.
- Track 3D (TAPIP3D) ở vùng residual lớn và vùng mới lộ ra.
- Sequential RANSAC + Kabsch; gộp nhóm cùng một screw; số part được ước lượng.

### B3. Factor graph
Mục đích: một bộ biến (camera, trục, trạng thái, nhãn) giải thích cùng lúc flow, depth, track.
```
X' = C_t' A_i(q_t') A_i(q_t)^-1 C_t^-1 X
e_flow  = x + f_obs - pi(K X')
e_depth = n^T (X' - Y_t')
e_track = X'_k - X^_k
min  sum w_f rho(|e_flow|^2) + sum w_d rho(e_depth^2)
   + sum w_k rho(|e_track|^2) + lambda sum |D2 q_t|^2 ,   w = 1/sigma^2
```
Xen kẽ: gán lại nhãn part, rồi tối ưu biến liên tục.

### B4. Loại khớp và độ bất định
```
BIC = sum r^2/sigma^2 + k ln N
k: static 0, revolute 4+T, prismatic 2+T
Cov(u,p) ~ (J^T J)^-1
```
Cov lớn: gắn cờ `low_observability`.

## Hyperparameter
`tau`, ngưỡng RANSAC, `lambda`, `sigma`: để trong `configs/`. Chỉnh trên scene riêng, giữ cố định khi chạy scene test.

## Bổ sung khi implement (2026-12-05, chưa chạy trên dữ liệu thật)

### Chi tiết format
```
scene/gt/  camera.npy (T,4,4 world->camera OpenCV)   labels/000000.png   joints.json
           parts/<nhãn>.ply  (mesh GT từng part, trạng thái frame 0, hệ world)   meta.json (kiểm tra của adapter)
out/       camera.npy  labels/  joints.json  motion_source.json (oracle | estimated)
           fusion/ fused.npz fused.ply fusion.json(t_ref)
           gen/<A|B|C>/inputs/ (image.png RGBA, cond_norm.ply, norm.json)   gen/<A|B|C>/seed_<s>/mesh.ply
           align/<A|B|C>/seed_<s>/<cách căn>/ mesh.ply T.npy align.json      align/<A|B|C>/metrics.json
           parts/<nearest|xpart>/<nhãn>.ply split.json
           mesh/<nhãn>.ply (trạng thái t_ref, hệ world)  mesh/merge.json  mesh/metrics.json
           model.urdf  urdf_meshes/
           preprocess/  preprocess.json ({"hand": sam|provided|none}), masks/obj, masks/hand, flow/   (tách riêng, dùng lại qua --preprocess)
           motion_work/ (camera_init, moving_map, tracks, queries.json, report.json)
```
- Nhãn part (png uint8): 0 nền, 1 base, 2..254 part chuyển động, 255 bỏ qua (tay, không rõ).
- `joints.json`: `q` theo frame, chỉ hiệu số `q_t - q_s` có nghĩa (offset tùy nguồn).
- World của M7 = camera frame 0. Evaluator đổi sang world GT bằng `C_gt[0]^-1 C_est[0]`.
- Chỉ stage `oracle` chép `gt/` sang `out/`; các stage dựng 3D chỉ đọc `out/` (`GroundTruth(..., allow=False)` báo lỗi).

### Đã xác minh từ source (third_party.lock)
- iTACO sim: `camera_pose.npy` là camera->world, quaternion `w x y z`, trục SAPIEN đổi sang OpenGL bằng cột `[1,2,0]·[-1,1,-1]`; world của adapter = hệ "label" (`R_zyx(90,0,-90) · inv(pose actor_6 frame 0)`). Depth `uint16` thì /1000.
  `data.py` tham chiếu `self.view_dir` chưa gán trong SimDataLoader: đúng là lỗi (adapter không dùng data.py).
- Omni: chuẩn hóa `(x - c) / L_max · 2 · 0.98` trên mọi vertex input; ảnh RGBA (alpha = mask), không tự tách nền; `--use_ema` không được dùng trong inference.py.
- X-Part: nhận `aabb [K,2,3]` do người dùng đưa (hệ mesh input), trả Scene đã đảo chuẩn hóa; box rỗng bị bỏ, part lỗi bị bỏ qua.
- TAPIP3D: `extrinsics` world->camera, query `[t, X, Y, Z]` world. WAFT: `load_ckpt` dùng `strict=False` (wrapper tự kiểm key).

### Chỗ implement khác hoặc thêm so với thiết kế (cần duyệt)
1. ICP căn mét ghép theo chiều điểm đo -> mesh (điểm đo chỉ một phía).
2. A6 mặc định đúng định nghĩa (pixel gần nhất). Đo trên scene giả lập: mesh GT vẫn bị báo vi phạm 1.0% (640x480) đến 24% (96x72) do biên silhouette và mặt xiên. Thêm tùy chọn `free_space.min_filter_px` (depth nhỏ nhất trong lân cận), mặc định tắt.
3. Factor graph dùng cả pixel nền (đứng yên) cho flow/depth; thiếu nền thì camera sau tối ưu kém hơn RANSAC.
4. Sequential RANSAC chỉ dùng track thấy ở >= max(3, T/2) frame (giả thuyết chỉ có vài frame đầu gộp nhầm base với part chậm).
5. "Gộp nhóm cùng screw" làm theo tham số khớp khởi tạo (loại, trục, pivot, chuỗi q), cộng gộp theo residual cứng.
6. BIC mặc định đúng B4 (`sum r^2`). Thêm `bic_cost: robust` (cost Huber) vì outlier của track làm `sum r^2` lớn gấp nhiều lần `k ln N`.
7. Va chạm (M6): mặc định bỏ vertex base sinh nằm trong part động ở q_t quan sát (vd. base sinh lấp hộc ngăn kéo).
8. Gán part X-Part về box bằng IoU AABB (tỉ lệ vertex trong box hòa khi part nhỏ nằm trong box base).
9. Tiền xử lý tách riêng khỏi các bước chính (như iTACO). Mask tay khai báo theo dataset (`preprocess.hand`: sam | provided | none), không có mặc định; `none` chỉ khi dataset không có tay. Thiếu file khi mode là sam/provided thì lỗi.
10. Pipeline không có nhánh thay thế: thiếu mask/flow/track thì dừng; tham số chỉ lấy từ `configs/`.
11. Sửa khi rà lại: frame cuối được gán nhãn bằng flow ngược; nhãn trả về ứng với tham số cuối; tách part thiếu nhãn thì dừng.
