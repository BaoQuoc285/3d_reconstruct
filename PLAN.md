# Kế hoạch implement

Làm theo thứ tự. Dừng sau mỗi milestone để người dùng duyệt.
M0–M6 dùng camera pose, mask part và trạng thái khớp **ground truth**. M7 mới thay bằng kết quả tự ước lượng.
Ngưỡng ở mục "Đạt khi" là đề xuất ban đầu, chưa kiểm chứng.

## Cấu trúc repo
```
artrec/  adapters/  geometry/  recon/  motion/  eval/  export/
scripts/colab/      configs/   tests/  reports/
run.py   third_party.lock
```

## M0. Khung dự án và Colab
- [ ] Tạo cấu trúc repo, `pytest` chạy được.
- [ ] Mở session L4 theo `docs/COLAB.md`, in `nvidia-smi`, phiên bản Python, dung lượng đĩa trống.
- [ ] Viết script đóng gói code, upload, giải nén, chạy, tải output về.

**Đạt khi:** một lệnh chạy được script thử trên Colab và tải file kết quả về máy.

## M1. Adapter iTACO synthetic
- [ ] Lấy 2 sample theo `docs/DATA.md`: 1 revolute (`Microwave/7265/joint_0_bg/view_0`) và 1 prismatic (chọn ngăn kéo từ file split).
- [ ] Ghi về format `scene/` trong `docs/DESIGN.md`; ground truth để riêng trong `gt/`.
- [ ] **CẦN XÁC MINH:** đơn vị depth trong `depth/*.npz`; quy ước trục camera (data.py dùng `opengl`); `camera_pose.npy` là camera-to-world hay ngược lại; thứ tự quaternion (dataset card ghi w, x, y, z).

**Đạt khi:** chiếu pixel tĩnh của frame i sang frame j, trung vị |z dự đoán − D_j| < 1 cm trên ít nhất 10 cặp frame. Có test tự động.

## M2. Ground truth hình học và evaluator
- [ ] Đọc khớp, `qpos`, mask part; dựng mesh từng part từ URDF PartNet-Mobility, đưa về cùng hệ với camera.
- [ ] `state_fusion`: đưa điểm depth của mọi link về trạng thái `q_ref`.
- [ ] Evaluator: Chamfer tách vùng thấy / không thấy, tỉ lệ vi phạm free space (định nghĩa trong `docs/DESIGN.md`).
- [ ] Unit test công thức khớp và free space bằng khối hộp giả lập.

**Đạt khi:** mesh ground truth tại `q_t` khớp điểm depth của vật, trung vị khoảng cách < 1 cm.
**Ghi chú 2026-12-06:** người dùng bỏ mesh GT (không tải PartNet-Mobility); tiêu chí này không đo. Xem `reports/M2.md`.

## M3. T0: Hunyuan3D-2.1 so với Omni
- [ ] Cài mỗi model trong môi trường riêng (xem `docs/COLAB.md` về Python 3.10).
- [ ] Chạy inference demo của repo trước.
- [ ] **CẦN XÁC MINH:** hệ trục của mesh output so với point cloud điều kiện. Cách kiểm tra: dùng point cloud ground truth **đầy đủ** làm điều kiện, so mesh output với input khi chỉ đảo phép chuẩn hóa.
- [ ] Chạy 3 cấu hình, cùng ảnh, cùng 3 seed:
  - A: Hunyuan3D-2.1, chỉ ảnh.
  - B: Omni, ảnh + point cloud đo được (partial).
  - C: Omni, ảnh + point cloud đầy đủ từ ground truth (cận trên, chỉ để chẩn đoán).
- [ ] A và B căn bằng cùng một quy trình (scale + rotation nhiều khởi tạo + ICP). B báo thêm số khi chưa ICP.

**Đạt khi:** B có Chamfer vùng thấy thấp hơn A, và Chamfer vùng không thấy không cao hơn A quá 5%.
**Không đạt:** dừng, báo người dùng, không tự đổi model.

## M4. T1: frame tham chiếu và căn mét
- [ ] So `t_ref` lúc đóng với `t_ref` lúc mở.
- [ ] So 3 cách căn: chỉ đảo chuẩn hóa; thêm ICP; thêm ICP có xét visibility.

**Đạt khi:** sai scale × kích thước lớn nhất của vật < 2 cm. Báo cả sai tâm.

## M5. T2: tách part bằng X-Part
- [ ] **CẦN XÁC MINH:** đọc `XPart/` trong repo Hunyuan3D-Part: có nhận box do người dùng đưa không, format box, VRAM. Bản weights công khai là bản light.
- [ ] Box mỗi part lấy từ điểm đã gán nhãn ground truth, trong hệ của mesh sinh ra.
- [ ] Baseline: gán nhãn mỗi vertex theo điểm đo gần nhất, không dùng X-Part.

**Đạt khi:** đủ số part, các part chuyển động tách rời khỏi base. Báo Chamfer từng part cho cả hai cách.
**Không nhận box:** dùng baseline và báo người dùng.

## M6. T3: kiểm tra, merge, URDF
- [ ] Lọc free space và va chạm.
- [ ] TSDF từng part; giữ bề mặt đo, chỉ thêm bề mặt sinh ở chỗ chưa đo.
- [ ] Xuất `model.urdf`; load lại bằng `yourdfpy` và kiểm tra forward kinematics.

**Đạt khi:** tỉ lệ vi phạm giảm so với trước khi lọc, Chamfer không tăng, URDF load được và part chuyển động đúng trục.

## M7. T4: ước lượng chuyển động (thay ground truth)
Làm từng khối, mỗi khối so với ground truth trước khi nối tiếp.
- [ ] M7.1 SAM 3.1 (mask vật, tay) và WAFT (flow + forward-backward check).
- [ ] M7.2 Camera init: RANSAC SE(3) trên flow nền + depth. Đo sai số pose.
- [ ] M7.3 Residual flow. Đo mIoU moving map.
- [ ] M7.4 TAPIP3D, nhóm part bằng sequential RANSAC, SAM 3.1 refine.
- [ ] M7.5 Screw init, factor graph, chọn loại khớp bằng BIC, covariance. Ablation từng factor.
- [ ] M7.6 Chạy lại M3–M6 với kết quả tự ước lượng.

**Đạt khi:** báo được lỗi trục, pivot, loại khớp, `q`, và mức giảm Chamfer so với M6. Chưa đặt ngưỡng.

## M8. E2E và dataset khác
- [ ] `python run.py --scene <dir> --out <dir>` chạy hết các stage, không đọc `gt/`.
- [ ] Adapter iTACO real, rồi RBO.
- [ ] Chạy baseline iTACO trên cùng sample. iTACO gốc dùng thêm surface point cloud của vật: ghi rõ khi so.
