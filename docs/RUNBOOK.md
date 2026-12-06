# Lệnh chạy từng milestone trên Colab (CHƯA CHẠY)

Chạy từ WSL tại `/mnt/d/optical/paper-pipeline/paper-pipeline`, venv `~/.venvs/artrec`.
`D=python scripts/colab/driver.py` ; job chạy nền trên VM với cwd `/content/code`.
Mọi lệnh `artrec` trên VM: `python -m artrec.cli <stage> ... --config configs/default.yaml --config configs/colab.yaml`.

## Chuẩn bị (người dùng)
- Token HF loại Read, đã chấp nhận điều khoản `3dlg-hcvc/video2articulation` và xin quyền `facebook/sam3.1`.
- Upload token: `colab upload -s paper <file token> /root/.cache/huggingface/token` (không in, không commit).
- PartNet-Mobility: tải object 7265 và object ngăn kéo đã chọn từ SAPIEN, upload lên `/content/data/partnet-mobility-v0/<id>/`.

## M1
```bash
$D up && $D push
$D job scripts/colab/setup_models.sh -- main
$D job scripts/colab/get_itaco_sim.py -- --list            # in ứng viên ngăn kéo; chọn 1
$D job scripts/colab/get_itaco_sim.py -- --extract '*Microwave/7265/*' '*<Cat>/<id>/*'
$D fetch /content/data/itaco_sim_samples.tgz data/itaco_sim_samples.tgz
# trên VM (job .sh tự viết hoặc local nếu đã tải về):
python -m artrec.cli adapt-itaco-sim --view <.../Microwave/7265/joint_0_bg/view_0> --out data/scenes/mw7265 \
    --meta_json <meta.json> [--partnet /content/data/partnet-mobility-v0]
python -m artrec.cli check-reproj --scene data/scenes/mw7265        # tiêu chí M1
```
Adapter và check-reproj chạy được trên CPU local sau khi tải sample về.

## M2
```bash
python -m artrec.cli check-gt-mesh --scene data/scenes/mw7265      # tiêu chí M2 (cần --partnet ở M1)
python -m artrec.cli oracle --scene data/scenes/mw7265 --out out/mw7265
python -m artrec.cli fuse   --scene data/scenes/mw7265 --out out/mw7265
```

## M3 (GPU)
```bash
$D job scripts/colab/setup_models.sh -- omni hunyuan21
for S in A B; do python -m artrec.cli gen --setup $S ...; python -m artrec.cli align --setup $S ...; python -m artrec.cli eval-recon --setup $S ...; done
python -m artrec.cli gen --setup C --oracle ... ; align ; eval-recon        # cận trên, chẩn đoán
```
CẦN XÁC MINH trước: chạy `inference.py --control_type point` của repo; kiểm hệ trục output so với input bằng setup C
(chỉ đảo chuẩn hóa, xem `align/C/.../denorm`).

## M4
`fuse --t_ref first` rồi `--t_ref max_q` (hai thư mục out khác nhau), `gen B`, `align --methods denorm icp icp_vis`, `eval-recon`.

## M5
```bash
$D job scripts/colab/setup_models.sh -- xpart
python -m artrec.cli split --setup B --seed 1234 --align_method icp_vis --method nearest ...
python -m artrec.cli split --setup B --seed 1234 --align_method icp_vis --method xpart ...
```

## M6
`merge --parts xpart` (hoặc nearest) rồi `evaluate`.

## M7
```bash
$D job scripts/colab/setup_models.sh -- sam3 waft tapip3d
# Mỗi dataset khai báo mask tay bằng config riêng (preprocess.hand = sam | provided | none), không có mặc định:
CFG="--config configs/default.yaml --config configs/colab.yaml --config configs/datasets/itaco_sim.yaml"
# Tiền xử lý, tách riêng, chạy một lần cho mỗi video (ra <out>/preprocess/ hoặc thư mục --preprocess):
python -m artrec.cli preprocess --scene S --out O $CFG          # = masks (SAM 3.1) + flow (WAFT)
# dataset có mask tay riêng: hand = provided, rồi: import-hand-masks --hand_src <thư mục> ...
# Các bước chính (đọc preprocess, có thể chạy lại không cần chạy lại preprocess):
python -m artrec.cli camera --scene S --out O $CFG ; tracks ... ; motion ... ; eval-motion ...
# ablation: --config với motion.factor_graph.use_flow/use_depth/use_track/use_smooth = false, out khác nhau
# M7.6: fuse, gen B, align, split, merge, evaluate trên out đã có kết quả motion
```

## M8
`python run.py --scene <scene> --out <out> --config configs/default.yaml --config configs/colab.yaml`
Adapter real: `adapt-itaco-real --video --source_preprocess`, `adapt-rbo --src <book01_o> --t1 6.2 --n 20`.

Xong việc: `$D stop` rồi `colab sessions`.
