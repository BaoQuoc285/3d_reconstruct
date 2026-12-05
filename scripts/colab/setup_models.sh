#!/usr/bin/env bash
# Cài model trên VM Colab: mỗi model một venv (uv), repo clone đúng commit trong third_party.lock.
# Dùng: bash scripts/colab/setup_models.sh omni hunyuan21 xpart sam3 waft tapip3d    (chọn model cần)
# CHƯA CHẠY LẦN NÀO. Lệnh cài lấy từ README từng repo (đọc ở commit đã khóa); chỗ ghi "KIỂM KHI CHẠY" là suy luận.
# Token HF: người dùng tự đặt ở /root/.cache/huggingface/token (không truyền qua script này, không in ra).
set -euo pipefail
TP=/content/third_party
ENVS=/content/envs
W=/content/weights
LOCK="$(dirname "$0")/../../third_party.lock"
mkdir -p "$TP" "$ENVS" "$W" /content/logs

commit_of() { awk -v n="$1" '$1==n {print $3}' "$LOCK"; }
url_of() { awk -v n="$1" '$1==n {print $2}' "$LOCK"; }

clone() {  # clone + checkout đúng commit khóa
  local n="$1" dst="$TP/$1"
  if [ ! -d "$dst/.git" ]; then git clone -q "$(url_of "$n")" "$dst"; fi
  git -C "$dst" fetch -q --depth 1 origin "$(commit_of "$n")" || true
  git -C "$dst" checkout -q "$(commit_of "$n")"
  echo "$n @ $(git -C "$dst" rev-parse HEAD)"
}

mkenv() {  # mkenv <tên> <python version>
  [ -x "$ENVS/$1/bin/python" ] || uv venv -q "$ENVS/$1" --python "$2"
}
pipin() { local e="$1"; shift; uv pip install -q --python "$ENVS/$e/bin/python" "$@"; }

setup_omni() {   # README Omni: Python 3.10, torch 2.5.1 cu124, requirements.txt
  clone Hunyuan3D-Omni
  mkenv omni 3.10
  pipin omni torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
  pipin omni -r "$TP/Hunyuan3D-Omni/requirements.txt" --index-strategy unsafe-best-match
  # weights tencent/Hunyuan3D-Omni tự tải khi from_pretrained
}

setup_hunyuan21() {   # README 2.1: Python 3.10, torch 2.5.1 cu124, requirements.txt. Chỉ cần shape: bỏ các bước hy3dpaint.
  clone Hunyuan3D-2.1
  mkenv hunyuan21 3.10
  pipin hunyuan21 torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
  pipin hunyuan21 -r "$TP/Hunyuan3D-2.1/requirements.txt" --index-strategy unsafe-best-match
}

setup_xpart() {   # XPart README: Python 3.10, PyTorch 2.4 (cu121 hoặc cu124 theo comment requirements), Sonata deps
  clone Hunyuan3D-Part
  mkenv xpart 3.10
  pipin xpart torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
  pipin xpart -r "$TP/Hunyuan3D-Part/XPart/requirements.txt"
  # KIỂM KHI CHẠY: demo.py import pytorch_lightning, pipeline import diffusers, safetensors, trimesh: không có trong requirements.txt
  pipin xpart pytorch_lightning diffusers safetensors trimesh huggingface_hub
  # KIỂM KHI CHẠY: torch_scatter / torch_cluster theo link trong comment requirements (wheel pt24cu124)
  pipin xpart torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.4.0+cu124.html
}

setup_sam3() {   # README SAM3: Python >= 3.12, torch 2.10 cu128, pip install -e . ; checkpoint gated facebook/sam3.1
  clone sam3
  mkenv sam3 3.12
  pipin sam3 torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
  pipin sam3 -e "$TP/sam3"
}

setup_waft() {   # README WAFT: Python 3.12, torch 2.7.0 cu128, requirements.txt, xformers
  clone WAFT
  mkenv waft 3.12
  pipin waft torch==2.7.0 torchvision --index-url https://download.pytorch.org/whl/cu128
  pipin waft -r "$TP/WAFT/requirements.txt"
  pipin waft xformers --index-url https://download.pytorch.org/whl/cu128
  # constructor a1 đọc depth-anything-ckpts/depth_anything_v2_vits.pth (tương đối cwd = repo)
  mkdir -p "$TP/WAFT/depth-anything-ckpts" "$W/waft"
  [ -f "$TP/WAFT/depth-anything-ckpts/depth_anything_v2_vits.pth" ] || \
    "$ENVS/waft/bin/python" -c "from huggingface_hub import hf_hub_download as d; import shutil; shutil.copy(d('depth-anything/Depth-Anything-V2-Small','depth_anything_v2_vits.pth'), '$TP/WAFT/depth-anything-ckpts/')"
  # checkpoint a1 khuyên dùng (README, Google Drive file id 1CxzBQx0iSg6AyIgt6MF0ROlF_cAeZLPC)
  pipin waft gdown
  [ -f "$W/waft/waft_a1.pth" ] || "$ENVS/waft/bin/gdown" 1CxzBQx0iSg6AyIgt6MF0ROlF_cAeZLPC -O "$W/waft/waft_a1.pth"
}

setup_tapip3d() {   # README TAPIP3D: Python 3.10, torch 2.4.1 cu124 + xformers, torch-scatter, requirements, compile pointops2, megasam
  clone TAPIP3D
  git -C "$TP/TAPIP3D" submodule update --init --recursive
  mkenv tapip3d 3.10
  pipin tapip3d torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 "xformers>=0.0.27" --index-url https://download.pytorch.org/whl/cu124
  pipin tapip3d torch-scatter -f https://data.pyg.org/whl/torch-2.4.1+cu124.html
  pipin tapip3d -r "$TP/TAPIP3D/requirements.txt"
  (cd "$TP/TAPIP3D/third_party/pointops2" && "$ENVS/tapip3d/bin/python" setup.py install)
  # inference.py import annotation.megasam ở đầu file; README compile megasam. KIỂM KHI CHẠY nếu thiếu thì mới build.
  (cd "$TP/TAPIP3D/third_party/megasam/base" && "$ENVS/tapip3d/bin/python" setup.py install) || echo "megasam build lỗi: xem log"
  mkdir -p "$TP/TAPIP3D/checkpoints"
  [ -f "$TP/TAPIP3D/checkpoints/tapip3d_final.pth" ] || \
    curl -sfL -o "$TP/TAPIP3D/checkpoints/tapip3d_final.pth" https://huggingface.co/zbww/tapip3d/resolve/main/tapip3d_final.pth
}

setup_main() {   # môi trường của artrec (Python hệ thống VM)
  python -m pip install -q numpy scipy pyyaml pillow scikit-image pytest trimesh yourdfpy huggingface_hub
}

for m in "$@"; do
  echo "===== setup $m"
  "setup_$m" 2>&1 | tee "/content/logs/setup_$m.log"
  echo "===== $m xong"
done
