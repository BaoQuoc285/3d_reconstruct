"""M0 smoke test trên VM: in GPU, Python, đĩa trống; chạy pytest; đóng gói output vào /content/out/m0.tgz."""
import json
import os
import shutil
import subprocess
import sys
import tarfile

from artrec.stage import write_run_meta

OUT = "/content/out/m0"
os.makedirs(OUT, exist_ok=True)


def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (p.stdout + p.stderr).strip(), p.returncode


info = {}
info["nvidia_smi"], _ = sh("nvidia-smi")
info["gpu_query"], _ = sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
info["python"] = sys.version
info["python_executable"] = sys.executable
du = shutil.disk_usage("/content")
info["disk_content_free_gb"] = round(du.free / 1e9, 2)
info["disk_content_total_gb"] = round(du.total / 1e9, 2)
info["cuda_nvcc"], _ = sh("nvcc --version | tail -1")
try:
    import torch

    info["torch"] = torch.__version__
    info["torch_cuda"] = torch.version.cuda
    info["cuda_available"] = torch.cuda.is_available()
except ImportError:
    info["torch"] = None
info["uv"], _ = sh("uv --version")
info["py310_available"], _ = sh("ls /usr/bin/python3.10 2>/dev/null || echo none")

for k in ["gpu_query", "python", "disk_content_free_gb", "disk_content_total_gb", "torch", "torch_cuda",
          "cuda_available", "cuda_nvcc", "uv", "py310_available"]:
    print(f"{k}: {info.get(k)}")
print(info["nvidia_smi"])

_, rc = sh("python -c 'import pytest' || pip install -q pytest")
pt, rc = sh("python -m pytest tests")  # -q đã có trong pyproject
info["pytest"] = pt.splitlines()[-1] if pt else ""
info["pytest_rc"] = rc
print("pytest:", info["pytest"])

with open(f"{OUT}/env.json", "w") as f:
    json.dump(info, f, indent=2)
write_run_meta(OUT, "m0_smoke", {}, seed=0)

with tarfile.open("/content/out/m0.tgz", "w:gz") as tf:
    tf.add(OUT, arcname="m0")
print("wrote /content/out/m0.tgz")
sys.exit(0 if rc == 0 else 1)
