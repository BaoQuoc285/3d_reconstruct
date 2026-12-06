"""Gọi model qua subprocess trong venv riêng (docs/COLAB.md: mỗi model một venv, trao đổi bằng file).

Đường dẫn python/repo/checkpoint lấy từ config `models:` (configs/colab.yaml). Không chạy được trên máy local.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "models"


def _run(cmd: list[str], log: Path | None = None) -> None:
    print("$", " ".join(map(str, cmd)), flush=True)
    if log is None:
        subprocess.run(list(map(str, cmd)), check=True)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        p = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        print(log.read_text()[-3000:], file=sys.stderr)
        raise RuntimeError(f"{cmd[1]} lỗi (exit {p.returncode}), log: {log}")


def _m(cfg: dict, name: str) -> dict:
    try:
        return cfg["models"][name]
    except KeyError as e:
        raise KeyError(f"thiếu cấu hình models.{name} (xem configs/colab.yaml)") from e


def run_omni(cfg, input_dir, out_dir, seed, gen_cfg):
    m = _m(cfg, "omni")
    _run([m["python"], SCRIPTS / "run_omni.py", "--repo", m["repo"], "--input_dir", input_dir, "--out_dir", out_dir,
          "--seed", seed, "--steps", gen_cfg["steps"], "--octree_resolution", gen_cfg["octree_resolution"],
          "--guidance_scale", gen_cfg["guidance_scale"]] + (["--flashvdm"] if gen_cfg["flashvdm"] else []),
         Path(out_dir) / "log.txt")


def run_hunyuan21(cfg, input_dir, out_dir, seed, gen_cfg):
    m = _m(cfg, "hunyuan21")
    h = gen_cfg["hunyuan21"]
    _run([m["python"], SCRIPTS / "run_hunyuan21.py", "--repo", m["repo"], "--input_dir", input_dir, "--out_dir", out_dir,
          "--seed", seed, "--steps", h["steps"], "--octree_resolution", h["octree_resolution"],
          "--guidance_scale", h["guidance_scale"]], Path(out_dir) / "log.txt")


def run_xpart(cfg, input_dir, out_dir, seed):
    m = _m(cfg, "xpart")
    _run([m["python"], SCRIPTS / "run_xpart.py", "--repo", m["repo"], "--input_dir", input_dir, "--out_dir", out_dir,
          "--seed", seed], Path(out_dir) / "log.txt")


def run_sam3(cfg, frames_dir, out_dir, texts: dict[str, str] | None = None, points_json=None):
    m = _m(cfg, "sam3")
    cmd = [m["python"], SCRIPTS / "run_sam3.py", "--frames_dir", frames_dir, "--out_dir", out_dir,
           "--version", m.get("version", "sam3.1")]
    for k, v in (texts or {}).items():
        cmd += ["--text", f"{k}={v}"]
    if points_json:
        cmd += ["--points_json", points_json]
    _run(cmd, Path(out_dir) / "sam3_log.txt")


def run_waft(cfg, frames_dir, out_dir):
    m = _m(cfg, "waft")
    _run([m["python"], SCRIPTS / "run_waft.py", "--repo", m["repo"], "--cfg", m["cfg"], "--ckpt", m["ckpt"],
          "--frames_dir", frames_dir, "--out_dir", out_dir], Path(out_dir) / "waft_log.txt")


def run_tapip3d(cfg, input_npz, out_dir):
    m = _m(cfg, "tapip3d")
    _run([m["python"], SCRIPTS / "run_tapip3d.py", "--repo", m["repo"], "--checkpoint", m["ckpt"],
          "--input_npz", input_npz, "--out_dir", out_dir, "--resolution_factor", m.get("resolution_factor", 2)],
         Path(out_dir) / "tapip3d_log.txt")
