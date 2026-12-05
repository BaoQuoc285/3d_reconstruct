"""TAPIP3D (zbw001/TAPIP3D @4cb7e69) với depth + camera đã biết. Venv riêng (Python 3.10). Gọi inference.py của repo.

Đã đọc inference.py / utils/inference_utils.py:
- input .npz: video (T,H,W,3) uint8, depths (T,H,W) float32, intrinsics (T,3,3), extrinsics (T,4,4),
  query_point (N,4) = [t, X, Y, Z] hệ world. extrinsics là world -> camera (code dùng inv(extrinsics) để ra world).
- CLI: --input_path --checkpoint --output_dir --resolution_factor --num_iters --support_grid_size --device.
- output: <output_dir>/<timestamp>/<tên>.result.npz với coords (T,N,3) world, visibs (T,N), extrinsics, intrinsics (đã resize).
Input ở đây: <in>/tapip3d_input.npz do artrec ghi. Output: <out>/tracks.npz (coords, visibs, extrinsics gốc).
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input_npz", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--resolution_factor", type=int, default=2)
    ap.add_argument("--num_iters", type=int, default=6)
    ap.add_argument("--support_grid_size", type=int, default=16)
    a = ap.parse_args()
    raw = os.path.join(a.out_dir, "tapip3d_raw")
    os.makedirs(raw, exist_ok=True)
    cmd = [sys.executable, "inference.py", "--input_path", os.path.abspath(a.input_npz), "--checkpoint",
           os.path.abspath(a.checkpoint), "--output_dir", raw, "--resolution_factor", str(a.resolution_factor),
           "--num_iters", str(a.num_iters), "--support_grid_size", str(a.support_grid_size)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=a.repo, check=True)
    res = sorted(glob.glob(os.path.join(raw, "*", "*.result.npz")))[-1]
    z = np.load(res)
    inp = np.load(a.input_npz)
    np.savez_compressed(os.path.join(a.out_dir, "tracks.npz"), coords=z["coords"], visibs=z["visibs"],
                        extrinsics=inp["extrinsics"], query_points=z["query_points"])
    print("tracks:", z["coords"].shape, "visible frac", float(np.mean(z["visibs"])))


if __name__ == "__main__":
    main()
