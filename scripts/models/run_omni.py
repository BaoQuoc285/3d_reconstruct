"""Hunyuan3D-Omni, điều kiện point cloud. Chạy trong venv Omni (Python 3.10), cwd bất kỳ.

Theo inference.py của repo (@4d47c0c, third_party.lock):
  pipeline = Hunyuan3DOmniSiTFlowMatchingPipeline.from_pretrained(repo_id, fast_decode=flashvdm)
  result = pipeline(image=<path RGBA>, point=FloatTensor[1,N,3] đã chuẩn hóa, num_inference_steps=50,
                    octree_resolution=512, mc_level=0, guidance_scale=4.5, generator=Generator('cuda').manual_seed(seed))
  mesh = result['shapes'][0][0]; FloaterRemover, DegenerateFaceRemover.
Ghi chú: inference.py có cờ --use_ema nhưng không truyền vào from_pretrained, nên ở đây cũng không dùng.

Input: <in>/image.png (RGBA), <in>/cond_norm.ply (điểm đã chuẩn hóa bởi artrec, |x| <= 0.98).
Output: <out>/mesh.ply (hệ chuẩn hóa), <out>/sampled_point.ply, <out>/run.json.
"""
import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np


def read_ply_points(path):
    import trimesh

    return np.asarray(trimesh.load(path).vertices, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--octree_resolution", type=int, default=512)
    ap.add_argument("--guidance_scale", type=float, default=4.5)
    ap.add_argument("--repo_id", default="tencent/Hunyuan3D-Omni")
    ap.add_argument("--flashvdm", action="store_true")
    a = ap.parse_args()
    ctypes.CDLL("libgcc_s.so.1")   # như inference.py
    sys.path.insert(0, a.repo)
    import torch
    from hy3dshape.pipelines import Hunyuan3DOmniSiTFlowMatchingPipeline
    from hy3dshape.postprocessors import FloaterRemover, DegenerateFaceRemover

    os.makedirs(a.out_dir, exist_ok=True)
    pts = read_ply_points(os.path.join(a.input_dir, "cond_norm.ply"))
    if np.abs(pts).max() > 0.98 + 1e-4:
        raise ValueError(f"điểm chưa chuẩn hóa: max |x| = {np.abs(pts).max()}")
    pipe = Hunyuan3DOmniSiTFlowMatchingPipeline.from_pretrained(a.repo_id, fast_decode=a.flashvdm)
    point = torch.FloatTensor(pts).unsqueeze(0).to(pipe.device).to(pipe.dtype)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    result = pipe(image=os.path.join(a.input_dir, "image.png"), point=point, num_inference_steps=a.steps,
                  octree_resolution=a.octree_resolution, mc_level=0, guidance_scale=a.guidance_scale,
                  generator=torch.Generator("cuda").manual_seed(a.seed))
    mesh = result["shapes"][0][0]
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh.export(os.path.join(a.out_dir, "mesh.ply"))
    sp = result["sampled_point"][0].float().cpu().numpy()
    import trimesh

    trimesh.PointCloud(sp).export(os.path.join(a.out_dir, "sampled_point.ply"))
    info = {"seed": a.seed, "steps": a.steps, "octree_resolution": a.octree_resolution, "guidance_scale": a.guidance_scale,
            "n_points": int(len(pts)), "n_vertices": int(len(mesh.vertices)), "n_faces": int(len(mesh.faces)),
            "seconds": time.time() - t0, "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
            "mesh_bounds": np.asarray(mesh.bounds).tolist()}
    json.dump(info, open(os.path.join(a.out_dir, "run.json"), "w"), indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
