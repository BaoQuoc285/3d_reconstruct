"""Hunyuan3D-2.1 shape, chỉ ảnh (cấu hình A). Chạy trong venv riêng (Python 3.10).

Theo hy3dshape/minimal_demo.py (@82920d6): sys.path chứa <repo>/hy3dshape,
  pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2.1')
  mesh = pipe(image=<path RGBA>)[0]   (mặc định 50 steps, guidance 5.0, octree 384)
Thêm generator để cố định seed; post-process như Omni (hy3dshape.postprocessors có FloaterRemover, DegenerateFaceRemover).
Output: <out>/mesh.ply (hệ của model, scale tùy ý), <out>/run.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--octree_resolution", type=int, default=384)
    ap.add_argument("--guidance_scale", type=float, default=5.0)
    ap.add_argument("--model_path", default="tencent/Hunyuan3D-2.1")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.repo, "hy3dshape"))
    import torch
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dshape.postprocessors import FloaterRemover, DegenerateFaceRemover

    os.makedirs(a.out_dir, exist_ok=True)
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(a.model_path)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    mesh = pipe(image=os.path.join(a.input_dir, "image.png"), num_inference_steps=a.steps,
                octree_resolution=a.octree_resolution, guidance_scale=a.guidance_scale,
                generator=torch.Generator("cuda").manual_seed(a.seed))[0]
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh.export(os.path.join(a.out_dir, "mesh.ply"))
    info = {"seed": a.seed, "steps": a.steps, "octree_resolution": a.octree_resolution, "guidance_scale": a.guidance_scale,
            "n_vertices": int(len(mesh.vertices)), "n_faces": int(len(mesh.faces)), "seconds": time.time() - t0,
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9, "mesh_bounds": np.asarray(mesh.bounds).tolist()}
    json.dump(info, open(os.path.join(a.out_dir, "run.json"), "w"), indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
