"""X-Part (Hunyuan3D-Part/XPart, @e96be06), box do người dùng đưa. Chạy trong venv riêng, cwd = <repo>/XPart.

Theo demo.py + partformer_pipeline.py:
  pl.seed_everything(seed)
  pipe = PartFormerPipeline.from_pretrained(model_path="tencent/Hunyuan3D-Part", verbose=True)  # tải cả P3-SAM
  pipe.to(device="cuda", dtype=torch.float32)
  out, extra = pipe(mesh_path=..., aabb=Tensor[K,2,3] (min,max, cùng hệ mesh input), octree_resolution=512,
                    output_type="trimesh", seed=seed)
  -> out: trimesh.Scene, geometry đã đảo chuẩn hóa về hệ mesh input. Box rỗng bị bỏ; part export lỗi bị bỏ qua.
Bản weights công khai là bản light (README).
Input: <in>/mesh.ply, <in>/boxes.json {"labels": [...], "aabb": [[[x,y,z],[x,y,z]], ...]}.
Output: <out>/part_<i>.ply (thứ tự output, KHÔNG phải thứ tự box), <out>/run.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="thư mục XPart/")
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--octree_resolution", type=int, default=512)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    os.chdir(a.repo)
    import pytorch_lightning as pl
    import torch
    from partgen.partformer_pipeline import PartFormerPipeline

    os.makedirs(a.out_dir, exist_ok=True)
    boxes = json.load(open(os.path.join(a.input_dir, "boxes.json")))
    aabb = torch.tensor(np.asarray(boxes["aabb"], np.float32))
    pl.seed_everything(a.seed, workers=True)
    pipe = PartFormerPipeline.from_pretrained(model_path="tencent/Hunyuan3D-Part", verbose=True)
    pipe.to(device="cuda", dtype=torch.float32)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    out, _ = pipe(mesh_path=os.path.join(a.input_dir, "mesh.ply"), aabb=aabb, octree_resolution=a.octree_resolution,
                  output_type="trimesh", seed=a.seed)
    names = list(out.geometry.keys())
    for i, k in enumerate(names):
        out.geometry[k].export(os.path.join(a.out_dir, f"part_{i}.ply"))
    info = {"n_boxes": int(len(aabb)), "n_parts_out": len(names), "seconds": time.time() - t0,
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9, "seed": a.seed}
    json.dump(info, open(os.path.join(a.out_dir, "run.json"), "w"), indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
