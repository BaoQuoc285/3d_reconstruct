"""WAFT optical flow (princeton-vl/WAFT @b152ff1). Venv riêng (repo: Python 3.12, torch 2.7, xformers). cwd = repo.

Theo demo.py:
  args = json_to_args(cfg); model = fetch_model(args); load_ckpt(model, ckpt)   # load_ckpt dùng strict=False
  wrapped = InferenceWrapper(model, scale=0, train_size=args.image_size, pad_to_train_size=False, tiling=False)
  flow = wrapped.calc_flow(img1, img2)['flow'][-1]     # img: float32 [1,3,H,W], RGB 0..255
Constructor a1 tự load depth-anything-ckpts/depth_anything_v2_<backbone>.pth (đường dẫn tương đối cwd) và
timm resnet18 pretrained. README khuyên checkpoint "a1" cho downstream (Google Drive).
load_ckpt strict=False sẽ im lặng bỏ qua key lệch: ở đây tự load và dừng nếu thiếu key (sai config/checkpoint).
Output: <out>/000000.npz với fw (t->t+1), bw (t+1->t), float16 (H,W,2).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True, help="vd config/a1/tar-c-t.json (CẦN XÁC MINH khớp checkpoint)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--frames_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--allow_missing_keys", action="store_true")
    a = ap.parse_args()
    os.chdir(a.repo)
    sys.path.insert(0, a.repo)
    import torch
    from config.parser import json_to_args
    from inference_tools import InferenceWrapper
    from model import fetch_model

    args = json_to_args(a.cfg)
    model = fetch_model(args)
    sd = torch.load(a.ckpt, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and not any(k.startswith("refine_net") for k in sd):
        sd = sd["model"]
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    report = {"missing_keys": len(missing), "unexpected_keys": len(unexpected), "missing_examples": missing[:10],
              "unexpected_examples": unexpected[:10], "cfg": a.cfg}
    print(json.dumps(report))
    if missing and not a.allow_missing_keys:
        raise RuntimeError("checkpoint thiếu key so với config: sai cặp cfg/ckpt?")
    model = model.cuda().eval()
    wrapped = InferenceWrapper(model, scale=0, train_size=args.image_size, pad_to_train_size=False, tiling=False)
    files = sorted(glob.glob(os.path.join(a.frames_dir, "*.png")))
    os.makedirs(a.out_dir, exist_ok=True)

    def load(f):
        im = np.asarray(Image.open(f).convert("RGB"), np.float32)
        return torch.from_numpy(im).permute(2, 0, 1)[None].cuda()

    with torch.no_grad():
        prev = load(files[0])
        for t in range(len(files) - 1):
            nxt = load(files[t + 1])
            fw = wrapped.calc_flow(prev, nxt)["flow"][-1][0].permute(1, 2, 0).float().cpu().numpy()
            bw = wrapped.calc_flow(nxt, prev)["flow"][-1][0].permute(1, 2, 0).float().cpu().numpy()
            np.savez_compressed(os.path.join(a.out_dir, f"{t:06d}.npz"), fw=fw.astype(np.float16), bw=bw.astype(np.float16))
            prev = nxt
    report["n_pairs"] = len(files) - 1
    report["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(report, open(os.path.join(a.out_dir, "waft_run.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
