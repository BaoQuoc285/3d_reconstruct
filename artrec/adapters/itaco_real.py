"""Adapter iTACO real -> scene/ (M8). Theo data.RealDataLoader (video2articulation @ 74903b4):

- K = metadata.json['K'] reshape(3,3).T (lưu cột-trước).
- depth: <preprocess>/prompt_depth_video/*.npy, sắp theo tên, chỉ số theo vị trí; depth2xyz(..., "opencv").
- frame dùng: tên file trong sample_rgb/.
- cam2world.npy: một ma trận 4x4 (camera frame đầu -> hệ label). Không có camera GT theo frame.
Không có ground truth đầy đủ: chỉ đánh giá định tính (docs/DATA.md).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..scene import SceneWriter, save_json


def convert(video_dir: str | Path, preprocess_dir: str | Path, out: str | Path, prompt: str = "object",
            resize_depth: bool = True) -> dict:
    video_dir, preprocess_dir, out = Path(video_dir), Path(preprocess_dir), Path(out)
    meta = json.loads((video_dir / "metadata.json").read_text())
    K = np.array(meta["K"], float).reshape(3, 3).T
    idx = sorted(int(Path(f).stem) for f in glob.glob(str(video_dir / "sample_rgb" / "*")))
    rgbs = sorted(glob.glob(str(video_dir / "rgb" / "*.jpg")))
    depths = sorted(glob.glob(str(preprocess_dir / "prompt_depth_video" / "*.npy")))
    sw = SceneWriter(out)
    info = {"n_rgb": len(rgbs), "n_depth": len(depths), "frame_index": idx}
    for t, i in enumerate(idx):
        rgb = np.array(Image.open(rgbs[i]).convert("RGB"))
        d = np.load(depths[i]).astype(np.float32)
        if d.shape != rgb.shape[:2]:
            info.setdefault("depth_resized_from", list(d.shape))
            if not resize_depth:
                raise ValueError(f"depth {d.shape} khác rgb {rgb.shape[:2]}")
            d = np.array(Image.fromarray(d).resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST))
        sw.frame(t, rgb, d)
    H, W = rgb.shape[:2]
    sw.meta(K, W, H, len(idx), fps=None, prompt=prompt, source="itaco_real", source_dir=str(video_dir))
    gt = {"source": "itaco_real", "note": "không có GT đầy đủ", **info}
    c2w = preprocess_dir / "cam2world.npy"
    if c2w.exists():
        gt["cam2world_frame0"] = np.load(c2w).tolist()
    for extra in ["gt.json"]:
        if (video_dir / extra).exists():
            gt[extra] = json.loads((video_dir / extra).read_text())
    save_json(out / "gt" / "meta.json", gt)
    return info
