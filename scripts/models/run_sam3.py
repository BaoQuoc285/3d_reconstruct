"""SAM 3.1 video: mask vật (text prompt), mask tay (text "hand"), và mask part từ point prompt. Venv Python 3.12.

Theo README + examples/sam3.1_video_predictor_example.ipynb (@31cb7e6):
  predictor = build_sam3_predictor(version="sam3.1")       # checkpoint gated: facebook/sam3.1 (cần quyền HF)
  sid = predictor.handle_request(dict(type="start_session", resource_path=<thư mục JPEG>))["session_id"]
  predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=...))
  hoặc points=Tensor[N,2] (tọa độ tương đối 0-1), point_labels=Tensor[N] int32, obj_id=...
  for r in predictor.handle_stream_request(dict(type="propagate_in_video", session_id=sid)):
      r["frame_index"], r["outputs"]["out_obj_ids"], r["outputs"]["out_binary_masks"] (N,H,W)
  đổi prompt text thì reset_session trước. Thư mục ảnh: tên file sắp theo int(tên).
Input: --frames_dir (ảnh rgb/*.png của scene), --text, hoặc --points_json {"obj_id": [[u,v,label], ...]} (pixel).
Output: <out>/<name>/000000.png (hợp các object của prompt), hoặc <out>/part_<obj_id>/000000.png.
"""
import argparse
import glob
import json
import os
import tempfile

import numpy as np
from PIL import Image


def to_jpeg_dir(frames_dir):
    files = sorted(glob.glob(os.path.join(frames_dir, "*.png")) + glob.glob(os.path.join(frames_dir, "*.jpg")))
    d = tempfile.mkdtemp(prefix="sam3_frames_")
    for i, f in enumerate(files):
        Image.open(f).convert("RGB").save(os.path.join(d, f"{i:05d}.jpg"), quality=95)
    w, h = Image.open(files[0]).size
    return d, len(files), w, h


def propagate(pred, sid):
    out = {}
    for r in pred.handle_stream_request(dict(type="propagate_in_video", session_id=sid)):
        out[r["frame_index"]] = r["outputs"]
    return out


def save_union(outputs, n, h, w, out_dir, obj_filter=None):
    os.makedirs(out_dir, exist_ok=True)
    for i in range(n):
        m = np.zeros((h, w), bool)
        o = outputs.get(i)
        if o is not None:
            for j, oid in enumerate(np.asarray(o["out_obj_ids"]).tolist()):
                if obj_filter is None or oid == obj_filter:
                    m |= np.asarray(o["out_binary_masks"][j]).astype(bool)
        Image.fromarray(m.astype(np.uint8) * 255).save(os.path.join(out_dir, f"{i:06d}.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--text", action="append", default=[], help="name=prompt, vd obj='microwave' hand='hand'")
    ap.add_argument("--points_json", default=None)
    ap.add_argument("--version", default="sam3.1")
    a = ap.parse_args()
    import torch
    from sam3.model_builder import build_sam3_predictor

    jdir, n, w, h = to_jpeg_dir(a.frames_dir)
    pred = build_sam3_predictor(version=a.version)
    sid = pred.handle_request(dict(type="start_session", resource_path=jdir))["session_id"]
    info = {"n_frames": n, "version": a.version}
    for item in a.text:
        name, prompt = item.split("=", 1)
        pred.handle_request(dict(type="reset_session", session_id=sid))
        pred.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=prompt))
        outs = propagate(pred, sid)
        save_union(outs, n, h, w, os.path.join(a.out_dir, name))
        info[name] = {"prompt": prompt, "frames_with_mask": int(sum(1 for o in outs.values() if len(o["out_obj_ids"])))}
    if a.points_json:
        pts = json.load(open(a.points_json))
        pred.handle_request(dict(type="reset_session", session_id=sid))
        for oid, plist in pts.items():
            p = np.asarray(plist, float)
            pred.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0,
                                     points=torch.tensor(p[:, :2] / [w, h], dtype=torch.float32),
                                     point_labels=torch.tensor(p[:, 2], dtype=torch.int32), obj_id=int(oid)))
        outs = propagate(pred, sid)
        for oid in pts:
            save_union(outs, n, h, w, os.path.join(a.out_dir, f"part_{oid}"), obj_filter=int(oid))
    pred.handle_request(dict(type="close_session", session_id=sid))
    json.dump(info, open(os.path.join(a.out_dir, "sam3_run.json"), "w"), indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
