"""Adapter RBO (https://arxiv.org/pdf/1806.06465) -> scene/ (M8).

Đọc file gốc (vd. book01_o/):
- camera_rgb/*.png, camera_depth_registered/*.txt (mét, nan = không hợp lệ). Tên file: <idx>-<unix_time>.<ext>.
- camera_rgb_camera_info.csv: K0..K8, D0..D4 (plumb_bob: k1 k2 p1 p2 k3). Depth registered vào khung RGB
  (frame_id camera_rgb_optical_frame trong csv) nên dùng cùng K và D.
- <object>_joint_states.csv: field.header.stamp (ns), field.position0 (rad).
Đã làm: undistort RGB (bilinear) và depth (nearest) về cùng K; ghép depth theo timestamp gần nhất;
q GT nội suy theo timestamp RGB, đã unwrap.
CẦN XÁC MINH: camera có đứng yên không (chưa ghi camera GT); trục khớp từ rb_poses_array.csv (quaternion
ROS x y z w) cần biến đổi camera->mocap từ tf.csv; chưa làm, nên gt chỉ có q và loại khớp.
"""
from __future__ import annotations

import csv
import glob
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from ..scene import SceneWriter, save_json


def _stamp(path: str) -> float:
    m = re.search(r"-(\d+\.\d+)\.\w+$", os.path.basename(path))
    return float(m.group(1))


def read_camera_info(path: str | Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    rows = list(csv.reader(open(path)))
    kv = dict(zip(rows[0], rows[1]))
    K = np.array([float(kv[f"field.K{i}"]) for i in range(9)]).reshape(3, 3)
    D = np.array([float(kv[f"field.D{i}"]) for i in range(5)])
    if kv.get("field.distortion_model", "plumb_bob") != "plumb_bob":
        raise ValueError(kv.get("field.distortion_model"))
    return K, D, int(kv["field.height"]), int(kv["field.width"])


def distort_map(K: np.ndarray, D: np.ndarray, H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    """Với mỗi pixel ảnh đã khử méo (cùng K), tọa độ tương ứng trên ảnh gốc."""
    k1, k2, p1, p2, k3 = D
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return xd * K[0, 0] + K[0, 2], yd * K[1, 1] + K[1, 2]


def undistort(img: np.ndarray, mu: np.ndarray, mv: np.ndarray, nearest: bool) -> np.ndarray:
    order = 0 if nearest else 1
    if img.ndim == 2:
        return map_coordinates(img, [mv, mu], order=order, mode="constant", cval=0)
    return np.stack([map_coordinates(img[..., c], [mv, mu], order=order, mode="constant", cval=0)
                     for c in range(img.shape[2])], -1)


def convert(src: str | Path, out: str | Path, joint_csv: str = "book_joint_states.csv", t0: float = 0.0,
            t1: float | None = None, n: int = 30, prompt: str = "book") -> dict:
    src, out = Path(src), Path(out)
    rgb_files = sorted(glob.glob(str(src / "camera_rgb" / "*.png")))
    dep_files = sorted(glob.glob(str(src / "camera_depth_registered" / "*.txt")))
    t_rgb = np.array([_stamp(p) for p in rgb_files])
    t_dep = np.array([_stamp(p) for p in dep_files])
    rel = t_rgb - t_rgb[0]
    i0 = int(np.argmin(np.abs(rel - t0)))
    i1 = int(np.argmin(np.abs(rel - (t1 if t1 is not None else rel[-1]))))
    sel = np.unique(np.round(np.linspace(i0, i1, n)).astype(int))
    K, D, H, W = read_camera_info(src / "camera_rgb_camera_info.csv")
    mu, mv = distort_map(K, D, H, W)
    js = list(csv.reader(open(src / joint_csv)))
    hh = js[0]
    jt = np.array([int(r[hh.index("field.header.stamp")]) for r in js[1:]]) / 1e9
    jp = np.array([float(r[hh.index("field.position0")]) for r in js[1:]])
    o = np.argsort(jt)
    jt, jp = jt[o], np.unwrap(jp[o])
    q = np.interp(t_rgb[sel], jt, jp)
    sw = SceneWriter(out)
    sync_ms = []
    for k, i in enumerate(sel):
        rgb = np.array(Image.open(rgb_files[i]).convert("RGB"))
        j = int(np.argmin(np.abs(t_dep - t_rgb[i])))
        sync_ms.append(float(abs(t_dep[j] - t_rgb[i]) * 1000))
        d = np.nan_to_num(np.loadtxt(dep_files[j]).astype(np.float32), nan=0.0)
        sw.frame(k, undistort(rgb, mu, mv, nearest=False).astype(np.uint8), undistort(d, mu, mv, nearest=True))
    fps = float(1.0 / np.median(np.diff(t_rgb[sel]))) if len(sel) > 1 else None
    sw.meta(K, W, H, len(sel), fps=fps, prompt=prompt, source="rbo", source_dir=str(src), undistorted=True)
    info = {"source": "rbo", "frame_index": sel.tolist(), "t_rel_s": rel[sel].tolist(), "q_rad": (q - q[0]).tolist(),
            "joint_type": "revolute", "depth_sync_ms_max": max(sync_ms), "distortion_D": D.tolist(),
            "note": "chỉ có q và loại khớp; trục và camera GT chưa làm (CẦN XÁC MINH)"}
    save_json(out / "gt" / "meta.json", info)
    return info
