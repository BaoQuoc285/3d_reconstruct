"""A1. State fusion: đưa điểm depth của mọi frame về cùng trạng thái khớp q_ref.

x_ref = A_i(q_ref - q_t) C_t^-1 X   (part tĩnh: A_i = I)
Nhãn lấy từ labels/ của MotionState (oracle: chép từ gt; M7: tự ước lượng).
"""
from __future__ import annotations

import numpy as np

from ..geometry.joints import part_transform
from ..geometry.sampling import voxel_downsample
from ..geometry.se3 import backproject, inv_T, apply_T
from ..scene import Scene, MotionState, BASE, IGNORE


def fuse(scene: Scene, motion: MotionState, t_ref: int, frames: list[int] | None = None, voxel: float | None = 0.003,
         max_per_frame: int | None = None, erode_px: int = 0, seed: int = 0) -> dict:
    """Trả dict: xyz (N,3) world ở trạng thái frame t_ref, label (N,), frame (N,), rgb (N,3) uint8."""
    rng = np.random.default_rng(seed)
    frames = list(range(scene.n_frames)) if frames is None else frames
    out = {"xyz": [], "label": [], "frame": [], "rgb": []}
    for t in frames:
        lab = motion.labels(t)
        if erode_px > 0:
            lab = erode_labels(lab, erode_px)
        obj = (lab >= BASE) & (lab < IGNORE)
        D = scene.depth(t)
        X, uv = backproject(D, scene.K, obj)
        if max_per_frame and len(X) > max_per_frame:
            k = rng.choice(len(X), max_per_frame, replace=False)
            X, uv = X[k], uv[k]
        L = lab[uv[:, 1], uv[:, 0]]
        Xw = apply_T(inv_T(motion.cameras[t]), X)
        Xr = np.empty_like(Xw)
        for k in np.unique(L):
            m = L == k
            A = part_transform(motion.joints, int(k), t_ref, t_from=t)   # trạng thái t -> t_ref
            Xr[m] = apply_T(A, Xw[m])
        out["xyz"].append(Xr)
        out["label"].append(L.astype(np.int32))
        out["frame"].append(np.full(len(X), t, np.int32))
        out["rgb"].append(scene.rgb(t)[uv[:, 1], uv[:, 0]])
    res = {k: np.concatenate(v) for k, v in out.items()}
    if voxel:
        keep = []
        for k in np.unique(res["label"]):   # downsample từng part để không trộn nhãn
            idx = np.nonzero(res["label"] == k)[0]
            keep.append(idx[voxel_downsample(res["xyz"][idx], voxel)])
        keep = np.sort(np.concatenate(keep))
        res = {k: v[keep] for k, v in res.items()}
    res["t_ref"] = t_ref
    return res


def erode_labels(lab: np.ndarray, r: int) -> np.ndarray:
    """Bỏ pixel gần biên giữa các nhãn khác nhau (giảm điểm lẫn ở mép depth)."""
    from scipy.ndimage import minimum_filter, maximum_filter

    lab = lab.astype(np.int32)
    edge = minimum_filter(lab, size=2 * r + 1) != maximum_filter(lab, size=2 * r + 1)
    out = lab.copy()
    out[edge] = IGNORE
    return out.astype(np.uint8)
