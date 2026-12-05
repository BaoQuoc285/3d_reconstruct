"""Flow: forward-backward check, flow giả lập từ chuyển động biết trước (test), lưu/đọc."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..geometry.joints import part_transform
from ..geometry.se3 import backproject, project, apply_T, inv_T, sample_bilinear, sample_nearest, pixel_grid
from ..scene import fid


def fb_check(f_fw: np.ndarray, f_bw: np.ndarray, alpha: float = 0.01, beta: float = 0.5) -> np.ndarray:
    """Hợp lệ nếu |f_fw(x) + f_bw(x + f_fw(x))|^2 < alpha (|f_fw|^2 + |f_bw(..)|^2) + beta (Sundaram 2010)."""
    H, W = f_fw.shape[:2]
    u, v = pixel_grid(H, W)
    uv2 = np.stack([u + f_fw[..., 0], v + f_fw[..., 1]], -1).reshape(-1, 2)
    fb, inside = sample_bilinear(f_bw, uv2)
    fb = fb.reshape(H, W, 2)
    d = ((f_fw + fb) ** 2).sum(-1)
    m = alpha * ((f_fw ** 2).sum(-1) + (fb ** 2).sum(-1)) + beta
    return (d < m) & inside.reshape(H, W)


def save_flow(d: Path, t: int, fw: np.ndarray, bw: np.ndarray, valid: np.ndarray) -> None:
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{fid(t)}.npz", fw=fw.astype(np.float16), bw=bw.astype(np.float16), valid=valid)


def load_flow(d: Path, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """fw (t -> t+1), bw (t+1 -> t), valid (None nếu file không có; WAFT wrapper không ghi valid)."""
    z = np.load(d / f"{fid(t)}.npz")
    return z["fw"].astype(np.float32), z["bw"].astype(np.float32), (z["valid"] if "valid" in z else None)


def motion_flow(depth_t: np.ndarray, labels_t: np.ndarray, depth_t2: np.ndarray, K: np.ndarray, motion, t: int, t2: int,
                occ_tol: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Flow t -> t2 sinh từ depth + camera + khớp biết trước (chỉ để test). valid: không bị che ở t2."""
    H, W = depth_t.shape
    X, uv = backproject(depth_t, K)
    L = labels_t[uv[:, 1], uv[:, 0]]
    Xw = apply_T(inv_T(motion.cameras[t]), X)
    X2 = np.empty_like(Xw)
    for k in np.unique(L):
        m = L == k
        X2[m] = apply_T(part_transform(motion.joints, int(k), t2, t_from=t), Xw[m])
    uv2, z2 = project(apply_T(motion.cameras[t2], X2), K)
    D2, inside = sample_nearest(depth_t2, uv2)
    flow = np.zeros((H, W, 2), np.float32)
    valid = np.zeros((H, W), bool)
    flow[uv[:, 1], uv[:, 0]] = uv2 - uv
    valid[uv[:, 1], uv[:, 0]] = inside & (D2 > 0) & (np.abs(D2 - z2) < occ_tol)
    return flow, valid
