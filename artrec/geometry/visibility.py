"""Free space (A6), điểm thấy / không thấy (metric), z-buffer cho mesh."""
from __future__ import annotations

import numpy as np

from .joints import part_transform
from .se3 import apply_T, project, sample_nearest


def per_frame_points(V: np.ndarray, label: int, motion, t: int, t_ref: int) -> np.ndarray:
    """v_t = C_t A_i(q_t - q_ref) v  (hệ camera frame t)."""
    A = part_transform(motion.joints, label, t, t_from=t_ref)
    return apply_T(motion.cameras[t] @ A, V)


def min_valid_filter(D: np.ndarray, r: int) -> np.ndarray:
    """Depth nhỏ nhất trong cửa sổ (2r+1)^2, bỏ qua pixel không hợp lệ (0)."""
    from scipy.ndimage import minimum_filter

    Dinf = np.where(D > 0, D, np.inf)
    M = minimum_filter(Dinf, size=2 * r + 1, mode="nearest")
    return np.where(np.isfinite(M), M, 0).astype(D.dtype)


def free_space_violation(V: np.ndarray, label: int, motion, depths, K: np.ndarray, t_ref: int, tau: float = 0.02,
                         frames: list[int] | None = None, return_count: bool = False, min_filter_px: int = 0) -> np.ndarray:
    """True nếu tồn tại t: v_t chiếu vào ảnh, D > 0, z(v_t) > 0 và z(v_t) < D_t - tau.

    depths: hàm t -> D_t hoặc mảng (T,H,W).
    min_filter_px > 0: dùng depth nhỏ nhất trong lân cận thay cho pixel gần nhất (giảm báo nhầm ở biên
    silhouette và mặt xiên). 0 = đúng định nghĩa docs/DESIGN.md A6.
    """
    get = depths if callable(depths) else (lambda t: depths[t])
    frames = range(len(motion.cameras)) if frames is None else frames
    cnt = np.zeros(len(V), np.int32)
    for t in frames:
        Xc = per_frame_points(V, label, motion, t, t_ref)
        uv, z = project(Xc, K)
        Dt = get(t)
        if min_filter_px > 0:
            Dt = min_valid_filter(Dt, min_filter_px)
        D, inside = sample_nearest(Dt, uv)
        bad = inside & (D > 0) & (z > 0) & (z < D - tau)
        cnt += bad
    return cnt if return_count else cnt > 0


def visible_mask(P: np.ndarray, label: int, motion, depths, labels_fn, K: np.ndarray, t_ref: int, tol: float = 0.02,
                 obj_labels=(1, 254)) -> np.ndarray:
    """Điểm thấy (docs/DESIGN.md Metric): tồn tại t mà điểm chiếu vào ảnh, thuộc mask vật và |z - D| < tol."""
    get = depths if callable(depths) else (lambda t: depths[t])
    vis = np.zeros(len(P), bool)
    for t in range(len(motion.cameras)):
        Xc = per_frame_points(P, label, motion, t, t_ref)
        uv, z = project(Xc, K)
        D, inside = sample_nearest(get(t), uv)
        L, _ = sample_nearest(labels_fn(t), uv)
        ok = inside & (D > 0) & (L >= obj_labels[0]) & (L <= obj_labels[1]) & (np.abs(z - D) < tol)
        vis |= ok
    return vis


def zbuffer_visible(P: np.ndarray, C: np.ndarray, K: np.ndarray, H: int, W: int, tol: float = 0.01,
                    occluders: np.ndarray | None = None) -> np.ndarray:
    """Điểm P (world) nhìn thấy từ camera C: z-buffer dựng bằng splat chính P (và occluders), giữ điểm có z <= zmin + tol.

    Xấp xỉ cho visibility của mesh: P nên là mẫu dày trên bề mặt.
    """
    allP = P if occluders is None else np.vstack([P, occluders])
    Xc = apply_T(C, allP)
    uv, z = project(Xc, K)
    ui = np.round(uv[:, 0])
    vi = np.round(uv[:, 1])
    ok = np.isfinite(ui) & (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    zbuf = np.full(H * W, np.inf)
    pix = np.where(ok, vi * W + ui, 0).astype(np.int64)
    np.minimum.at(zbuf, pix[ok], z[ok])
    vis = ok[: len(P)] & (z[: len(P)] <= zbuf[pix[: len(P)]] + tol)
    return vis
