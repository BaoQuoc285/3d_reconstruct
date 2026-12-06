"""Chọn query cho TAPIP3D (panel c): track ở nơi residual flow lớn và ở pixel mới lộ ra.

Query = [t, X, Y, Z] hệ world (camera_init). Nguồn:
  1. frame 0: lưới trên mask vật (phủ cả base lẫn part động),
  2. pixel mới lộ ra ở frame t: pixel vật không có tương ứng hợp lệ về frame t-1 (forward-backward check của flow ngược),
  3. pixel mới bị coi là chuyển động ở frame t: moving map (residual flow lớn) mà không phải là ảnh của moving map frame t-1 qua flow.
Mọi nguồn lấy mẫu trên lưới `query_stride`; tổng query bị giới hạn `query_max` (lấy mẫu ngẫu nhiên có seed).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from ..geometry.se3 import backproject, apply_T, inv_T
from ..scene import Scene, fid
from .flow import load_flow, fb_check


def _grid(mask: np.ndarray, stride: int) -> np.ndarray:
    g = np.zeros_like(mask)
    g[::stride, ::stride] = True
    return mask & g


def warp_mask(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Ảnh của mask frame t-1 sang frame t theo flow (làm dày 1 px để tránh lỗ do làm tròn)."""
    H, W = mask.shape
    v, u = np.nonzero(mask)
    u2 = np.round(u + flow[v, u, 0]).astype(int)
    v2 = np.round(v + flow[v, u, 1]).astype(int)
    ok = (u2 >= 0) & (u2 < W) & (v2 >= 0) & (v2 < H)
    out = np.zeros_like(mask)
    out[v2[ok], u2[ok]] = True
    return binary_dilation(out, iterations=1)


def select_queries(scene: Scene, work: Path, cams: np.ndarray, obj_only: np.ndarray, moving: np.ndarray,
                   stride: int, max_queries: int, fb_alpha: float, fb_beta: float, seed: int) -> tuple[np.ndarray, dict]:
    T = scene.n_frames
    depths = scene.depths()
    sel: list[tuple[int, np.ndarray]] = []
    info = {"frame0": 0, "newly_revealed": 0, "newly_moving": 0}
    m0 = _grid(obj_only[0] & (depths[0] > 0), stride)
    sel.append((0, m0))
    info["frame0"] = int(m0.sum())
    for t in range(1, T):
        fw, bw, _ = load_flow(work / "flow", t - 1)         # pair (t-1, t): fw t-1 -> t, bw t -> t-1
        bw_valid = fb_check(bw, fw, fb_alpha, fb_beta)        # pixel frame t có tương ứng hợp lệ về t-1
        valid_obj = obj_only[t] & (depths[t] > 0)
        revealed = _grid(valid_obj & ~bw_valid, stride)
        prev_moving = warp_mask(moving[t - 1], fw) if t - 1 < len(moving) else np.zeros_like(revealed)
        newly_moving = _grid(valid_obj & moving[t] & ~prev_moving, stride) if t < len(moving) else np.zeros_like(revealed)
        m = revealed | newly_moving
        info["newly_revealed"] += int(revealed.sum())
        info["newly_moving"] += int((newly_moving & ~revealed).sum())
        if m.any():
            sel.append((t, m))
    rows = []
    for t, m in sel:
        X, _ = backproject(depths[t], scene.K, m)
        Xw = apply_T(inv_T(cams[t]), X)
        rows.append(np.hstack([np.full((len(Xw), 1), t, np.float32), Xw.astype(np.float32)]))
    q = np.vstack(rows)
    info["total_before_cap"] = int(len(q))
    if len(q) > max_queries:
        q = q[np.random.default_rng(seed).choice(len(q), max_queries, replace=False)]
    info["total"] = int(len(q))
    return q, info
