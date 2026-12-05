"""B2 (camera) và B1 (residual flow).

Camera: RANSAC SE(3) trên tương ứng 3D của nền (flow + depth), ngoài mask vật và tay. World := camera frame 0.
Residual: X = D_t(x) K^-1 x~, f_ego = pi(K T_{t->t'} X) - x, r = f_obs - f_ego, s = r^T Sigma^-1 r.
"""
from __future__ import annotations

import numpy as np

from ..geometry.registration import ransac_se3
from ..geometry.se3 import backproject, backproject_pixels, project, apply_T, sample_bilinear, sample_nearest, inv_T


def flow_correspondences(D0: np.ndarray, D1: np.ndarray, flow: np.ndarray, valid: np.ndarray, mask: np.ndarray,
                         K: np.ndarray, max_n: int | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Điểm 3D tương ứng frame t, t+1 từ flow. Trả (X0, X1, uv0)."""
    X0, uv = backproject(D0, K, mask & valid)
    if max_n and len(X0) > max_n:
        k = np.random.default_rng(seed).choice(len(X0), max_n, replace=False)
        X0, uv = X0[k], uv[k]
    uv1 = uv + flow[uv[:, 1], uv[:, 0]]
    d1, inside = sample_nearest(D1, uv1)
    ok = inside & (d1 > 0)
    X1 = backproject_pixels(uv1[ok], d1[ok], K)
    return X0[ok], X1, uv[ok]


def estimate_cameras(depths, flows, static_masks, K: np.ndarray, thresh: float = 0.02, iters: int = 1000,
                     max_n: int = 20000, seed: int = 0) -> tuple[np.ndarray, list[dict]]:
    """depths: list (T) ; flows: list (T-1) các (fw, valid); static_masks: list (T) bool (nền, không vật, không tay).

    Trả C (T,4,4) world->camera với C_0 = I, và thống kê từng cặp.
    """
    T = len(depths)
    C = [np.eye(4)]
    stats = []
    for t in range(T - 1):
        fw, valid = flows[t]
        X0, X1, _ = flow_correspondences(depths[t], depths[t + 1], fw, valid, static_masks[t], K, max_n, seed + t)
        Tr, inl = ransac_se3(X0, X1, thresh, iters=iters, seed=seed + t)
        if Tr is None:
            Tr = np.eye(4)
            stats.append({"t": t, "n": int(len(X0)), "inliers": 0, "failed": True})
        else:
            stats.append({"t": t, "n": int(len(X0)), "inliers": int(inl.sum()), "failed": False})
        C.append(Tr @ C[-1])
    return np.stack(C), stats


def residual_flow(D0: np.ndarray, flow: np.ndarray, K: np.ndarray, T_rel: np.ndarray, sigma_px: float = 1.0
                  ) -> tuple[np.ndarray, np.ndarray]:
    """T_rel = C_{t'} C_t^-1. Trả (r (H,W,2), s (H,W) = |r|^2/sigma^2). Pixel không có depth: s = 0."""
    H, W = D0.shape
    X, uv = backproject(D0, K)
    uv2, _ = project(apply_T(T_rel, X), K)
    f_ego = np.zeros((H, W, 2), np.float32)
    f_ego[uv[:, 1], uv[:, 0]] = uv2 - uv
    r = flow - f_ego
    s = (r ** 2).sum(-1) / sigma_px ** 2
    s[D0 <= 0] = 0
    return r, s


def moving_map(s: np.ndarray, obj_mask: np.ndarray, valid: np.ndarray, chi2_thresh: float = 9.21) -> np.ndarray:
    """s > ngưỡng chi2 (2 bậc tự do, 99%: 9.21) trong mask vật và flow hợp lệ."""
    return (s > chi2_thresh) & obj_mask & valid
