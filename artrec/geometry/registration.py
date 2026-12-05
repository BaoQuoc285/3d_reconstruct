"""ICP (có scale), ICP nhiều khởi tạo quay, RANSAC SE(3) từ tương ứng 3D."""
from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import cKDTree

from .se3 import kabsch, sim3_T, apply_T


def icp(src: np.ndarray, dst: np.ndarray, T0: np.ndarray | None = None, with_scale: bool = True,
        iters: int = 50, trim: float = 0.9, max_dist: float | None = None, tol: float = 1e-7,
        src_mask_fn=None, reverse: bool = False) -> tuple[np.ndarray, float]:
    """Căn src -> dst. Trả (T 4x4 sim3, sai số trimmed trung bình).

    trim: giữ tỉ lệ cặp gần nhất (robust với phần không chồng lấn).
    reverse=False: mỗi điểm src tìm điểm gần nhất trong dst.
    reverse=True: mỗi điểm dst tìm điểm gần nhất trong src đã biến đổi. Dùng khi dst là điểm đo một phía
    và src là mesh đầy đủ (tránh kéo mặt sau của mesh về mặt trước).
    src_mask_fn(T) -> mask: chỉ dùng điểm src được chọn (vd. visibility); bật reverse.
    """
    T = np.eye(4) if T0 is None else T0.copy()
    tree_dst = cKDTree(dst)
    prev = np.inf
    err = np.inf
    for _ in range(iters):
        S = apply_T(T, src)
        if src_mask_fn is not None or reverse:
            m = src_mask_fn(T) if src_mask_fn is not None else np.ones(len(src), bool)
            if m.sum() < 10:
                break
            tree_s = cKDTree(S[m])
            d, j = tree_s.query(dst)
            P_src = src[m][j]
            P_dst = dst
        else:
            d, j = tree_dst.query(S)
            P_src = src
            P_dst = dst[j]
        keep = d <= np.quantile(d, trim) if trim < 1 else np.ones(len(d), bool)
        if max_dist is not None:
            keep &= d < max_dist
        if keep.sum() < 3:
            break
        err = float(np.mean(d[keep]))
        s, R, t = kabsch(P_src[keep], P_dst[keep], with_scale=with_scale)
        T = sim3_T(s, R, t)
        if abs(prev - err) < tol:
            break
        prev = err
    return T, err


def rotations_24() -> list[np.ndarray]:
    """24 phép quay giữ trục (hoán vị có dấu, det = +1)."""
    Rs = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                R[i, j] = s
            if np.linalg.det(R) > 0:
                Rs.append(R)
    return Rs


def icp_multistart(src: np.ndarray, dst: np.ndarray, with_scale: bool = True, n_extra: int = 0, seed: int = 0,
                   iters: int = 40, trim: float = 0.8, reverse: bool = False) -> tuple[np.ndarray, float, list[float]]:
    """Khởi tạo: căn tâm, scale theo đường chéo bbox, 24 quay trục (+ n_extra quay ngẫu nhiên). Chọn sai số nhỏ nhất."""
    cs, cd = src.mean(0), dst.mean(0)
    ds = np.linalg.norm(np.ptp(src, 0))
    dd = np.linalg.norm(np.ptp(dst, 0))
    s0 = dd / max(ds, 1e-12) if with_scale else 1.0
    Rs = rotations_24()
    if n_extra:
        from scipy.spatial.transform import Rotation

        Rs += list(Rotation.random(n_extra, random_state=seed).as_matrix())
    best, best_err, errs = None, np.inf, []
    for R in Rs:
        T0 = sim3_T(s0, R, cd - s0 * R @ cs)
        T, e = icp(src, dst, T0, with_scale=with_scale, iters=iters, trim=trim, reverse=reverse)
        errs.append(e)
        if e < best_err:
            best, best_err = T, e
    return best, best_err, errs


def ransac_se3(P: np.ndarray, Q: np.ndarray, thresh: float, iters: int = 1000, seed: int = 0,
               min_inliers: int = 3) -> tuple[np.ndarray | None, np.ndarray]:
    """Tìm T: Q ~ T P bằng RANSAC 3 điểm + Kabsch, tinh chỉnh trên inlier. Trả (T, mask inlier)."""
    N = len(P)
    if N < 3:
        return None, np.zeros(N, bool)
    rng = np.random.default_rng(seed)
    best = np.zeros(N, bool)
    for _ in range(iters):
        idx = rng.choice(N, 3, replace=False)
        a, b, c = P[idx]
        if np.linalg.norm(np.cross(b - a, c - a)) < 1e-8:
            continue
        _, R, t = kabsch(P[idx], Q[idx])
        r = np.linalg.norm(P @ R.T + t - Q, axis=1)
        inl = r < thresh
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < max(min_inliers, 3):
        return None, best
    for _ in range(3):
        _, R, t = kabsch(P[best], Q[best])
        r = np.linalg.norm(P @ R.T + t - Q, axis=1)
        new = r < thresh
        if new.sum() < 3:
            break
        best = new
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T, best
