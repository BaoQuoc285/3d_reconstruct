"""B2. Track 3D, nhóm part bằng sequential RANSAC + Kabsch, gộp nhóm cùng screw, khởi tạo khớp.

Track: (T,N,3) world + vis (T,N). Nguồn: TAPIP3D (scripts/models/run_tapip3d.py) hoặc chuỗi flow (tracks_from_flow).
"""
from __future__ import annotations

import numpy as np

from ..geometry.joints import Joint, REVOLUTE, PRISMATIC, fit_revolute, fit_prismatic, joint_transform
from ..geometry.se3 import kabsch, apply_T, inv_T, backproject_pixels, sample_bilinear, sample_nearest, make_T


def tracks_from_flow(depths, flows, cameras, K, query_mask: np.ndarray, t0: int = 0, max_n: int = 3000,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nối flow từ frame t0 về sau. Trả (X (T,N,3) world, vis (T,N), uv (T,N,2))."""
    T = len(depths)
    v, u = np.nonzero(query_mask & (depths[t0] > 0))
    if len(u) > max_n:
        k = np.random.default_rng(seed).choice(len(u), max_n, replace=False)
        u, v = u[k], v[k]
    uv = np.zeros((T, len(u), 2))
    vis = np.zeros((T, len(u)), bool)
    uv[t0] = np.stack([u, v], -1)
    vis[t0] = True
    for t in range(t0, T - 1):
        fw, valid = flows[t]
        f, inside = sample_bilinear(fw, uv[t])
        val, _ = sample_nearest(valid.astype(np.uint8), uv[t])
        uv[t + 1] = uv[t] + f
        vis[t + 1] = vis[t] & inside & (val > 0)
    X = np.zeros((T, len(u), 3))
    for t in range(T):
        d, inside = sample_nearest(depths[t], uv[t])
        ok = vis[t] & inside & (d > 0)
        vis[t] = ok
        Xc = backproject_pixels(uv[t][ok], d[ok], K)
        X[t][ok] = apply_T(inv_T(cameras[t]), Xc)
    return X, vis, uv


def fit_group_motion(X: np.ndarray, vis: np.ndarray, idx: np.ndarray, ref: int) -> np.ndarray | None:
    """Kabsch từng frame cho nhóm idx: M_t sao cho X_t ~ M_t X_ref. Frame thiếu điểm: nan."""
    T = X.shape[0]
    M = np.full((T, 4, 4), np.nan)
    for t in range(T):
        m = vis[t, idx] & vis[ref, idx]
        if m.sum() < 3:
            continue
        _, R, tt = kabsch(X[ref, idx[m]], X[t, idx[m]])
        M[t] = make_T(R, tt)
    return M


def group_residuals(X: np.ndarray, vis: np.ndarray, M: np.ndarray, ref: int, min_frames: int = 1) -> np.ndarray:
    """Trung vị qua frame của |M_t X_ref - X_t| cho mọi track.

    inf nếu track (cùng giả thuyết M) được so trên ít hơn min_frames frame: track hoặc giả thuyết chỉ có
    vài frame đầu thì không phân biệt được part chuyển động chậm với base.
    """
    T, N, _ = X.shape
    res = np.full((T, N), np.nan)
    for t in range(T):
        if np.isnan(M[t]).any():
            continue
        m = vis[t] & vis[ref]
        res[t, m] = np.linalg.norm(apply_T(M[t], X[ref, m]) - X[t, m], axis=1)
    with np.errstate(all="ignore"):
        r = np.nanmedian(res, axis=0)
    cnt = (~np.isnan(res)).sum(0)
    r[np.isnan(r) | (cnt < min_frames)] = np.inf
    return r


def sequential_ransac(X: np.ndarray, vis: np.ndarray, thresh: float = 0.01, iters: int = 300, min_group: int = 30,
                      max_groups: int = 6, seed: int = 0, min_frames: int | None = None) -> list[dict]:
    """Tìm lần lượt nhóm track chuyển động cứng lớn nhất. Trả list {idx, M (T,4,4), ref}.

    Chỉ dùng track thấy ở ít nhất min_frames frame (mặc định max(3, T//2)); track ngắn để không gán nhãn.
    """
    rng = np.random.default_rng(seed)
    T, N, _ = X.shape
    min_frames = max(3, T // 2) if min_frames is None else min_frames
    ref = int(np.argmax(vis.sum(1)))
    remaining = np.nonzero(vis[ref] & (vis.sum(0) >= min(min_frames, T)))[0]
    groups = []
    while len(remaining) >= min_group and len(groups) < max_groups:
        best = np.zeros(0, int)
        for _ in range(iters):
            s = rng.choice(remaining, 3, replace=False)
            M = fit_group_motion(X, vis, s, ref)
            r = group_residuals(X[:, remaining], vis[:, remaining], M, ref, min_frames)
            inl = remaining[r < thresh]
            if len(inl) > len(best):
                best = inl
        if len(best) < min_group:
            break
        for _ in range(3):   # tinh chỉnh trên toàn bộ inlier
            M = fit_group_motion(X, vis, best, ref)
            r = group_residuals(X[:, remaining], vis[:, remaining], M, ref, min_frames)
            new = remaining[r < thresh]
            if len(new) < 3:
                break
            best = new
        groups.append({"idx": best, "M": fit_group_motion(X, vis, best, ref), "ref": ref})
        remaining = np.setdiff1d(remaining, best)
    return groups


def motion_magnitude(M: np.ndarray) -> float:
    ok = ~np.isnan(M).any((1, 2))
    return float(np.mean(np.abs(M[ok] - np.eye(4)).max((1, 2)))) if ok.any() else np.inf


def relative_to_base(M: np.ndarray, B: np.ndarray) -> list[np.ndarray]:
    """Chuyển động của nhóm so với base, biểu diễn trong world ở trạng thái ref: B_t^-1 M_t."""
    out = []
    for t in range(len(M)):
        if np.isnan(M[t]).any() or np.isnan(B[t]).any():
            out.append(None)
        else:
            out.append(inv_T(B[t]) @ M[t])
    return out


def init_joint(Mrel: list, child: int, T: int) -> tuple[dict[str, Joint], dict]:
    """Khởi tạo cả hai loại khớp từ chuyển động tương đối. q tương đối frame ref; frame thiếu: nội suy."""
    ok = [i for i, M in enumerate(Mrel) if M is not None]
    Ms = [Mrel[i] for i in ok]
    u_r, p_r, th = fit_revolute(Ms)
    u_p, d = fit_prismatic(Ms)
    th_full = np.interp(np.arange(T), ok, th)
    d_full = np.interp(np.arange(T), ok, d)

    def err(jt, u, p, qs):
        return float(np.mean([np.linalg.norm(joint_transform(jt, u, p, q)[:3] - M[:3]) for q, M in zip(qs, Ms)]))

    info = {"init_err_revolute": err(REVOLUTE, u_r, p_r, th), "init_err_prismatic": err(PRISMATIC, u_p, np.zeros(3), d)}
    return {REVOLUTE: Joint(REVOLUTE, u_r, p_r, th_full, child=child),
            PRISMATIC: Joint(PRISMATIC, u_p, np.zeros(3), d_full, child=child)}, info


def same_screw(a: Joint, b: Joint, ang_deg: float = 5.0, dist_m: float = 0.02, q_tol_rev_deg: float = 3.0,
               q_tol_pri_m: float = 0.01) -> bool:
    """Hai khớp (khởi tạo) mô tả cùng một screw: cùng loại, trục lệch < ang_deg, (xoay) hai trục cách < dist_m,
    chuỗi q (tương đối frame đầu, chỉnh dấu theo trục) lệch trung bình < ngưỡng."""
    from ..geometry.joints import axis_angle_error, line_distance

    if a.type != b.type:
        return False
    if np.rad2deg(axis_angle_error(a.axis, b.axis)) > ang_deg:
        return False
    if a.type == REVOLUTE and line_distance(a.pivot, a.axis, b.pivot, b.axis) > dist_m:
        return False
    s = 1.0 if a.axis @ b.axis >= 0 else -1.0
    dq = np.abs((a.q - a.q[0]) - s * (b.q - b.q[0])).mean()
    tol = np.deg2rad(q_tol_rev_deg) if a.type == REVOLUTE else q_tol_pri_m
    return bool(dq < tol)


def merge_same_screw(groups: list[dict], X: np.ndarray, vis: np.ndarray, thresh: float) -> list[dict]:
    """Gộp hai nhóm nếu một chuyển động cứng chung giải thích được cả hai (residual < thresh)."""
    merged = True
    while merged and len(groups) > 1:
        merged = False
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                idx = np.concatenate([groups[a]["idx"], groups[b]["idx"]])
                ref = groups[a]["ref"]
                M = fit_group_motion(X, vis, idx, ref)
                r = group_residuals(X[:, idx], vis[:, idx], M, ref)
                if np.median(r) < thresh and np.quantile(r, 0.9) < 2 * thresh:
                    groups[a] = {"idx": idx, "M": M, "ref": ref}
                    groups.pop(b)
                    merged = True
                    break
            if merged:
                break
    return groups
