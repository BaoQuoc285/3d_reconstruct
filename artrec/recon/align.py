"""A4. Căn mesh sinh về hệ mét của scene.

Ba cách (M4): 'denorm' chỉ đảo chuẩn hóa; 'icp' thêm ICP sim3; 'icp_vis' ICP chỉ ghép với phần mesh
nhìn thấy được từ camera (z-buffer). Mesh ảnh-only (Hunyuan3D-2.1) không có phép chuẩn hóa biết trước:
dùng 'multistart' (scale theo bbox + 24 quay trục + ICP) cho cả A và B để so công bằng (PLAN M3).
"""
from __future__ import annotations

import numpy as np

from ..geometry.registration import icp, icp_multistart
from ..geometry.sampling import sample_mesh_surface, nn_dist
from ..geometry.se3 import apply_T, kabsch
from ..geometry.visibility import zbuffer_visible
from .gen_input import omni_denormalize


def visible_from_cameras(P: np.ndarray, cameras: np.ndarray, K: np.ndarray, H: int, W: int, tol: float = 0.01) -> np.ndarray:
    vis = np.zeros(len(P), bool)
    for C in cameras:
        vis |= zbuffer_visible(P, C, K, H, W, tol=tol)
    return vis


def align_mesh(V: np.ndarray, F: np.ndarray, measured: np.ndarray, method: str, norm: dict | None = None,
               cameras: np.ndarray | None = None, K: np.ndarray | None = None, HW: tuple[int, int] | None = None,
               n_samples: int = 20000, trim: float = 0.8, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Trả (T sim3 4x4 áp lên V gốc, info). measured: điểm đo đã state-fusion (hệ world, trạng thái t_ref)."""
    S, _ = sample_mesh_surface(V, F, n_samples, seed=seed)
    info = {"method": method}
    if method in ("denorm", "icp", "icp_vis"):
        if norm is None:
            raise ValueError("cần norm.json để đảo chuẩn hóa")
        s = norm["L_max"] / (2 * norm["scale"])
        T0 = np.eye(4)
        T0[:3, :3] *= s
        T0[:3, 3] = np.asarray(norm["center"])
        assert np.allclose(apply_T(T0, V[:3]), omni_denormalize(V[:3], norm))
    elif method in ("multistart", "multistart_vis"):
        T0, e, _ = icp_multistart(S, measured, with_scale=True, trim=trim, seed=seed, reverse=True)
        info["multistart_err"] = e
    else:
        raise ValueError(method)
    T = T0
    if method in ("icp", "multistart"):
        T, e = icp(S, measured, T0, with_scale=True, trim=trim, iters=80, reverse=True)
        info["icp_err"] = e
    elif method in ("icp_vis", "multistart_vis"):
        if cameras is None:
            raise ValueError("icp_vis cần cameras")
        H, W = HW

        def mask_fn(Tc):
            return visible_from_cameras(apply_T(Tc, S), cameras, K, H, W)

        T, e = icp(S, measured, T0, with_scale=True, trim=trim, iters=60, src_mask_fn=mask_fn)
        info["icp_err"] = e
        info["visible_fraction"] = float(mask_fn(T).mean())
    d, _ = nn_dist(measured, apply_T(T, S))
    info["measured_to_mesh_median_m"] = float(np.median(d))
    info["scale"] = float(np.cbrt(np.linalg.det(T[:3, :3])))
    return T, info


def scale_center_error(pred_pts: np.ndarray, gt_pts: np.ndarray) -> dict:
    """M4: căn pred -> GT bằng sim3 ICP từ identity; sai scale |s-1| x kích thước lớn nhất GT, sai tâm bbox."""
    T, e = icp(pred_pts, gt_pts, None, with_scale=True, trim=0.9, iters=80)
    s = float(np.cbrt(np.linalg.det(T[:3, :3])))
    Lgt = float(np.ptp(gt_pts, 0).max())
    cp = (pred_pts.min(0) + pred_pts.max(0)) / 2
    cg = (gt_pts.min(0) + gt_pts.max(0)) / 2
    return {"scale_factor_to_gt": s, "scale_err_x_Lmax_m": abs(1 / s - 1) * Lgt, "center_err_m": float(np.linalg.norm(cp - cg)),
            "icp_residual_m": e, "gt_Lmax_m": Lgt}
