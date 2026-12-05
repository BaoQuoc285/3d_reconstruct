"""Evaluator. Được đọc gt/. Mọi số là mét / radian trong code; báo cáo đổi sang mm / độ."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..geometry.joints import axis_angle_error, line_distance, part_transform, REVOLUTE, PRISMATIC
from ..geometry.sampling import sample_mesh_surface, nn_dist
from ..geometry.se3 import apply_T, inv_T, rot_angle
from ..geometry.visibility import visible_mask, free_space_violation
from ..meshio import read_mesh
from ..scene import Scene, GroundTruth


def gt_surface_at_ref(gt: GroundTruth, t_ref: int, n_per_part: int = 20000, seed: int = 0) -> dict[int, np.ndarray]:
    """Mẫu bề mặt GT từng part ở trạng thái frame t_ref (mesh GT lưu ở trạng thái frame 0)."""
    out = {}
    for lbl in gt.part_ids():
        p = gt.part_mesh_path(lbl)
        if not p.exists():
            continue
        V, F = read_mesh(p)
        P, _ = sample_mesh_surface(V, F, n_per_part, seed=seed + lbl)
        out[lbl] = apply_T(part_transform(gt.joints, lbl, t_ref, t_from=0), P)
    return out


def chamfer_split(gt_pts: dict[int, np.ndarray], gt_vis: dict[int, np.ndarray], pred_pts: np.ndarray) -> dict:
    """GT->pred trên vùng thấy, GT->pred vùng không thấy, pred->GT toàn bộ (mm, mean và median)."""
    G = np.vstack(list(gt_pts.values()))
    Vm = np.concatenate([gt_vis[k] for k in gt_pts])
    d_g, _ = nn_dist(G, pred_pts)
    d_p, _ = nn_dist(pred_pts, G)

    def st(x):
        return {"mean_mm": float(1000 * x.mean()), "median_mm": float(1000 * np.median(x)), "n": int(len(x))} if len(x) else None

    return {"gt_to_pred_visible": st(d_g[Vm]), "gt_to_pred_invisible": st(d_g[~Vm]), "pred_to_gt_all": st(d_p),
            "visible_fraction": float(Vm.mean())}


def chamfer_per_part(gt_pts: dict[int, np.ndarray], pred_parts: dict[int, np.ndarray]) -> dict:
    res = {}
    for k, G in gt_pts.items():
        P = pred_parts.get(k)
        if P is None or len(P) == 0:
            res[k] = None
            continue
        a, _ = nn_dist(G, P)
        b, _ = nn_dist(P, G)
        res[k] = {"gt_to_pred_mean_mm": float(1000 * a.mean()), "pred_to_gt_mean_mm": float(1000 * b.mean()),
                  "chamfer_mm": float(500 * (a.mean() + b.mean()))}
    return res


def gt_visibility(scene: Scene, gt: GroundTruth, gt_pts: dict[int, np.ndarray], t_ref: int, tol: float) -> dict[int, np.ndarray]:
    depths = scene.depths()
    return {k: visible_mask(P, k, gt, depths, gt.labels, scene.K, t_ref, tol=tol) for k, P in gt_pts.items()}


def eval_meshes(scene_root, pred_meshes: dict[int, tuple[np.ndarray, np.ndarray]], t_ref: int, cfg: dict,
                world_align: np.ndarray | None = None, n_samples: int = 100000) -> dict:
    """pred_meshes: nhãn -> (V,F) ở trạng thái frame t_ref, hệ world của pipeline.

    world_align: ma trận đổi world pipeline -> world GT (M7: C_gt[0]^-1 C_est[0]). Oracle: None.
    """
    scene = Scene(scene_root)
    gt = GroundTruth(Path(scene_root) / "gt", allow=True)
    gt_pts = gt_surface_at_ref(gt, t_ref, n_samples)
    vis = gt_visibility(scene, gt, gt_pts, t_ref, cfg.get("visible_depth_tol", 0.02))
    pred_parts = {}
    for k, (V, F) in pred_meshes.items():
        if world_align is not None:
            V = apply_T(world_align, V)
        pred_parts[k] = sample_mesh_surface(V, F, n_samples, seed=k)[0] if len(F) else V
    allp = np.vstack(list(pred_parts.values()))
    res = {"chamfer": chamfer_split(gt_pts, vis, allp), "per_part": chamfer_per_part(gt_pts, pred_parts)}
    # vi phạm free space: tỉ lệ vertex sinh ra bị A6 loại (dùng camera + khớp GT)
    depths = scene.depths()
    nv, nb = 0, 0
    for k, (V, F) in pred_meshes.items():
        if world_align is not None:
            V = apply_T(world_align, V)
        bad = free_space_violation(V, k, gt, depths, scene.K, t_ref, tau=cfg.get("tau", 0.02),
                                   min_filter_px=cfg.get("min_filter_px", 0))
        nv += len(V)
        nb += int(bad.sum())
    res["free_space_violation_rate"] = nb / max(nv, 1)
    return res


def joint_errors(pred, gt_joint, world_align: np.ndarray | None = None) -> dict:
    """Lỗi trục (độ), pivot (m, khoảng cách hai đường thẳng; prismatic: không tính), loại khớp, q (trung bình |.|).

    q so sánh tương đối frame 0, chỉnh dấu theo hướng trục.
    """
    u, p = pred.axis.copy(), pred.pivot.copy()
    if world_align is not None:
        u = world_align[:3, :3] @ u
        p = apply_T(world_align, p[None])[0]
    res = {"type_pred": pred.type, "type_gt": gt_joint.type, "type_correct": pred.type == gt_joint.type,
           "axis_err_deg": float(np.rad2deg(axis_angle_error(u, gt_joint.axis)))}
    if gt_joint.type == REVOLUTE and pred.type == REVOLUTE:
        res["pivot_err_m"] = line_distance(p, u, gt_joint.pivot, gt_joint.axis)
    sign = 1.0 if u @ gt_joint.axis >= 0 else -1.0
    qp = sign * (pred.q - pred.q[0])
    qg = gt_joint.q - gt_joint.q[0]
    n = min(len(qp), len(qg))
    err = np.abs(qp[:n] - qg[:n])
    res["q_err_mean"] = float(err.mean())
    res["q_err_unit"] = "deg" if gt_joint.type == REVOLUTE else "m"
    if gt_joint.type == REVOLUTE:
        res["q_err_mean"] = float(np.rad2deg(res["q_err_mean"]))
    return res


def camera_errors(C_pred: np.ndarray, C_gt: np.ndarray) -> dict:
    """Căn world bằng frame 0: so C_pred[t] C_pred[0]^-1 với C_gt[t] C_gt[0]^-1 (pose tương đối, có metric)."""
    rel_p = np.einsum("tij,jk->tik", C_pred, inv_T(C_pred[0]))
    rel_g = np.einsum("tij,jk->tik", C_gt, inv_T(C_gt[0]))
    dR = np.einsum("tij,tkj->tik", rel_p[:, :3, :3], rel_g[:, :3, :3])
    rot = np.rad2deg(rot_angle(dR))
    # vị trí tâm camera trong world (frame 0 làm gốc)
    cp = np.array([-(R.T @ t) for R, t in zip(rel_p[:, :3, :3], rel_p[:, :3, 3])])
    cg = np.array([-(R.T @ t) for R, t in zip(rel_g[:, :3, :3], rel_g[:, :3, 3])])
    tr = np.linalg.norm(cp - cg, axis=1)
    return {"rot_err_deg_mean": float(rot.mean()), "rot_err_deg_max": float(rot.max()),
            "trans_err_m_mean": float(tr.mean()), "trans_err_m_max": float(tr.max())}


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """mIoU trên các frame có hợp khác rỗng. pred, gt (T,H,W) bool."""
    inter = (pred & gt).sum((1, 2))
    union = (pred | gt).sum((1, 2))
    ok = union > 0
    return float((inter[ok] / union[ok]).mean()) if ok.any() else float("nan")
