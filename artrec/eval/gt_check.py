"""M2 tiêu chí: mesh GT ở trạng thái q_t khớp điểm depth của vật, trung vị khoảng cách < 1 cm."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..geometry.joints import part_transform
from ..geometry.sampling import sample_mesh_surface, nn_dist
from ..geometry.se3 import backproject, apply_T, inv_T
from ..meshio import read_mesh
from ..scene import Scene, GroundTruth, BASE, IGNORE


def gt_mesh_vs_depth(scene_root, frames: list[int] | None = None, n_samples: int = 50000, max_px: int = 20000,
                     seed: int = 0) -> dict:
    scene = Scene(scene_root)
    gt = GroundTruth(Path(scene_root) / "gt", allow=True)
    rng = np.random.default_rng(seed)
    meshes = {k: read_mesh(gt.part_mesh_path(k)) for k in gt.part_ids() if gt.part_mesh_path(k).exists()}
    samples = {k: sample_mesh_surface(V, F, n_samples, seed=seed + k)[0] for k, (V, F) in meshes.items()}
    frames = list(range(scene.n_frames)) if frames is None else frames
    per = []
    for t in frames:
        lab = gt.labels(t)
        X, uv = backproject(scene.depth(t), scene.K, (lab >= BASE) & (lab < IGNORE))
        if len(X) > max_px:
            k = rng.choice(len(X), max_px, replace=False)
            X, uv = X[k], uv[k]
        Xw = apply_T(inv_T(gt.cameras[t]), X)
        S = np.vstack([apply_T(part_transform(gt.joints, k, t, t_from=0), P) for k, P in samples.items()])
        d, _ = nn_dist(Xw, S)
        L = lab[uv[:, 1], uv[:, 0]]
        row = {"t": t, "median_m": float(np.median(d)), "p90_m": float(np.quantile(d, 0.9))}
        for k in samples:   # từng part với mesh của chính part đó
            m = L == k
            if m.any():
                Sk = apply_T(part_transform(gt.joints, k, t, t_from=0), samples[k])
                row[f"median_part{k}_m"] = float(np.median(nn_dist(Xw[m], Sk)[0]))
        per.append(row)
    med = float(np.median([r["median_m"] for r in per]))
    return {"frames": per, "median_over_frames_m": med, "pass": all(r["median_m"] < 0.01 for r in per)}


def fusion_consistency(scene_root, t_ref: int = 0, max_per_frame: int = 20000, seed: int = 0) -> dict:
    """Kiểm state fusion không cần mesh GT: gộp frame chẵn và frame lẻ riêng về q_ref, so hai đám mây theo từng nhãn.

    Nếu bù khớp đúng thì điểm của part động từ hai nửa video trùng nhau; đối chứng: không bù khớp.
    Dùng gt/ (camera, nhãn, khớp): đây là kiểm tra của evaluator, không phải pipeline.
    """
    from ..recon.state_fusion import fuse
    from ..scene import MotionState

    scene = Scene(scene_root)
    gt = GroundTruth(Path(scene_root) / "gt", allow=True)
    even = list(range(0, scene.n_frames, 2))
    odd = list(range(1, scene.n_frames, 2))
    res = {"t_ref": t_ref, "frames_even": len(even), "frames_odd": len(odd)}
    for name, motion in [("compensated", gt), ("no_compensation", MotionState(gt.cameras, {}, gt.labels_dir))]:
        a = fuse(scene, motion, t_ref, frames=even, voxel=None, max_per_frame=max_per_frame, seed=seed)
        b = fuse(scene, motion, t_ref, frames=odd, voxel=None, max_per_frame=max_per_frame, seed=seed)
        r = {}
        for k in np.unique(np.concatenate([a["label"], b["label"]])):
            A, B = a["xyz"][a["label"] == k], b["xyz"][b["label"] == k]
            if len(A) < 100 or len(B) < 100:
                continue
            dab = nn_dist(A, B)[0]
            dba = nn_dist(B, A)[0]
            d = np.concatenate([dab, dba])
            r[int(k)] = {"n_even": int(len(A)), "n_odd": int(len(B)), "median_mm": float(1000 * np.median(d)),
                         "p90_mm": float(1000 * np.quantile(d, 0.9))}
        res[name] = r
    return res
