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
