"""M6 / A6-A7. Lọc free space + va chạm, TSDF từng part, merge bề mặt đo với bề mặt sinh.

- Free space: bỏ face có vertex vi phạm A6.
- Va chạm: điểm của part động nằm trong thể tích base ở một q_t quan sát được. Kiểm "trong" bằng dấu
  (x - s) . n với s là điểm gần nhất trên mesh, n pháp tuyến ngoài (xấp xỉ, cần mesh kín, hướng nhất quán).
- TSDF: hệ canonical = trạng thái frame t_ref (world). Camera của part k ở frame t: C_t A_k(q_t - q_ref).
  Chỉ cập nhật voxel chiếu vào pixel có nhãn k.
- Merge: giữ bề mặt đo (TSDF); bề mặt sinh chỉ giữ face cách bề mặt đo > gen_min_dist và qua A6.
"""
from __future__ import annotations

import numpy as np

from ..geometry.joints import part_transform
from ..geometry.sampling import sample_mesh_surface, face_normals, nn_dist
from ..geometry.se3 import apply_T, project, sample_nearest
from ..geometry.visibility import free_space_violation
from ..meshio import submesh, concat_meshes
from ..scene import IGNORE


def remove_faces_with_bad_vertices(V, F, bad_v: np.ndarray):
    keep = ~bad_v[F].any(1)
    return submesh(V, F, keep), int((~keep).sum())


def filter_free_space(V, F, label, motion, depths, K, t_ref, tau, min_filter_px=0):
    bad = free_space_violation(V, label, motion, depths, K, t_ref, tau=tau, min_filter_px=min_filter_px)
    (V2, F2), nrem = remove_faces_with_bad_vertices(V, F, bad)
    return (V2, F2), {"violating_vertices": int(bad.sum()), "n_vertices": int(len(V)), "removed_faces": nrem}


def oriented_normals(V, F) -> np.ndarray:
    """Pháp tuyến face, lật toàn bộ nếu thể tích có dấu âm (mesh quay vào trong)."""
    n = face_normals(V, F)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0
    return -n if vol < 0 else n


def inside_mesh(X: np.ndarray, V: np.ndarray, F: np.ndarray, tol: float = 0.005, n_samples: int = 50000, seed: int = 0) -> np.ndarray:
    """X nằm trong mesh sâu hơn tol (xấp xỉ bằng pháp tuyến của điểm mẫu gần nhất)."""
    S, fi = sample_mesh_surface(V, F, n_samples, seed=seed)
    N = oriented_normals(V, F)[fi]
    d, j = nn_dist(X, S)
    sd = np.einsum("ij,ij->i", X - S[j], N[j])
    return sd < -tol


def collision_rate(moving: tuple, label: int, base: tuple, motion, t_ref: int, tol: float = 0.005,
                   n_samples: int = 5000) -> dict:
    """Tỉ lệ điểm part động nằm trong base, trung bình và max theo frame (base đứng yên trong world)."""
    P, _ = sample_mesh_surface(*moving, n_samples)
    rates = []
    for t in range(len(motion.cameras)):
        Pt = apply_T(part_transform(motion.joints, label, t, t_from=t_ref), P)
        rates.append(float(inside_mesh(Pt, *base, tol=tol).mean()))
    return {"mean": float(np.mean(rates)), "max": float(np.max(rates)), "per_frame": rates}


def remove_base_swept(base: tuple, moving: tuple, label: int, motion, t_ref: int, tol: float = 0.005,
                      keep_mask: np.ndarray | None = None) -> tuple[tuple, int]:
    """Bỏ vertex base (sinh) nằm trong part động ở một q_t nào đó (vd. base sinh lấp kín hộc ngăn kéo)."""
    Vb, Fb = base
    bad = np.zeros(len(Vb), bool)
    for t in range(len(motion.cameras)):
        A = part_transform(motion.joints, label, t, t_from=t_ref)
        Vm = apply_T(A, moving[0])
        bad |= inside_mesh(Vb, Vm, moving[1], tol=tol)
    if keep_mask is not None:
        bad &= ~keep_mask
    return remove_faces_with_bad_vertices(Vb, Fb, bad)


def tsdf_part(scene, motion, label: int, t_ref: int, bounds: np.ndarray, voxel: float = 0.005, trunc: float | None = None,
              frames: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """TSDF ở hệ canonical của part. Trả mesh (V,F) bằng marching cubes (skimage)."""
    from skimage.measure import marching_cubes

    trunc = trunc or 4 * voxel
    lo, hi = bounds
    dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    gi = np.stack(np.meshgrid(*[np.arange(d) for d in dims], indexing="ij"), -1).reshape(-1, 3)
    P = lo + gi * voxel
    tsdf = np.ones(len(P), np.float32)
    w = np.zeros(len(P), np.float32)
    frames = range(scene.n_frames) if frames is None else frames
    for t in frames:
        A = part_transform(motion.joints, label, t, t_from=t_ref)
        Xc = apply_T(motion.cameras[t] @ A, P)
        uv, z = project(Xc, scene.K)
        D, inside = sample_nearest(scene.depth(t), uv)
        L, _ = sample_nearest(motion.labels(t), uv)
        ok = inside & (D > 0) & (z > 0) & (L == label)
        sdf = D - z
        ok &= sdf > -trunc
        val = np.clip(sdf / trunc, -1, 1)
        tsdf[ok] = (tsdf[ok] * w[ok] + val[ok]) / (w[ok] + 1)
        w[ok] += 1
    vol = tsdf.reshape(dims)
    obs = (w > 0).reshape(dims)
    if not obs.any() or vol[obs].min() > 0 or vol[obs].max() < 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    Vg, Fg, _, _ = marching_cubes(np.where(obs, vol, 1.0), level=0.0, mask=obs)
    return lo + Vg * voxel, Fg.astype(np.int64)


def merge_measured_generated(measured: tuple, generated: tuple, gen_min_dist: float = 0.01) -> tuple[tuple, dict]:
    Vm, Fm = measured
    Vg, Fg = generated
    if len(Fm) == 0:
        return generated, {"kept_generated_faces": int(len(Fg)), "measured_faces": 0}
    S, _ = sample_mesh_surface(Vm, Fm, 50000)
    d, _ = nn_dist(Vg, S)
    far = d > gen_min_dist
    keep = far[Fg].all(1)
    Vk, Fk = submesh(Vg, Fg, keep)
    return concat_meshes([measured, (Vk, Fk)]), {"kept_generated_faces": int(keep.sum()), "generated_faces": int(len(Fg)),
                                                  "measured_faces": int(len(Fm))}
