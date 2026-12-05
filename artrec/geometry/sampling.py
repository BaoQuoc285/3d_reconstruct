"""Lấy mẫu điểm: FPS, voxel, bề mặt mesh, nearest neighbor."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def farthest_point_sampling(X: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Trả chỉ số n điểm theo FPS. O(N n), đủ cho N ~ 1e5, n ~ 2048."""
    N = len(X)
    if n >= N:
        return np.arange(N)
    rng = np.random.default_rng(seed)
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(N)
    d = np.linalg.norm(X - X[idx[0]], axis=1)
    for i in range(1, n):
        idx[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(X - X[idx[i]], axis=1))
    return idx


def voxel_downsample(X: np.ndarray, voxel: float) -> np.ndarray:
    """Chỉ số một điểm đại diện mỗi voxel."""
    if len(X) == 0:
        return np.zeros(0, dtype=np.int64)
    keys = np.floor(X / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return np.sort(idx)


def sample_mesh_surface(V: np.ndarray, F: np.ndarray, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Lấy mẫu đều theo diện tích. Trả (điểm (n,3), chỉ số face (n,))."""
    rng = np.random.default_rng(seed)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0:
        raise ValueError("mesh có diện tích 0")
    fi = rng.choice(len(F), size=n, p=area / area.sum())
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    P = (1 - r1)[:, None] * a[fi] + (r1 * (1 - r2))[:, None] * b[fi] + (r1 * r2)[:, None] * c[fi]
    return P, fi


def face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def nn_dist(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Với mỗi điểm A: khoảng cách và chỉ số điểm gần nhất trong B."""
    if len(B) == 0:
        return np.full(len(A), np.inf), np.full(len(A), -1)
    d, i = cKDTree(B).query(A, k=1)
    return d, i
