"""SE(3), camera, projection. Quy ước: camera OpenCV (x phải, y xuống, z trước), C_t: world -> camera, mét."""
from __future__ import annotations

import numpy as np

# Đổi trục camera OpenGL (x phải, y lên, z sau) <-> OpenCV. Ma trận tự nghịch đảo.
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    """Nghịch đảo SE(3), hỗ trợ batch (...,4,4)."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Ti = np.zeros_like(T)
    Rt = np.swapaxes(R, -1, -2)
    Ti[..., :3, :3] = Rt
    Ti[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, t)
    Ti[..., 3, 3] = 1.0
    return Ti


def apply_T(T: np.ndarray, X: np.ndarray) -> np.ndarray:
    """X (N,3) -> T X."""
    return X @ T[:3, :3].T + T[:3, 3]


def skew(w: np.ndarray) -> np.ndarray:
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=float)


def axis_angle_to_R(u: np.ndarray, theta: float) -> np.ndarray:
    """Rodrigues. u không cần đơn vị (sẽ chuẩn hóa)."""
    u = np.asarray(u, float)
    n = np.linalg.norm(u)
    if n < 1e-12:
        return np.eye(3)
    u = u / n
    K = skew(u)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def rotvec_to_R(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    return axis_angle_to_R(w / th, th)


def R_to_rotvec(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()


def quat_to_R(q: np.ndarray, order: str) -> np.ndarray:
    """order: 'wxyz' hoặc 'xyzw'."""
    from scipy.spatial.transform import Rotation

    q = np.asarray(q, float)
    if order == "wxyz":
        q = np.concatenate([q[..., 1:], q[..., :1]], axis=-1)
    elif order != "xyzw":
        raise ValueError(order)
    return Rotation.from_quat(q).as_matrix()


def pose7_to_T(p: np.ndarray, order: str) -> np.ndarray:
    """[x y z q0 q1 q2 q3] -> 4x4, thứ tự quaternion theo `order`."""
    return make_T(quat_to_R(p[3:7], order), p[:3])


def rot_angle(R: np.ndarray) -> np.ndarray:
    """Góc quay (rad) của R, hỗ trợ batch."""
    c = (np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.arccos(np.clip(c, -1.0, 1.0))


# ---------------- camera ----------------

def pixel_grid(H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    v, u = np.mgrid[0:H, 0:W]
    return u.astype(np.float64), v.astype(np.float64)


def backproject(depth: np.ndarray, K: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """depth (H,W) mét -> điểm camera (N,3) và chỉ số pixel (N,2) [u,v]. Chỉ lấy depth > 0 (và mask)."""
    H, W = depth.shape
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid &= mask
    v, u = np.nonzero(valid)
    z = depth[v, u].astype(np.float64)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], -1), np.stack([u, v], -1)


def backproject_pixels(uv: np.ndarray, z: np.ndarray, K: np.ndarray) -> np.ndarray:
    """uv (N,2) float, z (N,) -> điểm camera (N,3)."""
    x = (uv[:, 0] - K[0, 2]) * z / K[0, 0]
    y = (uv[:, 1] - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], -1)


def project(X: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Điểm camera (N,3) -> pixel (N,2) float, z (N,). z <= 0 cho uv = nan."""
    z = X[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * X[:, 0] / z + K[0, 2]
        v = K[1, 1] * X[:, 1] / z + K[1, 2]
    uv = np.stack([u, v], -1)
    uv[z <= 1e-9] = np.nan
    return uv, z


def sample_nearest(img: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lấy giá trị pixel gần nhất. Trả (giá trị, inside). Ngoài ảnh: giá trị 0."""
    H, W = img.shape[:2]
    ui = np.round(uv[:, 0])
    vi = np.round(uv[:, 1])
    inside = np.isfinite(ui) & np.isfinite(vi) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    out = np.zeros((len(uv),) + img.shape[2:], dtype=img.dtype)
    out[inside] = img[vi[inside].astype(int), ui[inside].astype(int)]
    return out, inside


def sample_bilinear(img: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nội suy song tuyến. inside chỉ đúng khi cả 4 pixel lân cận nằm trong ảnh."""
    H, W = img.shape[:2]
    u, v = uv[:, 0], uv[:, 1]
    inside = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    u0 = np.floor(np.where(inside, u, 0)).astype(int).clip(0, W - 2)
    v0 = np.floor(np.where(inside, v, 0)).astype(int).clip(0, H - 2)
    a = (np.where(inside, u, 0) - u0)
    b = (np.where(inside, v, 0) - v0)
    if img.ndim == 3:
        a = a[:, None]
        b = b[:, None]
    f = img.astype(np.float64)
    out = (f[v0, u0] * (1 - a) * (1 - b) + f[v0, u0 + 1] * a * (1 - b)
           + f[v0 + 1, u0] * (1 - a) * b + f[v0 + 1, u0 + 1] * a * b)
    out[~inside] = 0
    return out, inside


def depth_normals(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pháp tuyến camera (H,W,3) từ depth bằng sai phân trung tâm. Pixel lỗi: 0."""
    H, W = depth.shape
    u, v = pixel_grid(H, W)
    X = np.stack([(u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1], depth], -1)
    dx = np.zeros_like(X)
    dy = np.zeros_like(X)
    dx[:, 1:-1] = X[:, 2:] - X[:, :-2]
    dy[1:-1] = X[2:] - X[:-2]
    n = np.cross(dx, dy)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = (nn[..., 0] > 1e-12) & (depth > 0)
    n = np.where(ok[..., None], n / np.maximum(nn, 1e-12), 0.0)
    # hướng về camera
    flip = (n * X).sum(-1) > 0
    n[flip] *= -1
    return n


def kabsch(P: np.ndarray, Q: np.ndarray, w: np.ndarray | None = None, with_scale: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    """Tìm s, R, t: Q ~ s R P + t (Umeyama). P, Q (N,3)."""
    if w is None:
        w = np.ones(len(P))
    w = w / w.sum()
    mp = (w[:, None] * P).sum(0)
    mq = (w[:, None] * Q).sum(0)
    Pc, Qc = P - mp, Q - mq
    S = (w[:, None] * Qc).T @ Pc
    U, D, Vt = np.linalg.svd(S)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    if with_scale:
        var_p = (w * (Pc ** 2).sum(1)).sum()
        s = float(np.trace(np.diag(D) @ E) / max(var_p, 1e-12))
    else:
        s = 1.0
    t = mq - s * R @ mp
    return s, R, t


def sim3_T(s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T
