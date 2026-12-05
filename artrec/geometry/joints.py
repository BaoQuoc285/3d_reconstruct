"""Mô hình khớp 1 bậc tự do (docs/DESIGN.md).

A_rev(q) = [R(u,q), (I - R(u,q)) p],  A_pri(q) = [I, q u].
Part i ở trạng thái q_t, điểm thế giới ở trạng thái q_ref: x_t = A_i(q_t - q_ref) x_ref.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .se3 import axis_angle_to_R, R_to_rotvec, inv_T

REVOLUTE = "revolute"
PRISMATIC = "prismatic"
STATIC = "static"


@dataclass
class Joint:
    type: str                 # revolute | prismatic | static
    axis: np.ndarray          # u (3,), đơn vị, hệ world
    pivot: np.ndarray         # p (3,), hệ world (prismatic: không dùng)
    q: np.ndarray             # (T,) trạng thái theo frame
    child: int                # nhãn part (>=2)
    parent: int = 1           # base
    name: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.axis = np.asarray(self.axis, float)
        n = np.linalg.norm(self.axis)
        if n > 0:
            self.axis = self.axis / n
        self.pivot = np.asarray(self.pivot, float)
        self.q = np.asarray(self.q, float)

    def A(self, dq: float) -> np.ndarray:
        return joint_transform(self.type, self.axis, self.pivot, dq)

    def to_dict(self) -> dict:
        d = {"name": self.name, "type": self.type, "axis": self.axis.tolist(), "pivot": self.pivot.tolist(),
             "q": self.q.tolist(), "child": int(self.child), "parent": int(self.parent)}
        if self.extra:
            d["extra"] = self.extra
        return d

    @staticmethod
    def from_dict(d: dict) -> "Joint":
        return Joint(type=d["type"], axis=np.array(d["axis"]), pivot=np.array(d["pivot"]), q=np.array(d["q"]),
                     child=int(d["child"]), parent=int(d.get("parent", 1)), name=d.get("name", ""),
                     extra=d.get("extra", {}))


def joint_transform(jtype: str, u: np.ndarray, p: np.ndarray, q: float) -> np.ndarray:
    T = np.eye(4)
    if jtype == REVOLUTE:
        R = axis_angle_to_R(u, q)
        T[:3, :3] = R
        T[:3, 3] = (np.eye(3) - R) @ p
    elif jtype == PRISMATIC:
        T[:3, 3] = q * np.asarray(u, float) / np.linalg.norm(u)
    elif jtype == STATIC:
        pass
    else:
        raise ValueError(jtype)
    return T


def part_transform(joints: dict[int, Joint], label: int, t: int, t_from: int | None = None, q_from: float | None = None) -> np.ndarray:
    """Phép biến đổi world của part `label` từ trạng thái nguồn tới trạng thái frame t.

    Nguồn: frame t_from, hoặc giá trị q_from. Base / nhãn không có khớp: identity.
    """
    j = joints.get(label)
    if j is None or j.type == STATIC:
        return np.eye(4)
    q0 = j.q[t_from] if t_from is not None else (q_from if q_from is not None else 0.0)
    return j.A(j.q[t] - q0)


def screw_from_transform(M: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Phân tích chuyển động cứng M thành screw: trục u, góc theta, điểm p trên trục (gần gốc nhất), tịnh tiến dọc trục d."""
    R = M[:3, :3]
    t = M[:3, 3]
    w = R_to_rotvec(R)
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        n = np.linalg.norm(t)
        u = t / n if n > 0 else np.array([0.0, 0.0, 1.0])
        return u, 0.0, np.zeros(3), float(n)
    u = w / th
    d = float(u @ t)
    t_perp = t - d * u
    # (I - R) p = t_perp, p ⟂ u
    A = np.vstack([np.eye(3) - R, u[None]])
    b = np.concatenate([t_perp, [0.0]])
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    return u, th, p, d


def fit_revolute(Ms: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ước lượng khớp xoay từ chuỗi chuyển động M_t (so với frame tham chiếu).

    Trả (u, p, theta_t). Dấu u cố định theo chuyển động có góc lớn nhất; theta_t có dấu.
    """
    rv = np.array([R_to_rotvec(M[:3, :3]) for M in Ms])
    k = int(np.argmax(np.linalg.norm(rv, axis=1)))
    if np.linalg.norm(rv[k]) < 1e-9:
        return np.array([0.0, 0.0, 1.0]), np.zeros(3), np.zeros(len(Ms))
    # trục: vector riêng chính của tổng rv rv^T (ổn định với nhiễu)
    _, _, Vt = np.linalg.svd(rv, full_matrices=False)
    u = Vt[0]
    if u @ rv[k] < 0:
        u = -u
    theta = rv @ u
    rows, rhs = [], []
    for M, th in zip(Ms, theta):
        if abs(th) < 1e-6:
            continue
        R = axis_angle_to_R(u, th)
        rows.append(np.eye(3) - R)
        rhs.append(M[:3, 3] - (u @ M[:3, 3]) * u)
    rows.append(u[None] * 1.0)
    rhs.append(np.zeros(1))
    p = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
    return u, p, theta


def fit_prismatic(Ms: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Ước lượng khớp trượt: u = hướng chính của các tịnh tiến, d_t = u . t_t."""
    ts = np.array([M[:3, 3] for M in Ms])
    k = int(np.argmax(np.linalg.norm(ts, axis=1)))
    if np.linalg.norm(ts[k]) < 1e-12:
        return np.array([0.0, 0.0, 1.0]), np.zeros(len(Ms))
    _, _, Vt = np.linalg.svd(ts, full_matrices=False)
    u = Vt[0]
    if u @ ts[k] < 0:
        u = -u
    return u, ts @ u


def relative_motions(poses: np.ndarray, ref: int = 0) -> list[np.ndarray]:
    """poses (T,4,4) part->world. Chuyển động world của part từ frame ref tới t: P_t P_ref^-1."""
    Pr = inv_T(poses[ref])
    return [P @ Pr for P in poses]


def axis_angle_error(u_pred: np.ndarray, u_gt: np.ndarray) -> float:
    """Góc giữa hai trục, không phân biệt dấu (rad)."""
    a = np.asarray(u_pred, float) / np.linalg.norm(u_pred)
    b = np.asarray(u_gt, float) / np.linalg.norm(u_gt)
    return float(np.arccos(np.clip(abs(a @ b), 0.0, 1.0)))


def line_distance(p1: np.ndarray, u1: np.ndarray, p2: np.ndarray, u2: np.ndarray) -> float:
    """Khoảng cách ngắn nhất giữa hai đường thẳng 3D."""
    u1 = u1 / np.linalg.norm(u1)
    u2 = u2 / np.linalg.norm(u2)
    n = np.cross(u1, u2)
    d = p2 - p1
    if np.linalg.norm(n) < 1e-8:  # song song
        return float(np.linalg.norm(d - (d @ u1) * u1))
    return float(abs(d @ n) / np.linalg.norm(n))
