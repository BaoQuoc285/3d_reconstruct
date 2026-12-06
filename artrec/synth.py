"""Scene giả lập nhỏ để test trên CPU: vật gồm các hộp, 1 khớp (xoay hoặc trượt), camera di chuyển.

Render bằng ray casting giải tích (depth, nhãn, màu). Ghi đúng format scene/ + gt/.
Không dùng cho kết quả thực nghiệm, chỉ để kiểm công thức.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry.joints import Joint, REVOLUTE, PRISMATIC
from .geometry.se3 import inv_T, make_T, apply_T, backproject_pixels, sample_bilinear, sample_nearest
from .meshio import write_ply, concat_meshes
from .scene import SceneWriter, MotionState, save_json, save_labels, fid, BG, BASE


@dataclass
class Box:
    center: np.ndarray   # hệ world ở trạng thái q = q_0
    half: np.ndarray
    label: int
    color: tuple


def look_at(eye: np.ndarray, target: np.ndarray, up=np.array([0.0, -1.0, 0.0])) -> np.ndarray:
    """C (world -> camera OpenCV), z nhìn tới target. `up`: hướng lên của world (world ở đây có y xuống)."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-8:
        x = np.cross(np.array([1.0, 0, 0]), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])          # hàng = trục camera trong world
    return make_T(R, -R @ eye)


def box_mesh(b: Box) -> tuple[np.ndarray, np.ndarray]:
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    V = b.center + s * b.half
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]])
    return V, F


def make_object(kind: str) -> tuple[list[Box], Joint]:
    """Tủ 0.4 x 0.4 x 0.3 m. revolute: cửa bản lề dọc trục y ở mép trái. prismatic: ngăn kéo trượt theo -z."""
    base = [
        Box(np.array([0.0, 0.0, 0.0]), np.array([0.2, 0.2, 0.15]), BASE, (180, 140, 90)),
    ]
    if kind == REVOLUTE:
        door = Box(np.array([0.0, 0.0, -0.16]), np.array([0.19, 0.19, 0.01]), 2, (60, 120, 200))
        j = Joint(REVOLUTE, axis=np.array([0.0, 1.0, 0.0]), pivot=np.array([-0.19, 0.0, -0.16]), q=np.zeros(1), child=2,
                  name="joint_door")
        return base + [door], j
    if kind == PRISMATIC:
        drawer = Box(np.array([0.0, -0.05, -0.2]), np.array([0.15, 0.06, 0.05]), 2, (60, 200, 120))
        j = Joint(PRISMATIC, axis=np.array([0.0, 0.0, -1.0]), pivot=np.zeros(3), q=np.zeros(1), child=2,
                  name="joint_drawer")
        return base + [drawer], j
    raise ValueError(kind)


def _ray_box(o: np.ndarray, d: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """o (3,), d (N,3) hệ local của hộp. Trả (t_hit (N,) inf nếu trượt, trục mặt trúng (N,))."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1 = (-half - o) * inv
        t2 = (half - o) * inv
    tmin = np.minimum(t1, t2)
    tmax = np.maximum(t1, t2)
    tmin = np.nan_to_num(tmin, nan=-np.inf)
    tmax = np.nan_to_num(tmax, nan=np.inf)
    tn = tmin.max(1)
    tf = tmax.min(1)
    hit = (tn <= tf) & (tn > 1e-6)
    t = np.where(hit, tn, np.inf)
    return t, tmin.argmax(1)


def render(boxes: list[Box], part_T: dict[int, np.ndarray], C: np.ndarray, K: np.ndarray, H: int, W: int,
           background: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trả depth (H,W), labels (H,W) uint8, rgb (H,W,3) uint8."""
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u.ravel() + 0.0 - K[0, 2]) / K[0, 0], (v.ravel() + 0.0 - K[1, 2]) / K[1, 1], np.ones(H * W)], -1)
    depth = np.full(H * W, np.inf)
    lab = np.zeros(H * W, np.uint8)
    rgb = np.zeros((H * W, 3), np.uint8)
    Cinv = inv_T(C)
    all_boxes = list(boxes)
    if background:  # tường phía sau + sàn, nhãn nền, có vân để camera ước lượng được
        all_boxes += [Box(np.array([0.0, 0.0, 0.9]), np.array([2.0, 2.0, 0.02]), BG, (120, 120, 120)),
                      Box(np.array([0.0, 0.25, 0.0]), np.array([2.0, 0.02, 2.0]), BG, (90, 90, 90))]
    for b in all_boxes:
        P = part_T.get(b.label, np.eye(4)) if b.label != BG else np.eye(4)
        Pb = P @ make_T(np.eye(3), b.center)          # box local -> world
        M = inv_T(Pb) @ Cinv                          # camera -> box local
        o = M[:3, 3]
        dl = d @ M[:3, :3].T
        t, face = _ray_box(o, dl, b.half)
        closer = t < depth
        depth[closer] = t[closer]                     # d có z = 1 nên t = depth
        lab[closer] = b.label
        # màu: màu hộp nhân vân ô cờ theo tọa độ local để flow có texture
        hitp = o + dl[closer] * t[closer, None]
        chk = (np.floor(hitp * 25).sum(1) % 2).astype(float)
        shade = 0.75 + 0.25 * chk + 0.05 * face[closer]
        rgb[closer] = np.clip(np.array(b.color)[None] * shade[:, None], 0, 255).astype(np.uint8)
    depth[~np.isfinite(depth)] = 0
    return depth.reshape(H, W).astype(np.float32), lab.reshape(H, W), rgb.reshape(H, W, 3)


def make_scene(root: str | Path, kind: str = REVOLUTE, T: int = 10, H: int = 96, W: int = 128, q_max: float | None = None,
               camera_motion: bool = True, background: bool = True, seed: int = 0) -> Path:
    """Ghi scene/ + scene/gt/. Trả đường dẫn scene."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    boxes, joint = make_object(kind)
    if q_max is None:
        q_max = np.deg2rad(70) if kind == REVOLUTE else 0.15
    q = np.linspace(0.0, q_max, T)
    joint.q = q
    K = np.array([[W * 0.9, 0, W / 2 - 0.5], [0, W * 0.9, H / 2 - 0.5], [0, 0, 1.0]])
    cams = []
    for t in range(T):
        a = np.deg2rad(-25 + (20 * t / max(T - 1, 1) if camera_motion else 0))
        eye = np.array([0.9 * np.sin(a), -0.35, -0.9 * np.cos(a)]) + (rng.normal(0, 0.003, 3) if camera_motion else 0)
        cams.append(look_at(eye, np.array([0.0, 0.0, 0.0])))
    cams = np.stack(cams)
    sw = SceneWriter(root)
    gt = root / "gt"
    for t in range(T):
        part_T = {joint.child: joint.A(q[t] - q[0])}
        depth, lab, rgb = render(boxes, part_T, cams[t], K, H, W, background)
        sw.frame(t, rgb, depth)
        save_labels(gt / "labels" / f"{fid(t)}.png", lab)
    sw.meta(K, W, H, T, fps=10.0, prompt="cabinet", source="synthetic")
    MotionState(cams, {joint.child: joint}, None).save(gt, extra={"q_semantics": "absolute; mesh in parts/ at q[0]"})
    for lbl in sorted({b.label for b in boxes}):
        V, F = concat_meshes([box_mesh(b) for b in boxes if b.label == lbl])
        write_ply(gt / "parts" / f"{lbl}.ply", V, F)
    save_json(gt / "meta.json", {"source": "synthetic", "kind": kind, "mesh_state": "frame0"})
    return root


# ---- chỉ dùng trong test: thay output TAPIP3D bằng track nối từ flow (flow tính từ GT) ----
def tracks_from_motion_flow(depths, flows, cameras, K, query_mask: np.ndarray, t0: int = 0, max_n: int = 3000,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TEST ONLY. Nối flow từ frame t0 về sau. Trả (X (T,N,3) world, vis (T,N), uv (T,N,2))."""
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




def write_tracks_npz(path, depths, flows, cameras, K, query_mask, max_n: int, seed: int) -> None:
    """TEST ONLY: ghi tracks.npz đúng định dạng run_tapip3d.py (coords world, visibs, extrinsics)."""
    X, vis, _ = tracks_from_motion_flow(depths, flows, cameras, K, query_mask, t0=0, max_n=max_n, seed=seed)
    np.savez_compressed(path, coords=X, visibs=vis, extrinsics=cameras)
