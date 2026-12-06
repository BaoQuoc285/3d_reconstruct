"""A2. Chuẩn bị input cho model sinh mesh.

Chuẩn hóa giống Hunyuan3D-Omni inference.py (đã đọc source, @4d47c0c):
  normalize_mesh(mesh, scale=0.98): center = tâm bbox, x_n = (x - center) / L_max * 2 * 0.98
  với infer_point: dùng mọi vertex của file đưa vào, không lấy mẫu lại trong encoder.
Mình lấy FPS n điểm trước (mặc định 2048) rồi mới chuẩn hóa theo bbox của chính các điểm đó.
Ảnh: ImageProcessorV2 đọc RGBA, alpha = mask, crop theo mask, viền 0.15, nền trắng; không tự tách nền.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..geometry.sampling import farthest_point_sampling
from ..meshio import write_ply
from ..scene import save_json, BASE, IGNORE

OMNI_SCALE = 0.98


def omni_normalize(X: np.ndarray, scale: float = OMNI_SCALE) -> tuple[np.ndarray, dict]:
    lo, hi = X.min(0), X.max(0)
    c = (lo + hi) / 2
    L = float((hi - lo).max())
    Xn = (X - c) / L * 2 * scale
    return Xn, {"center": c.tolist(), "L_max": L, "scale": scale}


def omni_denormalize(Xn: np.ndarray, norm: dict) -> np.ndarray:
    return Xn * norm["L_max"] / (2 * norm["scale"]) + np.asarray(norm["center"])


def rgba_image(rgb: np.ndarray, labels: np.ndarray) -> np.ndarray:
    obj = (labels >= BASE) & (labels < IGNORE)
    return np.dstack([rgb, (obj * 255).astype(np.uint8)])


def write_gen_inputs(out_dir: str | Path, rgb: np.ndarray, labels: np.ndarray, cond_xyz: np.ndarray | None,
                     n_points: int = 2048, seed: int = 0) -> dict:
    """Ghi image.png (RGBA) và, nếu có điều kiện point cloud, cond_world.ply + cond_norm.ply + norm.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba_image(rgb, labels), "RGBA").save(out_dir / "image.png")
    info = {"image": "image.png"}
    if cond_xyz is not None:
        idx = farthest_point_sampling(cond_xyz, n_points, seed=seed)
        X = cond_xyz[idx]
        Xn, norm = omni_normalize(X)
        write_ply(out_dir / "cond_world.ply", X)
        write_ply(out_dir / "cond_norm.ply", Xn)
        save_json(out_dir / "norm.json", norm)
        info.update({"cond_norm": "cond_norm.ply", "norm": norm, "n_points": int(len(X))})
    save_json(out_dir / "inputs.json", info)
    return info


def select_t_ref(motion, mode: str | int) -> int:
    """'first' | 'last' | 'min_q' | 'max_q' | số frame. min/max theo khớp đầu tiên (q tương đối frame 0)."""
    if isinstance(mode, int) or (isinstance(mode, str) and mode.isdigit()):
        return int(mode)
    T = len(motion.cameras)
    if mode == "first":
        return 0
    if mode == "last":
        return T - 1
    if not motion.joints:
        raise ValueError(f"không có khớp nào để chọn t_ref theo q (mode={mode})")
    j = next(iter(motion.joints.values()))
    q = np.abs(j.q - j.q[0])
    return int(np.argmin(q)) if mode == "min_q" else int(np.argmax(q))
