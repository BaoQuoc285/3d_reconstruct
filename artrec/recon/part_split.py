"""M5. Tách mesh toàn vật thành part.

X-Part (đã đọc source Hunyuan3D-Part/XPart @e96be06): pipeline(mesh_path=..., aabb=[K,2,3]) nhận box do người dùng
đưa (min, max, cùng hệ với mesh input); tự chuẩn hóa mesh + box, trả trimesh.Scene đã đảo chuẩn hóa.
Box không chứa face nào bị bỏ (valid_parts_mask), part export lỗi bị bỏ qua -> không dựa vào thứ tự output:
gán mỗi part output về box bằng tỉ lệ vertex nằm trong box.
Baseline: nhãn vertex = nhãn điểm đo gần nhất (không dùng X-Part).
"""
from __future__ import annotations

import numpy as np

from ..geometry.sampling import nn_dist
from ..meshio import submesh


def pca_frame(X: np.ndarray) -> np.ndarray:
    """R (3x3, det +1): hàng là trục chính. Dùng để box ôm sát hơn khi vật xoay so với world."""
    c = X.mean(0)
    _, _, Vt = np.linalg.svd(X - c, full_matrices=False)
    R = Vt
    if np.linalg.det(R) < 0:
        R[2] *= -1
    return R


def boxes_from_points(X: np.ndarray, labels: np.ndarray, margin: float = 0.02, R: np.ndarray | None = None,
                      q_lo: float = 0.0, q_hi: float = 1.0) -> dict[int, np.ndarray]:
    """AABB [2,3] mỗi nhãn, trong hệ đã xoay bởi R (nếu có). Quantile để bỏ điểm lạc."""
    Y = X if R is None else X @ R.T
    out = {}
    for k in np.unique(labels):
        P = Y[labels == k]
        lo = np.quantile(P, q_lo, axis=0) - margin
        hi = np.quantile(P, q_hi, axis=0) + margin
        out[int(k)] = np.stack([lo, hi])
    return out


def label_vertices_nearest(V: np.ndarray, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    _, i = nn_dist(V, X)
    return labels[i]


def split_by_vertex_labels(V: np.ndarray, F: np.ndarray, vlab: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Nhãn face = đa số nhãn 3 vertex (hòa: nhãn vertex đầu)."""
    fl = vlab[F]
    flab = np.where(fl[:, 1] == fl[:, 2], fl[:, 1], fl[:, 0])
    return {int(k): submesh(V, F, flab == k) for k in np.unique(flab)}


def split_nearest(V: np.ndarray, F: np.ndarray, X: np.ndarray, labels: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    return split_by_vertex_labels(V, F, label_vertices_nearest(V, X, labels))


def aabb_iou(a: np.ndarray, b: np.ndarray) -> float:
    lo = np.maximum(a[0], b[0])
    hi = np.minimum(a[1], b[1])
    inter = np.prod(np.clip(hi - lo, 0, None))
    va, vb = np.prod(a[1] - a[0]), np.prod(b[1] - b[0])
    return float(inter / max(va + vb - inter, 1e-12))


def assign_parts_to_boxes(parts: list[tuple[np.ndarray, np.ndarray]], boxes: dict[int, np.ndarray],
                          min_frac: float = 0.3) -> tuple[dict[int, list[int]], list[dict]]:
    """Mỗi part output -> nhãn box có IoU (AABB part, box) lớn nhất, với điều kiện tỉ lệ vertex trong box >= min_frac.

    Chỉ dùng tỉ lệ vertex thì part nhỏ nằm trong box lớn của base sẽ hòa; IoU phân biệt được.
    Trả (nhãn -> chỉ số part, chi tiết).
    """
    assign: dict[int, list[int]] = {k: [] for k in boxes}
    detail = []
    for i, (V, _) in enumerate(parts):
        fr = {k: float(np.mean(np.all((V >= b[0]) & (V <= b[1]), axis=1))) for k, b in boxes.items()}
        pb = np.stack([V.min(0), V.max(0)])
        iou = {k: aabb_iou(pb, b) for k, b in boxes.items()}
        cand = {k: iou[k] for k in boxes if fr[k] >= min_frac}
        k = max(cand, key=cand.get) if cand else max(fr, key=fr.get)
        ok = bool(cand)
        detail.append({"part": i, "best_label": k, "frac_in_box": fr, "iou": iou, "assigned": ok})
        if ok:
            assign[k].append(i)
    return assign, detail
