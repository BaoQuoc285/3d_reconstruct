"""Đọc/ghi mesh và point cloud dạng PLY, OBJ (không phụ thuộc trimesh).

Model wrapper (chạy trong venv riêng, có trimesh) luôn xuất .ply để artrec đọc được.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def write_ply(path: str | Path, V: np.ndarray, F: np.ndarray | None = None, colors: np.ndarray | None = None,
              labels: np.ndarray | None = None) -> None:
    """PLY nhị phân little-endian. colors uint8 (N,3); labels int (N,) lưu thành property 'label'."""
    V = np.asarray(V, np.float32)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if labels is not None:
        fields += [("label", "<i4")]
    a = np.empty(len(V), dtype=fields)
    a["x"], a["y"], a["z"] = V[:, 0], V[:, 1], V[:, 2]
    if colors is not None:
        c = np.asarray(colors, np.uint8)
        a["red"], a["green"], a["blue"] = c[:, 0], c[:, 1], c[:, 2]
    if labels is not None:
        a["label"] = np.asarray(labels, np.int32)
    tname = {"<f4": "float", "u1": "uchar", "<i4": "int"}
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(V)}"]
    header += [f"property {tname[t]} {n}" for n, t in fields]
    if F is not None:
        header += [f"element face {len(F)}", "property list uchar int vertex_indices"]
    header.append("end_header")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(a.tobytes())
        if F is not None:
            F = np.asarray(F, np.int32)
            fa = np.empty(len(F), dtype=[("n", "u1"), ("i", "<i4", (3,))])
            fa["n"] = 3
            fa["i"] = F
            f.write(fa.tobytes())


def read_ply(path: str | Path) -> dict:
    """Trả dict: 'V' (N,3) float64, 'F' (M,3) hoặc None, và các property khác của vertex."""
    with open(path, "rb") as f:
        fmt = None
        elements: list[tuple[str, int, list]] = []
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element"):
                _, name, cnt = line.split()
                elements.append((name, int(cnt), []))
            elif line.startswith("property"):
                elements[-1][2].append(line.split()[1:])
            elif line == "end_header":
                break
        out: dict = {"F": None}
        if fmt == "ascii":
            rest = f.read().decode("ascii").split()
            pos = 0
            for name, cnt, props in elements:
                if name == "vertex":
                    k = len(props)
                    arr = np.array(rest[pos:pos + cnt * k], float).reshape(cnt, k)
                    pos += cnt * k
                    for j, p in enumerate(props):
                        out[p[-1]] = arr[:, j]
                elif name == "face":
                    faces = []
                    for _ in range(cnt):
                        n = int(rest[pos])
                        faces.append([int(x) for x in rest[pos + 1:pos + 1 + n]])
                        pos += 1 + n
                    out["F"] = _triangulate(faces)
                else:
                    pos += cnt * len(props)
        else:
            end = "<" if fmt == "binary_little_endian" else ">"
            for name, cnt, props in elements:
                if props and props[0][0] == "list":
                    # đọc từng face (thường là tam giác)
                    ct, it = _PLY_TYPES[props[0][1]], _PLY_TYPES[props[0][2]]
                    faces = []
                    for _ in range(cnt):
                        n = int(np.frombuffer(f.read(np.dtype(ct).itemsize), end + ct)[0])
                        faces.append(np.frombuffer(f.read(n * np.dtype(it).itemsize), end + it).tolist())
                    if name == "face":
                        out["F"] = _triangulate(faces)
                else:
                    dt = np.dtype([(p[1], end + _PLY_TYPES[p[0]]) for p in props])
                    arr = np.frombuffer(f.read(cnt * dt.itemsize), dt)
                    if name == "vertex":
                        for p in props:
                            out[p[1]] = arr[p[1]].astype(np.float64)
    out["V"] = np.stack([out["x"], out["y"], out["z"]], -1)
    return out


def _triangulate(faces: list) -> np.ndarray:
    tris = []
    for fc in faces:
        for k in range(1, len(fc) - 1):
            tris.append([fc[0], fc[k], fc[k + 1]])
    return np.array(tris, np.int64).reshape(-1, 3)


def write_obj(path: str | Path, V: np.ndarray, F: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="ascii") as f:
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in np.asarray(F) + 1:
            f.write(f"f {t[0]} {t[1]} {t[2]}\n")


def read_obj(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    V, F = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(V) + i for i in idx]
                for k in range(1, len(idx) - 1):
                    F.append([idx[0], idx[k], idx[k + 1]])
    return np.array(V, float).reshape(-1, 3), np.array(F, np.int64).reshape(-1, 3)


def read_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    p = str(path).lower()
    if p.endswith(".ply"):
        d = read_ply(path)
        F = d["F"] if d["F"] is not None else np.zeros((0, 3), np.int64)
        return d["V"], F
    if p.endswith(".obj"):
        return read_obj(path)
    raise ValueError(f"định dạng chưa hỗ trợ: {path} (model wrapper phải xuất .ply)")


def submesh(V: np.ndarray, F: np.ndarray, face_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Giữ các face được chọn, đánh lại chỉ số vertex."""
    Fk = F[face_mask]
    used = np.unique(Fk)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[Fk]


def subdivide(V: np.ndarray, F: np.ndarray, levels: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Chia mỗi tam giác thành 4 (điểm giữa cạnh), không gộp vertex trùng."""
    for _ in range(levels):
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        n = len(F)
        Vn = np.concatenate([a, b, c, ab, bc, ca])
        i = np.arange(n)
        A, B, C, AB, BC, CA = i, i + n, i + 2 * n, i + 3 * n, i + 4 * n, i + 5 * n
        F = np.concatenate([np.stack([A, AB, CA], 1), np.stack([AB, B, BC], 1), np.stack([CA, BC, C], 1),
                            np.stack([AB, BC, CA], 1)])
        V = Vn
    return V, F


def concat_meshes(meshes: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    Vs, Fs, off = [], [], 0
    for V, F in meshes:
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.vstack(Vs), np.vstack(Fs)
