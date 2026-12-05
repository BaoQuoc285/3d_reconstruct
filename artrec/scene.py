"""Format thư mục scene/ và out/ (docs/DESIGN.md "Format file").

scene/ rgb/000000.png, depth/000000.npy (float32, mét, 0 = không hợp lệ), meta.json
       gt/   chỉ evaluator, adapter và stage `oracle` được đọc.
Nhãn part (labels/*.png, uint8): 0 nền, 1 base, 2..254 part chuyển động, 255 bỏ qua (tay, không rõ).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry.joints import Joint

BG, BASE, IGNORE = 0, 1, 255


def fid(i: int) -> str:
    return f"{i:06d}"


def save_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_labels(path: str | Path, lab: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(lab.astype(np.uint8)).save(path)


def load_labels(path: str | Path) -> np.ndarray:
    return np.array(Image.open(path))


def save_mask(path: str | Path, m: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((m > 0).astype(np.uint8) * 255).save(path)


def load_mask(path: str | Path) -> np.ndarray:
    return np.array(Image.open(path)) > 127


class Scene:
    """Đọc scene/. Không có quyền đọc gt/ (dùng GroundTruth riêng)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.meta = load_json(self.root / "meta.json")
        self.K = np.array(self.meta["K"], float).reshape(3, 3)
        self.W = int(self.meta["width"])
        self.H = int(self.meta["height"])
        self.n_frames = int(self.meta["n_frames"])
        self.prompt = self.meta.get("prompt", "object")

    def rgb(self, t: int) -> np.ndarray:
        return np.array(Image.open(self.root / "rgb" / f"{fid(t)}.png").convert("RGB"))

    def depth(self, t: int) -> np.ndarray:
        d = np.load(self.root / "depth" / f"{fid(t)}.npy").astype(np.float32)
        d[~np.isfinite(d)] = 0
        return d

    def depths(self) -> np.ndarray:
        return np.stack([self.depth(t) for t in range(self.n_frames)])


class SceneWriter:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "rgb").mkdir(parents=True, exist_ok=True)
        (self.root / "depth").mkdir(parents=True, exist_ok=True)

    def frame(self, t: int, rgb: np.ndarray, depth: np.ndarray) -> None:
        Image.fromarray(rgb.astype(np.uint8)).save(self.root / "rgb" / f"{fid(t)}.png")
        d = depth.astype(np.float32)
        d[~np.isfinite(d)] = 0
        np.save(self.root / "depth" / f"{fid(t)}.npy", d)

    def meta(self, K: np.ndarray, width: int, height: int, n_frames: int, fps: float, prompt: str, **extra) -> None:
        save_json(self.root / "meta.json", {"K": np.asarray(K).tolist(), "width": width, "height": height,
                                            "n_frames": n_frames, "fps": fps, "prompt": prompt, **extra})


# ---------------- trạng thái chuyển động (out/ hoặc gt/) ----------------

class MotionState:
    """camera.npy (T,4,4 world->camera), labels/*.png, joints.json. Dùng chung cho gt/ và out/."""

    def __init__(self, cameras: np.ndarray, joints: dict[int, Joint], labels_dir: Path | None):
        self.cameras = cameras
        self.joints = joints
        self.labels_dir = labels_dir

    def labels(self, t: int) -> np.ndarray:
        return load_labels(self.labels_dir / f"{fid(t)}.png")

    def part_ids(self) -> list[int]:
        return [BASE] + sorted(self.joints.keys())

    @staticmethod
    def load(root: str | Path) -> "MotionState":
        root = Path(root)
        cams = np.load(root / "camera.npy")
        jd = load_json(root / "joints.json") if (root / "joints.json").exists() else {"joints": []}
        joints = {int(j["child"]): Joint.from_dict(j) for j in jd["joints"]}
        lab = root / "labels"
        return MotionState(cams, joints, lab if lab.exists() else None)

    def save(self, root: str | Path, extra: dict | None = None) -> None:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        np.save(root / "camera.npy", self.cameras)
        save_json(root / "joints.json", {"joints": [j.to_dict() for j in self.joints.values()], **(extra or {})})


class GroundTruth(MotionState):
    """gt/ = MotionState + parts/<label>.ply (mesh mỗi part ở trạng thái frame 0, hệ world) + meta.json."""

    def __init__(self, root: str | Path, *, allow: bool):
        if not allow:
            raise PermissionError("Pipeline không được đọc gt/. Chỉ evaluator, adapter và --oracle.")
        root = Path(root)
        st = MotionState.load(root)
        super().__init__(st.cameras, st.joints, st.labels_dir)
        self.root = root
        self.meta = load_json(root / "meta.json") if (root / "meta.json").exists() else {}

    def part_mesh_path(self, label: int) -> Path:
        return self.root / "parts" / f"{label}.ply"

    def has_meshes(self) -> bool:
        return (self.root / "parts").exists() and any((self.root / "parts").glob("*.ply"))
