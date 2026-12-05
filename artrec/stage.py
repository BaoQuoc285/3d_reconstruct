"""Quy ước chung cho mỗi stage: đọc file vào, ghi file ra, lưu config + seed cạnh output."""
from __future__ import annotations

import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

META_NAME = "run_meta.json"


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | list | None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Một file hoặc list file YAML, ghép sâu theo thứ tự (file sau ghi đè)."""
    cfg: dict[str, Any] = {}
    paths = [] if path is None else (path if isinstance(path, (list, tuple)) else [path])
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch chỉ có trên Colab
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _git_rev(path: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def write_run_meta(out_dir: str | Path, stage: str, config: dict[str, Any], seed: int,
                   inputs: dict[str, str] | None = None) -> Path:
    """Ghi config, seed, input, môi trường vào out_dir/run_meta.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "stage": stage,
        "seed": seed,
        "config": config,
        "inputs": inputs or {},
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "code_rev": _git_rev(Path(__file__).resolve().parent.parent),
    }
    p = out_dir / META_NAME
    p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return p
