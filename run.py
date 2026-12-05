"""E2E (M8): python run.py --scene <dir> --out <dir> [--config configs/default.yaml --config configs/colab.yaml]

Chạy hết các stage, KHÔNG đọc gt/: masks -> flow -> camera -> tracks -> motion -> fuse -> gen B -> align -> split -> merge.
Đánh giá (đọc gt/) là lệnh riêng: python -m artrec.cli evaluate / eval-motion.
--from <stage>: chạy tiếp từ stage đó (các stage trước đã có output).
"""
import argparse
import sys

from artrec.cli import main as cli

STEPS = ["masks", "flow", "camera", "tracks", "motion", "fuse", "gen", "align", "split", "merge"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", action="append", default=None)
    ap.add_argument("--from", dest="start", default=STEPS[0], choices=STEPS)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no_tapip3d", action="store_true", help="bỏ TAPIP3D, dùng track nối từ flow")
    a = ap.parse_args()
    base = ["--scene", a.scene, "--out", a.out]
    for c in a.config or []:
        base += ["--config", c]
    extra = {
        "gen": ["--setup", "B", "--seeds", str(a.seed)],
        "align": ["--setup", "B", "--methods", "icp_vis"],
        "split": ["--setup", "B", "--seed", str(a.seed), "--align_method", "icp_vis"],
    }
    for s in STEPS[STEPS.index(a.start):]:
        if s == "tracks" and a.no_tapip3d:
            continue
        print(f"===== {s}", flush=True)
        cli([s] + base + extra.get(s, []))
    return 0


if __name__ == "__main__":
    sys.exit(main())
