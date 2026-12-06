"""E2E (M8): python run.py --scene <dir> --out <dir> [--config configs/default.yaml --config configs/colab.yaml]

Chạy hết các stage, KHÔNG đọc gt/: masks -> flow -> camera -> tracks -> motion -> fuse -> gen B -> align -> split -> merge.
Đánh giá (đọc gt/) là lệnh riêng: python -m artrec.cli evaluate / eval-motion.
--from <stage>: chạy tiếp từ stage đó (các stage trước đã có output).
"""
import argparse
import sys

from artrec.cli import main as cli, DEFAULT_CFG
from artrec.stage import load_config

STEPS = ["masks", "flow", "camera", "tracks", "motion", "fuse", "gen", "align", "split", "merge"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", action="append", default=None)
    ap.add_argument("--from", dest="start", default=STEPS[0], choices=STEPS)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    cfgs = a.config or [str(DEFAULT_CFG)]
    pc = load_config(cfgs)["pipeline"]
    base = ["--scene", a.scene, "--out", a.out]
    for c in cfgs:
        base += ["--config", c]
    extra = {
        "gen": ["--setup", pc["gen_setup"], "--seeds", str(a.seed)],
        "align": ["--setup", pc["gen_setup"], "--methods", pc["align_method"]],
        "split": ["--setup", pc["gen_setup"], "--seed", str(a.seed), "--align_method", pc["align_method"],
                  "--method", pc["split_method"]],
        "merge": ["--parts", pc["split_method"]],
    }
    for s in STEPS[STEPS.index(a.start):]:
        print(f"===== {s}", flush=True)
        cli([s] + base + extra.get(s, []))
    return 0


if __name__ == "__main__":
    sys.exit(main())
