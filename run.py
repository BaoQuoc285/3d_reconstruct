"""E2E (M8): python run.py --scene <dir> --out <dir> [--config configs/default.yaml --config configs/colab.yaml]

Chạy hết các stage, KHÔNG đọc gt/: preprocess (masks + flow) -> camera -> tracks -> motion -> fuse -> gen -> align -> split -> merge.
Preprocess tách riêng: chạy một lần rồi dùng lại bằng --preprocess <thư mục> và --from camera. Dataset khai báo mask tay
(preprocess.hand) bằng cách ghép thêm configs/datasets/<dataset>.yaml.
Đánh giá (đọc gt/) là lệnh riêng: python -m artrec.cli evaluate / eval-motion.
--from <stage>: chạy tiếp từ stage đó (các stage trước đã có output).
"""
import argparse
import sys

from artrec.cli import main as cli, DEFAULT_CFG
from artrec.stage import load_config

STEPS = ["preprocess", "camera", "tracks", "motion", "fuse", "gen", "align", "split", "merge"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", action="append", default=None)
    ap.add_argument("--from", dest="start", default=STEPS[0], choices=STEPS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--preprocess", help="thư mục tiền xử lý có sẵn (mặc định <out>/preprocess)")
    a = ap.parse_args()
    cfgs = a.config or [str(DEFAULT_CFG)]
    pc = load_config(cfgs)["pipeline"]
    base = ["--scene", a.scene, "--out", a.out] + (["--preprocess", a.preprocess] if a.preprocess else [])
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
