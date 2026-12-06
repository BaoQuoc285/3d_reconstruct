"""M1 trên VM: lấy 2 sample iTACO synthetic (docs/DATA.md). CHƯA CHẠY.

Bước 1 (--list): liệt kê file nhỏ trong dataset HF (split, meta json), tải meta json, in ứng viên ngăn kéo (slider).
Bước 2 (--extract PATTERN ...): stream 5 phần origin_data, chỉ giải nén các pattern (một lần truyền ~47.6 GB),
        rồi nén phần đã lấy vào /content/data/itaco_sim_samples.tgz để colab download về.
Token: đọc từ /root/.cache/huggingface/token (người dùng tự đặt). Không in token.
"""
import argparse
import json
import os
import subprocess
import sys

REPO = "3dlg-hcvc/video2articulation"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/sim_data"
DATA = "/content/data/itaco_sim"


def token():
    p = os.path.expanduser("~/.cache/huggingface/token")
    if not os.path.exists(p):
        sys.exit("thiếu token HF ở ~/.cache/huggingface/token (người dùng tự upload)")
    return open(p).read().strip()


def do_list():
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(REPO, repo_type="dataset", token=token())
    print("số file trong repo:", len(files))
    small = [f for f in files if not f.endswith((".tar.gz",)) and ".part" not in f]
    for f in small:
        print("  ", f)
    metas = [f for f in files if f.endswith("meta.json")]
    os.makedirs(DATA, exist_ok=True)
    cands = []
    for m in metas:
        p = hf_hub_download(REPO, m, repo_type="dataset", token=token(), local_dir=DATA)
        meta = json.load(open(p))
        for cat, objs in meta.items():
            for oid, d in objs.items():
                for it in d.get("interaction_list", []):
                    if it.get("type") == "slider":
                        cands.append((cat, oid, it["id"]))
    print("ứng viên prismatic (slider):", len(cands))
    for c in cands[:50]:
        print("  ", c)
    json.dump({"metas": metas, "prismatic_candidates": cands}, open(f"{DATA}/list.json", "w"), indent=1)


def do_extract(patterns, excludes):
    os.makedirs(DATA, exist_ok=True)
    tok = token()
    parts = " ".join(f'"{BASE}/origin_data.tar.gz.part0000{i}"' for i in range(5))
    pats = " ".join(f"'{p}'" for p in patterns)
    excl = " ".join(f"--exclude='{e}'" for e in excludes)   # đặt trước pattern (GNU tar)
    # token qua biến môi trường của subprocess, không xuất hiện trong lệnh in ra
    cmd = (f'set -o pipefail; for u in {parts}; do curl -sfL -H "Authorization: Bearer $HF_TOKEN" "$u" || exit 1; done '
           f"| tar -xz -C {DATA} --wildcards {excl} {pats}")
    print("$ (stream 5 phần) | tar -xz --wildcards", excl, pats, flush=True)
    subprocess.run(["bash", "-c", cmd], check=True, env=dict(os.environ, HF_TOKEN=tok))
    subprocess.run(["bash", "-c", f"cd {DATA} && find . -maxdepth 6 -type d | head -50"], check=True)
    subprocess.run(["tar", "czf", "/content/data/itaco_sim_samples.tgz", "-C", DATA, "."], check=True)
    print("đã nén /content/data/itaco_sim_samples.tgz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--extract", nargs="*")
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    if a.list:
        do_list()
    if a.extract:
        do_extract(a.extract, a.exclude)
