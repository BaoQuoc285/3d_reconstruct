"""Điều khiển Colab từ máy local bằng google-colab-cli (`colab`).

Lệnh:
  python scripts/colab/driver.py up                       # tạo session (mặc định 'paper', A100) nếu chưa có
  python scripts/colab/driver.py push                     # đóng gói repo -> upload -> giải nén /content/code
  python scripts/colab/driver.py job scripts/colab/smoke.py [-- args...]
                                                          # chạy nền trên VM, poll log tới khi xong
  python scripts/colab/driver.py fetch /content/out/x.tgz outputs/x.tgz [--extract]
  python scripts/colab/driver.py stop
  python scripts/colab/driver.py smoke [--keep]           # M0: up + push + job smoke + fetch + stop

Job chạy bằng `python <script>` (hoặc `bash` nếu .sh) với cwd=/content/code, PYTHONPATH=/content/code.
Log: /content/logs/<name>.log, mã thoát: /content/logs/<name>.done.
Không truyền token qua đây; token do người dùng tự đặt lên VM (docs/COLAB.md).
"""
from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REMOTE_CODE = "/content/code"
REMOTE_TGZ = "/content/code.tgz"
VALID_GPU = {"T4", "L4", "G4", "H100", "A100"}
PACK_EXCLUDE_DIRS = {".git", "data", "outputs", "__pycache__", ".pytest_cache", "scene", "scenes", "third_party"}
TEXT_EXT = {".py", ".sh", ".yaml", ".yml", ".md", ".toml", ".lock", ".json", ".txt"}
TRANSIENT = ("Connection was lost", "ConnectionError", "timed out", "503", "502", "Connection reset",
             "Service Unavailable", "Bad Gateway")

COLAB = shutil.which("colab")


def _run(args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([COLAB, *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def colab(args: list[str], tries: int = 5, timeout: float = 900, check: bool = True) -> str:
    """Gọi colab CLI, thử lại khi lỗi kết nối tạm thời."""
    delay = 5
    for i in range(1, tries + 1):
        try:
            p = _run(args, timeout=timeout)
            out = (p.stdout or "") + (p.stderr or "")
            ok = p.returncode == 0
        except subprocess.TimeoutExpired:
            out, ok = "timeout", False
        if ok:
            return out
        transient = out == "timeout" or any(t in out for t in TRANSIENT)
        if not transient or i == tries:
            if check:
                raise RuntimeError(f"colab {' '.join(args[:3])} thất bại:\n{out[-3000:]}")
            return out
        print(f"  [lỗi tạm thời lần {i}/{tries}: {out.strip().splitlines()[-1][:100] if out.strip() else ''}] thử lại sau {delay}s",
              flush=True)
        time.sleep(delay)
        delay = min(delay * 2, 60)
    return ""


def rexec_py(session: str, code: str, timeout: float = 120) -> str:
    """Chạy một đoạn Python ngắn trong kernel VM, trả về output."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        path = f.name
    try:
        out = colab(["exec", "-s", session, "-f", path, "--timeout", str(timeout)], timeout=timeout + 60)
    finally:
        Path(path).unlink(missing_ok=True)
    if "Traceback (most recent call last)" in out:
        raise RuntimeError(f"Lỗi khi exec trên VM:\n{out[-3000:]}")
    return out


def session_exists(session: str) -> bool:
    out = colab(["status", "-s", session], check=False)
    return "not found" not in out.lower() and "no active" not in out.lower()


def up(session: str, gpu: str) -> None:
    if gpu not in VALID_GPU:
        sys.exit(f"--gpu {gpu} không hợp lệ (giá trị lạ bị chuyển thành A100). Hợp lệ: {sorted(VALID_GPU)}")
    if gpu == "H100":
        sys.exit("H100 cần người dùng đồng ý trước (CLAUDE.md). A100 đã được người dùng chọn (2026-12-06).")
    if not session_exists(session):
        print(f"Tạo session '{session}' GPU {gpu} ...", flush=True)
        colab(["new", "-s", session, "--gpu", gpu], tries=5, timeout=900)
    print(colab(["status", "-s", session]).strip(), flush=True)
    for i in range(8):
        try:
            if "runtime-ok" in rexec_py(session, "print('runtime-ok')", timeout=60):
                return
        except RuntimeError as e:
            print(f"  runtime chưa sẵn sàng ({i + 1}/8): {str(e).splitlines()[-1][:100]}", flush=True)
            time.sleep(10)
    sys.exit("Runtime không phản hồi. Kiểm tra: colab sessions")


def pack(dst: Path) -> Path:
    def filt(ti: tarfile.TarInfo):
        parts = Path(ti.name).parts
        if any(p in PACK_EXCLUDE_DIRS for p in parts) or ti.name.endswith((".pyc", ".tgz")):
            return None
        return ti

    def add(tf, path: Path):
        arc = path.relative_to(ROOT).as_posix()
        if any(part in PACK_EXCLUDE_DIRS for part in Path(arc).parts) or arc.endswith((".pyc", ".tgz")):
            return
        if path.is_dir():
            tf.addfile(tf.gettarinfo(str(path), arcname=arc))
            for c in sorted(path.iterdir()):
                add(tf, c)
        elif path.suffix in TEXT_EXT:
            data = path.read_bytes().replace(b"\r\n", b"\n")   # VM Linux: CRLF lam hong script .sh
            ti = tf.gettarinfo(str(path), arcname=arc)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        else:
            tf.add(str(path), arcname=arc, recursive=False)

    with tarfile.open(dst, "w:gz") as tf:
        for item in sorted(ROOT.iterdir()):
            add(tf, item)
    return dst


def push(session: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        tgz = pack(Path(td) / "code.tgz")
        print(f"Upload code ({tgz.stat().st_size / 1e3:.1f} kB) ...", flush=True)
        colab(["upload", "-s", session, str(tgz), REMOTE_TGZ])
    unpack = (ROOT / "scripts/colab/unpack.py").read_text(encoding="utf-8")
    print(rexec_py(session, unpack).strip(), flush=True)


def job(session: str, script: str, args: list[str], poll: float = 20, name: str | None = None) -> int:
    """Chạy script nền trên VM rồi poll log. Trả về mã thoát."""
    name = name or Path(script).stem
    rel = Path(script).resolve().relative_to(ROOT).as_posix()
    launch = f"""
import os, subprocess, shlex
os.makedirs('/content/logs', exist_ok=True)
for p in ['/content/logs/{name}.done']:
    if os.path.exists(p): os.remove(p)
env = dict(os.environ, PYTHONPATH='{REMOTE_CODE}', PYTHONUNBUFFERED='1')
interp = 'bash' if '{rel}'.endswith('.sh') else 'python'
cmd = ' '.join([interp, shlex.quote('{rel}')] + [shlex.quote(a) for a in {args!r}])
full = f"({{cmd}}) > /content/logs/{name}.log 2>&1; echo $? > /content/logs/{name}.done"
subprocess.Popen(['bash', '-c', full], cwd='{REMOTE_CODE}', env=env, start_new_session=True)
print('launched', {name!r})
"""
    print(rexec_py(session, launch).strip(), flush=True)
    seen = 0
    while True:
        time.sleep(poll)
        out = rexec_py(session, f"""
import os
lines = open('/content/logs/{name}.log', encoding='utf-8', errors='replace').read().splitlines() if os.path.exists('/content/logs/{name}.log') else []
for l in lines[{seen}:]: print(l)
print('__N__', len(lines))
d = '/content/logs/{name}.done'
if os.path.exists(d): print('__DONE__', open(d).read().strip())
""", timeout=120)
        rc = None
        for line in out.splitlines():
            if line.startswith("__N__"):
                seen = int(line.split()[1])
            elif line.startswith("__DONE__"):
                rc = int(line.split()[1])
            else:
                print(line, flush=True)
        if rc is not None:
            print(f"job {name}: exit {rc}", flush=True)
            return rc


def fetch(session: str, remote: str, local: str, extract: bool = False) -> Path:
    dst = Path(local)
    dst.parent.mkdir(parents=True, exist_ok=True)
    colab(["download", "-s", session, remote, str(dst)])
    print(f"Đã tải {remote} -> {dst} ({dst.stat().st_size / 1e3:.1f} kB)", flush=True)
    if extract:
        with tarfile.open(dst) as tf:
            tf.extractall(dst.parent, filter="data")
        print(f"Giải nén vào {dst.parent}", flush=True)
    return dst


def stop(session: str) -> None:
    print(colab(["stop", "-s", session], check=False).strip(), flush=True)
    print(colab(["sessions"], check=False).strip(), flush=True)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # console Windows mặc định cp1252
        stream.reconfigure(encoding="utf-8", errors="replace")
    if COLAB is None:
        sys.exit("Không tìm thấy lệnh 'colab'. Cài: uv tool install google-colab-cli")
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="paper")
    ap.add_argument("--gpu", default="A100")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("up")
    sub.add_parser("push")
    j = sub.add_parser("job")
    j.add_argument("script")
    j.add_argument("args", nargs=argparse.REMAINDER)
    f = sub.add_parser("fetch")
    f.add_argument("remote")
    f.add_argument("local")
    f.add_argument("--extract", action="store_true")
    sub.add_parser("stop")
    sm = sub.add_parser("smoke")
    sm.add_argument("--keep", action="store_true")
    a = ap.parse_args()

    if a.cmd == "up":
        up(a.session, a.gpu)
    elif a.cmd == "push":
        push(a.session)
    elif a.cmd == "job":
        args = a.args[1:] if a.args[:1] == ["--"] else a.args
        return job(a.session, a.script, args)
    elif a.cmd == "fetch":
        fetch(a.session, a.remote, a.local, a.extract)
    elif a.cmd == "stop":
        stop(a.session)
    elif a.cmd == "smoke":
        rc = 1
        try:
            up(a.session, a.gpu)
            push(a.session)
            rc = job(a.session, str(ROOT / "scripts/colab/smoke.py"), [])
            if rc == 0:
                fetch(a.session, "/content/out/m0.tgz", str(ROOT / "outputs/m0.tgz"), extract=True)
        finally:
            if not a.keep:
                stop(a.session)
        return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
