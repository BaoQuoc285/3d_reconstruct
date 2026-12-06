"""Tiêu chí M1 trên sample iTACO thật (cần data/itaco_sim, không có thì bỏ qua).

data/ không được commit; tạo bằng scripts/colab/get_itaco_sim.py (xem reports/M1.md).
"""
from pathlib import Path

import pytest

from artrec.adapters import itaco_sim

ROOT = Path(__file__).resolve().parents[1] / "data" / "itaco_sim" / "partnet_mobility"
SAMPLES = [("Microwave/7265", "revolute"), ("StorageFurniture/45146", "prismatic")]


@pytest.mark.parametrize("sample,kind", SAMPLES)
def test_real_sample_reprojection(tmp_path, sample, kind):
    view = ROOT / sample / "joint_0_bg" / "view_0"
    if not view.exists():
        pytest.skip(f"chưa có dữ liệu: {view}")
    out = tmp_path / "scene"
    checks = itaco_sim.convert(view, out)
    assert checks["depth_dtype"] == "uint16" and checks["segment"]["minus1_px"] == 0
    assert checks["n_actor_pose"]["actor_6"] == checks["n_rgb"]
    r = itaco_sim.reprojection_check(out, n_pairs=12)
    assert r["n_pairs_pass_1cm"] >= 10, r     # tiêu chí PLAN M1
    from artrec.scene import GroundTruth
    assert next(iter(GroundTruth(out / "gt", allow=True).joints.values())).type == kind
