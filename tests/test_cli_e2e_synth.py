"""Kiểm đường ống CLI trên scene giả lập, không chạy model:
- oracle: oracle -> fuse -> gen --prepare_only (+ mesh giả ở vị trí output model) -> align -> eval-recon -> split nearest
  -> merge -> evaluate
- M7: mask/flow tính từ GT ghi vào motion_work -> camera -> motion -> eval-motion (track nối từ flow).
"""
import json

import numpy as np
import pytest

from artrec.cli import main as cli
from artrec.geometry.joints import part_transform, REVOLUTE
from artrec.geometry.se3 import apply_T
from artrec.meshio import read_mesh, write_ply, subdivide, concat_meshes
from artrec.recon.gen_input import omni_normalize
from artrec.scene import GroundTruth, Scene, load_json
from artrec.synth import make_scene

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_m7_synth import make_motion_inputs   # noqa: E402
from artrec.synth import write_tracks_npz   # noqa: E402

FAST = {"eval": {"n_samples": 20000}, "seeds": [7]}


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return make_scene(tmp_path_factory.mktemp("cli") / "scene", kind=REVOLUTE, T=8, H=96, W=128)


def _cfg(tmp_path, extra):
    import yaml
    from artrec.stage import load_config
    from artrec.cli import DEFAULT_CFG
    sim = DEFAULT_CFG.parent / "datasets" / "itaco_sim.yaml"      # dataset khai báo mask tay (none)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(load_config([DEFAULT_CFG, sim], extra)))
    return str(p)


def test_oracle_recon_pipeline(tmp_path, scene):
    out = tmp_path / "out"
    cfg = _cfg(tmp_path, FAST | {"fusion": {"voxel": 0.004, "max_per_frame": 20000, "erode_px": 1},
                                 "free_space": {"tau": 0.02, "min_filter_px": 1}, "merge": {"voxel": 0.006}})
    base = ["--scene", str(scene), "--out", str(out), "--config", cfg]
    cli(["oracle"] + base)
    cli(["fuse"] + base)
    cli(["gen"] + base + ["--setup", "B", "--prepare_only"])
    # 'output Omni': mesh GT trong hệ chuẩn hóa của chính input (đúng phép chuẩn hóa đã lưu)
    gt = GroundTruth(scene / "gt", allow=True)
    t_ref = load_json(out / "fusion" / "fusion.json")["t_ref"]
    norm = load_json(out / "gen" / "B" / "inputs" / "norm.json")
    V, F = concat_meshes([subdivide(*read_mesh(gt.part_mesh_path(k)), 3) for k in gt.part_ids()])
    Vn = (V - np.array(norm["center"])) / norm["L_max"] * 2 * norm["scale"]
    write_ply(out / "gen" / "B" / "seed_7" / "mesh.ply", Vn, F)
    cli(["align"] + base + ["--setup", "B", "--methods", "denorm", "icp"])
    cli(["eval-recon"] + base + ["--setup", "B"])
    m = load_json(out / "align" / "B" / "metrics.json")
    r = m["runs"]["seed_7/icp"]
    assert r["chamfer"]["gt_to_pred_visible"]["mean_mm"] < 8 and r["scale_center"]["scale_err_x_Lmax_m"] < 0.02, r
    cli(["split"] + base + ["--setup", "B", "--seed", "7", "--align_method", "icp", "--method", "nearest"])
    cli(["merge"] + base + ["--parts", "nearest"])
    mj = load_json(out / "mesh" / "merge.json")
    assert max(mj["fk_max_err_m"].values()) < 1e-5
    cli(["evaluate"] + base)
    ev = load_json(out / "mesh" / "metrics.json")
    assert ev["motion_source"] == "oracle" and set(ev["per_part"]) == {"1", "2"}


def test_motion_pipeline(tmp_path, scene):
    out = tmp_path / "out"
    pre, work = out / "preprocess", out / "motion_work"
    make_motion_inputs(scene, pre)
    cfg = _cfg(tmp_path, {"motion": {"ransac_thresh_m": 0.01, "ransac_iters": 300, "group_iters": 100, "min_group": 20,
                                     "n_outer": 2, "factor_graph": {"n_flow_per_pair_label": 150, "max_nfev": 30}}})
    base = ["--scene", str(scene), "--out", str(out), "--config", cfg]
    cli(["camera"] + base)
    # thay TAPIP3D bằng track nối từ flow GT (test); stage `tracks` thật cần GPU + TAPIP3D
    from artrec.motion.estimate import load_inputs
    from artrec.stage import load_config as lc
    sc = Scene(scene)
    obj, hand, flows = load_inputs(sc, pre, lc([cfg])["motion"])
    write_tracks_npz(work / "tracks.npz", sc.depths(), flows, np.load(work / "camera_init.npy"), sc.K,
                     obj[0] & ~hand[0] & (sc.depth(0) > 0), 1500, 0)
    cli(["motion"] + base)
    cli(["eval-motion"] + base)
    r = load_json(out / "motion_metrics.json")
    j = r["joints"]["2"]
    assert j["type_correct"] and j["axis_err_deg"] < 3 and j["pivot_err_m"] < 0.02, r
    # M7.6: dựng lại bằng kết quả tự ước lượng (không đọc gt/ ở các stage này)
    cfg2 = _cfg(tmp_path, FAST | {"fusion": {"voxel": 0.004, "max_per_frame": 20000, "erode_px": 1}})
    base2 = ["--scene", str(scene), "--out", str(out), "--config", cfg2]
    cli(["fuse"] + base2)
    fused = load_json(out / "fusion" / "fusion.json")
    assert fused["per_label"].get("2", 0) > 100
