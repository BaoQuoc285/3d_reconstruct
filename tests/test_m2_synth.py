"""M2 trên scene giả lập: state fusion, free space, evaluator, kiểm mesh GT so với depth."""
import numpy as np
import pytest

from artrec.eval.gt_check import gt_mesh_vs_depth
from artrec.eval.metrics import eval_meshes, joint_errors, camera_errors
from artrec.geometry.joints import REVOLUTE, PRISMATIC, part_transform
from artrec.geometry.sampling import nn_dist, sample_mesh_surface
from artrec.geometry.se3 import apply_T
from artrec.geometry.visibility import free_space_violation
from artrec.meshio import read_mesh, subdivide
from artrec.recon.state_fusion import fuse
from artrec.scene import Scene, GroundTruth, MotionState
from artrec.synth import make_scene, Box, box_mesh


@pytest.fixture(scope="module", params=[REVOLUTE, PRISMATIC])
def scene(tmp_path_factory, request):
    return make_scene(tmp_path_factory.mktemp(request.param) / "scene", kind=request.param, T=8, H=72, W=96)


def test_gt_mesh_matches_depth(scene):
    r = gt_mesh_vs_depth(scene, n_samples=40000)
    assert r["pass"], r


def test_state_fusion_points_on_gt_surface(scene):
    sc = Scene(scene)
    gt = GroundTruth(scene / "gt", allow=True)
    t_ref = 5
    fz = fuse(sc, gt, t_ref, voxel=None)
    for k in gt.part_ids():
        V, F = read_mesh(gt.part_mesh_path(k))
        S = apply_T(part_transform(gt.joints, k, t_ref, t_from=0), sample_mesh_surface(V, F, 60000)[0])
        d, _ = nn_dist(fz["xyz"][fz["label"] == k], S)
        assert np.median(d) < 0.004, (k, np.median(d))


def test_free_space_gt_vs_inflated(scene):
    sc = Scene(scene)
    gt = GroundTruth(scene / "gt", allow=True)
    depths = sc.depths()
    V, F = read_mesh(gt.part_mesh_path(1))
    P = sample_mesh_surface(V, F, 5000)[0]
    # Định nghĩa DESIGN (pixel gần nhất) ở ảnh 96x72 báo nhầm nhiều trên mặt xiên (đo được ~24%),
    # nên test dùng lân cận 1 px. Mức sàn của định nghĩa gốc được ghi trong report.
    bad = free_space_violation(P, 1, gt, depths, sc.K, t_ref=0, tau=0.02, min_filter_px=1)
    assert bad.mean() < 0.01, bad.mean()
    # hộp phồng ra 5 cm: phải bị loại nhiều, với cả hai cách lấy depth
    big = box_mesh(Box(np.zeros(3), np.array([0.2, 0.2, 0.15]) + 0.05, 1, (0, 0, 0)))
    Pb = sample_mesh_surface(*big, 5000)[0]
    assert free_space_violation(Pb, 1, gt, depths, sc.K, t_ref=0, tau=0.02, min_filter_px=1).mean() > 0.2
    assert free_space_violation(Pb, 1, gt, depths, sc.K, t_ref=0, tau=0.02).mean() > 0.2


def test_evaluator_gt_as_prediction(scene):
    gt = GroundTruth(scene / "gt", allow=True)
    t_ref = 3
    pred = {}
    for k in gt.part_ids():
        V, F = subdivide(*read_mesh(gt.part_mesh_path(k)), levels=4)
        pred[k] = (apply_T(part_transform(gt.joints, k, t_ref, t_from=0), V), F)
    r = eval_meshes(scene, pred, t_ref, {"tau": 0.02, "visible_depth_tol": 0.02, "min_filter_px": 1}, n_samples=40000)
    c = r["chamfer"]
    assert c["gt_to_pred_visible"]["mean_mm"] < 3 and c["pred_to_gt_all"]["mean_mm"] < 3
    assert 0.05 < c["visible_fraction"] < 0.95       # mặt sau không thấy
    assert r["free_space_violation_rate"] < 0.01
    j = gt.joints[2]
    e = joint_errors(j, j)
    assert e["axis_err_deg"] < 1e-6 and e["q_err_mean"] < 1e-9 and e["type_correct"]
    ce = camera_errors(gt.cameras, gt.cameras)
    assert ce["rot_err_deg_max"] < 1e-5 and ce["trans_err_m_max"] < 1e-9
