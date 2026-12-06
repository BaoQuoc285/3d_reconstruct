"""M7 trên scene giả lập: thay output SAM/WAFT bằng mask và flow tính từ GT, chạy toàn bộ phần hình học."""
import numpy as np
import pytest

from artrec.geometry.joints import REVOLUTE, PRISMATIC
from artrec.geometry.se3 import inv_T
from artrec.motion.camera import estimate_cameras, residual_flow, moving_map
from artrec.motion.estimate import estimate_motion, eval_motion, init_camera_and_residual, load_inputs
from artrec.stage import load_config
from artrec.cli import DEFAULT_CFG
from artrec.synth import write_tracks_npz
from artrec.motion.flow import motion_flow, save_flow, fb_check
from artrec.eval.metrics import camera_errors, mask_iou
from artrec.scene import Scene, GroundTruth, save_mask, fid, IGNORE
from artrec.synth import make_scene


def motion_cfg(**fg):
    """Config mặc định của repo, chỉ thu nhỏ cho scene giả lập 96x128 (không đổi ngưỡng đánh giá)."""
    m = load_config([DEFAULT_CFG])["motion"]
    m.update({"ransac_thresh_m": 0.01, "ransac_iters": 300, "group_iters": 100, "min_group": 20, "n_outer": 2})
    m["factor_graph"].update({"n_flow_per_pair_label": 150, "max_nfev": 30, **fg})
    return m


def make_motion_inputs(root, work):
    """Thay output SAM/WAFT bằng mask và flow tính từ GT (test). Mask tay: rỗng vì scene giả lập không có tay."""
    sc = Scene(root)
    gt = GroundTruth(root / "gt", allow=True)
    T = sc.n_frames
    for t in range(T):
        lab = gt.labels(t)
        save_mask(work / "masks" / "obj" / f"{fid(t)}.png", (lab >= 1) & (lab < IGNORE))
        save_mask(work / "masks" / "hand" / f"{fid(t)}.png", np.zeros(lab.shape, bool))
    for t in range(T - 1):
        fw, _ = motion_flow(sc.depth(t), gt.labels(t), sc.depth(t + 1), sc.K, gt, t, t + 1)
        bw, _ = motion_flow(sc.depth(t + 1), gt.labels(t + 1), sc.depth(t), sc.K, gt, t + 1, t)
        save_flow(work / "flow", t, fw, bw, fb_check(fw, bw))
    return sc, gt


@pytest.fixture(scope="module", params=[REVOLUTE, PRISMATIC])
def data(tmp_path_factory, request):
    d = tmp_path_factory.mktemp(request.param)
    root = make_scene(d / "scene", kind=request.param, T=8, H=96, W=128)
    sc, gt = make_motion_inputs(root, d / "work")
    return root, d, sc, gt, request.param


def test_camera_and_residual(data):
    root, d, sc, gt, kind = data
    obj, hand, flows = load_inputs(sc, d / "work", motion_cfg())
    depths = sc.depths()
    C, st = estimate_cameras(depths, flows, ~obj & (depths > 0), sc.K, thresh=0.01, iters=300)
    e = camera_errors(C, gt.cameras)
    assert e["rot_err_deg_max"] < 0.2 and e["trans_err_m_max"] < 0.005, e
    pred, ref = [], []
    for t in range(sc.n_frames - 1):
        _, s = residual_flow(depths[t], flows[t][0], sc.K, C[t + 1] @ inv_T(C[t]))
        pred.append(moving_map(s, obj[t], flows[t][1]))
        ref.append(gt.labels(t) == 2)
    P, R = np.stack(pred), np.stack(ref)
    # B1 chỉ dùng residual 2D: chuyển động dọc tia nhìn cho |r| nhỏ => recall thấp.
    # Đo được: cửa recall ~0.52; ngăn kéo trượt về phía camera recall 0 (moving map rỗng).
    if P.sum():
        assert (P & R).sum() / P.sum() > 0.95
    if kind == REVOLUTE:
        assert (P & R).sum() / R.sum() > 0.4


def test_full_motion_estimation(data):
    root, d, sc, gt, kind = data
    cfg = motion_cfg()
    work = d / "work"
    init_camera_and_residual(root, work, cfg, seed=0)
    # thay TAPIP3D: track nối từ flow (GT) ghi đúng định dạng tracks.npz; pipeline chỉ có một đường đọc file này
    obj, hand, flows = load_inputs(sc, work, cfg)
    cams = np.load(work / "camera_init.npy")
    write_tracks_npz(work / "tracks.npz", sc.depths(), flows, cams, sc.K, obj[0] & ~hand[0] & (sc.depth(0) > 0), 1500, 0)
    estimate_motion(root, d / "out", work, cfg, seed=0)
    r = eval_motion(root, d / "out")
    assert r["n_parts_pred"] == 1, r
    j = r["joints"][2]
    assert j["type_correct"], r
    assert j["axis_err_deg"] < 3, r
    if kind == REVOLUTE:
        assert j["pivot_err_m"] < 0.02, r
        assert j["q_err_mean"] < 3, r       # độ
    else:
        assert j["q_err_mean"] < 0.01, r    # m
    # Track nối từ flow (ảnh 96x128, depth pixel gần nhất) nhiễu cỡ cm và kéo camera lệch so với RANSAC
    # (ablation đo được: đủ factor 0.68 độ, bỏ track 0.28 độ, cố định camera 0.12 độ). Không chỉnh sigma ở đây.
    assert r["camera"]["rot_err_deg_max"] < 1.0, r
    assert r["moving_map_miou"] > 0.7, r


def test_missing_inputs_raise(tmp_path):
    """Không có nhánh thay thế: thiếu tracks.npz hoặc mask tay thì lỗi."""
    import pytest
    root = make_scene(tmp_path / "scene", kind=REVOLUTE, T=4, H=48, W=64)
    work = tmp_path / "work"
    make_motion_inputs(root, work)
    cfg = motion_cfg()
    init_camera_and_residual(root, work, cfg, seed=0)
    with pytest.raises(FileNotFoundError, match="tracks"):
        estimate_motion(root, tmp_path / "out", work, cfg, seed=0)
    (work / "masks" / "hand" / "000001.png").unlink()
    with pytest.raises(FileNotFoundError, match="masks"):
        init_camera_and_residual(root, work, cfg, seed=0)
