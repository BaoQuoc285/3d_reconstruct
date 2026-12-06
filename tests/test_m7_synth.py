"""M7 trên scene giả lập: thay output SAM/WAFT bằng mask và flow tính từ GT, chạy toàn bộ phần hình học."""
import numpy as np
import pytest

from artrec.geometry.joints import REVOLUTE, PRISMATIC
from artrec.geometry.se3 import inv_T
from artrec.motion.camera import estimate_cameras, residual_flow, moving_map
from artrec.motion.estimate import estimate_motion, eval_motion, init_camera_and_residual, load_inputs
from artrec.stage import load_config
from artrec.cli import DEFAULT_CFG
from artrec.motion.queries import select_queries
from artrec.synth import write_tracks_npz
from artrec.motion.flow import motion_flow, save_flow, fb_check
from artrec.eval.metrics import camera_errors, mask_iou
from artrec.scene import Scene, GroundTruth, save_mask, save_json, fid, IGNORE
from artrec.synth import make_scene


def motion_cfg(**fg):
    """Config mặc định của repo, chỉ thu nhỏ cho scene giả lập 96x128 (không đổi ngưỡng đánh giá)."""
    m = load_config([DEFAULT_CFG])["motion"]
    m.update({"ransac_thresh_m": 0.01, "ransac_iters": 300, "group_iters": 100, "min_group": 20, "n_outer": 2})
    m["factor_graph"].update({"n_flow_per_pair_label": 150, "max_nfev": 30, **fg})
    return m


def make_motion_inputs(root, pre, hand="none"):
    """Thay output SAM/WAFT bằng mask và flow tính từ GT (test), ghi vào thư mục preprocess.

    hand = none: scene giả lập không có tay, khai báo trong preprocess.json (không ghi mask tay).
    """
    sc = Scene(root)
    gt = GroundTruth(root / "gt", allow=True)
    T = sc.n_frames
    save_json(pre / "preprocess.json", {"hand": hand})
    for t in range(T):
        lab = gt.labels(t)
        save_mask(pre / "masks" / "obj" / f"{fid(t)}.png", (lab >= 1) & (lab < IGNORE))
        if hand != "none":
            save_mask(pre / "masks" / "hand" / f"{fid(t)}.png", np.zeros(lab.shape, bool))
    for t in range(T - 1):
        fw, _ = motion_flow(sc.depth(t), gt.labels(t), sc.depth(t + 1), sc.K, gt, t, t + 1)
        bw, _ = motion_flow(sc.depth(t + 1), gt.labels(t + 1), sc.depth(t), sc.K, gt, t + 1, t)
        save_flow(pre / "flow", t, fw, bw, fb_check(fw, bw))
    return sc, gt


@pytest.fixture(scope="module", params=[REVOLUTE, PRISMATIC])
def data(tmp_path_factory, request):
    d = tmp_path_factory.mktemp(request.param)
    root = make_scene(d / "scene", kind=request.param, T=8, H=96, W=128)
    sc, gt = make_motion_inputs(root, d / "preprocess")
    return root, d, sc, gt, request.param


def test_camera_and_residual(data):
    root, d, sc, gt, kind = data
    obj, hand, flows = load_inputs(sc, d / "preprocess", motion_cfg())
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
    pre, work = d / "preprocess", d / "work"
    init_camera_and_residual(root, pre, work, cfg, seed=0)
    # thay TAPIP3D: track nối từ flow (GT) ghi đúng định dạng tracks.npz; pipeline chỉ có một đường đọc file này
    obj, hand, flows = load_inputs(sc, pre, cfg)
    cams = np.load(work / "camera_init.npy")
    write_tracks_npz(work / "tracks.npz", sc.depths(), flows, cams, sc.K, obj[0] & ~hand[0] & (sc.depth(0) > 0), 1500, 0)
    estimate_motion(root, d / "out", pre, work, cfg, seed=0)
    r = eval_motion(root, d / "out")
    from artrec.scene import load_json
    assert load_json(work / "report.json")["hand_mask_source"] == "none"   # ghi lại nguồn mask tay trong report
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
    # frame cuối chỉ có flow ngược: phải được gán nhãn như các frame khác (trước đây giữ nhãn base cho mọi pixel vật)
    from artrec.scene import MotionState
    est = MotionState.load(d / "out")
    last = sc.n_frames - 1
    pred_last = est.labels(last) == 2
    gt_last = gt.labels(last) == 2
    iou_last = (pred_last & gt_last).sum() / max((pred_last | gt_last).sum(), 1)
    print("IoU part động frame cuối:", iou_last)
    assert iou_last > 0.7, iou_last


def test_hand_mask_modes_and_missing_inputs(tmp_path):
    """Mask tay: mode khai báo trong preprocess.json. none -> rỗng; sam/provided -> bắt buộc có file. Thiếu file khác -> lỗi."""
    root = make_scene(tmp_path / "scene", kind=REVOLUTE, T=4, H=48, W=64)
    pre, work = tmp_path / "pre", tmp_path / "work"
    make_motion_inputs(root, pre, hand="none")
    cfg = motion_cfg()
    sc = Scene(root)
    obj, hand, _ = load_inputs(sc, pre, cfg)
    assert not hand.any()                       # dataset khai báo không có tay
    # đổi khai báo sang sam mà không có mask tay -> lỗi (không tự coi là rỗng)
    save_json(pre / "preprocess.json", {"hand": "sam"})
    with pytest.raises(FileNotFoundError, match="masks"):
        load_inputs(sc, pre, cfg)
    save_json(pre / "preprocess.json", {"hand": "bat_ky"})
    with pytest.raises(ValueError, match="hand"):
        load_inputs(sc, pre, cfg)
    (pre / "preprocess.json").unlink()
    with pytest.raises(FileNotFoundError, match="preprocess"):
        load_inputs(sc, pre, cfg)
    # có mask tay (cung cấp riêng) + khai báo provided -> dùng
    make_motion_inputs(root, pre, hand="provided")
    assert load_inputs(sc, pre, cfg)[1].shape == obj.shape
    # bước chính thiếu tracks.npz -> lỗi
    init_camera_and_residual(root, pre, work, cfg, seed=0)
    with pytest.raises(FileNotFoundError, match="tracks"):
        estimate_motion(root, tmp_path / "out", pre, work, cfg, seed=0)


def test_select_queries(data):
    root, d, sc, gt, kind = data
    cfg = motion_cfg()
    pre, work = d / "preprocess", d / "work"
    init_camera_and_residual(root, pre, work, cfg, seed=0)
    obj, hand, _ = load_inputs(sc, pre, cfg)
    moving = np.load(work / "moving_map.npz")["a"]
    cams = np.load(work / "camera_init.npy")
    q, info = select_queries(sc, pre, cams, obj & ~hand, moving, stride=4, max_queries=100000, fb_alpha=cfg["fb_alpha"],
                             fb_beta=cfg["fb_beta"], seed=0)
    assert info["frame0"] > 0 and info["total"] == len(q) and q.shape[1] == 4
    assert set(np.unique(q[:, 0]).astype(int)) <= set(range(sc.n_frames))
    assert info["newly_revealed"] + info["newly_moving"] > 0, info     # vật mở ra: có pixel mới lộ hoặc mới chuyển động
    capped, info2 = select_queries(sc, pre, cams, obj & ~hand, moving, stride=4, max_queries=50, fb_alpha=cfg["fb_alpha"],
                                   fb_beta=cfg["fb_beta"], seed=0)
    assert len(capped) == 50 and info2["total_before_cap"] == info["total"]
