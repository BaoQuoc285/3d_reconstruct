"""M7. Ước lượng chuyển động từ mask (SAM 3.1), flow (WAFT), track (TAPIP3D). Không đọc gt/.

Mỗi bước đọc file do bước trước ghi; thiếu file thì báo lỗi, không có nhánh thay thế. Mọi tham số lấy từ config.
Tiền xử lý (<pre>, stage `preprocess` hoặc do dataset cung cấp), tách riêng khỏi các bước chính như iTACO:
  preprocess.json                               ({"hand": "sam" | "provided" | "none"}: mask tay lấy từ đâu)
  masks/obj/000000.png                          (mask vật, bắt buộc)
  masks/hand/000000.png                         (bắt buộc nếu hand = sam | provided; hand = none: dataset không có tay)
  flow/000000.npz                               (WAFT: fw t->t+1, bw t+1->t)
Bước chính (<work> = out/motion_work):
  camera_init.npy, moving_map.npz               (stage `camera`)
  tracks.npz                                    (stage `tracks`: TAPIP3D, coords (T,N,3) world, visibs, extrinsics)
Output: out/camera.npy, out/labels/, out/joints.json, <work>/report.json.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..geometry.joints import Joint, REVOLUTE, PRISMATIC, STATIC
from ..geometry.se3 import depth_normals, apply_T, project, sample_nearest
from ..scene import Scene, MotionState, save_json, load_json, save_labels, load_mask, fid, BG, BASE, IGNORE
from .camera import estimate_cameras, residual_flow, moving_map
from .factor_graph import FGConfig, Observations, optimize, select_joint_types, relabel
from .flow import fb_check, load_flow
from .grouping import (sequential_ransac, merge_same_screw, motion_magnitude, relative_to_base,
                       init_joint, same_screw, fit_group_motion)


def _need(path: Path, hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"thiếu {path}: {hint}")
    return path


HAND_MODES = ("sam", "provided", "none")


def hand_mode(pre: Path) -> str:
    """Nguồn mask tay do bước tiền xử lý ghi lại; không suy ra từ việc file có hay không."""
    mode = load_json(_need(pre / "preprocess.json", "chạy stage preprocess (hoặc ghi preprocess.json)"))["hand"]
    if mode not in HAND_MODES:
        raise ValueError(f"preprocess.json: hand = {mode!r}, cần một trong {HAND_MODES}")
    return mode


def load_inputs(scene: Scene, pre: Path, cfg: dict):
    T = scene.n_frames
    obj = np.stack([load_mask(_need(pre / "masks" / "obj" / f"{fid(t)}.png", "chạy stage masks")) for t in range(T)])
    if hand_mode(pre) == "none":   # dataset được khai báo là không có tay (vd. iTACO sim): mask tay rỗng
        hand = np.zeros_like(obj)
    else:
        hand = np.stack([load_mask(_need(pre / "masks" / "hand" / f"{fid(t)}.png", "chạy stage masks hoặc import-hand-masks"))
                         for t in range(T)])
    flows = []
    for t in range(T - 1):
        _need(pre / "flow" / f"{fid(t)}.npz", "chạy stage flow")
        fw, bw, _ = load_flow(pre / "flow", t)
        flows.append((fw, fb_check(fw, bw, cfg["fb_alpha"], cfg["fb_beta"])))
    return obj, hand, flows


def load_backward_flows(scene: Scene, pre: Path, cfg: dict):
    """flow ngược t+1 -> t và mask hợp lệ (forward-backward check với flow tiến) cho từng cặp."""
    out = []
    for t in range(scene.n_frames - 1):
        fw, bw, _ = load_flow(pre / "flow", t)
        out.append((bw, fb_check(bw, fw, cfg["fb_alpha"], cfg["fb_beta"])))
    return out


def init_camera_and_residual(scene_root, pre, work, cfg: dict, seed: int) -> dict:
    """M7.2 camera init (RANSAC SE3 trên nền) và M7.3 residual flow. Ghi camera_init.npy, moving_map.npz."""
    scene = Scene(scene_root)
    pre, work = Path(pre), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    depths = scene.depths()
    obj, hand, flows = load_inputs(scene, pre, cfg)
    static = ~obj & ~hand & (depths > 0)
    cams, cstats = estimate_cameras(depths, flows, static, scene.K, thresh=cfg["ransac_thresh_m"],
                                    iters=cfg["ransac_iters"], seed=seed)
    T = scene.n_frames
    mov = np.zeros_like(obj)
    for t in range(T - 1):
        T_rel = cams[t + 1] @ np.linalg.inv(cams[t])
        _, s = residual_flow(depths[t], flows[t][0], scene.K, T_rel, cfg["sigma_flow_px"])
        mov[t] = moving_map(s, obj[t] & ~hand[t], flows[t][1], cfg["chi2_thresh"])
    np.save(work / "camera_init.npy", cams)
    np.savez_compressed(work / "moving_map.npz", a=mov)
    save_json(work / "camera_init.json", cstats)
    return {"camera_pairs": cstats, "moving_pixels_per_frame": mov.sum((1, 2)).tolist()}


def estimate_motion(scene_root, out, pre, work, cfg: dict, seed: int) -> dict:
    scene = Scene(scene_root)
    out, pre, work = Path(out), Path(pre), Path(work)
    T = scene.n_frames
    depths = scene.depths()
    obj, hand, flows = load_inputs(scene, pre, cfg)
    obj_only = obj & ~hand
    report = {"hand_mask_source": hand_mode(pre)}

    cams = np.load(_need(work / "camera_init.npy", "chạy stage camera"))
    _need(work / "moving_map.npz", "chạy stage camera")

    # M7.4 track (TAPIP3D) + nhóm part
    z = np.load(_need(work / "tracks.npz", "chạy stage tracks (TAPIP3D)"))
    X, vis = z["coords"], z["visibs"].astype(bool)
    # TAPIP3D trả world theo extrinsics đã đưa vào; đưa về world của cams hiện tại
    Xc = np.einsum("tij,tnj->tni", z["extrinsics"][:, :3, :3], X) + z["extrinsics"][:, None, :3, 3]
    Ci = np.linalg.inv(cams)
    X = np.einsum("tij,tnj->tni", Ci[:, :3, :3], Xc) + Ci[:, None, :3, 3]
    report["tracks_source"] = "tapip3d"
    thr = cfg["group_thresh_m"]
    groups = sequential_ransac(X, vis, thresh=thr, iters=cfg["group_iters"], min_group=cfg["min_group"],
                               max_groups=cfg["max_groups"], min_frames=max(cfg["min_track_frames_min"], int(cfg["min_track_frac"] * T)), seed=seed)
    groups = merge_same_screw(groups, X, vis, thr)
    if not groups:
        raise RuntimeError("không tìm được nhóm track nào")
    mags = [motion_magnitude(g["M"]) for g in groups]
    ib = int(np.argmin(mags))
    report["groups"] = [{"n": int(len(g["idx"])), "motion": m, "base": i == ib} for i, (g, m) in enumerate(zip(groups, mags))]
    base_g = groups[ib]
    movers = [g for i, g in enumerate(groups) if i != ib]

    def _init(g):
        hyps, inf = init_joint(relative_to_base(g["M"], base_g["M"]), 0, T)
        best = REVOLUTE if inf["init_err_revolute"] <= inf["init_err_prismatic"] else PRISMATIC
        return hyps, inf, best

    # gộp nhóm cùng screw (DESIGN B2) theo tham số khớp khởi tạo, lặp tới khi không gộp thêm
    sc_cfg = cfg["same_screw"]
    merged = True
    while merged and len(movers) > 1:
        merged = False
        ini = [_init(g) for g in movers]
        for a in range(len(movers)):
            for b in range(a + 1, len(movers)):
                if same_screw(ini[a][0][ini[a][2]], ini[b][0][ini[b][2]], **sc_cfg):
                    idx = np.concatenate([movers[a]["idx"], movers[b]["idx"]])
                    movers[a] = {"idx": idx, "M": fit_group_motion(X, vis, idx, movers[a]["ref"]), "ref": movers[a]["ref"]}
                    movers.pop(b)
                    merged = True
                    break
            if merged:
                break
    report["n_moving_groups_after_screw_merge"] = len(movers)
    track_label = np.full(X.shape[1], IGNORE, np.int32)
    track_label[base_g["idx"]] = BASE
    inits, init_info = {}, {}
    for label, g in enumerate(movers, start=2):
        hyps, inf, best = _init(g)
        for j in hyps.values():
            j.child = label
        hyps["_best_init"] = best
        inits[label] = hyps
        init_info[label] = inf
        track_label[g["idx"]] = label
    report["joint_init"] = init_info

    # nhãn ban đầu: base cho mọi pixel vật, rồi gán lại theo residual flow với khớp khởi tạo
    labels0 = np.where(obj_only, BASE, BG).astype(np.uint8)
    labels0[hand] = IGNORE
    normals = np.stack([depth_normals(d, scene.K) for d in depths])
    Xcam = np.einsum("tij,tnj->tni", cams[:, :3, :3], X) + cams[:, None, :3, 3]
    obs = Observations(scene.K, depths, normals, flows, load_backward_flows(scene, pre, cfg), Xcam, vis, track_label)
    fgc = FGConfig(**cfg["factor_graph"], seed=seed)
    cur = {k: (v[v["_best_init"]]) for k, v in inits.items()}
    labels0 = relabel(obs, cams, cur, labels0, fgc.relabel_px, fgc.relabel_margin_px)

    # M7.5 chọn loại khớp (BIC) rồi tối ưu xen kẽ
    chosen, bic_report = select_joint_types(obs, cams, inits, labels0, fgc) if inits else ({}, {})
    report["bic"] = {str(k): v for k, v in bic_report.items()}
    moving = {k: j for k, j in chosen.items() if j.type != STATIC}
    for k in [k for k, j in chosen.items() if j.type == STATIC]:   # part tĩnh -> gộp vào base
        labels0[labels0 == k] = BASE
        obs.tracks_label[obs.tracks_label == k] = BASE
    cams_f, joints_f, labels_f, opt_info = optimize(obs, cams, moving, labels0, fgc, n_outer=cfg["n_outer"])
    report["optimize"] = opt_info
    for k, j in joints_f.items():
        j.name = j.name or f"joint_{k}"
    MotionState(cams_f, joints_f, None).save(out, extra={"source": "estimated", "world": "camera frame 0"})
    for t in range(T):
        save_labels(out / "labels" / f"{fid(t)}.png", labels_f[t])
    save_json(work / "report.json", _jsonable(report))
    return report


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def eval_motion(scene_root, out) -> dict:
    """So kết quả M7 với GT (evaluator, được đọc gt/). Ghép part dự đoán với part GT theo IoU mask."""
    from ..eval.metrics import camera_errors, joint_errors, mask_iou
    from ..scene import GroundTruth

    scene = Scene(scene_root)
    gt = GroundTruth(Path(scene_root) / "gt", allow=True)
    est = MotionState.load(out)
    T = scene.n_frames
    res = {"camera": camera_errors(est.cameras, gt.cameras)}
    W = np.linalg.inv(gt.cameras[0]) @ est.cameras[0]   # world ước lượng -> world GT
    Lp = np.stack([est.labels(t) for t in range(T)])
    Lg = np.stack([gt.labels(t) for t in range(T)])
    res["moving_map_miou"] = mask_iou((Lp >= 2) & (Lp < IGNORE), (Lg >= 2) & (Lg < IGNORE))
    res["n_parts_pred"] = len(est.joints)
    res["n_parts_gt"] = len(gt.joints)
    res["joints"] = {}
    for kg, jg in gt.joints.items():
        best, bi = None, -1.0
        for kp in est.joints:
            iou = mask_iou(Lp == kp, Lg == kg)
            if iou > bi:
                best, bi = kp, iou
        if best is None:
            res["joints"][kg] = None
            continue
        e = joint_errors(est.joints[best], jg, world_align=W)
        e["matched_pred_label"] = best
        e["mask_iou"] = bi
        e["low_observability"] = est.joints[best].extra.get("low_observability")
        res["joints"][kg] = e
    return res
