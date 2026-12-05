"""Adapter iTACO synthetic (video2articulation sim_data) -> scene/ + scene/gt/.

Phép đổi tọa độ chép từ source đã đọc (third_party.lock: video2articulation @ 74903b4):
- utils.precompute_object2label: object2label = origin2label @ inv(pose base frame 0),
  origin2label = R_zyx(90, 0, -90) độ, base = "actor_6" (hard-code trong data.py).
- utils.precompute_camera2label: camera_pose[t] = [x y z | qw qx qy qz] (scalar_first=True),
  cột quay hoán vị [1,2,0] nhân dấu [-1,1,-1] -> camera OpenGL; camera2label = object2label @ camera2object.
  => camera_pose là camera -> world (SAPIEN). Ở đây world := hệ "label" của iTACO.
- utils.depth2xyz: depth uint16 thì /1000, còn lại dùng thẳng; K chuẩn (u phải, v xuống).
- data.SimDataLoader.load_obj_mask: object = (segment == -1) | segment in actor ids.

Những điểm chưa chắc (ghi vào gt/meta.json để kiểm trên dữ liệu thật):
- đơn vị depth dạng float; ý nghĩa segment == -1; độ dài actor_pose == số frame rgb;
- trục trong meta json có cùng hệ "label" không (so với trục fit từ actor pose).
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import re
from pathlib import Path

import numpy as np
from PIL import Image

from ..geometry.joints import Joint, REVOLUTE, PRISMATIC, fit_revolute, fit_prismatic, axis_angle_error, line_distance
from ..geometry.se3 import GL_TO_CV, inv_T, make_T, quat_to_R, apply_T
from ..scene import SceneWriter, MotionState, save_json, save_labels, fid, BG, BASE, IGNORE

BASE_ACTOR = "actor_6"
ORIGIN2LABEL_EULER_ZYX_DEG = (90.0, 0.0, -90.0)


def origin2label() -> np.ndarray:
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("zyx", ORIGIN2LABEL_EULER_ZYX_DEG, degrees=True).as_matrix()
    return T


def object2label(base_pose0: np.ndarray) -> np.ndarray:
    return origin2label() @ inv_T(make_T(quat_to_R(base_pose0[3:7], "wxyz"), base_pose0[:3]))


def camera2label_gl(camera_pose: np.ndarray, obj2label: np.ndarray) -> np.ndarray:
    """Chép utils.precompute_camera2label."""
    R = quat_to_R(camera_pose[3:7], "wxyz")
    R = R[:, [1, 2, 0]] * np.array([[-1.0, 1.0, -1.0]])
    return obj2label @ make_T(R, camera_pose[:3])


def world_to_camera_cv(camera_pose: np.ndarray, obj2label: np.ndarray) -> np.ndarray:
    """C_t (world=label -> camera OpenCV)."""
    return inv_T(camera2label_gl(camera_pose, obj2label) @ GL_TO_CV)


def parse_view_dir(view_dir: str | Path) -> dict:
    parts = Path(os.path.normpath(view_dir)).parts
    m = re.match(r"joint_(\d+)", parts[-2])
    if not m:
        raise ValueError(f"không đọc được joint id từ {parts[-2]}")
    return {"cat": parts[-4], "obj_id": parts[-3], "joint_id": int(m.group(1)), "joint_dir": parts[-2],
            "view": parts[-1]}


def load_depth(path: str) -> tuple[np.ndarray, str]:
    a = np.load(path)["a"]
    dt = str(a.dtype)
    if a.dtype == np.uint16:
        return a.astype(np.float32) / 1000.0, dt
    return a.astype(np.float32), dt


def moving_actors(poses_label: dict[str, np.ndarray], tol: float = 1e-4) -> list[str]:
    """Actor có pose (so với base) thay đổi theo thời gian."""
    B = poses_label[BASE_ACTOR]
    out = []
    for name, P in poses_label.items():
        if name == BASE_ACTOR:
            continue
        rel = np.einsum("tij,tjk->tik", inv_T(B), P)
        if np.abs(rel - rel[:1]).max() > tol:
            out.append(name)
    return out


def fit_joint_from_poses(P: np.ndarray, B: np.ndarray) -> tuple[Joint, dict]:
    """P, B: (T,4,4) pose world của part động và base. Chọn loại khớp theo sai số fit."""
    Ms = [B[0] @ inv_T(B[t]) @ P[t] @ inv_T(P[0]) for t in range(len(P))]  # chuyển động trong hệ base frame 0
    u_r, p_r, th = fit_revolute(Ms)
    u_p, d = fit_prismatic(Ms)
    from ..geometry.joints import joint_transform

    def resid(jt, u, p, qs):
        return float(np.mean([np.abs(joint_transform(jt, u, p, q) - M).max() for q, M in zip(qs, Ms)]))

    er, ep = resid(REVOLUTE, u_r, p_r, th), resid(PRISMATIC, u_p, np.zeros(3), d)
    if er <= ep:
        j = Joint(REVOLUTE, u_r, p_r, th, child=2)
    else:
        j = Joint(PRISMATIC, u_p, np.zeros(3), d, child=2)
    return j, {"fit_residual_revolute": er, "fit_residual_prismatic": ep}


def convert(view_dir: str | Path, out: str | Path, meta_json: str | Path | None = None, frames: str = "sample",
            max_frames: int | None = None, partnet_dir: str | Path | None = None) -> dict:
    """Chuyển một view iTACO sim. Trả dict thông tin kiểm tra (cũng ghi vào gt/meta.json)."""
    view_dir = Path(view_dir)
    out = Path(out)
    info = parse_view_dir(view_dir)
    joint_dir = view_dir.parent
    with open(joint_dir / "actor_pose.pkl", "rb") as f:
        actor_pose = pickle.load(f)
    actor_pose = {k: np.asarray(v, float) for k, v in actor_pose.items()}
    o2l = object2label(actor_pose[BASE_ACTOR][0])
    poses_label = {k: np.stack([o2l @ make_T(quat_to_R(p[3:7], "wxyz"), p[:3]) for p in v]) for k, v in actor_pose.items()}

    rgb_files = sorted(glob.glob(str(view_dir / "rgb" / "*.jpg")))
    depth_files = sorted(glob.glob(str(view_dir / "depth" / "*.npz")))
    cam_pose = np.load(view_dir / "camera_pose.npy")
    K = np.load(view_dir / "intrinsics.npy").astype(float)
    if frames == "sample":
        idx = sorted(int(Path(f).stem) for f in os.listdir(view_dir / "sample_rgb"))
    else:
        idx = list(range(len(rgb_files)))
    if max_frames:
        idx = idx[:max_frames]
    checks = {"n_rgb": len(rgb_files), "n_depth": len(depth_files), "n_camera_pose": len(cam_pose),
              "n_actor_pose": {k: len(v) for k, v in actor_pose.items()}, "frame_index": idx}
    n_act = len(actor_pose[BASE_ACTOR])
    if n_act != len(rgb_files):
        checks["WARN_actor_pose_len"] = f"actor_pose có {n_act} pose, rgb có {len(rgb_files)} frame"

    movers = moving_actors(poses_label)
    actor_ids = {int(k[6:]): k for k in actor_pose}
    checks["moving_actors"] = movers
    if not movers:
        raise RuntimeError("không tìm thấy actor chuyển động")

    sw = SceneWriter(out)
    gt = out / "gt"
    cams = []
    seg_stats = {"minus1_px": 0, "object_px": 0, "total_px": 0}
    depth_dtype = None
    depth_obj_median = []
    for t, i in enumerate(idx):
        rgb = np.array(Image.open(rgb_files[i]).convert("RGB"))
        depth, depth_dtype = load_depth(depth_files[i])
        seg = np.load(view_dir / "segment" / f"{fid(i)}.npz")["a"]
        if seg.ndim != 2:
            raise ValueError(f"segment {i} có shape {seg.shape}, cần (H,W). Kiểm lại format.")
        lab = np.full(seg.shape, BG, np.uint8)
        for aid, name in actor_ids.items():
            lab[seg == aid] = 2 if name in movers else BASE
        lab[seg == -1] = IGNORE   # data.py coi -1 là object nhưng không rõ thuộc part nào
        seg_stats["minus1_px"] += int((seg == -1).sum())
        seg_stats["object_px"] += int(((lab >= 1) & (lab < IGNORE)).sum())
        seg_stats["total_px"] += seg.size
        ob = (lab >= 1) & (lab < IGNORE) & (depth > 0)
        if ob.any():
            depth_obj_median.append(float(np.median(depth[ob])))
        sw.frame(t, rgb, depth)
        save_labels(gt / "labels" / f"{fid(t)}.png", lab)
        cams.append(world_to_camera_cv(cam_pose[i], o2l))
    H, W = depth.shape
    sw.meta(K, W, H, len(idx), fps=None, prompt=info["cat"].lower(), source="itaco_sim", source_dir=str(view_dir),
            source_frame_index=idx)
    checks["depth_dtype"] = depth_dtype
    checks["depth_object_median_m"] = [float(np.min(depth_obj_median)), float(np.max(depth_obj_median))] if depth_obj_median else None
    checks["segment"] = seg_stats

    # khớp ground truth: fit từ actor pose (hệ label), so với meta json nếu có
    P = np.stack([poses_label[m] for m in movers])[0][idx]   # nếu nhiều actor động: lấy actor đầu (chúng đi cùng nhau)
    B = poses_label[BASE_ACTOR][idx]
    joint, fitinfo = fit_joint_from_poses(P, B)
    joint.name = f"joint_{info['joint_id']}"
    checks.update(fitinfo)
    if meta_json is not None:
        checks["meta_json_compare"] = compare_meta(meta_json, info, joint, joint_dir, idx)
    MotionState(np.stack(cams), {joint.child: joint}, None).save(gt, extra={
        "q_semantics": "q[0] = 0, tương đối so với frame 0 của scene; dấu theo trục"})
    if partnet_dir is not None:
        from .itaco_gt_mesh import export_part_meshes

        checks["gt_mesh"] = export_part_meshes(Path(partnet_dir), info, joint_dir, gt / "parts")
    save_json(gt / "meta.json", {"source": "itaco_sim", **info, "checks": checks,
                                 "world": "iTACO label frame", "mesh_state": "frame0 (qpos[0])"})
    return checks


def compare_meta(meta_json, info, joint: Joint, joint_dir: Path, idx) -> dict:
    meta = json.loads(Path(meta_json).read_text())
    inter = [x for x in meta[info["cat"]][info["obj_id"]]["interaction_list"] if x["id"] == info["joint_id"]]
    if not inter:
        return {"error": "không thấy interaction"}
    it = inter[0]
    jt = {"hinge": REVOLUTE, "slider": PRISMATIC}.get(it["type"], it["type"])
    u = np.array(it["joint"]["axis"]["direction"], float)
    p = np.array(it["joint"]["axis"]["origin"], float)
    res = {"meta_type": jt, "fit_type": joint.type, "axis_angle_deg": float(np.rad2deg(axis_angle_error(u, joint.axis)))}
    if jt == REVOLUTE and joint.type == REVOLUTE:
        res["axis_line_dist_m"] = line_distance(p, u, joint.pivot, joint.axis)
    gv = joint_dir / "gt_joint_value.npy"
    if gv.exists():
        g = np.load(gv)[idx]
        res["gt_joint_value_vs_fit_abs_err"] = float(np.max(np.abs(np.abs(g - g[0]) - np.abs(joint.q))))
    return res


def reprojection_check(scene_root: str | Path, pairs: list[tuple[int, int]] | None = None, n_pairs: int = 12,
                       max_px: int = 20000, seed: int = 0) -> dict:
    """Tiêu chí M1: chiếu pixel tĩnh (nền + base) frame i sang j, trung vị |z - D_j|.

    Chỉ dùng gt/ (camera, nhãn): đây là kiểm tra adapter, không phải pipeline.
    """
    from ..scene import Scene, GroundTruth
    from ..geometry.se3 import backproject, project, sample_nearest

    sc = Scene(scene_root)
    gt = GroundTruth(Path(scene_root) / "gt", allow=True)
    T = sc.n_frames
    rng = np.random.default_rng(seed)
    if pairs is None:
        all_pairs = [(i, j) for i in range(T) for j in range(T) if i != j]
        pairs = [all_pairs[k] for k in rng.choice(len(all_pairs), min(n_pairs, len(all_pairs)), replace=False)]
    res = []
    for i, j in pairs:
        Di, Dj = sc.depth(i), sc.depth(j)
        Li, Lj = gt.labels(i), gt.labels(j)
        X, uv = backproject(Di, sc.K, (Li == BG) | (Li == BASE))
        if len(X) > max_px:
            k = rng.choice(len(X), max_px, replace=False)
            X = X[k]
        Xj = apply_T(gt.cameras[j] @ inv_T(gt.cameras[i]), X)
        uvj, z = project(Xj, sc.K)
        dj, inside = sample_nearest(Dj, uvj)
        lj, _ = sample_nearest(Lj, uvj)
        ok = inside & (dj > 0) & ((lj == BG) | (lj == BASE))
        err = np.abs(z[ok] - dj[ok])
        res.append({"pair": [i, j], "n": int(ok.sum()), "median_abs_err_m": float(np.median(err)) if ok.any() else None})
    meds = [r["median_abs_err_m"] for r in res if r["median_abs_err_m"] is not None]
    passed = sum(m < 0.01 for m in meds)
    return {"pairs": res, "n_pairs_pass_1cm": passed, "pass": passed >= 10, "median_of_medians_m": float(np.median(meds)) if meds else None}
