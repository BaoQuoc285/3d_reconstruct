"""Các stage, mỗi stage đọc file vào, ghi file ra, chạy lại độc lập được, ghi run_meta.json (config + seed).

python -m artrec.cli <stage> --scene <scene> --out <out> [--config a.yaml --config b.yaml]

Quy tắc gt/: chỉ adapter, check-*, oracle, gen --setup C (chẩn đoán, cần --oracle), evaluate, eval-motion được đọc.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import models
from .meshio import read_mesh, write_ply, read_ply
from .scene import Scene, MotionState, GroundTruth, save_json, load_json, fid
from .stage import load_config, write_run_meta, set_seed

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / "configs" / "default.yaml"


# ---------------- M1 / M2: adapter và kiểm tra ----------------

def st_adapt_itaco_sim(a, cfg):
    from .adapters import itaco_sim

    r = itaco_sim.convert(a.view, a.out, meta_json=a.meta_json, frames=a.frames, max_frames=a.max_frames,
                          partnet_dir=a.partnet)
    write_run_meta(a.out, "adapt-itaco-sim", {"view": a.view, "frames": a.frames}, 0)
    print(json.dumps(r, indent=1, default=str)[:4000])


def st_adapt_itaco_real(a, cfg):
    from .adapters import itaco_real

    print(itaco_real.convert(a.video, a.source_preprocess, a.out, prompt=a.prompt))
    write_run_meta(a.out, "adapt-itaco-real", {"video": a.video}, 0)


def st_adapt_rbo(a, cfg):
    from .adapters import rbo

    print(rbo.convert(a.src, a.out, joint_csv=a.joint_csv, t0=a.t0, t1=a.t1, n=a.n, prompt=a.prompt))
    write_run_meta(a.out, "adapt-rbo", vars(a) | {"func": None}, 0)


def st_check_reproj(a, cfg):
    from .adapters.itaco_sim import reprojection_check

    r = reprojection_check(a.scene, n_pairs=a.n_pairs)
    save_json(Path(a.scene) / "gt" / "check_reproj.json", r)
    print(json.dumps({k: v for k, v in r.items() if k != "pairs"}, indent=1))


def st_check_gt_mesh(a, cfg):
    from .eval.gt_check import gt_mesh_vs_depth

    r = gt_mesh_vs_depth(a.scene)
    save_json(Path(a.scene) / "gt" / "check_gt_mesh.json", r)
    print(json.dumps({k: v for k, v in r.items() if k != "frames"}, indent=1))


def st_check_fusion(a, cfg):
    from .eval.gt_check import fusion_consistency

    r = fusion_consistency(a.scene, t_ref=int(a.t_ref or 0))
    save_json(Path(a.scene) / "gt" / "check_fusion.json", r)
    print(json.dumps(r, indent=1))


def st_oracle(a, cfg):
    """Chép camera, khớp, nhãn GT vào out/ (M0-M6 dùng GT). Ghi rõ nguồn."""
    gt = GroundTruth(Path(a.scene) / "gt", allow=True)
    out = Path(a.out)
    MotionState(gt.cameras, gt.joints, None).save(out, extra={"source": "oracle (gt/)"})
    if (out / "labels").exists():
        shutil.rmtree(out / "labels")
    shutil.copytree(gt.labels_dir, out / "labels")
    save_json(out / "motion_source.json", {"source": "oracle", "note": "camera, khớp, nhãn chép từ gt/"})
    write_run_meta(out / "oracle_meta", "oracle", {}, 0)


# ---------------- M3-M6: dựng 3D ----------------

def _t_ref(out: Path) -> int:
    return int(load_json(out / "fusion" / "fusion.json")["t_ref"])


def st_fuse(a, cfg):
    from .recon.gen_input import select_t_ref
    from .recon.state_fusion import fuse

    sc, out = Scene(a.scene), Path(a.out)
    ms = MotionState.load(out)
    fc = cfg["fusion"]
    t_ref = select_t_ref(ms, a.t_ref if a.t_ref is not None else cfg["gen"]["t_ref"])
    fz = fuse(sc, ms, t_ref, voxel=fc["voxel"], max_per_frame=fc["max_per_frame"], erode_px=fc["erode_px"], seed=cfg["seed"])
    d = out / "fusion"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "fused.npz", **{k: v for k, v in fz.items() if k != "t_ref"})
    write_ply(d / "fused.ply", fz["xyz"], colors=fz["rgb"], labels=fz["label"])
    save_json(d / "fusion.json", {"t_ref": t_ref, "n_points": int(len(fz["xyz"])),
                                  "per_label": {int(k): int((fz["label"] == k).sum()) for k in np.unique(fz["label"])}})
    write_run_meta(d, "fuse", fc | {"t_ref": t_ref}, cfg["seed"])
    print(load_json(d / "fusion.json"))


def _gt_full_cloud(scene_root, t_ref, n=20000):
    from .eval.metrics import gt_surface_at_ref

    gt = GroundTruth(Path(scene_root) / "gt", allow=True)
    pts = gt_surface_at_ref(gt, t_ref, n_per_part=n)
    return np.vstack(list(pts.values()))


def st_gen(a, cfg):
    """M3. Setup A: Hunyuan3D-2.1 chỉ ảnh. B: Omni + điểm đo (partial). C: Omni + điểm GT đầy đủ (cận trên, cần --oracle)."""
    from .recon.gen_input import write_gen_inputs

    sc, out = Scene(a.scene), Path(a.out)
    ms = MotionState.load(out)
    t_ref = _t_ref(out)
    fz = np.load(out / "fusion" / "fused.npz")
    g = cfg["gen"]
    base = out / "gen" / a.setup
    if a.setup == "A":
        cond = None
    elif a.setup == "B":
        cond = fz["xyz"]
    elif a.setup == "C":
        if not a.oracle:
            sys.exit("setup C đọc gt/: cần --oracle")
        cond = _gt_full_cloud(a.scene, t_ref)
    else:
        sys.exit(a.setup)
    info = write_gen_inputs(base / "inputs", sc.rgb(t_ref), ms.labels(t_ref), cond, n_points=g["n_points"], seed=cfg["seed"])
    write_run_meta(base / "inputs", f"gen-prep-{a.setup}", g | {"t_ref": t_ref}, cfg["seed"])
    if a.prepare_only:
        print(info)
        return
    for s in (a.seeds or cfg["seeds"]):
        od = base / f"seed_{s}"
        if a.setup == "A":
            models.run_hunyuan21(cfg, base / "inputs", od, s, g)
        else:
            models.run_omni(cfg, base / "inputs", od, s, g)
        write_run_meta(od, f"gen-{a.setup}", g, s)


def st_align(a, cfg):
    from .recon.align import align_mesh
    from .geometry.se3 import apply_T

    sc, out = Scene(a.scene), Path(a.out)
    ms = MotionState.load(out)
    fz = np.load(out / "fusion" / "fused.npz")
    base = out / "gen" / a.setup
    norm = load_json(base / "inputs" / "norm.json") if (base / "inputs" / "norm.json").exists() else None
    methods = a.methods or (["multistart", "multistart_vis"] if a.setup == "A" else cfg["align"]["methods"])
    for sd in sorted(base.glob("seed_*")):
        V, F = read_mesh(sd / "mesh.ply")
        for m in methods:
            T, info = align_mesh(V, F, fz["xyz"], m, norm=norm, cameras=ms.cameras, K=sc.K, HW=(sc.H, sc.W),
                                 n_samples=cfg["align"]["n_samples"], trim=cfg["align"]["trim"], seed=cfg["seed"])
            od = out / "align" / a.setup / sd.name / m
            write_ply(od / "mesh.ply", apply_T(T, V), F)
            np.save(od / "T.npy", T)
            save_json(od / "align.json", info)
            write_run_meta(od, "align", cfg["align"] | {"method": m}, cfg["seed"])
            print(a.setup, sd.name, m, info)


def st_eval_recon(a, cfg):
    """M3/M4: Chamfer tách vùng thấy / không thấy trên mesh toàn vật đã căn + sai scale/tâm. Đọc gt/."""
    from .eval.metrics import gt_surface_at_ref, gt_visibility, chamfer_split
    from .geometry.sampling import sample_mesh_surface
    from .recon.align import scale_center_error

    sc, out = Scene(a.scene), Path(a.out)
    gt = GroundTruth(Path(a.scene) / "gt", allow=True)
    t_ref = _t_ref(out)
    ec = cfg["eval"]
    gt_pts = gt_surface_at_ref(gt, t_ref, ec["n_samples"])
    vis = gt_visibility(sc, gt, gt_pts, t_ref, ec["visible_depth_tol"])
    G = np.vstack(list(gt_pts.values()))
    res = {"t_ref": t_ref, "gt_used": "gt/ meshes, cameras, joints, labels (visibility)", "runs": {}}
    for md in sorted((out / "align" / a.setup).glob("seed_*/*")):
        V, F = read_mesh(md / "mesh.ply")
        P = sample_mesh_surface(V, F, ec["n_samples"], seed=0)[0]
        r = {"chamfer": chamfer_split(gt_pts, vis, P), "scale_center": scale_center_error(P, G),
             "align": load_json(md / "align.json")}
        res["runs"][f"{md.parent.name}/{md.name}"] = r
    save_json(out / "align" / a.setup / "metrics.json", res)
    for k, r in res["runs"].items():
        c = r["chamfer"]
        print(a.setup, k, "vis %.1f mm | invis %.1f mm | pred->gt %.1f mm | scale*L %.3f m" % (
            c["gt_to_pred_visible"]["mean_mm"], c["gt_to_pred_invisible"]["mean_mm"] if c["gt_to_pred_invisible"] else np.nan,
            c["pred_to_gt_all"]["mean_mm"], r["scale_center"]["scale_err_x_Lmax_m"]))


def st_split(a, cfg):
    """M5. nearest: nhãn điểm đo gần nhất. xpart: box từ điểm đo đã gán nhãn (hệ mesh), chạy X-Part, gán part về box."""
    from .recon.part_split import split_nearest, boxes_from_points, assign_parts_to_boxes, pca_frame
    from .meshio import concat_meshes

    out = Path(a.out)
    fz = np.load(out / "fusion" / "fused.npz")
    X, L = fz["xyz"], fz["label"]
    mesh_path = out / "align" / a.setup / f"seed_{a.seed}" / a.align_method / "mesh.ply"
    V, F = read_mesh(mesh_path)
    sp = cfg["split"]
    od = out / "parts" / a.method
    od.mkdir(parents=True, exist_ok=True)
    info = {"source_mesh": str(mesh_path), "method": a.method}
    if a.method == "nearest":
        parts = split_nearest(V, F, X, L)
    else:
        R = pca_frame(X) if sp["box_frame"] == "pca" else np.eye(3)
        boxes = boxes_from_points(X, L, margin=sp["box_margin"], R=R)
        inp = od / "xpart_input"
        write_ply(inp / "mesh.ply", V @ R.T, F)
        labs = sorted(boxes)
        save_json(inp / "boxes.json", {"labels": labs, "aabb": [boxes[k].tolist() for k in labs], "R": R.tolist()})
        if a.prepare_only:
            print("đã ghi", inp)
            return
        models.run_xpart(cfg, inp, od / "xpart_raw", a.seed)
        raw = sorted((od / "xpart_raw").glob("part_*.ply"), key=lambda p: int(p.stem.split("_")[1]))
        outs = [read_mesh(p) for p in raw]
        assign, detail = assign_parts_to_boxes(outs, boxes, sp["min_frac_in_box"])
        parts = {k: concat_meshes([(outs[i][0] @ R, outs[i][1]) for i in idx]) for k, idx in assign.items() if idx}
        info.update({"assignment": detail, "missing_labels": [k for k, v in assign.items() if not v]})
    for k, (Vk, Fk) in parts.items():
        write_ply(od / f"{k}.ply", Vk, Fk)
    info["labels"] = sorted(int(k) for k in parts)
    save_json(od / "split.json", info)
    write_run_meta(od, "split", sp | {"method": a.method}, a.seed)
    print(json.dumps(info, default=str)[:3000])
    expected = sorted(int(k) for k in np.unique(L))
    if info["labels"] != expected:   # PLAN M5: đủ số part; thiếu thì dừng, không bỏ part
        sys.exit(f"tách part thiếu nhãn {sorted(set(expected) - set(info['labels']))} (cần {expected}); xem {od / 'split.json'}")


def st_merge(a, cfg):
    """M6. Lọc free space + va chạm, TSDF từng part, merge, xuất URDF, kiểm FK."""
    from .recon.merge import filter_free_space, remove_base_swept, collision_rate, tsdf_part, merge_measured_generated
    from .export.urdf import write_urdf, fk_check

    sc, out = Scene(a.scene), Path(a.out)
    ms = MotionState.load(out)
    t_ref = _t_ref(out)
    fz = np.load(out / "fusion" / "fused.npz")
    pdir = out / "parts" / a.parts
    labels = load_json(pdir / "split.json")["labels"]
    gen = {k: read_mesh(pdir / f"{k}.ply") for k in labels}
    depths = sc.depths()
    fs, cc, mc = cfg["free_space"], cfg["collision"], cfg["merge"]
    info = {"before": {}, "after": {}}
    filt = {}
    for k, m in gen.items():
        info["before"][k] = {"faces": int(len(m[1]))}
        filt[k], st = filter_free_space(*m, k, ms, depths, sc.K, t_ref, fs["tau"], fs["min_filter_px"])
        info["after"][k] = st
    if cc["remove"] == "base" and 1 in filt:
        for k in [k for k in filt if k != 1 and k in ms.joints]:
            filt[1], nrem = remove_base_swept(filt[1], filt[k], k, ms, t_ref, cc["tol"], cc["inside_samples"])
            info["after"][1][f"removed_swept_by_{k}"] = nrem
    info["collision_before"] = {k: collision_rate(gen[k], k, gen[1], ms, t_ref, cc["tol"], cc["n_points"], cc["inside_samples"])["max"]
                                for k in gen if k != 1 and 1 in gen and k in ms.joints}
    info["collision_after"] = {k: collision_rate(filt[k], k, filt[1], ms, t_ref, cc["tol"], cc["n_points"], cc["inside_samples"])["max"]
                               for k in filt if k != 1 and 1 in filt and k in ms.joints and len(filt[k][1])}
    final = {}
    for k in labels:
        P = fz["xyz"][fz["label"] == k]
        if len(P) == 0:
            raise RuntimeError(f"part {k} không có điểm đo sau state fusion, không dựng được bề mặt đo")
        b = np.stack([P.min(0) - mc["bounds_margin"], P.max(0) + mc["bounds_margin"]])
        meas = tsdf_part(sc, ms, k, t_ref, b, voxel=mc["voxel"], trunc=mc["trunc_voxels"] * mc["voxel"])
        final[k], mi = merge_measured_generated(meas, filt[k], mc["gen_min_dist"])
        info["after"][k]["merge"] = mi
        write_ply(out / "mesh" / f"measured_{k}.ply", *meas)
    for k, (V, F) in final.items():
        write_ply(out / "mesh" / f"{k}.ply", V, F)
    p = write_urdf(out, final, {k: j for k, j in ms.joints.items() if k in final}, t_ref)
    info["fk_max_err_m"] = fk_check(p, final, {k: j for k, j in ms.joints.items() if k in final}, t_ref)
    from .export.urdf import yourdfpy_check   # bắt buộc: thiếu yourdfpy thì báo lỗi

    info["yourdfpy_max_err"] = yourdfpy_check(p, {k: j for k, j in ms.joints.items() if k in final}, t_ref)
    save_json(out / "mesh" / "merge.json", info)
    save_json(out / "mesh" / "recon.json", {"t_ref": t_ref, "parts_from": a.parts})
    write_run_meta(out / "mesh", "merge", {"free_space": fs, "collision": cc, "merge": mc}, cfg["seed"])
    print(json.dumps(info, default=str)[:3000])


def st_evaluate(a, cfg):
    """Metric mesh từng part (out/<mesh_dir>/<k>.ply ở trạng thái t_ref). Đọc gt/."""
    from .eval.metrics import eval_meshes

    out = Path(a.out)
    t_ref = _t_ref(out)
    md = out / a.mesh_dir
    meshes = {int(p.stem): read_mesh(p) for p in md.glob("*.ply") if p.stem.isdigit()}
    W = None
    src = load_json(out / "motion_source.json")["source"]   # bắt buộc: stage oracle hoặc motion ghi file này
    if src != "oracle":
        gt = GroundTruth(Path(a.scene) / "gt", allow=True)
        W = np.linalg.inv(gt.cameras[0]) @ MotionState.load(out).cameras[0]
    r = eval_meshes(a.scene, meshes, t_ref, cfg["eval"], world_align=W, n_samples=cfg["eval"]["n_samples"])
    r["motion_source"] = src
    r["gt_used"] = "gt/ meshes, cameras, joints, labels"
    save_json(md / "metrics.json", r)
    print(json.dumps(r, indent=1, default=str)[:3000])


# ---------------- Tiền xử lý (tách riêng khỏi các bước chính, như iTACO) ----------------

def _work(out):
    return Path(out) / "motion_work"


def _pre(a) -> Path:
    """Thư mục tiền xử lý: --preprocess nếu có (dùng chung giữa các lần chạy / do dataset cung cấp), không thì <out>/preprocess."""
    return Path(a.preprocess) if a.preprocess else Path(a.out) / "preprocess"


def _pre_cfg(cfg) -> dict:
    if "preprocess" not in cfg or "hand" not in cfg["preprocess"]:
        sys.exit("thiếu preprocess.hand trong config: mỗi dataset phải khai báo mask tay (sam | provided | none), "
                 "ghép thêm configs/datasets/<dataset>.yaml")
    return cfg["preprocess"]


def st_masks(a, cfg):
    """Mask vật (SAM 3.1, prompt lấy từ meta.json của scene hoặc --prompt) và, nếu preprocess.hand = sam, mask tay."""
    sc, pre, pc = Scene(a.scene), _pre(a), _pre_cfg(cfg)
    texts = {"obj": a.prompt or sc.prompt}
    if pc["hand"] == "sam":
        texts["hand"] = pc["hand_prompt"]
    elif pc["hand"] == "provided":
        print("hand = provided: không chạy SAM cho tay; dùng stage import-hand-masks để nạp mask có sẵn")
    models.run_sam3(cfg, Path(a.scene) / "rgb", pre / "masks", texts=texts)
    save_json(pre / "preprocess.json", {"hand": pc["hand"], "masks": texts})
    write_run_meta(pre / "masks", "masks", {"texts": texts, "hand": pc["hand"]}, 0)


def st_import_hand_masks(a, cfg):
    """Nạp mask tay do dataset cung cấp (.npy bool hoặc .png) vào <pre>/masks/hand, theo source_frame_index của scene."""
    from PIL import Image
    from .scene import save_mask

    sc, pre, pc = Scene(a.scene), _pre(a), _pre_cfg(cfg)
    if pc["hand"] != "provided":
        sys.exit(f"preprocess.hand = {pc['hand']}, import-hand-masks chỉ dùng khi hand = provided")
    idx = sc.meta["source_frame_index"]
    src = Path(a.hand_src)
    for t, i in enumerate(idx):
        npy, png = src / f"{i:06d}.npy", src / f"{i:06d}.png"
        if npy.exists():
            m = np.load(npy).astype(bool)
        elif png.exists():
            m = np.array(Image.open(png)) > 127
        else:
            sys.exit(f"thiếu mask tay cho frame {i} ({npy} hoặc {png})")
        if m.shape != (sc.H, sc.W):
            sys.exit(f"mask tay frame {i} có shape {m.shape}, cần {(sc.H, sc.W)}")
        save_mask(pre / "masks" / "hand" / f"{fid(t)}.png", m)
    pj = pre / "preprocess.json"
    cur = load_json(pj) if pj.exists() else {}
    save_json(pj, {**cur, "hand": "provided", "hand_src": str(src)})


def st_flow(a, cfg):
    pre = _pre(a)
    models.run_waft(cfg, Path(a.scene) / "rgb", pre / "flow")
    write_run_meta(pre / "flow", "flow", cfg["models"]["waft"], 0)


def st_preprocess(a, cfg):
    """masks + flow. Chạy một lần cho mỗi video; các bước chính dùng lại qua --preprocess."""
    st_masks(a, cfg)
    st_flow(a, cfg)


# ---------------- M7: các bước chính ----------------

def st_camera(a, cfg):
    from .motion.estimate import init_camera_and_residual

    w = _work(a.out)
    r = init_camera_and_residual(a.scene, _pre(a), w, cfg["motion"], cfg["seed"])
    write_run_meta(w, "camera", cfg["motion"], cfg["seed"])
    print(json.dumps({"moving_pixels_per_frame": r["moving_pixels_per_frame"]}))


def st_tracks(a, cfg):
    """TAPIP3D với query ở nơi residual lớn và pixel mới lộ ra (artrec/motion/queries.py)."""
    from .motion.estimate import load_inputs
    from .motion.queries import select_queries

    sc, pre, w, mc = Scene(a.scene), _pre(a), _work(a.out), cfg["motion"]
    C = np.load(w / "camera_init.npy")
    obj, hand, _ = load_inputs(sc, pre, mc)
    moving = np.load(w / "moving_map.npz")["a"]
    q, info = select_queries(sc, pre, C, obj & ~hand, moving, mc["query_stride"], mc["query_max"], mc["fb_alpha"],
                             mc["fb_beta"], cfg["seed"])
    print("queries:", info)
    T = sc.n_frames
    video = np.stack([sc.rgb(t) for t in range(T)])
    np.savez(w / "tapip3d_input.npz", video=video, depths=sc.depths().astype(np.float32),
             intrinsics=np.repeat(sc.K[None], T, 0).astype(np.float32), extrinsics=C.astype(np.float32), query_point=q)
    models.run_tapip3d(cfg, w / "tapip3d_input.npz", w)
    save_json(w / "queries.json", info)
    write_run_meta(w, "tracks", mc | {"queries": info}, cfg["seed"])


def st_motion(a, cfg):
    from .motion.estimate import estimate_motion

    r = estimate_motion(a.scene, a.out, _pre(a), _work(a.out), cfg["motion"], seed=cfg["seed"])
    save_json(Path(a.out) / "motion_source.json", {"source": "estimated (M7)"})
    write_run_meta(_work(a.out), "motion", cfg["motion"], cfg["seed"])
    print(json.dumps({k: r[k] for k in ("hand_mask_source", "groups", "bic") if k in r}, default=str)[:3000])


def st_eval_motion(a, cfg):
    from .motion.estimate import eval_motion

    r = eval_motion(a.scene, a.out)
    r["gt_used"] = "gt/ cameras, joints, labels"
    save_json(Path(a.out) / "motion_metrics.json", r)
    print(json.dumps(r, indent=1, default=str))


STAGES = {
    "adapt-itaco-sim": st_adapt_itaco_sim, "adapt-itaco-real": st_adapt_itaco_real, "adapt-rbo": st_adapt_rbo,
    "check-reproj": st_check_reproj, "check-gt-mesh": st_check_gt_mesh, "check-fusion": st_check_fusion, "oracle": st_oracle,
    "fuse": st_fuse, "gen": st_gen, "align": st_align, "eval-recon": st_eval_recon, "split": st_split,
    "merge": st_merge, "evaluate": st_evaluate,
    "masks": st_masks, "flow": st_flow, "preprocess": st_preprocess, "import-hand-masks": st_import_hand_masks, "camera": st_camera, "tracks": st_tracks, "motion": st_motion,
    "eval-motion": st_eval_motion,
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="artrec")
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--config", action="append", default=None)
    ap.add_argument("--scene")
    ap.add_argument("--out")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--preprocess", help="thư mục tiền xử lý (mặc định <out>/preprocess)")
    ap.add_argument("--hand_src", help="thư mục mask tay có sẵn của dataset (import-hand-masks)")
    # adapter
    ap.add_argument("--view"); ap.add_argument("--meta_json"); ap.add_argument("--partnet")
    ap.add_argument("--frames", default="sample"); ap.add_argument("--max_frames", type=int)
    ap.add_argument("--video"); ap.add_argument("--source_preprocess", help="exp_results/preprocessing/<scene> của dataset iTACO real"); ap.add_argument("--src")
    ap.add_argument("--joint_csv", default="book_joint_states.csv"); ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float); ap.add_argument("--n", type=int, default=30); ap.add_argument("--prompt")
    ap.add_argument("--n_pairs", type=int, default=12)
    # recon
    ap.add_argument("--t_ref"); ap.add_argument("--setup", choices=["A", "B", "C"])
    ap.add_argument("--seeds", type=int, nargs="*"); ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--methods", nargs="*"); ap.add_argument("--align_method", default="icp_vis")
    ap.add_argument("--method", default="xpart"); ap.add_argument("--parts", default="xpart")
    ap.add_argument("--mesh_dir", default="mesh"); ap.add_argument("--prepare_only", action="store_true")
    return ap


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config or [DEFAULT_CFG])
    set_seed(cfg.get("seed", 0))
    STAGES[a.stage](a, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
