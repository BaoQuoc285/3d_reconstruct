"""Mesh ground truth từng part từ URDF PartNet-Mobility, đưa về hệ label của iTACO.

Chép cách làm của video2articulation data_utils.sample_urdf_pcd + data.SimDataLoader.load_gt_pcd:
- cfg khớp: joint_id_list.txt + qpos.npy[0]  (trạng thái frame đầu của video gốc)
- link pose: robot.get_transform(link) (hệ base URDF), mesh visual: T_link @ visual.origin, có scale
- đổi sang hệ label: nhân R_zyx(90, 0, -90).
- link động: hậu duệ của joint_<id> (data_utils.descendant_links).
Cần yourdfpy + trimesh (cài trong môi trường chạy adapter trên Colab).
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from ..meshio import write_ply
from .itaco_sim import origin2label


def descendant_links(robot, joint_name: str) -> list[str]:
    start = robot.joint_map[joint_name].child
    q, seen = deque([start]), set()
    while q:
        link = q.popleft()
        if link in seen:
            continue
        seen.add(link)
        for j in robot.joint_map.values():
            if j.parent == link:
                q.append(j.child)
    return sorted(seen)


def export_part_meshes(partnet_dir: Path, info: dict, joint_dir: Path, out_dir: Path) -> dict:
    import trimesh
    from yourdfpy import URDF

    urdf_path = (partnet_dir / info["obj_id"] / "mobility.urdf").resolve()
    robot = URDF.load(str(urdf_path), mesh_dir=str(urdf_path.parent))
    names = [ln.strip() for ln in (joint_dir / "joint_id_list.txt").read_text().splitlines() if ln.strip()]
    qpos = np.load(joint_dir / "qpos.npy")
    vals = qpos[0]
    if len(names) != len(vals):
        raise ValueError(f"{len(names)} tên khớp nhưng {len(vals)} giá trị")
    robot.update_cfg(dict(zip(names, map(float, vals))))
    moving = set(descendant_links(robot, f"joint_{info['joint_id']}"))
    R = origin2label()[:3, :3]
    per_label: dict[int, list] = {1: [], 2: []}
    for link_name, link in robot.link_map.items():
        T_link = robot.get_transform(link_name)
        for vis in link.visuals:
            geom = vis.geometry.mesh
            if geom is None or not hasattr(geom, "filename"):
                continue
            p = Path(geom.filename)
            p = p if p.is_absolute() else (urdf_path.parent / p)
            if not p.exists():
                continue
            m = trimesh.load_mesh(str(p), process=False, force="mesh")
            if getattr(geom, "scale", None) is not None:
                m.apply_scale(geom.scale)
            m.apply_transform(T_link @ vis.origin)
            per_label[2 if link_name in moving else 1].append(m)
    stats = {"urdf": str(urdf_path), "qpos_shape": list(qpos.shape), "moving_links": sorted(moving)}
    for lbl, ms in per_label.items():
        if not ms:
            continue
        m = trimesh.util.concatenate(ms)
        V = np.asarray(m.vertices) @ R.T
        write_ply(out_dir / f"{lbl}.ply", V, np.asarray(m.faces))
        stats[f"label{lbl}_n_faces"] = int(len(m.faces))
    return stats
