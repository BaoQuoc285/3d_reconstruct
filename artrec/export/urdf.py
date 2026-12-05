"""Xuất model.urdf (A7): base + mỗi part động nối thẳng vào base, giới hạn khớp = khoảng q quan sát. Không có mass, friction.

Quy ước: mesh part lưu ở trạng thái frame t_ref (world). URDF đặt joint origin tại pivot p (rpy 0), axis u.
Frame link con ở q_urdf = 0 trùng trạng thái q_ref (ta đặt q_urdf = q - q_ref), mesh con = mesh world - p.
=> FK: x_world(q_urdf) = A(q_urdf) x_ref. Giới hạn = [min, max] của q_t - q_ref.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..geometry.joints import Joint, REVOLUTE, PRISMATIC, joint_transform
from ..geometry.se3 import axis_angle_to_R
from ..meshio import write_obj


def write_urdf(out_dir: str | Path, meshes: dict[int, tuple[np.ndarray, np.ndarray]], joints: dict[int, Joint],
               t_ref: int, name: str = "object") -> Path:
    out_dir = Path(out_dir)
    (out_dir / "urdf_meshes").mkdir(parents=True, exist_ok=True)
    robot = ET.Element("robot", name=name)
    world = ET.SubElement(robot, "link", name="base")
    if 1 in meshes:
        write_obj(out_dir / "urdf_meshes" / "base.obj", *meshes[1])
        _visual(world, "urdf_meshes/base.obj", np.zeros(3))
    for k, j in sorted(joints.items()):
        if k not in meshes:
            continue
        ln = f"part_{k}"
        p = j.pivot if j.type == REVOLUTE else np.zeros(3)
        V, F = meshes[k]
        write_obj(out_dir / "urdf_meshes" / f"{ln}.obj", V - p, F)
        link = ET.SubElement(robot, "link", name=ln)
        _visual(link, f"urdf_meshes/{ln}.obj", np.zeros(3))
        jt = {REVOLUTE: "revolute", PRISMATIC: "prismatic"}.get(j.type, "fixed")
        je = ET.SubElement(robot, "joint", name=j.name or f"joint_{k}", type=jt)
        ET.SubElement(je, "parent", link="base")
        ET.SubElement(je, "child", link=ln)
        ET.SubElement(je, "origin", xyz=_v(p), rpy="0 0 0")
        if jt != "fixed":
            dq = j.q - j.q[t_ref]
            ET.SubElement(je, "axis", xyz=_v(j.axis))
            ET.SubElement(je, "limit", lower=f"{dq.min():.6f}", upper=f"{dq.max():.6f}", effort="0", velocity="0")
    path = out_dir / "model.urdf"
    ET.indent(robot)
    ET.ElementTree(robot).write(path, encoding="utf-8", xml_declaration=True)
    return path


def _v(x) -> str:
    return " ".join(f"{float(a):.6f}" for a in x)


def _visual(link, filename: str, xyz):
    for tag in ("visual", "collision"):
        e = ET.SubElement(link, tag)
        ET.SubElement(e, "origin", xyz=_v(xyz), rpy="0 0 0")
        g = ET.SubElement(e, "geometry")
        ET.SubElement(g, "mesh", filename=filename)


def fk_check(urdf_path: str | Path, meshes: dict[int, tuple[np.ndarray, np.ndarray]], joints: dict[int, Joint], t_ref: int,
             frames: list[int] | None = None) -> dict:
    """Tự parse URDF, tính FK (origin xyz + axis) và so với A(q_t - q_ref) áp lên mesh world. Trả sai số max (m)."""
    root = ET.parse(urdf_path).getroot()
    res = {}
    for je in root.findall("joint"):
        child = je.find("child").get("link")
        k = int(child.split("_")[1])
        j = joints[k]
        o = np.array([float(x) for x in je.find("origin").get("xyz").split()])
        ax = np.array([float(x) for x in je.find("axis").get("xyz").split()])
        V = meshes[k][0]
        V_local = V - (j.pivot if j.type == REVOLUTE else 0)
        errs = []
        for t in (frames if frames is not None else range(len(j.q))):
            qu = j.q[t] - j.q[t_ref]
            if je.get("type") == "revolute":
                Xu = V_local @ axis_angle_to_R(ax, qu).T + o
            else:
                Xu = V_local + o + qu * ax / np.linalg.norm(ax)
            A = joint_transform(j.type, j.axis, j.pivot, qu)
            Xw = V @ A[:3, :3].T + A[:3, 3]
            errs.append(float(np.abs(Xu - Xw).max()))
        res[k] = max(errs)
    return res


def yourdfpy_check(urdf_path: str | Path, joints: dict[int, Joint], t_ref: int) -> dict:
    """Load lại bằng yourdfpy (nếu có cài) và so pose link với A(q - q_ref) ở hai đầu giới hạn."""
    from yourdfpy import URDF

    robot = URDF.load(str(urdf_path), build_scene_graph=True, load_meshes=False)
    out = {}
    for k, j in joints.items():
        name = j.name or f"joint_{k}"
        for qv in (float((j.q - j.q[t_ref]).min()), float((j.q - j.q[t_ref]).max())):
            robot.update_cfg({name: qv})
            T = robot.get_transform(f"part_{k}", "base")
            p = j.pivot if j.type == REVOLUTE else np.zeros(3)
            A = joint_transform(j.type, j.axis, j.pivot, qv)
            # link frame ở q=0 là tịnh tiến p; pose kỳ vọng = A @ trans(p)
            Texp = A @ np.block([[np.eye(3), p[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
            out[f"{k}@{qv:.3f}"] = float(np.abs(T - Texp).max())
    return out
