"""Tạo một view giả theo format iTACO sim (theo đúng quy ước trong video2articulation/utils.py) rồi chạy adapter.

Kiểm: adapter đảo đúng phép đổi camera/actor, khớp fit lại đúng, và tiêu chí chiếu lại M1 đạt trên dữ liệu giả.
"""
import pickle

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from artrec.adapters import itaco_sim
from artrec.geometry.joints import axis_angle_error, line_distance, REVOLUTE, PRISMATIC
from artrec.geometry.se3 import GL_TO_CV, inv_T, make_T
from artrec.scene import GroundTruth, Scene, fid, BASE
from artrec.synth import make_object, render, look_at

import pytest


def _to_pose7(T):
    q = Rotation.from_matrix(T[:3, :3]).as_quat()      # xyzw
    return np.concatenate([T[:3, 3], [q[3], q[0], q[1], q[2]]])  # w x y z


def make_fake_itaco(root, kind, T=14, H=60, W=80, depth_uint16=True):
    """Vật synth đặt trong 'SAPIEN world' qua một pose base bất kỳ; xuất camera_pose, actor_pose, depth, segment."""
    view = root / "Cabinet" / "1234" / "joint_0_bg" / "view_0"
    for d in ["rgb", "depth", "segment", "sample_rgb"]:
        (view / d).mkdir(parents=True)
    boxes, joint = make_object(kind)
    q = np.linspace(0, np.deg2rad(60) if kind == REVOLUTE else 0.12, T)
    K = np.array([[W * 0.9, 0, W / 2 - 0.5], [0, W * 0.9, H / 2 - 0.5], [0, 0, 1.0]])
    # base pose trong SAPIEN world (bất kỳ) => object frame của synth = base frame
    B = make_T(Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix(), np.array([0.3, -0.2, 0.5]))
    o2l = itaco_sim.object2label(_to_pose7(B))
    label_from_synth = o2l @ B    # synth world -> label
    cam_poses, base_poses, door_poses = [], [], []
    for t in range(T):
        a = np.deg2rad(-20 + 25 * t / (T - 1))
        C_syn = look_at(np.array([0.9 * np.sin(a), -0.3, -0.9 * np.cos(a)]), np.zeros(3))
        part_T = {2: joint.A(q[t])}
        depth, lab, rgb = render(boxes, part_T, C_syn, K, H, W, background=True)
        # camera->SAPIEN world (OpenGL), rồi ngược phép hoán vị cột của precompute_camera2label
        c2w_cv = B @ inv_T(C_syn)
        c2w_gl = c2w_cv @ GL_TO_CV
        R_gl = c2w_gl[:3, :3]
        R_sap = np.zeros((3, 3))
        # R_gl = R_sap[:, [1,2,0]] * [-1,1,-1]  =>  R_sap[:,1] = -R_gl[:,0], R_sap[:,2] = R_gl[:,1], R_sap[:,0] = -R_gl[:,2]
        R_sap[:, 1] = -R_gl[:, 0]
        R_sap[:, 2] = R_gl[:, 1]
        R_sap[:, 0] = -R_gl[:, 2]
        cam_poses.append(_to_pose7(make_T(R_sap, c2w_gl[:3, 3])))
        base_poses.append(_to_pose7(B))
        door_poses.append(_to_pose7(B @ joint.A(q[t])))
        Image.fromarray(rgb).save(view / "rgb" / f"{fid(t)}.jpg", quality=95)
        if t % 1 == 0:
            Image.fromarray(rgb).save(view / "sample_rgb" / f"{fid(t)}.jpg")
        d = (depth * 1000).astype(np.uint16) if depth_uint16 else depth
        np.savez(view / "depth" / f"{fid(t)}.npz", a=d)
        seg = np.where(lab == 1, 6, np.where(lab == 2, 7, 0)).astype(np.int32)
        np.savez(view / "segment" / f"{fid(t)}.npz", a=seg)
    np.save(view / "camera_pose.npy", np.array(cam_poses))
    np.save(view / "intrinsics.npy", K)
    with open(view.parent / "actor_pose.pkl", "wb") as f:
        pickle.dump({"actor_6": np.array(base_poses), "actor_7": np.array(door_poses)}, f)
    # GT khớp trong hệ label
    from artrec.geometry.se3 import apply_T
    u_l = label_from_synth[:3, :3] @ joint.axis
    p_l = apply_T(label_from_synth, joint.pivot[None])[0]
    return view, (u_l, p_l, q)


@pytest.mark.parametrize("kind", [REVOLUTE, PRISMATIC])
def test_itaco_sim_adapter_roundtrip(tmp_path, kind):
    view, (u, p, q) = make_fake_itaco(tmp_path / "raw", kind)
    out = tmp_path / "scene"
    checks = itaco_sim.convert(view, out)
    assert checks["moving_actors"] == ["actor_7"]
    gt = GroundTruth(out / "gt", allow=True)
    j = gt.joints[2]
    assert j.type == kind
    assert axis_angle_error(j.axis, u) < 1e-6
    if kind == REVOLUTE:
        assert line_distance(j.pivot, j.axis, p, u) < 1e-6
    assert np.allclose(np.abs(j.q), q, atol=1e-6)
    sc = Scene(out)
    assert sc.n_frames == len(q) and (gt.labels(0) == BASE).any()
    r = itaco_sim.reprojection_check(out, n_pairs=12)
    assert r["pass"], r
    # ảnh 80x60 + lấy pixel gần nhất trên mặt nghiêng => vài mm; sai quy ước trục sẽ cho sai số cỡ chục cm
    assert r["median_of_medians_m"] < 0.005
