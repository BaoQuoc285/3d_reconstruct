import numpy as np
import pytest

from artrec.geometry.joints import (Joint, REVOLUTE, PRISMATIC, joint_transform, screw_from_transform, fit_revolute,
                                    fit_prismatic, axis_angle_error, line_distance)
from artrec.geometry.registration import icp, icp_multistart, ransac_se3
from artrec.geometry.sampling import farthest_point_sampling, sample_mesh_surface
from artrec.geometry.se3 import (axis_angle_to_R, backproject, project, inv_T, apply_T, kabsch, make_T, quat_to_R,
                                 sim3_T)
from artrec.meshio import write_ply, read_ply, write_obj, read_obj
from artrec.synth import box_mesh, Box

rng = np.random.default_rng(0)


def rand_T():
    w = rng.normal(size=3)
    return make_T(axis_angle_to_R(w, np.linalg.norm(w)), rng.normal(size=3))


def test_inv_apply():
    T = rand_T()
    X = rng.normal(size=(20, 3))
    assert np.allclose(apply_T(inv_T(T), apply_T(T, X)), X)


def test_quat_order():
    # quay 90 độ quanh z
    s = np.sqrt(0.5)
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    assert np.allclose(quat_to_R(np.array([s, 0, 0, s]), "wxyz"), Rz)
    assert np.allclose(quat_to_R(np.array([0, 0, s, s]), "xyzw"), Rz)


def test_backproject_project_roundtrip():
    K = np.array([[500, 0, 32], [0, 500, 24], [0, 0, 1.0]])
    D = rng.uniform(0.5, 2, (48, 64)).astype(np.float32)
    X, uv = backproject(D, K)
    uv2, z = project(X, K)
    assert np.allclose(uv2, uv, atol=1e-6) and np.allclose(z, D[uv[:, 1], uv[:, 0]], atol=1e-6)


def test_joint_revolute_fixes_axis_points():
    u, p = np.array([0, 1.0, 0]), np.array([0.3, 0, -0.2])
    A = joint_transform(REVOLUTE, u, p, 0.7)
    pts = p + np.outer(np.linspace(-1, 1, 5), u)
    assert np.allclose(apply_T(A, pts), pts)
    # A(a) A(b) = A(a+b), A(-q) = A(q)^-1
    assert np.allclose(joint_transform(REVOLUTE, u, p, 0.3) @ joint_transform(REVOLUTE, u, p, 0.4), A)
    assert np.allclose(joint_transform(REVOLUTE, u, p, -0.7), inv_T(A))


def test_joint_prismatic():
    u = np.array([1.0, 1.0, 0]) / np.sqrt(2)
    A = joint_transform(PRISMATIC, u, np.zeros(3), 0.1)
    assert np.allclose(A[:3, 3], 0.1 * u) and np.allclose(A[:3, :3], np.eye(3))


def test_screw_roundtrip():
    u, p = np.array([0.2, 0.9, 0.1]), np.array([0.5, -0.1, 0.3])
    u = u / np.linalg.norm(u)
    M = joint_transform(REVOLUTE, u, p, 0.9)
    u2, th, p2, d = screw_from_transform(M)
    assert axis_angle_error(u2, u) < 1e-8 and abs(th - 0.9) < 1e-8 and abs(d) < 1e-9
    assert line_distance(p2, u2, p, u) < 1e-8


def test_fit_revolute_prismatic():
    u, p = np.array([0, 0, 1.0]), np.array([0.1, 0.2, 0])
    qs = np.linspace(0, 1.2, 8)
    Ms = [joint_transform(REVOLUTE, u, p, q) for q in qs]
    u2, p2, th = fit_revolute(Ms)
    assert axis_angle_error(u2, u) < 1e-8 and line_distance(p2, u2, p, u) < 1e-8
    assert np.allclose(np.abs(th), qs, atol=1e-8)
    Ms = [joint_transform(PRISMATIC, u, p, q) for q in np.linspace(0, 0.3, 6)]
    u3, d = fit_prismatic(Ms)
    assert axis_angle_error(u3, u) < 1e-8 and np.allclose(np.abs(d), np.linspace(0, 0.3, 6))


def test_kabsch_sim3():
    P = rng.normal(size=(50, 3))
    T = rand_T()
    Q = 1.7 * P @ T[:3, :3].T + T[:3, 3]
    s, R, t = kabsch(P, Q, with_scale=True)
    assert abs(s - 1.7) < 1e-9 and np.allclose(R, T[:3, :3]) and np.allclose(t, T[:3, 3])


def test_icp_recovers_small_offset():
    V, F = box_mesh(Box(np.zeros(3), np.array([0.3, 0.2, 0.1]), 1, (0, 0, 0)))
    P, _ = sample_mesh_surface(V, F, 3000, seed=1)
    T = sim3_T(1.1, axis_angle_to_R(np.array([0, 0, 1.0]), 0.1), np.array([0.02, -0.01, 0.03]))
    Q = apply_T(T, P)
    Test, err = icp(P, Q, with_scale=True, trim=1.0, iters=100)
    assert err < 2e-3
    assert np.allclose(apply_T(Test, P), Q, atol=5e-3)


def test_icp_multistart_large_rotation():
    V, F = box_mesh(Box(np.zeros(3), np.array([0.3, 0.15, 0.05]), 1, (0, 0, 0)))
    P, _ = sample_mesh_surface(V, F, 2000, seed=2)
    T = sim3_T(2.0, axis_angle_to_R(np.array([1.0, 0.3, 0.2]), 2.5), np.array([1.0, 2.0, 3.0]))
    Q = apply_T(T, P)
    Test, err, _ = icp_multistart(P, Q, with_scale=True, iters=60, trim=1.0)
    assert np.median(np.linalg.norm(apply_T(Test, P) - Q, axis=1)) < 0.01


def test_ransac_se3_outliers():
    P = rng.normal(size=(200, 3))
    T = rand_T()
    Q = apply_T(T, P)
    Q[:60] += rng.normal(0, 1, (60, 3))
    Test, inl = ransac_se3(P, Q, thresh=0.01, iters=300)
    assert inl[60:].all() and inl[:60].sum() < 3 and np.allclose(Test, T, atol=1e-6)


def test_fps_spread():
    X = rng.uniform(size=(2000, 3))
    idx = farthest_point_sampling(X, 64)
    assert len(set(idx.tolist())) == 64


def test_ply_obj_roundtrip(tmp_path):
    V, F = box_mesh(Box(np.zeros(3), np.ones(3), 1, (0, 0, 0)))
    write_ply(tmp_path / "a.ply", V, F, labels=np.arange(len(V)))
    d = read_ply(tmp_path / "a.ply")
    assert np.allclose(d["V"], V) and np.array_equal(d["F"], F) and np.array_equal(d["label"], np.arange(len(V)))
    write_obj(tmp_path / "a.obj", V, F)
    V2, F2 = read_obj(tmp_path / "a.obj")
    assert np.allclose(V2, V, atol=1e-6) and np.array_equal(F2, F)
