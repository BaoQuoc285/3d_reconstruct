"""M3-M6 trên scene giả lập, thay output model bằng mesh GT có nhiễu (không chạy model)."""
import numpy as np
import pytest

from artrec.export.urdf import write_urdf, fk_check
from artrec.geometry.joints import REVOLUTE, PRISMATIC, part_transform
from artrec.geometry.sampling import sample_mesh_surface, nn_dist
from artrec.geometry.se3 import apply_T, axis_angle_to_R, sim3_T
from artrec.meshio import read_mesh, subdivide, concat_meshes, read_ply
from artrec.recon.align import align_mesh, scale_center_error
from artrec.recon.gen_input import omni_normalize, omni_denormalize, write_gen_inputs, select_t_ref
from artrec.recon.merge import filter_free_space, collision_rate, tsdf_part, merge_measured_generated, inside_mesh
from artrec.recon.part_split import split_nearest, boxes_from_points, assign_parts_to_boxes, pca_frame
from artrec.recon.state_fusion import fuse
from artrec.scene import Scene, GroundTruth
from artrec.synth import make_scene, box_mesh, Box

T_REF = 0


@pytest.fixture(scope="module", params=[REVOLUTE, PRISMATIC])
def setup(tmp_path_factory, request):
    root = make_scene(tmp_path_factory.mktemp(request.param) / "scene", kind=request.param, T=8, H=96, W=128)
    sc = Scene(root)
    gt = GroundTruth(root / "gt", allow=True)
    fz = fuse(sc, gt, T_REF, voxel=0.004)
    meshes = {k: subdivide(*read_mesh(gt.part_mesh_path(k)), levels=3) for k in gt.part_ids()}
    meshes = {k: (apply_T(part_transform(gt.joints, k, T_REF, t_from=0), V), F) for k, (V, F) in meshes.items()}
    return root, sc, gt, fz, meshes


def test_omni_normalize_matches_inference_py():
    X = np.random.default_rng(0).uniform(-3, 5, (500, 3)) * [1, 2, 0.5]
    Xn, norm = omni_normalize(X)
    assert np.isclose(np.ptp(Xn, 0).max(), 1.96) and np.allclose((Xn.min(0) + Xn.max(0)) / 2, 0)
    assert np.allclose(omni_denormalize(Xn, norm), X)


def test_gen_inputs(tmp_path, setup):
    root, sc, gt, fz, _ = setup
    info = write_gen_inputs(tmp_path, sc.rgb(T_REF), gt.labels(T_REF), fz["xyz"], n_points=512)
    from PIL import Image
    im = np.array(Image.open(tmp_path / "image.png"))
    assert im.shape[2] == 4 and set(np.unique(im[..., 3])) <= {0, 255}
    P = read_ply(tmp_path / "cond_norm.ply")["V"]
    assert len(P) == 512 and np.abs(P).max() <= 0.98 + 1e-6
    assert select_t_ref(gt, "first") == 0 and select_t_ref(gt, "max_q") == sc.n_frames - 1


def _fake_generation(meshes, rng, noise=0.002):
    """'Output model': mesh GT toàn vật, chuẩn hóa như Omni, thêm nhiễu nhỏ."""
    V, F = concat_meshes(list(meshes.values()))
    Vn, norm = omni_normalize(V)
    return Vn + rng.normal(0, noise, Vn.shape), F, norm


@pytest.mark.parametrize("method", ["denorm", "icp", "icp_vis"])
def test_align_methods(setup, method):
    root, sc, gt, fz, meshes = setup
    Vn, F, norm = _fake_generation(meshes, np.random.default_rng(1))
    # lệch phép chuẩn hóa như khi điểm điều kiện thiếu mặt sau: tâm sai 1 cm
    norm = dict(norm, center=(np.array(norm["center"]) + 0.01).tolist())
    T, info = align_mesh(Vn, F, fz["xyz"], method, norm=norm, cameras=gt.cameras, K=sc.K, HW=(sc.H, sc.W),
                         n_samples=8000)
    G = np.vstack([sample_mesh_surface(*m, 8000)[0] for m in meshes.values()])
    e = scale_center_error(apply_T(T, sample_mesh_surface(Vn, F, 8000)[0]), G)
    assert e["scale_err_x_Lmax_m"] < 0.02, e
    if method != "denorm":
        assert info["measured_to_mesh_median_m"] < 0.006, info


def test_align_multistart_image_only(setup):
    root, sc, gt, fz, meshes = setup
    V, F = concat_meshes(list(meshes.values()))
    # 'Hunyuan3D-2.1': hệ, scale tùy ý
    Ts = sim3_T(3.0, axis_angle_to_R(np.array([0.3, 1.0, -0.2]), 2.2), np.array([0.5, -1.0, 2.0]))
    Vg = apply_T(Ts, V)
    T, info = align_mesh(Vg, F, fz["xyz"], "multistart")
    G = np.vstack([sample_mesh_surface(*m, 6000)[0] for m in meshes.values()])
    e = scale_center_error(apply_T(T, sample_mesh_surface(Vg, F, 6000)[0]), G)
    assert info["measured_to_mesh_median_m"] < 0.006 and e["scale_err_x_Lmax_m"] < 0.02, (info, e)


def test_split_nearest_and_boxes(setup):
    root, sc, gt, fz, meshes = setup
    V, F = concat_meshes(list(meshes.values()))
    parts = split_nearest(V, F, fz["xyz"], fz["label"])
    assert set(parts) == {1, 2}
    true_lab = np.concatenate([np.full(len(m[0]), k) for k, m in meshes.items()])
    from artrec.recon.part_split import label_vertices_nearest
    acc = (label_vertices_nearest(V, fz["xyz"], fz["label"]) == true_lab).mean()
    # Baseline có lỗi thật: mặt base bị cửa đóng che (t_ref=0) gần điểm đo của cửa hơn => gán nhầm (đo được ~85%).
    assert acc > 0.8, acc
    R = pca_frame(fz["xyz"])
    boxes = boxes_from_points(fz["xyz"], fz["label"], margin=0.01, R=R)
    assign, _ = assign_parts_to_boxes([(meshes[k][0] @ R.T, meshes[k][1]) for k in (2, 1)], boxes)
    assert assign[2] == [0] and assign[1] == [1]


def test_free_space_filter_removes_inflated(setup):
    root, sc, gt, fz, meshes = setup
    big = subdivide(*box_mesh(Box(np.zeros(3), np.array([0.26, 0.26, 0.21]), 1, (0, 0, 0))), levels=3)
    (V2, F2), st = filter_free_space(*big, 1, gt, sc.depths(), sc.K, T_REF, tau=0.02, min_filter_px=1)
    assert st["removed_faces"] > 0.2 * len(big[1])


def test_collision_and_inside(setup):
    root, sc, gt, fz, meshes = setup
    assert inside_mesh(np.zeros((1, 3)), *meshes[1], tol=0.005, n_samples=20000)[0]
    assert not inside_mesh(np.array([[0, 0, -1.0]]), *meshes[1], tol=0.005, n_samples=20000)[0]
    c = collision_rate(meshes[2], 2, meshes[1], gt, T_REF, tol=0.005, n_points=2000, inside_samples=20000)
    assert c["max"] < 0.02, c


def test_tsdf_and_merge(setup):
    root, sc, gt, fz, meshes = setup
    for k in gt.part_ids():
        P = fz["xyz"][fz["label"] == k]
        b = np.stack([P.min(0) - 0.03, P.max(0) + 0.03])
        Vm, Fm = tsdf_part(sc, gt, k, T_REF, b, voxel=0.006, trunc=0.024)
        assert len(Fm) > 50
        S = sample_mesh_surface(Vm, Fm, 5000)[0]
        G = sample_mesh_surface(*meshes[k], 40000)[0]
        assert np.median(nn_dist(S, G)[0]) < 0.006, k
        (Vo, Fo), info = merge_measured_generated((Vm, Fm), meshes[k], gen_min_dist=0.01)
        assert info["kept_generated_faces"] > 0 and len(Fo) > len(Fm)


def test_urdf_fk(tmp_path, setup):
    root, sc, gt, fz, meshes = setup
    p = write_urdf(tmp_path, meshes, gt.joints, T_REF)
    err = fk_check(p, meshes, gt.joints, T_REF)
    assert max(err.values()) < 1e-5, err
    try:
        from artrec.export.urdf import yourdfpy_check
        e2 = yourdfpy_check(p, gt.joints, T_REF)
        assert max(e2.values()) < 1e-5, e2
    except ImportError:
        pass
