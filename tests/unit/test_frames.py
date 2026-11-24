"""Tests for frames (issue 006)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R  # cross-check only (scipy exists in all envs)

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.frames import (
    HML3D_TO_ROBOT,
    Frame,
    FrameContext,
    Pose,
    cv_from_usd_camera,
    cv_pose_from_usd_pose,
    hml3d_from_world,
    make_robot_base,
    mat_to_quat,
    quat_angle,
    quat_from_yaw,
    quat_mul,
    quat_rotate,
    quat_to_mat,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    quat_yaw,
    transform_point,
    transform_points,
    transform_pose,
    transform_vector,
    world_from_hml3d,
)

RNG = np.random.default_rng(1)


def rand_pose():
    q = RNG.normal(size=4)
    return Pose(RNG.uniform(-5, 5, 3), q)


def test_quat_matches_scipy():
    for _ in range(50):
        q = RNG.normal(size=4)
        q /= np.linalg.norm(q)
        v = RNG.normal(size=3)
        r = R.from_quat(quat_wxyz_to_xyzw(q))
        assert np.allclose(quat_rotate(q, v), r.apply(v), atol=1e-12)
        assert np.allclose(quat_to_mat(q), r.as_matrix(), atol=1e-12)
        assert quat_angle(mat_to_quat(r.as_matrix()), q) < 1e-7
    a, b = RNG.normal(size=4), RNG.normal(size=4)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    ref = (R.from_quat(quat_wxyz_to_xyzw(a)) * R.from_quat(quat_wxyz_to_xyzw(b))).as_quat()
    assert quat_angle(quat_xyzw_to_wxyz(ref), quat_mul(a, b)) < 1e-7


def test_xyzw_roundtrip():
    q = RNG.normal(size=(5, 4))
    assert np.allclose(quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(q)), q)


def test_double_cover():
    q = quat_from_yaw(0.7)
    assert quat_angle(q, -q) < 1e-7
    assert Pose([0, 0, 0], q).almost_equal(Pose([0, 0, 0], -q))


def test_pose_compose_inverse_1000():
    for _ in range(1000):
        a, b = rand_pose(), rand_pose()
        assert (a @ a.inverse()).almost_equal(Pose.identity(), 1e-9)
        p = RNG.normal(size=3)
        assert np.allclose((a @ b).apply(p), a.apply(b.apply(p)), atol=1e-9)
        assert Pose.from_matrix(a.matrix()).almost_equal(a, 1e-9)


@pytest.mark.parametrize("f", list(Frame))
def test_roundtrip_all_frames_1000(f):
    ctx = FrameContext(
        pelvis_w=rand_pose(), camera_w=rand_pose(), hml3d_origin_w=rand_pose(), dc_gen_w=rand_pose()
    )
    for g in Frame:
        pts = RNG.uniform(-3, 3, (100, 3))
        back = transform_points(transform_points(pts, f, g, ctx), g, f, ctx)
        assert np.allclose(back, pts, atol=1e-9)
    for _ in range(20):
        p = rand_pose()
        assert transform_pose(
            transform_pose(p, f, Frame.WORLD, ctx), Frame.WORLD, f, ctx
        ).almost_equal(p, 1e-8)


def test_hml3d_matches_dc_rot_mat():
    # DC: smpl_keypoints = einsum('ij, ankj -> anki', rot_mat, kp)
    rot = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    assert np.array_equal(HML3D_TO_ROBOT, rot) and np.isclose(np.linalg.det(rot), 1.0)
    kp = RNG.normal(size=(2, 7, 22, 3))
    dc = np.einsum("ij, ankj -> anki", rot, kp)
    assert np.allclose(world_from_hml3d(kp), dc)
    assert np.allclose(hml3d_from_world(dc), kp)
    # y-up (hml) -> z-up (robot); z-forward (hml) -> x-forward (robot)
    assert world_from_hml3d([0, 1, 0]).tolist() == [0, 0, 1]
    assert world_from_hml3d([0, 0, 1]).tolist() == [1, 0, 0]


def test_robot_base_zero_roll_pitch():
    for _ in range(200):
        pel = rand_pose()
        rb = make_robot_base(pel)
        m = quat_to_mat(rb.quat)
        assert np.allclose(m[2], [0, 0, 1], atol=1e-12) and rb.pos[2] == 0
        assert np.allclose(rb.pos[:2], pel.pos[:2])
    yaw = 1.1
    pel = Pose(
        [1, 2, 0.8], quat_mul(quat_from_yaw(yaw), R.from_euler("y", 0.3).as_quat()[[3, 0, 1, 2]])
    )
    assert abs(float(quat_yaw(make_robot_base(pel).quat)) - yaw) < 0.05  # heading survives tilt
    # tilted pelvis x-axis in robot_base: forward stays forward
    assert np.allclose(
        transform_point(
            [1, 0, 0.8],
            Frame.ROBOT_BASE,
            Frame.WORLD,
            FrameContext(pelvis_w=Pose([0, 0, 0.8], quat_from_yaw(np.pi / 2))),
        ),
        [0, 1, 0.8],
        atol=1e-12,
    )


def test_robot_base_captured_vs_live():
    ctx = FrameContext(pelvis_w=Pose([0, 0, 0.8])).freeze_robot_base()
    moved = FrameContext(pelvis_w=Pose([3, 0, 0.8]), robot_base_w=ctx.robot_base_w)
    assert np.allclose(transform_point([1, 0, 1], "robot_base", "world", moved), [1, 0, 1])


def test_usd_cv_camera():
    assert np.allclose(cv_from_usd_camera([0, 0, -1]), [0, 0, 1])  # forward axis
    assert np.allclose(cv_from_usd_camera([0, 1, 0]), [0, -1, 0])  # up -> -y(down)
    p = cv_pose_from_usd_pose(Pose())
    assert np.allclose(p.rotate([0, 0, 1]), [0, 0, -1])
    ctx = FrameContext(camera_w=Pose([1, 2, 3], quat_from_yaw(0.4)))
    pt = [0.3, -0.2, 2.0]
    usd = transform_point(pt, Frame.CAMERA, Frame.CAMERA_USD, ctx)
    assert np.allclose(usd, [0.3, 0.2, -2.0])
    assert np.allclose(
        transform_point(usd, Frame.CAMERA_USD, Frame.WORLD, ctx),
        transform_point(pt, Frame.CAMERA, Frame.WORLD, ctx),
    )


def test_transform_vector_ignores_translation_and_missing_ctx_errors():
    ctx = FrameContext(pelvis_w=Pose([9, 9, 0.8], quat_from_yaw(np.pi / 2)))
    assert np.allclose(transform_vector([0, 0, 1], "world", "pelvis", ctx), [0, 0, 1])
    with pytest.raises(AHError) as ei:
        transform_point([0, 0, 0], "camera", "world", FrameContext())
    assert ei.value.code.value == "INVALID_REQUEST"
    with pytest.raises(AHError):
        transform_point([np.nan, 0, 0], "world", "world")
    with pytest.raises(ValueError):
        Frame("nope")


def test_pose_dict_roundtrip():
    p = rand_pose()
    assert Pose.from_dict(p.to_dict()).almost_equal(p, 1e-12)
