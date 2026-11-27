"""Render module: quaternion / joint-order unit tests (pure numpy, no GPU, no EGL)."""
import numpy as np
import pytest

pytest.importorskip("mujoco")  # the render package imports its MuJoCo scene (sonic env only)

from agentic_humanoids.render.joints import MJ_JOINT_ORDER, dc27_to_29, reorder_joints
from agentic_humanoids.render.quat import (quat_normalize, quat_rotate, quat_slerp_resample,
                                           quat_wxyz_to_xyzw, quat_xyzw_to_wxyz, rotmat_to_quat_wxyz)
from agentic_humanoids.render.core import MotionArrays


def test_joint_order_has_29_unique_names_and_waist_at_12_14():
    assert len(MJ_JOINT_ORDER) == 29 and len(set(MJ_JOINT_ORDER)) == 29
    assert MJ_JOINT_ORDER[12:15] == ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]


def test_dc27_to_29_inserts_zeros_at_13_14():
    q = np.arange(1, 28, dtype=float)[None]
    o = dc27_to_29(q)
    assert o.shape == (1, 29) and o[0, 13] == 0 and o[0, 14] == 0
    assert o[0, 12] == 13 and o[0, 15] == 14 and o[0, -1] == 27
    with pytest.raises(ValueError):
        dc27_to_29(np.zeros((2, 29)))


def test_reorder_roundtrip_and_missing():
    rng = np.random.default_rng(0)
    perm = list(rng.permutation(MJ_JOINT_ORDER))
    q = rng.normal(size=(4, 29))
    back = reorder_joints(reorder_joints(q, MJ_JOINT_ORDER, perm), perm, MJ_JOINT_ORDER)
    assert np.allclose(back, q)
    with pytest.raises(ValueError):
        reorder_joints(q, perm[:-1])


def test_xyzw_wxyz_inverse():
    q = np.random.default_rng(1).normal(size=(5, 4))
    assert np.allclose(quat_wxyz_to_xyzw(quat_xyzw_to_wxyz(q)), q)
    assert quat_xyzw_to_wxyz(np.array([0, 0, 0, 1.0])).tolist() == [1, 0, 0, 0]


def test_normalize_handles_zero():
    out = quat_normalize(np.array([[0.0, 0, 0, 0], [0, 3.0, 0, 4.0]]))
    assert out[0].tolist() == [1, 0, 0, 0] and np.allclose(np.linalg.norm(out, axis=1), 1)


def test_rotmat_quat_rotate_consistent():
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    q = rotmat_to_quat_wxyz(R)
    assert np.allclose(q, [np.cos(th / 2), 0, 0, np.sin(th / 2)])
    v = np.array([1.0, 2.0, 3.0])
    assert np.allclose(quat_rotate(q, v), R @ v)


def test_slerp_midpoint_and_hemisphere():
    q = np.array([[1.0, 0, 0, 0], [-np.cos(0.4), 0, 0, -np.sin(0.4)]])  # same rotation as +(cos .4, sin .4) (sign flipped)
    out = quat_slerp_resample(q, np.array([0.0, 1.0]), np.array([0.0, 0.5, 1.0, 2.0]))
    assert np.allclose(out[1], [np.cos(0.2), 0, 0, np.sin(0.2)])     # shortest path, not through -q
    assert np.allclose(out[3], out[2])                               # clamped past the end


def test_motion_arrays_validation_and_resample():
    T = 11
    q = np.zeros((T, 29)); q[:, 0] = np.linspace(0, 1, T)
    m = MotionArrays(q, np.zeros((T, 3)), np.tile([2.0, 0, 0, 0], (T, 1)), fps=10)
    assert np.allclose(m.root_quat[0], [1, 0, 0, 0]) and np.isclose(m.duration, 1.0)
    r = m.resample(np.array([0.0, 0.25, 0.5]))
    assert np.allclose(r.q[:, 0], [0, 0.25, 0.5])
    with pytest.raises(ValueError):
        MotionArrays(np.zeros((T, 27)), np.zeros((T, 3)), np.zeros((T, 4)), 10)
