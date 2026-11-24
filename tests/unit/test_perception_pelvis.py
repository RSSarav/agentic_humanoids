"""GPU-free tests of the C3p pelvis-pose estimator (perception/pelvis_pose.py) on exact synthetic RGB-D.

Real-render numbers (Isaac RTX: standing, 30 deg waist yaw, the orchestrator's press stance) are in
internal/results/phase3_M3B_tabletop.md.
"""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.common.errors import AHError, ErrorCode
from agentic_humanoids.frames import Pose, quat_from_axis_angle, quat_from_yaw, quat_mul
from agentic_humanoids.perception.camera import camera_pose_world
from agentic_humanoids.perception.config import CameraConfig, load_perception_config
from agentic_humanoids.perception.pelvis_pose import (
    Landmark,
    PelvisEstimate,
    estimate_pelvis_pose,
    make_pelvis_pose_provider,
    marker_landmark,
    pelvis_errors,
    pelvis_from_landmark,
    synthetic_wall_frame,
)


@pytest.fixture(scope="module")
def cfg():
    return load_perception_config()


def _tilted(x, y, yaw, roll=0.0, pitch=0.0):
    q = quat_mul(quat_from_yaw(yaw), quat_mul(quat_from_axis_angle([1, 0, 0], roll), quat_from_axis_angle([0, 1, 0], pitch)))
    return Pose([x, y, 0.76], q)


def test_pelvis_from_landmark_inverts_the_camera_chain():
    rng = np.random.default_rng(0)
    cam = CameraConfig()
    for _ in range(20):
        true = _tilted(*rng.uniform(-1, 1, 2), rng.uniform(-np.pi, np.pi), *rng.uniform(-0.05, 0.05, 2))
        q = np.zeros(29)
        q[12:15] = [rng.uniform(-0.6, 0.6), rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)]
        T_cw = camera_pose_world(true, q, cam).inverse()
        lm = Landmark("m", rng.uniform(-2, 2, 3), np.array([np.cos(a := rng.uniform(-3, 3)), np.sin(a), 0.0]))
        est = pelvis_from_landmark(T_cw.apply(lm.position_w), T_cw.rotate(lm.normal_w), lm, q, cam, true.quat)
        assert est.almost_equal(true, 1e-9) or np.allclose(est.matrix(), true.matrix(), atol=1e-9)


@pytest.mark.parametrize("waist_yaw", [0.0, np.radians(30.0)])
def test_estimator_on_synthetic_frames_marker_and_waist_yaw(cfg, waist_yaw):
    for x, y, h in ((0.0, 0.0, 0.0), (0.3, -0.2, 0.2), (-0.1, 0.4, -0.3)):
        f, lms = synthetic_wall_frame(cfg, Pose([x, y, 0.76], quat_from_yaw(h)), waist_yaw=waist_yaw)
        est = estimate_pelvis_pose(f, lms, cfg, "oracle")
        e = pelvis_errors(est, f)
        assert est.landmark == "marker_1" and e["pos_err_mm"] < 2.0 and e["yaw_err_deg"] < 0.1, e


def test_press_stance_uses_the_marker_because_the_button_is_out_of_view(cfg):
    # orchestrator press stance: button at robot_base (0.43, -0.20); camera ~0.35 m from the wall
    f, lms = synthetic_wall_frame(cfg, Pose([0.0, 0.0, 0.76]), standoff_m=0.355, button_y=-0.2, button_z=1.0)
    est = estimate_pelvis_pose(f, lms, cfg, "oracle")
    assert est.landmark == "marker_1" and est.tried["button_1"] == "not seen"
    assert pelvis_errors(est, f)["target_in_pelvis_err_mm"] < 2.0


def test_partly_visible_landmarks_are_rejected_typed(cfg):
    f, lms = synthetic_wall_frame(cfg, Pose([0.0, 0.0, 0.76]), standoff_m=0.355, button_y=0.0)  # marker cut by border
    with pytest.raises(AHError) as ei:
        estimate_pelvis_pose(f, lms, cfg, "oracle")
    assert ei.value.code == ErrorCode.PERCEPTION_FAILED
    assert ei.value.info.detail["tried"]["marker_1"].startswith("partly visible")


def test_gt_backend_is_rejected(cfg):
    f, lms = synthetic_wall_frame(cfg, Pose([0.0, 0.0, 0.76]))
    with pytest.raises(AHError) as ei:
        estimate_pelvis_pose(f, lms, cfg, "gt")
    assert ei.value.code == ErrorCode.INVALID_REQUEST


def test_button_only_scene_falls_back_to_the_button(cfg):
    f, lms = synthetic_wall_frame(cfg, Pose([0.1, 0.0, 0.76], quat_from_yaw(0.1)), marker=False)
    est = estimate_pelvis_pose(f, lms, cfg, "oracle")
    assert est.landmark == "button_1" and pelvis_errors(est, f)["pos_err_mm"] < 2.0


def test_imu_gravity_matters_for_a_tilted_pelvis(cfg):
    true = _tilted(0.0, 0.0, 0.0, roll=np.radians(2.0), pitch=np.radians(-3.0))
    f, lms = synthetic_wall_frame(cfg, true)
    imu = pelvis_errors(estimate_pelvis_pose(f, lms, cfg, "oracle"), f)
    lvl_cfg = load_perception_config(["pelvis_estimator.gravity=level"])
    lvl = pelvis_errors(estimate_pelvis_pose(f, lms, lvl_cfg, "oracle"), f)
    assert imu["pos_err_mm"] < 2.0 and lvl["pos_err_mm"] > 10.0


def test_provider_contract_for_the_orchestrator(cfg):
    f, lms = synthetic_wall_frame(cfg, Pose([0.2, -0.1, 0.76], quat_from_yaw(0.05)))
    seen = []
    prov = make_pelvis_pose_provider(lambda: f, lambda: lms, cfg, "oracle", on_estimate=lambda e, fr: seen.append(e))
    p = prov()
    assert isinstance(p, Pose) and isinstance(prov.last, PelvisEstimate) and len(seen) == 1
    assert np.linalg.norm(p.pos - f.robot.pelvis_w.pos) < 2e-3


def test_marker_sits_flat_on_the_wall_next_to_the_button(cfg):
    yaw = 0.3
    lm = marker_landmark([1.0, 0.0, 1.0], yaw, cfg, protrusion_m=0.015)
    d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    wall_front = np.array([1.0, 0.0, 1.0]) + 0.015 * d
    thick = cfg.objects["marker_1"].extents[0]
    assert np.isclose((lm.position_w - wall_front) @ d, -thick) and np.isclose(lm.position_w[2], 1.2)
    assert np.isclose((lm.position_w - wall_front) @ np.array([-np.sin(yaw), np.cos(yaw), 0.0]), 0.2)
    assert np.allclose(lm.normal_w, -d)
