"""Grasp planner (taskloop.grasp_plan) on the measured Inspire hand table: CPU only, no MuJoCo."""

from __future__ import annotations

import math

import numpy as np
import pytest

from agentic_humanoids.taskloop.grasp_plan import BoxTarget, GraspPlanConfig, hand_model, plan_grasp, plan_grasp_forced


@pytest.fixture(scope="module")
def hm():
    return hand_model()


@pytest.fixture(scope="module")
def cfg():
    return GraspPlanConfig.from_yaml()


def _box(x=0.45, y=-0.1, size=0.055, support=0.0, yaw=0.0, mass=None):
    return BoxTarget(center_rb=(x, y, support + size / 2), extents_m=(size, size, size), yaw_rad=yaw, mass_kg=mass)


def test_floor_box_top_refused_side_planned(hm, cfg):
    p = plan_grasp(_box(), hm, cfg)
    assert p.feasible and p.approach == "side" and p.hand == "right"
    assert "refused: top" in p.reason and "below its pinch centre" in p.reason
    assert p.expected_contacts[0] == "thumb" and len(p.expected_contacts) >= cfg.min_contacts
    # the lowest hand point stays above the floor by the configured clearance
    assert p.grasp_point_rb[2] - p.checks["hand_below_pinch_m"] >= cfg.support_clearance_m - 1e-6


def test_hand_follows_box_side(hm, cfg):
    assert plan_grasp(_box(y=0.12), hm, cfg).hand == "left"
    assert plan_grasp(_box(y=-0.12), hm, cfg).hand == "right"


def test_wrist_pose_puts_pinch_on_grasp_point(hm, cfg):
    p = plan_grasp(_box(yaw=0.3), hm, cfg)
    R = np.asarray(p.wrist_rot_rb)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-5) and abs(np.linalg.det(R) - 1) < 1e-5
    fp = p.checks["footprint_m"]
    pinch = hm.pinch_at(p.checks["closure_contact"], fp) * np.array([1, -1 if p.hand == "left" else 1, 1])
    assert np.allclose(np.asarray(p.wrist_pos_rb) + R @ pinch, p.grasp_point_rb, atol=1e-4)


def test_palm_yaw_aligned_to_box_faces(hm, cfg):
    yaw = math.radians(20)
    p = plan_grasp(_box(yaw=yaw), hm, cfg)
    rel = (p.approach_yaw_rad - yaw) % (math.pi / 2)
    assert min(rel, math.pi / 2 - rel) < 1e-4


def test_close_target_past_contact_past_preshape(hm, cfg):
    p = plan_grasp(_box(), hm, cfg)
    c = p.checks
    assert c["closure_preshape"] < c["closure_contact"] < c["closure_target"]
    assert p.preshape_registers[3] > p.contact_registers[3] > p.close_registers[3]  # 1000 = open
    assert p.close_targets["index"] == p.close_registers[3]


@pytest.mark.parametrize("size,why", [(0.2, "larger than the measured hand table"), (0.09, "> hand opening")])
def test_too_big_refused(hm, cfg, size, why):
    p = plan_grasp(_box(size=size), hm, cfg)
    assert not p.feasible and why in p.reason


def test_too_heavy_refused(hm, cfg):
    p = plan_grasp(_box(mass=2.0), hm, cfg)
    assert not p.feasible and "needs" in p.reason and "squeeze" in p.reason


def test_table_box_uses_table_as_support(hm, cfg):
    p = plan_grasp(_box(support=0.40), hm, cfg)
    assert p.feasible and p.grasp_point_rb[2] > 0.40


def test_forced_top_on_floor_is_infeasible(hm, cfg):
    p = plan_grasp_forced(_box(), hm, cfg, "top")
    assert not p.feasible and p.approach == "top"


def test_side_box_behind_robot_has_no_side_face(hm, cfg):
    p = plan_grasp_forced(_box(x=-0.3, y=0.0), hm, GraspPlanConfig(max_approach_yaw_deg=10.0, approach_order=["side"]), "side")
    assert p.feasible or "bearing" in p.reason or "pinch" in p.reason


def test_scene_config_box_out_of_head_view():
    """Default box ~2 m away at a bearing outside the head camera's horizontal half field of view."""
    from agentic_humanoids.sim.sim_robot_scene import SceneConfig

    c = SceneConfig()
    half_hfov = math.degrees(math.atan(0.5 * c.cam_width / c.cam_fy))
    bearing = math.degrees(math.atan2(c.box_xy[1], c.box_xy[0]))
    assert 1.8 <= math.hypot(*c.box_xy) <= 2.2 and abs(bearing) > half_hfov + 10
    assert 0.05 <= c.box_size[0] <= 0.06 and 0.1 <= c.box_mass_kg <= 0.3 and c.box_friction <= 0.8


def test_force_set_from_needed_squeeze(hm, cfg):
    """The plan sets FORCE_SET to the squeeze the (assumed) mass needs; the hand stops pressing there."""
    p = plan_grasp(_box(), hm, cfg)  # perception cannot weigh: assumed_mass_kg
    need = p.checks["squeeze_needed_n"]
    fs = p.force_set_registers[0]
    assert len(p.force_set_registers) == 6 and cfg.force_limit_registers <= fs <= cfg.force_max_registers
    assert fs >= need * cfg.force_register_per_n - 1
    assert p.grip_force_n >= need - 1e-6


def test_grip_capped_by_force_register_range():
    c = GraspPlanConfig(squeeze_force_n={0.1: 30.0}, squeeze_closure=0.1)
    assert c.grip_n() == round(c.force_max_registers / c.force_register_per_n, 3)


def test_squeeze_targets_from_measured_contact(hm, cfg):
    from agentic_humanoids.taskloop.grasp_plan import squeeze_targets

    p = plan_grasp(_box(), hm, cfg)
    out = squeeze_targets(p, {3: 600, 4: 50}, [0, 0, 0, 0, 200, 0])
    assert out[3] == 600 - p.squeeze_registers[3] and out[4] == 0 and out[0] == 0  # clamped at 0, others kept


def test_demo_box_feasible_for_assumed_mass_at_measured_grip(hm, cfg):
    """Perception cannot weigh: the demo box is planned for assumed_mass_kg, and the measured squeeze table at
    squeeze_closure must cover it; FORCE_SET then caps the squeeze at what that mass needs."""
    p = plan_grasp(_box(), hm, cfg)
    need = cfg.assumed_mass_kg * 9.81 * cfg.safety_factor / (2 * cfg.friction_assumed)
    assert p.feasible and abs(p.checks["squeeze_needed_n"] - round(need, 2)) < 0.01
    assert cfg.grip_n() >= need and p.grip_force_n == pytest.approx(p.force_set_registers[0] / cfg.force_register_per_n, abs=1e-3)


def test_lower_squeeze_closure_refuses_on_force(hm):
    """At squeeze 0.12 the rig measured 4.99 N (min over frictions / solvers) < 5.89 N needed for 0.3 kg."""
    c = GraspPlanConfig.from_yaml().model_copy(update={"squeeze_closure": 0.12})
    p = plan_grasp(_box(), hm, c)
    assert not p.feasible and "squeeze" in p.reason
