"""real.press_point: the scripted press of a camera point (locate, plan, the walk loop, API-2 registration).

Tests that plan need the press bank (``runs/motiongen/bank/dc_real_v1``, built by ``scripts/real/g1_task.sh setup``).
"""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.real.config import REPO_ROOT, load_real_config
from agentic_humanoids.real.press_point import (
    button_geometry,
    locate,
    observe_point,
    plan_point,
    press_point,
    register_press_point,
    synthetic_observation,
)
from agentic_humanoids.schemas import SkillRequest

bank = pytest.mark.skipif(not (REPO_ROOT / "runs/motiongen/bank/dc_real_v1").exists(), reason="press bank not built")


class FakeRuntime:
    """A robot that walks ``gain`` x the commanded displacement and sees a fixed world point (motion frame at start)."""

    extra: dict = {}

    def __init__(self, point, cfg, gain=1.0):
        self.point, self.cfg, self.gain, self.moved, self.played = np.asarray(point, float), cfg, gain, np.zeros(3), []

    def observe(self):
        return synthetic_observation(self.point - self.moved, self.cfg)

    def walk(self, plan, step_dir):
        self.moved[:2] += self.gain * np.asarray(plan["displacement_m"], float)
        return {"measured_m": (self.gain * np.asarray(plan["displacement_m"], float)).round(4).tolist()}

    def play(self, reference_dir, servo_json, step_dir):
        self.played.append((reference_dir, servo_json))
        return {"metrics": {"touched": True, "tool_center_err_m": 0.01}}


def test_locate_recovers_the_point_from_a_leaning_robot():
    """Pixel + depth + the robot's own joints and IMU give the point in the feet's frame, also with the pelvis tilted
    and the waist turned (the camera rides on both)."""
    from agentic_humanoids.frames import Pose, quat_to_mat
    from agentic_humanoids.real.capture import dc_stance_q29, pelvis_pose_from_state
    from agentic_humanoids.real.encoder_offsets import offsets_rad

    cfg = load_real_config()
    q = dc_stance_q29()
    q[12] = 0.15  # waist yaw
    quat = np.array([np.cos(0.04), 0.0, np.sin(0.04), 0.0])  # pelvis pitched 4.6 deg forward
    pelvis, _ = pelvis_pose_from_state(q, quat)
    for point in ([0.70, 0.05, 0.75], [0.50, 0.10, 0.85]):
        obs = observe_point(point, Pose(pelvis.pos, pelvis.quat), q, cfg, q_read=q + offsets_rad(cfg))
        assert obs is not None
        assert np.allclose(locate(obs, cfg)["point"], point, atol=1e-6)
    assert abs(quat_to_mat(np.asarray(pelvis.quat))[0, 2]) > 0.05  # the pose really is tilted


def test_a_point_outside_the_image_is_not_observed():
    cfg = load_real_config()
    assert synthetic_observation([1.5, 0.0, 1.2], cfg) is None  # above the downward-looking camera's view
    assert synthetic_observation([0.33, -0.15, 0.95], cfg) is not None


def test_wall_button_has_no_table_in_front():
    g = button_geometry([0.33, -0.15, 0.95], load_real_config())
    assert g["table_z"] == 0.0 and g["table_edge_x"] == 0.33
    g = button_geometry([0.33, -0.15, 0.95], load_real_config(), table_z=0.90, table_edge_dx=0.05)
    assert g["table_z"] == 0.90 and abs(g["table_edge_x"] - 0.28) < 1e-9
    assert button_geometry([0.33, -0.15, 0.95], load_real_config(), table_z=0.90)["table_edge_x"] is None


@bank
def test_plan_point_in_reach_and_out_of_reach(tmp_path):
    cfg = load_real_config()
    p = plan_point(synthetic_observation([0.405, -0.15, 0.95], cfg), cfg, tmp_path / "a")
    assert p["status"] == "SUCCEEDED" and p["plan"]["approach"]["ok"] and p["plan"]["touch_check"]["valid"]
    assert np.allclose(p["point"], [0.405, -0.15, 0.95], atol=1e-3)
    far = plan_point(synthetic_observation([0.75, -0.15, 0.85], cfg), cfg, tmp_path / "b")
    assert far["status"] == "UNREACHABLE" and "plan" not in far
    left = plan_point(synthetic_observation([0.405, 0.18, 0.95], cfg), cfg, tmp_path / "c")
    assert left["status"] == "SUCCEEDED" and left["arm"] == "left"


@bank
def test_the_skill_walks_looks_again_and_presses(tmp_path):
    """Out of reach: one walk brings the point to the walk goal (the farthest stance it can be pressed from); a robot
    that walks 20 % short needs a second one; a low point gets a nearer goal (the reach at 0.80 m ends earlier)."""
    from agentic_humanoids.real.export import load_writer
    from agentic_humanoids.real.config import load_hosts

    dep = load_hosts().get("AH_SONIC_DEPLOY_DIR") if (REPO_ROOT / "configs/real/hosts.env").exists() else None
    if not dep:
        pytest.skip("no deploy checkout (hosts.env AH_SONIC_DEPLOY_DIR): the reference writer is needed to play")
    cfg, writer = load_real_config(), load_writer(dep)
    rt = FakeRuntime([0.75, -0.10, 0.82], cfg)
    rec = press_point(rt, cfg, tmp_path / "exact", writer)
    assert rec["status"] == "SUCCEEDED" and len(rec["walks"]) == 1 and len(rec["looks"]) == 2 and len(rt.played) == 1
    assert rec["looks"][0]["status"] == "UNREACHABLE" and rt.played[0][1] is not None  # the servo spec is played too
    assert rec["looks"][1]["hand_target"][0] in cfg.press_point.walk_goal_x_m and abs(rec["looks"][1]["hand_target"][1] + 0.10) < 0.01
    rt = FakeRuntime([0.72, -0.10, 0.85], cfg, gain=0.8)
    rec = press_point(rt, cfg, tmp_path / "short", writer)
    assert rec["status"] == "SUCCEEDED" and len(rec["walks"]) >= 2
    rt = FakeRuntime([0.80, -0.10, 0.80], cfg)
    rec = press_point(rt, cfg, tmp_path / "low", writer)
    assert rec["status"] == "SUCCEEDED" and len(rec["walks"]) == 1 and rec["looks"][1]["hand_target"][0] < 0.31


@bank
def test_a_point_too_low_is_refused_not_pressed(tmp_path):
    cfg = load_real_config()
    rt = FakeRuntime([0.405, -0.15, 0.70], cfg)
    rec = press_point(rt, cfg, tmp_path, None)
    assert rec["status"] == "ERROR" and rec["error"]["code"] == "TARGET_UNREACHABLE" and not rt.played


@bank
def test_api2_runs_the_registered_skill(tmp_path):
    from agentic_humanoids.orchestrator.execute_skill import execute_skill, executor_path
    from agentic_humanoids.orchestrator.skill_executors import unregister_skill_executor
    from agentic_humanoids.real.config import load_hosts
    from agentic_humanoids.real.export import load_writer

    dep = load_hosts().get("AH_SONIC_DEPLOY_DIR") if (REPO_ROOT / "configs/real/hosts.env").exists() else None
    if not dep:
        pytest.skip("no deploy checkout (hosts.env AH_SONIC_DEPLOY_DIR)")
    cfg = load_real_config()
    register_press_point(cfg, load_writer(dep), out_root=tmp_path)
    try:
        assert executor_path("press_point") == "skill_executors:press_point"
        rt = FakeRuntime([0.405, -0.15, 0.95], cfg)
        res = execute_skill(SkillRequest(skill_id="press_point", request_id="t1"), rt)
        assert res.status.value == "SUCCEEDED" and res.metrics["n_walks"] == 0 and res.metrics["touched"] is True
        assert res.provenance.extra["press_point"]["looks"][0]["point"] == [0.405, -0.15, 0.95]
        bad = execute_skill(SkillRequest(skill_id="press_point", options={"yaw_rad": "left"}), rt)
        assert bad.status.value == "ERROR" and bad.error.code.value == "INVALID_REQUEST"
    finally:
        unregister_skill_executor("press_point")


@bank
def test_plan_only_step_from_a_capture_pixel(tmp_path):
    """RealPressExecutor plans press_point from a pixel of the capture: the centre of the synthetic cube's near face."""
    from agentic_humanoids.real.capture import synthetic_capture
    from agentic_humanoids.real.executor import RealPressExecutor
    from agentic_humanoids.real.runtime import RealTabletopPerceiver

    cfg = load_real_config()
    per = RealTabletopPerceiver(synthetic_capture((0.405, -0.15, 0.95)), cfg)
    obs = synthetic_observation([0.405, -0.15, 0.97], cfg)
    ex = RealPressExecutor(per, cfg, tmp_path, None)
    res = ex(SkillRequest(skill_id="press_point", options={"pixel": list(obs.pixel), "table_z": 0.90, "table_edge_dx_m": 0.05}), 0)
    assert res.status.value == "SUCCEEDED", res.error
    pp = res.provenance.extra["press_point"]
    assert np.allclose(pp["point"], [0.405, -0.15, 0.97], atol=0.01) and res.provenance.extra["executed_on_robot"] is False
    miss = ex(SkillRequest(skill_id="press_point"), 1)
    assert miss.status.value == "ERROR" and miss.error.code.value == "INVALID_REQUEST"
