"""rotate_wrist (wave2): mechanical wrist reference + API-2 execution on the kinematic fakes. No GPU.

Covers: the reference holds every other joint, starts at the current pose, follows a minimum-jerk profile within the
speed limit and clamps to the G1 MJCF limits; the API-2 registry path (``execute_skill``) validates and runs it without
a reset; relative vs absolute targets; a fall; the ground fix is not applied twice; in a pick runtime an attached object
turns with the palm and the motion becomes ``last_reference`` for a later place.
Run: .envs/sonic/bin/python -m pytest -q tests/unit/test_rotate_wrist.py
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import yaml

from agentic_humanoids.frames import Pose
from agentic_humanoids.orchestrator.execute_skill import execute_skill, validate_request
from agentic_humanoids.orchestrator.fakes import KinematicRuntime, make_fake_runtime
from agentic_humanoids.orchestrator.skill_executors import registered_skills
from agentic_humanoids.orchestrator.wrist import (
    RotateWristConfig,
    WristProbeConfig,
    build_wrist_motion,
    load_rotate_wrist_config,
    min_jerk,
    plan_wrist_command,
    profile_duration_s,
    wrist_joint_index,
)
from agentic_humanoids.schemas import SkillRequest
from agentic_humanoids.schemas.g1 import JOINT_LOWER, JOINT_UPPER

CFG = RotateWristConfig(config_version=1)


def req(**options) -> SkillRequest:
    return SkillRequest(skill_id="rotate_wrist", options=options, seed=0)


def test_registered_as_api2_skill_and_validated():
    from agentic_humanoids.orchestrator.executors import kind_for_skill

    # G1: dispatched by its catalogue executor kind (configs/skills.yaml), no longer by the import-time override layer
    assert kind_for_skill("rotate_wrist")[0].name == "mechanical"
    assert validate_request(req(side="right", axis="roll", angle_deg=90)) == ("rotate_wrist", None)
    for bad, reason in [({"side": "middle", "axis": "roll", "angle_deg": 1}, "bad_side"),
                        ({"side": "left", "axis": "spin", "angle_deg": 1}, "bad_axis"),
                        ({"side": "left", "axis": "roll"}, "missing_angle"),
                        ({"side": "left", "axis": "roll", "angle_deg": 1, "target_deg": 2}, "missing_angle"),
                        ({"side": "left", "axis": "roll", "angle_deg": float("nan")}, "non_finite_angle"),
                        ({"side": "left", "axis": "roll", "angle_deg": 181}, "angle_out_of_range")]:  # fmt: skip
        r = execute_skill(req(**bad), make_fake_runtime())
        assert (r.status.value, r.error.code.value, r.error.detail["reason"]) == ("ERROR", "INVALID_REQUEST", reason), bad


def test_reference_holds_other_joints_and_follows_min_jerk_within_speed_limit():
    q0 = np.linspace(-0.3, 0.3, 29)
    c = plan_wrist_command(q0, "left", "pitch", angle_deg=40.0)
    m = build_wrist_motion(q0, np.array([0.1, -0.2, 0.77]), np.array([0.9238795, 0, 0, 0.3826834]), c, CFG)
    j = wrist_joint_index("left", "pitch")
    assert j == 20 and m.joint_names[j] == "left_wrist_pitch_joint"
    others = np.delete(np.asarray(m.q, dtype=np.float64), j, axis=1)
    assert np.allclose(others, np.delete(q0, j)[None], atol=1e-6)            # every other joint held
    wq = np.asarray(m.q[:, j], dtype=np.float64)
    assert abs(wq[0] - q0[j]) < 1e-6 and abs(wq[-1] - (q0[j] + math.radians(40))) < 1e-6
    v = np.abs(np.diff(wq)) * m.fps
    assert v.max() <= math.radians(CFG.max_speed_deg_s) * 1.01               # peak speed = the configured max
    assert v[0] < 0.02 * v.max() and v[-1] < 0.02 * v.max()                 # zero speed at both ends
    assert np.allclose(m.root_pos, [[0.1, -0.2, 0.77]]) and np.allclose(m.root_quat[:, 0], 0.9238795, atol=1e-6)
    assert np.allclose(min_jerk(np.linspace(0, 1, 5)), [0, 0.103515625, 0.5, 0.896484375, 1])


def test_clamped_to_mjcf_limits_minus_margin():
    for side, axis in [("right", "roll"), ("left", "pitch"), ("right", "yaw")]:
        j = wrist_joint_index(side, axis)
        c = plan_wrist_command(np.zeros(29), side, axis, angle_deg=170.0, limit_margin_deg=2.0)
        assert c.clamped and abs(c.target_rad - (JOINT_UPPER[j] - math.radians(2))) < 1e-9
        c = plan_wrist_command(np.zeros(29), side, axis, target_deg=-170.0, limit_margin_deg=2.0)
        assert c.clamped and abs(c.target_rad - (JOINT_LOWER[j] + math.radians(2))) < 1e-9
    assert not plan_wrist_command(np.zeros(29), "right", "roll", angle_deg=90.0).clamped
    assert profile_duration_s(math.radians(40), CFG) == pytest.approx(1.875 * 40 / 90)


def test_execute_from_current_pose_without_reset_relative_and_absolute():
    rt = make_fake_runtime()
    rt.sim.hold(0.5)
    steps0 = rt.sim._step
    r1 = execute_skill(req(side="right", axis="roll", angle_deg=90), rt)
    assert r1.status.value == "SUCCEEDED" and rt.sim._step > steps0          # no reset: the step counter kept going
    m = r1.metrics
    assert (m["start_deg"], m["commanded_target_deg"], m["clamped"], m["fell"]) == (0.0, 90.0, False, False)
    assert m["final_error_deg"] <= 0.01 and m["max_tracking_error_deg"] <= 2.0 and m["duration_s"] == 1.875
    r2 = execute_skill(req(side="right", axis="roll", angle_deg=-90), rt)    # "and back"
    assert (r2.metrics["start_deg"], r2.metrics["commanded_target_deg"]) == (90.0, 0.0)
    r3 = execute_skill(req(side="right", axis="yaw", target_deg=30), rt)     # absolute target
    assert r3.metrics["commanded_target_deg"] == 30.0 and r3.provenance.extra["reset"] is False
    q = rt.sim.robot_state()["q"]
    assert abs(math.degrees(q[wrist_joint_index("right", "yaw")]) - 30.0) < 0.01
    assert abs(q[wrist_joint_index("right", "roll")]) < 1e-5                 # the earlier rotation is held


def test_clamp_is_reported_and_fall_is_aborted():
    r = execute_skill(req(side="left", axis="roll", angle_deg=-170), make_fake_runtime())
    lo = round(math.degrees(JOINT_LOWER[wrist_joint_index("left", "roll")]) + 2, 2)
    # the wrist reaches the clamped target, but that is not what was asked: TASK_FAILED / TARGET_UNREACHABLE
    assert (r.status.value, r.error.code.value, r.error.detail["reason"]) == ("TASK_FAILED", "TARGET_UNREACHABLE", "joint_limit")
    assert r.metrics["clamped"] is True and r.metrics["success"] is False and r.metrics["final_error_deg"] <= 0.01
    assert r.metrics["commanded_target_deg"] == lo and r.metrics["requested_error_deg"] == pytest.approx(170 + lo, abs=0.01)
    assert r.metrics["achieved_delta_deg"] == pytest.approx(lo, abs=0.01) and r.metrics["limit_lower_deg"] == lo
    assert "outside the left_wrist_roll_joint limits" in r.provenance.extra["clamp_note"]
    rt = make_fake_runtime()                                   # already at the limit: a +90 is a no-op, never a success
    execute_skill(req(side="right", axis="roll", target_deg=111), rt)
    r = execute_skill(req(side="right", axis="roll", angle_deg=90), rt)
    assert r.status.value == "TASK_FAILED" and r.metrics["achieved_delta_deg"] == pytest.approx(0.0, abs=0.01)
    rt = make_fake_runtime()                                   # clamped by less than success_tol_deg: still a success
    execute_skill(req(side="right", axis="roll", target_deg=105), rt)
    r = execute_skill(req(side="right", axis="roll", angle_deg=10), rt)
    assert (r.status.value, r.metrics["clamped"], r.metrics["requested_error_deg"]) == ("SUCCEEDED", True, 4.0)
    rt = make_fake_runtime()
    rt.sim = KinematicRuntime(fall_after_s=0.3)
    r = execute_skill(req(side="right", axis="pitch", angle_deg=40), rt)
    assert (r.status.value, r.metrics["fell"], r.metrics["success"], r.error.code.value) == ("ABORTED", True, False, "ROBOT_FELL")


def test_ground_fix_is_not_applied_twice():
    rt = make_fake_runtime()
    rt.cfg = rt.cfg.model_copy(update={"execution": rt.cfg.execution.model_copy(update={"ground_fix_m": 0.035})})
    seen = {}
    orig = rt.sim.execute

    def spy(motion, **kw):
        seen["z"] = float(motion.root_pos[0, 2])
        return orig(motion, **kw)

    rt.sim.execute = spy
    z = float(rt.sim.robot_state()["root_pos"][2])
    execute_skill(req(side="right", axis="roll", angle_deg=10), rt)
    assert seen["z"] == pytest.approx(z - 0.035, abs=1e-6)  # the executor adds ground_fix_m back -> measured height


def test_angle_bound_has_one_source_the_agent_schema():
    c = load_rotate_wrist_config()
    assert c.hold_from == "measured" and c.max_speed_deg_s > 0 and "max_abs_angle_deg" not in c.model_dump()
    from agentic_humanoids.agent.config import repo_root
    from agentic_humanoids.orchestrator.wrist import agent_angle_bound_deg

    cat = yaml.safe_load((repo_root() / "configs" / "skills.yaml").read_text())
    ang = cat["skills"]["rotate_wrist"]["semantics"]["arguments"]["angle_deg"]
    assert (ang["minimum"], ang["maximum"]) == (-agent_angle_bound_deg(), agent_angle_bound_deg())


def test_hold_from_reference_uses_the_tracked_frame():
    rt = make_fake_runtime()
    rt.sim = KinematicRuntime(q_bias=np.r_[np.zeros(26), 0.05, 0.0, 0.0])    # measured right roll = reference + 0.05
    rt.sim.hold(0.2)                                                          # measured 0, tracked reference -0.05 rad
    cfg = load_rotate_wrist_config(["hold_from=reference"])
    from agentic_humanoids.orchestrator.wrist import execute_rotate_wrist

    r = execute_rotate_wrist(req(side="right", axis="roll", angle_deg=10), rt, cfg=cfg)
    assert r.provenance.extra["hold_from"] == "reference_frame"
    assert r.metrics["start_deg"] == pytest.approx(math.degrees(-0.05), abs=0.01)
    r = execute_rotate_wrist(req(side="right", axis="roll", angle_deg=10), rt)      # measured (default)
    assert r.provenance.extra["hold_from"] == "measured" and r.metrics["start_deg"] == pytest.approx(10.0, abs=0.01)


def test_pick_runtime_attached_object_turns_with_the_palm_and_place_starts_from_it():
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import task_scene

    pcfg = load_pick_config()
    sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe", layout=0))
    prt = PickRuntime.from_config(sim, pcfg=pcfg, walk=False)
    sim.reset(0, (-0.5, 0.0, 0.0))
    sim._grasp.attached, sim._grasp.rel, sim.window_open = "cube_red", Pose([0.0, -0.04, 0.0]), True  # held (attach grasp)
    sim.hold(0.1)
    p0 = np.asarray(sim.objects()["cube_red"]["pos"])
    r = execute_skill(req(side="right", axis="roll", angle_deg=90), prt)
    m = r.metrics
    assert r.status.value == "SUCCEEDED" and m["still_attached"] is True and r.provenance.extra["held_object"] == "cube_red"
    assert m["palm_rot_deg"] == pytest.approx(90.0, abs=0.5) and m["object_rot_deg"] == pytest.approx(90.0, abs=0.5)
    assert m["object_rel_rot_deg"] <= 0.5                                     # no rotation relative to the palm
    assert np.linalg.norm(np.asarray(sim.objects()["cube_red"]["pos"]) - p0) > 0.01  # the offset cube swung around
    assert prt.last_reference.provenance["source"] == "rotate_wrist"          # a later place starts here
    assert r.provenance.extra["grasp_mode"].startswith("attach (sim weld)")   # attachment abstraction disclosed
    assert sim.attached() == "cube_red"


def test_closed_loop_correction_removes_a_steady_state_wrist_error():
    bias = np.zeros(29)
    bias[wrist_joint_index("right", "pitch")] = -np.radians(15)               # SONIC-like: the wrist stays 15 deg short
    rt = make_fake_runtime()
    rt.sim = KinematicRuntime(q_bias=bias)
    from agentic_humanoids.orchestrator.wrist import execute_rotate_wrist

    open_loop = execute_rotate_wrist(req(side="right", axis="pitch", angle_deg=40), rt,
                                     cfg=load_rotate_wrist_config(["correction.max_iterations=0"]))  # fmt: skip
    assert open_loop.metrics["corrections"] == 0 and open_loop.metrics["final_error_deg"] == pytest.approx(15.0, abs=0.01)
    rt.sim = KinematicRuntime(q_bias=bias)
    r = execute_rotate_wrist(req(side="right", axis="pitch", angle_deg=40), rt)
    m = r.metrics
    assert r.status.value == "SUCCEEDED" and m["corrections"] >= 1 and m["final_error_deg"] <= 3.0
    assert open_loop.provenance.extra["open_loop"] is True and r.provenance.extra["open_loop"] is False
    assert m["profile_error_deg"] == pytest.approx(15.0, abs=0.01)
    assert m["final_command_deg"] - m["commanded_target_deg"] == pytest.approx(15.0, abs=0.5)  # command offset = the error
    capped = execute_rotate_wrist(req(side="right", axis="pitch", angle_deg=-40), rt,
                                  cfg=load_rotate_wrist_config(["correction.max_offset_deg=5"]))  # fmt: skip
    assert capped.metrics["final_command_deg"] - capped.metrics["commanded_target_deg"] <= 5.01


def test_correction_command_stays_inside_the_margin_shrunk_limits():
    bias = np.zeros(29)
    j = wrist_joint_index("right", "roll")
    bias[j] = -np.radians(15)                                                 # the wrist stays 15 deg short
    rt = make_fake_runtime()
    rt.sim = KinematicRuntime(q_bias=bias)
    from agentic_humanoids.orchestrator.wrist import execute_rotate_wrist

    r = execute_rotate_wrist(req(side="right", axis="roll", target_deg=105), rt)
    hi = round(math.degrees(JOINT_UPPER[j]) - 2, 2)
    assert r.metrics["corrections"] >= 1 and r.metrics["final_command_deg"] <= hi + 1e-6   # never the raw MJCF limit
    assert r.metrics["limit_upper_deg"] == hi


def test_control_period_comes_from_the_runtime():
    rt = make_fake_runtime()
    rt.sim.step_s = 0.04                                                      # a runtime with another control period
    from agentic_humanoids.orchestrator.wrist import execute_rotate_wrist

    r = execute_rotate_wrist(req(side="right", axis="roll", angle_deg=30), rt)
    assert r.status.value == "SUCCEEDED" and r.metrics["max_tracking_error_deg"] <= 2.0   # profile time from sim.step_s


def test_probe_block_needs_calls():
    """The wrist effort probe never runs zero calls: a ``probe`` block without calls fails at load; no block -> None."""
    from pydantic import ValidationError

    from agentic_humanoids.agent.config import repo_root

    assert len(load_rotate_wrist_config().probe.calls) == 5
    for bad in ({}, {"calls": []}):
        with pytest.raises(ValidationError):
            WristProbeConfig(**bad)
    raw = yaml.safe_load((repo_root() / "configs" / "orchestrator_rotate_wrist.yaml").read_text())
    raw.pop("probe")
    assert RotateWristConfig(**raw).probe is None
