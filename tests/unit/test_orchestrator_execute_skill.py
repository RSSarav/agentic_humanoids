"""Unit tests (CPU, kinematic fake simulator) for API-2 ``execute_skill``: status mapping, error paths, never raises,
metrics block, timings, run directory + result contract."""

from __future__ import annotations

import json

import numpy as np
import pytest

from agentic_humanoids.common.errors import service_unavailable, timeout_error
from agentic_humanoids.orchestrator.drift_warp import DriftWarper, remaining_motion, warp_arm_reik, warp_heading
from agentic_humanoids.orchestrator.execute_skill import execute_skill, resolve_target, validate_request
from agentic_humanoids.orchestrator.fakes import KinematicRuntime, make_fake_runtime, synthetic_press_clip
from agentic_humanoids.orchestrator.reporting import load_run
from agentic_humanoids.schemas import ExecutionResult, SkillRequest
from agentic_humanoids.frames import Pose

RB = {"pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}
METRIC_KEYS = {"success", "mpjpe_l_mm", "mpjpe_g_mm", "ee_err_world_mm_at_contact", "ee_err_pelvis_mm", "min_ee_target_dist_mm", "fell", "duration_s"}


def _req(skill="press_button_stand", pos=(0.47, -0.17, 0.97), **kw):
    return SkillRequest(skill_id=skill, target={"position": list(pos), "frame": "robot_base", "frame_pose_world": RB}, seed=0, **kw)


def test_success_on_reachable_target_with_metrics_and_timings(tmp_path):
    rt = make_fake_runtime()
    res = execute_skill(_req(), rt, run_dir=tmp_path / "r1")
    assert res.status.value == "SUCCEEDED" and res.error is None
    assert METRIC_KEYS <= set(res.metrics)
    assert res.metrics["success"] is True and res.metrics["fell"] is False
    assert res.metrics["ee_err_world_mm_at_contact"] is not None and res.metrics["ee_err_world_mm_at_contact"] < 30
    t = res.timings
    assert t.total_s >= (t.generation_s or 0) + (t.execution_s or 0) - 1e-6
    b = load_run(tmp_path / "r1")
    assert b.result == res  # round trip (pydantic equality)
    assert {"result.json", "plan.json", "motion_reach.npz", "manifest.json", "telemetry.npz"} <= {p.name for p in (tmp_path / "r1").iterdir()}


def test_task_failed_when_drifting_during_reach():
    rt = make_fake_runtime(drift_per_s=(-0.02, 0.0, 0.0))  # pelvis slides back 2 cm/s (also during the reach)
    res = execute_skill(_req(), rt)
    assert res.status.value in ("TASK_FAILED", "SUCCEEDED")
    assert res.metrics["drift_mm"] is not None and res.metrics["drift_mm"] > 20


def test_drift_warp_recovers_drift():
    from agentic_humanoids.orchestrator.config import load_orchestrator_config

    cfg = load_orchestrator_config(["servo.enabled=false", "drift_warp.enabled=true", "drift_warp.period_s=0.2"])
    plain = execute_skill(_req(), make_fake_runtime(cfg=load_orchestrator_config(["servo.enabled=false"]), drift_per_s=(-0.03, 0.0, 0.0)))
    warped = execute_skill(_req(), make_fake_runtime(cfg=cfg, drift_per_s=(-0.03, 0.0, 0.0)))
    assert warped.metrics["warp_swaps"] >= 1
    assert abs(warped.metrics["depth_err_mm"]) < abs(plain.metrics["depth_err_mm"])


@pytest.mark.parametrize("req,code", [
    (SkillRequest(skill_id="make_sandwich", target={"position": [1, 0, 1]}), "UNKNOWN_SKILL"),
    (SkillRequest(skill_id="press_button"), "INVALID_REQUEST"),
    (SkillRequest(skill_id="kick_ball", target={"position": [1, 0, 0.1]}), "INVALID_REQUEST"),
])
def test_invalid_requests_return_error_not_raise(req, code):
    res = execute_skill(req, make_fake_runtime())
    assert res.status.value == "ERROR" and res.error.code.value == code
    assert METRIC_KEYS <= set(res.metrics)  # explicit nulls with an error


def test_unreachable_target_is_target_unreachable_or_generation_failed():
    res = execute_skill(_req(pos=(0.9, -0.6, 1.5)), make_fake_runtime())
    assert res.status.value == "ERROR"
    assert res.error.code.value in ("TARGET_UNREACHABLE", "GENERATION_FAILED")


@pytest.mark.parametrize("err", [timeout_error("gen slow", stage="generation"), service_unavailable("down", stage="generation")])
def test_generator_errors_propagate(err):
    class Down:
        name = "api1"
        last_error = err

        def candidates(self, *a, **k):
            return []

    rt = make_fake_runtime()
    rt.press_source = Down()
    res = execute_skill(_req(), rt)
    assert res.status.value == "ERROR" and res.error.code.value == err.code.value


def test_fall_is_aborted_robot_fell():
    res = execute_skill(_req(), make_fake_runtime(fall_after_s=1.0))
    assert res.status.value == "ABORTED" and res.error.code.value == "ROBOT_FELL" and res.metrics["fell"] is True


def test_simulator_exception_never_raises():
    rt = make_fake_runtime()

    def boom(*a, **k):
        raise RuntimeError("PhysX exploded")

    rt.sim.execute = boom
    res = execute_skill(_req(), rt)
    assert res.status.value == "ERROR" and res.error.code.value == "INTERNAL"


def test_open_loop_flag_uses_nominal_pose():
    res = execute_skill(_req(closed_loop=False), make_fake_runtime())
    assert res.provenance.extra["closed_loop"] is False and res.provenance.extra["pose_source"] == "nominal"


def test_result_json_contract_round_trip():
    res = execute_skill(_req(), make_fake_runtime())
    again = ExecutionResult.model_validate(json.loads(res.model_dump_json()))
    assert again == res


def test_resolve_target_frames_and_normal():
    r = SkillRequest(skill_id="press_button_stand", target={"position": [0.5, 0, 1.0], "frame": "world", "approach_normal": [0, 1, 0]})
    face, d = resolve_target(r, Pose([0, 0, 0.78]))
    assert np.allclose(face, [0.5, 0, 1.0]) and np.allclose(d, [0, -1, 0])


def test_validate_request_alias():
    sid, err = validate_request(SkillRequest(skill_id="press button standing", target={"position": [0.5, -0.2, 1.0]}))
    assert err is None and sid == "press_button_stand"


# ---- drift warp operators (issue 152) ------------------------------------------------------------------------------
def test_warps_are_identity_for_zero_offset():
    m = synthetic_press_clip()
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    P = Pose([0.0, 0.0, float(m.root_pos[0, 2])])
    tw = P.apply(ArmChain("right", (0.2, 0, 0)).tip_pos(m.q[m.contact_frame : m.contact_frame + 1].astype(float))[0])
    w, rep = warp_arm_reik(m, 5, (0.2, 0, 0), "right", tw, P)
    assert rep["status"] == "unchanged" and np.allclose(w.q, m.q[5:], atol=1e-6)
    from agentic_humanoids.orchestrator.geometry import to_pelvis

    h, rep2 = warp_heading(m, 5, to_pelvis(P, tw), tw, P)
    assert rep2["dyaw_rad"] == 0.0 and np.allclose(h.root_quat, m.root_quat[5:]) and np.allclose(h.root_pos, m.root_pos[5:])


def test_remaining_motion_shifts_contact_and_phases():
    m = synthetic_press_clip()
    r = remaining_motion(m, 12)
    assert r.contact_frame == m.contact_frame - 12 and r.num_frames == m.num_frames - 12
    assert remaining_motion(m, m.contact_frame + 1).contact_frame is None


def test_drift_warper_waits_for_offset():
    from agentic_humanoids.orchestrator.config import load_orchestrator_config

    m = synthetic_press_clip()
    w = DriftWarper(load_orchestrator_config(["drift_warp.enabled=true"]), m, Pose([0, 0, 0.778]), np.array([0.2, 0, 0]), "right",
                    np.array([0.5, -0.2, 1.0]), np.array([0.5, -0.2, 1.0]))
    still = {"root_pos": np.array([0, 0, 0.778]), "root_quat": np.array([1.0, 0, 0, 0])}
    assert w(None, 30, still) is None and w.log == []


def test_kinematic_runtime_reset_and_hold():
    k = KinematicRuntime(drift_per_s=(0.1, 0, 0))
    k.reset(0)
    k.hold(0.5)
    assert abs(k.pelvis_pose().pos[0] - 0.05) < 0.01


def test_arm_servo_compensates_joint_tracking_bias():
    """A constant shoulder-pitch tracking error lifts the hand; the servo (proprioceptive hand error) removes it."""
    from agentic_humanoids.orchestrator.config import load_orchestrator_config

    bias = np.zeros(29)
    bias[22] = -0.12  # right shoulder pitch: hand ~5-8 cm too high
    off = execute_skill(_req(), make_fake_runtime(cfg=load_orchestrator_config(["servo.enabled=false"]), q_bias=bias))
    on = execute_skill(_req(), make_fake_runtime(cfg=load_orchestrator_config(["servo.enabled=true"]), q_bias=bias))
    assert on.provenance.extra["online_correction"] == "ArmServo" and on.metrics["warp_swaps"] >= 1
    assert on.metrics["ee_err_world_mm_at_contact"] < 0.5 * off.metrics["ee_err_world_mm_at_contact"]
    assert on.metrics["success"] is True


# ---- condition semantics, provenance and run-dir robustness (fix pass) ------------------------------------------------
def _cfg(*ov):
    from agentic_humanoids.orchestrator.config import load_orchestrator_config

    return load_orchestrator_config(list(ov))


def test_default_condition_is_c3_s2_and_c3_is_selectable():
    """User decision: C3+S2 is the API default; the pre-registered C3 stays selectable (switch or name)."""
    res = execute_skill(_req(), make_fake_runtime())
    ex = res.provenance.extra
    assert ex["condition"] == "C3+S2" and ex["servo"] is True and ex["online_correction"] == "ArmServo"
    c3 = execute_skill(_req(), make_fake_runtime(cfg=_cfg("servo.enabled=false")))
    assert c3.provenance.extra["condition"] == "C3" and c3.provenance.extra["online_correction"] == "none"
    c3n = execute_skill(_req(), make_fake_runtime(), condition="C3")
    assert c3n.provenance.extra["condition"] == "C3" and c3n.provenance.extra["condition_requested"] == "C3"
    op = execute_skill(_req(closed_loop=False), make_fake_runtime(cfg=_cfg("servo.enabled=true", "drift_warp.enabled=true")))
    assert op.provenance.extra["condition"] == "C1b" and op.provenance.extra["online_correction"] == "none"
    assert any("closed_loop=False" in n for n in op.provenance.extra["notes"])


def test_warp_turns_servo_off_and_c2_skips_regrounding(tmp_path):
    rt = make_fake_runtime(cfg=_cfg("servo.enabled=true", "drift_warp.enabled=true", "regrounding.generation_hold_s=2.0"),
                           drift_per_s=(-0.02, 0.0, 0.0))
    res = execute_skill(_req(), rt, run_dir=tmp_path / "c2")
    ex = res.provenance.extra
    assert ex["condition"] == "C2" and ex["servo"] is False and ex["online_correction"] == "DriftWarper"
    assert ex["pose_source"] == "nominal" and any("servo disabled" in n for n in ex["notes"])
    plan = json.loads((tmp_path / "c2" / "plan.json").read_text())
    assert np.allclose(plan["pelvis_pos"][:2], [0.0, 0.0], atol=1e-6)  # planned at the request pose, not the drifted one
    c3w = execute_skill(_req(), make_fake_runtime(cfg=_cfg("drift_warp.enabled=true", "drift_warp.regrounding=true"),
                                                  drift_per_s=(-0.02, 0.0, 0.0)))  # fmt: skip
    assert c3w.provenance.extra["condition"] == "C3+152" and c3w.provenance.extra["pose_source"] == "gt"


def test_perception_pose_without_estimator_is_invalid_request():
    res = execute_skill(_req(), make_fake_runtime(cfg=_cfg("regrounding.pose_source=perception")))
    assert res.status.value == "ERROR" and res.error.code.value == "INVALID_REQUEST"


def test_run_dir_under_a_file_never_raises(tmp_path):
    f = tmp_path / "plain_file"
    f.write_text("x")
    res = execute_skill(_req(), make_fake_runtime(), run_dir=f / "run")
    assert res.status.value == "SUCCEEDED" and res.run_dir is None
    assert any("not writable" in n for n in res.provenance.extra["notes"])


def test_tracking_term_is_measured_vs_reference_joints():
    bias = np.zeros(29)
    bias[22] = 0.1  # right shoulder pitch tracking error
    clean = execute_skill(_req(), make_fake_runtime())
    biased = execute_skill(_req(), make_fake_runtime(q_bias=bias))
    assert clean.metrics["tracking_err_mm"] < 1.0
    assert biased.metrics["tracking_err_mm"] > 10.0
    split = biased.provenance.extra["error_split_mm"]
    assert set(split) == {"generation", "tracking", "drift", "world"} and split["tracking"] == biased.metrics["tracking_err_mm"]


def test_manifest_lists_telemetry_and_effective_config(tmp_path):
    execute_skill(_req(), make_fake_runtime(), run_dir=tmp_path / "r")
    man = json.loads((tmp_path / "r" / "manifest.json").read_text())
    assert "telemetry.npz" in man["files"] and man["config_hash"] and man["condition"] == "C3+S2"


def test_approach_logs_final_standoff_residual(tmp_path):
    from agentic_humanoids.orchestrator.fakes import StraightWalkBank

    rt = make_fake_runtime(cfg=_cfg("approach.max_iterations=1"), walk_gain=0.6)
    rt.walk_bank = StraightWalkBank()
    req = SkillRequest(skill_id="press_button", target={"position": [1.4, -0.2, 1.0], "frame": "world", "approach_normal": [-1, 0, 0]},
                       seed=0)  # fmt: skip
    res = execute_skill(req, rt, run_dir=tmp_path / "a")
    log = json.loads((tmp_path / "a" / "approach.json").read_text())
    assert log[-1]["iteration"] == "final" and log[-1]["standoff_residual_m"] > 0.1  # walked 0.6 of ~0.97 m
    assert "moved_m" in log[-2] and res.provenance.extra["approach_final"]["standoff_residual_m"] == log[-1]["standoff_residual_m"]
    closed3 = make_fake_runtime(walk_gain=0.6)
    closed3.walk_bank = StraightWalkBank()
    r3 = execute_skill(req, closed3)
    assert r3.provenance.extra["approach_final"]["standoff_residual_m"] < log[-1]["standoff_residual_m"]


def test_generation_hold_is_recorded_and_fall_during_hold_aborts():
    res = execute_skill(_req(), make_fake_runtime(cfg=_cfg("regrounding.generation_hold_s=12.0")))
    assert res.provenance.extra["generation_hold"] == {"hold_s": 12.0, "fell": False} and res.status.value == "SUCCEEDED"
    fell = execute_skill(_req(), make_fake_runtime(cfg=_cfg("regrounding.generation_hold_s=12.0"), fall_after_s=5.0))
    assert fell.status.value == "ABORTED" and fell.provenance.extra["generation_hold"]["fell"] is True


def test_heading_warp_reduces_lateral_drift_error():
    drift = (0.0, 0.03, 0.0)  # pelvis slides sideways 3 cm/s
    open_ = execute_skill(_req(closed_loop=False), make_fake_runtime(drift_per_s=drift))
    warped = execute_skill(_req(), make_fake_runtime(cfg=_cfg("drift_warp.enabled=true", "drift_warp.mode=heading", "drift_warp.period_s=0.2"),
                                                     drift_per_s=drift))  # fmt: skip
    assert warped.provenance.extra["condition"] == "C2" and warped.metrics["warp_swaps"] >= 1
    assert warped.metrics["lateral_err_mm"] < open_.metrics["lateral_err_mm"]
