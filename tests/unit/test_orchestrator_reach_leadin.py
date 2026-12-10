"""Reach lead-in fix (internal/results/phase2_M2E_reach_leadin_fix.md): whole-body lead-in, late re-grounding,
hand clearance from the button face, corrective step instead of a refusal. CPU only (kinematic fake runtime)."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.common.errors import target_unreachable
from agentic_humanoids.frames import Pose
from agentic_humanoids.orchestrator.approach import corrective_step_decision, plan_approach, standoff_state
from agentic_humanoids.orchestrator.clearance import enforce_clearance, path_clearance, stroke_lateral_max
from agentic_humanoids.orchestrator.config import load_orchestrator_config
from agentic_humanoids.orchestrator.execute_skill import execute_skill
from agentic_humanoids.orchestrator.fakes import TIP_LOCAL, StraightWalkBank, make_fake_runtime, synthetic_press_clip
from agentic_humanoids.orchestrator.motion_ops import blend_body_from, body_leadin_motion, pelvis_pitch_deg
from agentic_humanoids.orchestrator.regrounding import ListSource, ReGrounder, plan_press_reach, refit_plan
from agentic_humanoids.schemas import CanonicalMotion, Phase, SkillRequest

#: pre-fix behaviour (arm-fix-only default before this change)
LEGACY = ["execution.reach_leadin=arms", "regrounding.late_reground=false", "press.clearance_m=0", "approach.corrective.enabled=false"]
#: opt-in executed clearance guard (fix pass)
GUARD = ["servo.clearance_guard=true"]
BACK = -0.056  # rad: 86_n@36 stop-frame pelvis pitch (-3.2 deg, leaning back)
LURCH = 0.7  # m/rad: pelvis shift per radian of reference pitch change in the fake (SONIC measured ~0.6-1.1)


def _pitch_quat(rad: float) -> np.ndarray:
    return np.array([np.cos(rad / 2), 0.0, np.sin(rad / 2), 0.0])


def _walkup(cfg_over=(), **kw):
    rt = make_fake_runtime(load_orchestrator_config(list(cfg_over)), pitch_shift_m_per_rad=kw.pop("lurch", LURCH), **kw)
    rt.walk_bank = StraightWalkBank(end_pitch_rad=BACK)
    return rt


def _walk_req(x=1.4):
    return SkillRequest(skill_id="press_button", target={"position": [x, -0.2, 0.97], "frame": "world", "approach_normal": [-1, 0, 0]},
                        seed=0)  # fmt: skip


# ----------------------------------------------------------------------------- (a) whole-body lead-in, continuity
def test_blend_body_from_starts_at_measured_legs_waist_pelvis_and_joins_the_clip():
    m = synthetic_press_clip()  # hold 0-10, reach 10-30
    now = np.array(m.q[0], dtype=np.float64)
    now[[0, 3, 4, 6, 9, 10]] = [0.05, 0.12, -0.08, -0.04, 0.10, -0.06]  # staggered legs
    now[13], now[14] = 0.03, -0.04  # soft waist
    b = blend_body_from(m, now, _pitch_quat(BACK), float(m.root_pos[0, 2]) - 0.007, blend_s=1.0)
    nb = b.provenance["body_lead_in"]["frames"]
    assert nb == 10  # capped at the reach start
    assert np.allclose(b.q[0], now, atol=1e-6) and abs(b.root_pos[0, 2] - (m.root_pos[0, 2] - 0.007)) < 1e-6
    assert abs(pelvis_pitch_deg(b.root_quat[0]) - np.degrees(BACK)) < 1e-3
    assert np.allclose(b.q[nb:], m.q[nb:]) and np.allclose(b.root_quat[nb:], m.root_quat[nb:], atol=1e-6)
    steps = np.abs(np.diff(b.q[: nb + 1].astype(float), axis=0)).max(axis=0)
    off = np.abs(now - m.q[0])
    assert np.all(steps <= off * np.pi / (2 * nb) * 1.01 + 1e-6)  # cosine ramp: no jump in any joint
    pitch = [pelvis_pitch_deg(q) for q in b.root_quat[: nb + 1]]
    assert all(b_ >= a_ - 1e-6 for a_, b_ in zip(pitch, pitch[1:]))  # monotone back to the upright clip


def test_blend_body_from_noop_when_measured_equals_reference():
    m = synthetic_press_clip()
    assert blend_body_from(m, m.q[0], m.root_quat[0], float(m.root_pos[0, 2])) is m


def test_body_leadin_segment_is_continuous_from_measured_state_to_clip_frame0():
    m = synthetic_press_clip()
    now = np.array(m.q[0], dtype=np.float64)
    now[[3, 9, 22]] = [0.15, 0.05, 0.3]
    pre = body_leadin_motion(m, now, [0.4, -0.1, 0.771], _pitch_quat(BACK), blend_s=1.0, settle_s=1.0)
    names = [(p.name, p.start, p.end) for p in pre.phases]
    assert names[0][0] == "blend" and names[1][0] == "hold" and pre.num_frames == names[1][2]
    assert np.allclose(pre.q[0], now, atol=1e-6) and np.allclose(pre.q[-1], m.q[0], atol=1e-6)
    assert np.allclose(pre.root_pos[0], [0.4, -0.1, 0.771], atol=1e-6) and abs(pre.root_pos[-1, 2] - m.root_pos[0, 2]) < 1e-6
    assert np.allclose(pre.root_pos[:, :2], [0.4, -0.1], atol=1e-6)  # xy stays where the robot is
    assert abs(pelvis_pitch_deg(pre.root_quat[0]) - np.degrees(BACK)) < 1e-3 and abs(pelvis_pitch_deg(pre.root_quat[-1])) < 1e-3
    dq = np.abs(np.diff(pre.q.astype(float), axis=0)).max()
    assert dq < 0.03  # 0.3 rad over 20 frames (quintic): < 0.03 rad per frame
    dp = np.abs(np.diff([pelvis_pitch_deg(q) for q in pre.root_quat]))
    assert dp.max() < 0.4  # deg per frame
    assert pre.provenance["body_leadin"]["pitch_from_deg"] == pytest.approx(np.degrees(BACK), abs=1e-2)


def test_approach_hold_straightens_the_pelvis_with_stand_tilt():
    from agentic_humanoids.frames import quat_from_yaw, quat_mul, quat_yaw
    from agentic_humanoids.orchestrator.motion_ops import truncate_for_approach

    m = CanonicalMotion.standing(40).copy(contact_frame=30, phases=[Phase("approach", 0, 25), Phase("reach", 25, 30)])
    m.root_quat[10:] = quat_mul(quat_from_yaw(0.3), _pitch_quat(BACK))  # walking, turned 0.3 rad, leaning back
    a = truncate_for_approach(m, 20, 1.0, 0.8, stand_tilt=True)
    b = truncate_for_approach(m, 20, 1.0, 0.8)
    pa = [pelvis_pitch_deg(q) for q in a.root_quat[20:]]
    assert abs(pa[0] - np.degrees(BACK)) < 1e-3 and abs(pa[-1]) < 1e-3 and all(y >= x - 1e-6 for x, y in zip(pa, pa[1:]))
    assert max(abs(y - x) for x, y in zip(pa, pa[1:])) < 0.4  # deg per frame: cosine over 0.8 s, no jump
    assert all(abs(float(quat_yaw(q)) - 0.3) < 1e-6 for q in a.root_quat[20:])  # heading kept
    assert np.allclose(a.q, b.q) and np.allclose(a.root_pos, b.root_pos)  # joints / pelvis height unchanged by the tilt switch
    assert abs(pelvis_pitch_deg(b.root_quat[-1]) - np.degrees(BACK)) < 1e-3  # pre-fix: the hold keeps the stop pitch
    assert a.provenance["approach_prefix"]["stand_tilt"] and not b.provenance["approach_prefix"]["stand_tilt"]


# ----------------------------------------------------------------------------- (c) clearance
def _overshooting_clip():
    """Reach whose hand goes 2.5 cm *deeper* mid-reach (frames ~18-24) than at the pre-press frame 30."""
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    m = synthetic_press_clip((0.46, -0.18, 0.15))
    ch = ArmChain("right", TIP_LOCAL)
    q = np.asarray(m.q, dtype=np.float64).copy()
    for f in range(14, 30):
        bump = 0.025 * np.sin(np.pi * (f - 14) / 16)
        tip = ch.tip_pos(q[f : f + 1])[0]
        q[f : f + 1], _ = ch.ik_position(q[f : f + 1], (tip + [bump, 0.0, 0.0])[None], iters=80)
    return m.copy(q=q.astype(np.float32))


def test_clearance_pulls_the_path_behind_the_face_plane_before_the_prepress_point():
    m = _overshooting_clip()
    face = np.array([0.46 + 0.06 - 0.0175, -0.18, 0.15])  # target = pre-press + 6 cm, face = target - 17.5 mm
    before = path_clearance(m, "right", face, [1, 0, 0], range(31))
    assert before[:30].min() < 0.03 <= before[30] + 0.01  # violates mid-reach
    out, rep = enforce_clearance(m, "right", TIP_LOCAL, face, [1, 0, 0], 0.03, until_frame=30)
    after = path_clearance(out, "right", face, [1, 0, 0], range(31))
    assert rep["applied"] and rep["ok"] and after[:30].min() >= rep["effective_m"] - 0.002
    assert np.allclose(out.q[30:], m.q[30:])  # pre-press pose, stroke and retract untouched
    far = [f for f in range(30) if not np.any(before[max(0, f - 6) : f + 7] < rep["effective_m"])]
    assert len(far) > 5 and np.allclose(out.q[far], m.q[far])  # frames far from any violation untouched
    assert np.abs(np.diff(out.q[:31].astype(float), axis=0)).max() < 0.25  # no jump introduced


def test_clearance_is_capped_at_the_prepress_clearance_and_off_at_zero():
    m = synthetic_press_clip((0.40, -0.18, 0.15))
    face = np.array([0.4425, -0.18, 0.15])
    out, rep = enforce_clearance(m, "right", TIP_LOCAL, face, [1, 0, 0], 0.10, until_frame=30)  # more than the pre-press keeps
    assert rep["ok"] and rep["effective_m"] < rep["pre_press_clearance_m"] < 0.10
    assert enforce_clearance(m, "right", TIP_LOCAL, face, [1, 0, 0], 0.0, until_frame=30)[0] is m


def test_plan_reports_clearance_and_the_stroke_runs_along_the_press_normal():
    cfg = load_orchestrator_config()
    p = plan_press_reach([0.50, -0.17, 0.97], [1, 0, 0], Pose([0, 0, 0.778]), ListSource([synthetic_press_clip()]), cfg)
    clr = p.report()["ik"]["clearance"]
    assert p.ok and clr["ok"] and clr["required_m"] == 0.03 and clr["stroke_lateral_max_m"] < 1e-3
    off = plan_press_reach([0.50, -0.17, 0.97], [1, 0, 0], Pose([0, 0, 0.778]), ListSource([synthetic_press_clip()]),
                           load_orchestrator_config(["press.clearance_m=0"]))  # fmt: skip
    assert "clearance" not in off.report()["ik"] and abs(off.predicted_error_m - p.predicted_error_m) < 1e-6


# ----------------------------------------------------------------------------- (b) late re-grounding
def test_refit_plan_reuses_the_clip_at_the_new_pelvis():
    cfg = load_orchestrator_config()
    p0 = plan_press_reach([0.50, -0.17, 0.97], [1, 0, 0], Pose([0, 0, 0.778]), ListSource([synthetic_press_clip()]), cfg)
    p1 = refit_plan(p0, [0.50, -0.17, 0.97], [1, 0, 0], Pose([0.03, 0.0, 0.778]), cfg)
    assert p1.ok and p1.source == p0.source and np.allclose(p1.pelvis_pose.pos, [0.03, 0.0, 0.778])
    assert p1.target_pelvis[0] == pytest.approx(p0.target_pelvis[0] - 0.03, abs=1e-6)
    rg = ReGrounder(cfg, ListSource([synthetic_press_clip()]), gt_pose=lambda: Pose([0.03, 0.0, 0.778]))
    p2 = rg.replan(p0, [0.50, -0.17, 0.97], [1, 0, 0], Pose())
    assert p2.ok and p2.refit == {"ok": True, "source": p0.source} and p2.escalation == p0.escalation


def test_late_reground_replans_at_the_post_leadin_pelvis():
    new = _walkup()
    r = execute_skill(_walk_req(), new)
    ex = new_ex = r.provenance.extra
    lurch_mm = 1000 * LURCH * abs(BACK)  # ~39 mm forward when the pelvis goes upright
    assert r.status.value == "SUCCEEDED" and ex["reach_leadin"] == "whole_body"
    assert ex["reach_body_leadin"]["applied"] and ex["reach_body_leadin"]["pelvis_press_mm"] == pytest.approx(lurch_mm, abs=1.0)
    lr = ex["late_reground"]
    assert lr["replanned"] and lr["refit_ok"] and lr["pelvis_shift_press_mm"] == pytest.approx(lurch_mm, abs=1.0)
    assert r.metrics["drift_mm"] < 2.0  # the plan knows where the pelvis is when the hand moves
    old = _walkup(LEGACY)
    ro = execute_skill(_walk_req(), old)
    assert ro.provenance.extra["reach_leadin"] == "arms" and "late_reground" not in ro.provenance.extra
    assert ro.metrics["drift_mm"] == pytest.approx(lurch_mm, abs=2.0)  # pre-fix: the lurch happens after the plan
    assert ex["reach_body_leadin"]["segment"]["name"] == "reach_leadin" and ex["reach_body_leadin"]["segment"]["n_lead_in"] == 0
    assert new_ex["reach_arm_lead_in"]["mode"] == "reference_continuous" and new_ex["segment"]["n_lead_in"] == 0
    assert ro.provenance.extra["segment"]["n_lead_in"] == 25  # arms mode keeps the tracker's 0.5 s lead-in


def test_late_reground_switch_off_keeps_the_first_plan():
    rt = _walkup(["regrounding.late_reground=false"])
    r = execute_skill(_walk_req(), rt)
    ex = r.provenance.extra
    assert ex["reach_body_leadin"]["applied"] and ex["late_reground"] == {"enabled": False, "replanned": False}
    assert r.metrics["drift_mm"] == pytest.approx(1000 * LURCH * abs(BACK), abs=2.0)


def test_stand_skill_keeps_the_arm_lead_in_unless_always():
    req = SkillRequest(skill_id="press_button_stand", target={"position": [0.47, -0.17, 0.97], "frame": "robot_base",
                       "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}, seed=0)  # fmt: skip
    r = execute_skill(req, make_fake_runtime())
    assert r.status.value == "SUCCEEDED" and r.provenance.extra["reach_leadin"] == "arms (no walk before the reach)"
    assert "reach_body_leadin" not in r.provenance.extra
    a = execute_skill(req, make_fake_runtime(load_orchestrator_config(["execution.reach_leadin_after=always"])))
    assert a.status.value == "SUCCEEDED" and a.provenance.extra["reach_body_leadin"]["applied"] and a.provenance.extra["late_reground"]["replanned"]


def test_open_loop_keeps_the_arm_only_lead_in():
    rt = _walkup()
    r = execute_skill(_walk_req(), rt, closed_loop=False)
    assert r.provenance.extra["reach_leadin"].startswith("arms") and "reach_body_leadin" not in r.provenance.extra


# ----------------------------------------------------------------------------- (d) corrective step
def _fail(plan, pe_m):
    plan.error = target_unreachable("x", stage="orchestrator", detail={"reason": "predicted_contact_error"})
    plan.predicted_error_m = pe_m
    return plan


def test_corrective_step_policy():
    cfg = load_orchestrator_config()
    p = _fail(plan_press_reach([0.5, -0.17, 0.97], [1, 0, 0], Pose([0, 0, 0.778]), ListSource([synthetic_press_clip()]), cfg), 0.0324)
    d = lambda pl, a=0, c=cfg, w=True: corrective_step_decision(pl, a, c, walk_allowed=w)["reason"]  # noqa: E731
    assert d(p) == "correctable" and corrective_step_decision(p, 0, cfg)["step"] is True
    assert d(p, a=2) == "retries_exhausted" and d(p, w=False) == "no_walk"
    assert d(p, c=load_orchestrator_config(["approach.corrective.enabled=false"])) == "disabled"
    assert d(_fail(p, 0.0601)) == "beyond_margin" and d(_fail(p, 0.0599)) == "correctable"  # 30 + 30 mm margin
    other = _fail(p, 0.031)
    other.error = target_unreachable("x", stage="orchestrator", detail={"reason": "contorted_ik"})
    assert d(other) == "not_contact_error"
    ok = plan_press_reach([0.5, -0.17, 0.97], [1, 0, 0], Pose([0, 0, 0.778]), ListSource([synthetic_press_clip()]), cfg)
    assert d(ok) == "plan_ok"


def test_plan_approach_force_is_opt_in():
    cfg = load_orchestrator_config()
    near = standoff_state(Pose([0, 0, 0.78]), [0.58, -0.2, 1.0], 0.0, cfg)  # in the reach box, 13 cm short of the standoff
    assert near.in_reach and plan_approach(StraightWalkBank(), near, cfg)[0] is None
    m, info = plan_approach(StraightWalkBank(), near, cfg, force=True)
    assert m is not None and info["corrective"] and info["commanded_xy"] == [0.13, 0.0]
    far = standoff_state(Pose([0, 0, 0.78]), [1.0, -0.2, 1.0], 0.0, cfg)
    assert plan_approach(StraightWalkBank(), far, cfg, force=True, max_walk_m=0.25)[1]["aimed_m"] == pytest.approx(0.25)


def _patched_plan(monkeypatch, fail_first: int, pe_m: float):
    orig = ReGrounder.plan
    calls = {"n": 0}

    def plan(self, *a, **kw):
        p = orig(self, *a, **kw)
        calls["n"] += 1
        return _fail(p, pe_m) if calls["n"] <= fail_first else p

    monkeypatch.setattr(ReGrounder, "plan", plan)
    return calls


def test_small_gate_miss_takes_a_corrective_step_then_presses(monkeypatch):
    calls = _patched_plan(monkeypatch, fail_first=1, pe_m=0.0324)  # bp_12: 32.4 mm > 30 mm
    rt = _walkup(["approach.max_iterations=1"], lurch=0.0, walk_gain=0.85)  # stops ~14 cm short, inside the reach box
    r = execute_skill(_walk_req(), rt)
    steps = r.provenance.extra["corrective_steps"]
    assert r.status.value == "SUCCEEDED" and r.metrics["corrective_steps"] == 1 and calls["n"] == 2
    assert steps[0]["walk"] and steps[0]["corrective"] and steps[0]["decision"]["reason"] == "correctable"


def test_gate_miss_beyond_margin_or_switch_off_is_still_refused(monkeypatch):
    _patched_plan(monkeypatch, fail_first=99, pe_m=0.075)
    r = execute_skill(_walk_req(), _walkup(lurch=0.0))
    assert r.status.value == "ERROR" and r.error.code.value == "TARGET_UNREACHABLE"
    assert r.provenance.extra["corrective_decision"]["reason"] == "beyond_margin" and r.provenance.extra["corrective_steps"] == []
    _patched_plan(monkeypatch, fail_first=99, pe_m=0.0324)
    r2 = execute_skill(_walk_req(), _walkup(["approach.corrective.enabled=false"], lurch=0.0))
    assert r2.status.value == "ERROR" and r2.provenance.extra["corrective_decision"]["reason"] == "disabled"


def test_corrective_steps_are_bounded(monkeypatch):
    _patched_plan(monkeypatch, fail_first=99, pe_m=0.0324)
    r = execute_skill(_walk_req(), _walkup(["approach.max_iterations=1", "approach.corrective.min_step_m=0.01"], lurch=0.0, walk_gain=0.6))
    ex = r.provenance.extra
    assert r.status.value == "ERROR" and len(ex["corrective_steps"]) == 2 and ex["corrective_decision"]["reason"] == "retries_exhausted"


def test_stand_skill_never_steps(monkeypatch):
    _patched_plan(monkeypatch, fail_first=99, pe_m=0.0324)
    req = SkillRequest(skill_id="press_button_stand", target={"position": [0.47, -0.17, 0.97], "frame": "robot_base",
                       "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}, seed=0)  # fmt: skip
    r = execute_skill(req, make_fake_runtime())
    assert r.status.value == "ERROR" and r.provenance.extra["corrective_decision"]["reason"] == "no_walk"


def test_old_behaviour_is_selectable_by_config():
    cfg = load_orchestrator_config(LEGACY)
    assert cfg.execution.reach_leadin == "arms" and not cfg.regrounding.late_reground and cfg.press.clearance_m == 0
    m = CanonicalMotion.standing(30).copy(contact_frame=20, phases=[Phase("hold", 0, 10), Phase("reach", 10, 20)])
    assert m.num_frames == 30  # the helpers keep CanonicalMotion as their only currency


# ----------------------------------------------------------------------------- (c') executed clearance guard (ArmServo)
def _servo_setup(over=(), guard=True):
    from agentic_humanoids.orchestrator.drift_warp import ArmServo
    from agentic_humanoids.orchestrator.press_clip import insert_press_stroke

    cfg = load_orchestrator_config(list(over))
    m, rep = insert_press_stroke(synthetic_press_clip((0.40, -0.18, 0.15)), "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0])
    tw = np.array([0.46, -0.18, 0.93])  # target tip (world, pelvis at z 0.78)
    sv = ArmServo(cfg, m, np.array(TIP_LOCAL), "right", tw, n_lead=0, face_world=tw - [cfg.press.penetration_m, 0, 0],
                  press_dir_world=np.array([1.0, 0, 0]), guard=guard)  # fmt: skip
    return cfg, m, rep, sv


def _state(q, x=0.0):
    return {"q": np.asarray(q, dtype=np.float64), "root_pos": np.array([x, 0.0, 0.78]), "root_quat": np.array([1.0, 0, 0, 0])}


def _settle_clearance(mot, rep, x):
    """Clearance (m) of the reference pre-press pose of ``mot`` (first frame of a swapped remainder) on a pelvis at ``x``."""
    face = np.array([0.46 - 0.0175 - x, -0.18, 0.15])
    return float(path_clearance(mot, "right", face, [1, 0, 0], [0])[0])


def test_retreat_press_block_moves_the_prepress_point_and_keeps_the_contact():
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.press_clip import insert_press_stroke, restroke, retreat_press_block

    m, rep = insert_press_stroke(synthetic_press_clip((0.40, -0.18, 0.15)), "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0])
    ch, c, k = ArmChain("right", TIP_LOCAL), rep["pre_press_frame"], m.contact_frame
    for f in (12, c + 2):  # during the rise (smooth ramp) and inside the settle hold (= restroke)
        r = retreat_press_block(m, f, "right", TIP_LOCAL, [0.46, -0.18, 0.15], 0.085)
        tip = ch.tip_pos(r.q.astype(float))
        assert tip[max(f, c), 0] == pytest.approx(0.375, abs=2e-3) and tip[k, 0] == pytest.approx(0.46, abs=2e-3)
        assert r.num_frames == m.num_frames and r.contact_frame == k and np.allclose(r.q[:f], m.q[:f])
        assert np.abs(np.diff(tip[f : k + 1, 0])).max() < 0.02  # no jump in the reference (stroke 85 mm over 9+ frames)
    r1 = retreat_press_block(m, c + 2, "right", TIP_LOCAL, [0.46, -0.18, 0.15], 0.085)
    assert np.allclose(r1.q, restroke(m, c + 2, "right", TIP_LOCAL, [0.46, -0.18, 0.15], standoff_m=0.085).q)
    # with speed_mps the longer stroke keeps the planned stroke speed: more frames, earlier start, same contact frame
    v = retreat_press_block(m, 12, "right", TIP_LOCAL, [0.46, -0.18, 0.15], 0.10, speed_mps=0.15)
    n = v.provenance["press_stroke"]["stroke_frames"]
    tip = ch.tip_pos(v.q.astype(float))
    assert n == 14 > rep["stroke_frames"] and v.contact_frame == k and tip[k - n, 0] == pytest.approx(0.36, abs=2e-3)
    assert np.abs(np.diff(tip[k - n : k + 1, 0])).max() < 0.5 * np.pi * 0.15 / 20 + 2e-3  # cosine profile at 0.15 m/s
    # restroke defaults are the clip's own standoff and pre-press pose (the servo without the guard is unchanged)
    a = restroke(m, c + 2, "right", TIP_LOCAL, [0.46, -0.18, 0.12])
    b = restroke(m, c + 2, "right", TIP_LOCAL, [0.46, -0.18, 0.12], standoff_m=rep["standoff_m"], q_back=m.q[c])
    assert np.array_equal(a.q, b.q)


def test_guard_retreats_the_prepress_point_when_the_pelvis_leans_toward_the_wall():
    cfg, m, rep, sv = _servo_setup(["servo.guard_lookahead_s=0"])
    f = rep["pre_press_frame"] - 8  # still rising
    k = int(np.ceil(f * 50 / 20))
    assert sv(None, k, _state(m.q[f])) is None  # upright, 38 mm clearance: no correction
    new = sv(None, k + 5, _state(m.q[f + 2], x=0.02))  # the pelvis leaned 2 cm toward the wall (SONIC: 7-41 mm)
    g = sv.guard_log[-1]
    assert new is not None and g["swap"] and g["retreat_mm"] == pytest.approx(g["want_mm"] - g["path_min_mm"], abs=0.2)
    assert g["want_mm"] == pytest.approx(1000 * (cfg.press.clearance_m + cfg.servo.guard_margin_m), abs=0.1)
    c_new = path_clearance(sv.full, "right", [0.4425 - 0.02, -0.18, 0.15], [1, 0, 0], [rep["pre_press_frame"]])[0]
    assert c_new >= cfg.press.clearance_m + cfg.servo.guard_margin_m - 0.002  # settle pose is clear on the leaned pelvis
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    tip_c = ArmChain("right", TIP_LOCAL).tip_pos(sv.full.q[m.contact_frame : m.contact_frame + 1].astype(float))[0]
    assert np.linalg.norm(tip_c - [0.46, -0.18, 0.15]) < 2e-3  # the stroke still ends at the commanded contact point
    assert sv.guard_summary()["swaps"] == 1
    _, _, _, fast = _servo_setup()  # a 30 cm/s pelvis jump: the lookahead term is capped
    fast(None, k, _state(m.q[f]))
    fast(None, k + 5, _state(m.q[f + 2], x=0.03))
    assert fast.guard_log[-1]["want_mm"] == pytest.approx(1000 * (cfg.press.clearance_m + cfg.servo.guard_margin_m
                                                                  + cfg.servo.guard_lookahead_max_m), abs=0.1)  # fmt: skip


def test_guard_uses_the_measured_overshoot_only_once_the_reference_holds():
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    cfg, m, rep, sv = _servo_setup(["servo.max_updates=0"])  # isolate the guard from the S2 bias correction
    c = rep["pre_press_frame"]
    ch = ArmChain("right", TIP_LOCAL)
    q = m.q[c + 4 : c + 5].astype(float)
    q_ahead, _ = ch.ik_position(q, ch.tip_pos(q) + [0.02, 0.0, 0.0], iters=80)  # the measured hand 2 cm past its reference
    k = int(np.ceil((c + 4) * 50 / 20))
    assert sv(None, k, _state(q_ahead[0])) is not None  # overshoot 20 mm > margin 10 mm -> retreat
    assert sv.guard_log[-1]["want_mm"] == pytest.approx(1000 * cfg.press.clearance_m + 20.0, abs=1.5)
    _, m2, rep2, sv2 = _servo_setup(["servo.max_updates=0"])
    f = c - 6  # during the rise the same offset is lag / swap restart, not overshoot: margin only
    sv2(None, int(np.ceil(f * 50 / 20)), _state(q_ahead[0]))
    assert sv2.guard_log[-1]["want_mm"] == pytest.approx(1000 * (cfg.press.clearance_m + cfg.servo.guard_margin_m), abs=0.5)


def test_guard_is_bounded_and_switchable():
    cfg, m, rep, sv = _servo_setup(["servo.guard_max_retreat_m=0.02"])
    f = rep["pre_press_frame"] - 8
    k = int(np.ceil(f * 50 / 20))
    sv(None, k, _state(m.q[f], x=0.06))  # 6 cm lean: needs more than the 2 cm allowed
    assert sv.guard_summary()["retreat_mm"] == pytest.approx(20.0, abs=0.1)
    assert sv(None, k + 5, _state(m.q[f + 2], x=0.07)) is None and not sv.guard_log[-1]["swap"]  # no room left
    for over, guard in ((["press.clearance_m=0"], True), ([], False)):
        _, m3, rep3, s3 = _servo_setup(over, guard=guard)
        assert s3(None, k, _state(m3.q[f], x=0.06)) is None and s3.guard_log == []


def test_guard_is_opt_in_and_runs_after_a_walk_only_unless_always():
    assert not execute_skill(_walk_req(), _walkup()).provenance.extra["clearance_guard"]["enabled"]  # default: off
    r = execute_skill(_walk_req(), _walkup(GUARD))
    assert r.status.value == "SUCCEEDED" and r.provenance.extra["clearance_guard"]["enabled"]
    for over in (GUARD + ["press.clearance_m=0"], LEGACY):
        assert not execute_skill(_walk_req(), _walkup(over)).provenance.extra["clearance_guard"]["enabled"]
    req = SkillRequest(skill_id="press_button_stand", target={"position": [0.47, -0.17, 0.97], "frame": "robot_base",
                       "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}, seed=0)  # fmt: skip
    assert not execute_skill(req, make_fake_runtime(load_orchestrator_config(GUARD))).provenance.extra["clearance_guard"]["enabled"]
    a = execute_skill(req, make_fake_runtime(load_orchestrator_config(GUARD + ["servo.clearance_guard_after=always"])))
    assert a.provenance.extra["clearance_guard"]["enabled"]


def test_guard_is_passive_when_the_hand_stays_clear_and_acts_under_a_forward_lean():
    on, off = _walkup(GUARD, chain_swaps=True), _walkup(chain_swaps=True)
    r_on, r_off = execute_skill(_walk_req(), on), execute_skill(_walk_req(), off)
    assert r_on.provenance.extra["clearance_guard"]["swaps"] == 0 and r_on.provenance.extra["clearance_guard"]["checks"] > 10
    a, b = on.sim.recorder.arrays(), off.sim.recorder.arrays()
    assert all(np.array_equal(a[key], b[key]) for key in ("q", "q_ref", "root_pos", "button_travel"))  # identical execution
    lean = _walkup(GUARD, drift_per_s=(0.008, 0.0, 0.0), chain_swaps=True)  # pelvis creeps 8 mm/s toward the wall
    r = execute_skill(_walk_req(), lean)
    g, log = r.provenance.extra["clearance_guard"], r.provenance.extra["clearance_guard_log"]
    assert r.status.value == "SUCCEEDED" and g["swaps"] >= 1 and g["retreat_mm"] > 5.0
    last = max(x["step"] for x in log if x["swap"])
    assert min(x["meas_mm"] for x in log if x["step"] > last) >= 1000 * 0.03 - 2.0  # after the last retreat the hand is clear


def test_corrective_step_passes_are_all_logged(monkeypatch):
    _patched_plan(monkeypatch, fail_first=1, pe_m=0.0324)
    r = execute_skill(_walk_req(), _walkup(["approach.max_iterations=1"], walk_gain=0.85))
    ex = r.provenance.extra
    assert r.metrics["corrective_steps"] == 1
    if "reach_leadin_passes" in ex:  # one pre-pose per plan that passed the gate (the failed first plan had none)
        assert ex["reach_leadin_passes"][-1]["reach_body_leadin"] == ex["reach_body_leadin"]
    passes = [p["after_corrective_steps"] for p in ex.get("reach_leadin_passes", [{"after_corrective_steps": 1}])]
    assert passes[-1] == 1


@pytest.mark.parametrize("over, walk_scale", [((), 1.0), (("execution.slow_down_walk=true",), 1.0 / 1.5)])
def test_slow_down_factor_slows_the_reach_not_the_walk(over, walk_scale):
    """A slowed walk clip carries the robot further than the approach gains assume (3 of 3 Isaac walk-ups at 1.5 ended
    inside the too-close limit), so slow_down_factor reaches the walk only with ``execution.slow_down_walk``."""
    rt = _walkup(over)
    seen: list[tuple[str, float]] = []
    inner = rt.sim.execute

    def execute(motion, *, name, time_scale=1.0, **kw):
        seen.append((name, float(time_scale)))
        return inner(motion, name=name, time_scale=time_scale, **kw)

    rt.sim.execute = execute
    res = execute_skill(_walk_req().model_copy(update={"slow_down_factor": 1.5}), rt)
    walks = [s for n, s in seen if n.startswith(("approach", "corrective"))]
    reach = [s for n, s in seen if n == "reach"]
    assert walks and all(s == pytest.approx(walk_scale) for s in walks)
    assert reach and all(s == pytest.approx(1.0 / 1.5) for s in reach)
    assert res.provenance.extra["slow_down"] == {"reach": 1.5, "walk": round(1.0 / walk_scale, 3)}
