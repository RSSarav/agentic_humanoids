"""HD-08: the ``pick_stand`` skill on the real planning path (``real.pick``, ``real.pick_step``). CPU only; nothing here
talks to a robot or to an LLM.

Tests marked with ``needs_pick_bank`` use the pick entries of the bank (``scripts/real/build_dc_pick_bank.py``) and are
skipped without them.

    <python> -m pytest -q tests/unit/test_real_pick.py
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from agentic_humanoids.real import pick as P
from agentic_humanoids.real.capture import synthetic_capture
from agentic_humanoids.real.config import REPO_ROOT, load_real_config
from agentic_humanoids.schemas import CanonicalMotion

MOCK = {"agent": {"provider": "mock"}}
ON = {**MOCK, "gripper": {"enabled": True}, "pick": {"enabled": True}}
CFG = load_real_config(overrides=ON)
TALL = {**ON, "perception": {"box_extents_m": [0.06, 0.06, 0.14]}}  # a block the hand can take from the side
BANK = REPO_ROOT / "runs/motiongen/bank/dc_real_v1/index.json"


def _bank_has(skill: str) -> bool:
    return BANK.exists() and any(e["skill_id"] == skill for e in json.loads(BANK.read_text())["entries"])


needs_pick_bank = pytest.mark.skipif(not _bank_has("pick_stand"), reason="no pick_stand bank entries (scripts/real/build_dc_pick_bank.py)")
needs_press_bank = pytest.mark.skipif(not _bank_has("press_button_stand"), reason="bank dc_real_v1 not built")


def _rz(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------------------------------------------- config
def test_config_carries_the_hand_driver_and_hd05_values():
    g = load_real_config().gripper
    assert (g.contact_force, g.contact_poll_s) == (150, 0.03)
    assert g.grasp_center_offset_m == [0.216, 0.080, 0.029] and g.max_grasp_width_m == 0.10
    j = g.hand_driver_json()
    assert j["contact_force"] == 150 and j["contact_poll_s"] == 0.03
    assert set(j) - set(g.robot_json()) == {"contact_force", "contact_poll_s"}  # gripper.json itself is unchanged
    pts = np.array(load_real_config().pick.hand_points_open)
    assert pts[:, 0].max() == 0.30 and (pts[:, 1].min(), pts[:, 1].max()) == (-0.025, 0.125) and abs(pts[:, 2]).max() == 0.05


# ---------------------------------------------------------------------------------------------------- geometry
def test_grasp_point_is_the_centre_raised_clear_of_the_table():
    g = P.grasp_geometry([0.45, -0.10, 0.97], 0.0, [0.06, 0.06, 0.14], 1.04, 0.90, np.eye(3), CFG)
    f = P.hand_frame(CFG, "right")
    assert g["error"] is None and g["width_m"] == 0.06
    assert np.allclose(g["grasp_point"][:2], [0.45, -0.10])
    # lowest safe height: table + clearance + margin + (grasp centre above the lowest hand point)
    low = CFG.gripper.table_clearance_m + CFG.pick.table_margin_m
    assert np.isclose(g["grasp_point"][2], 0.90 + low + 0.029 + 0.05) and np.isclose(g["raised_m"], g["grasp_point"][2] - 0.97)
    wrist = g["hand_target"] - f["origin"]  # R = identity
    assert np.allclose(wrist + f["offset"], g["grasp_point"])  # the grasp centre is on the grasp point
    assert np.isclose((wrist + f["points"])[:, 2].min(), 0.90 + low)  # and no hand point is lower than allowed
    # an object whose centre is already higher keeps its centre
    hi = P.grasp_geometry([0.45, -0.10, 1.10], 0.0, [0.06, 0.06, 0.30], 1.25, 0.90, np.eye(3), CFG)
    assert hi["grasp_point"][2] == 1.10 and hi["raised_m"] == 0.0
    # without a table the centre is used as it is
    assert P.grasp_geometry([0.45, -0.10, 0.97], 0.0, [0.06, 0.06, 0.14], 1.04, None, np.eye(3), CFG)["min_grasp_z_m"] is None


@pytest.mark.parametrize("R", [np.eye(3), _rz(90.0), _rz(-35.0) @ np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])])
def test_hand_target_follows_the_wrist_orientation(R):
    """Nothing assumes where the palm faces: for any wrist orientation the grasp centre lands on the grasp point."""
    g = P.grasp_geometry([0.45, -0.10, 1.10], 0.3, [0.05, 0.05, 0.30], 1.25, 0.90, R, CFG)
    f = P.hand_frame(CFG, "right")
    wrist = g["hand_target"] - R @ f["origin"]
    assert np.allclose(wrist + R @ f["offset"], g["grasp_point"])
    assert ((wrist + f["points"] @ R.T)[:, 2].min() >= 0.90 + CFG.gripper.table_clearance_m + CFG.pick.table_margin_m - 1e-9)


def test_width_is_measured_along_the_closing_axis_and_wide_objects_are_refused():
    box = ([0.45, -0.10, 1.10], 0.0, [0.04, 0.12, 0.30], 1.25, 0.90)
    wide = P.grasp_geometry(*box, np.eye(3), CFG)  # closing axis = wrist y = world y: 0.12 m
    assert wide["width_m"] == 0.12 and wide["error"]["reason"] == "object_too_wide"
    assert str(CFG.gripper.max_grasp_width_m) in wide["error"]["message"]
    ok = P.grasp_geometry(*box, _rz(90.0), CFG)  # hand turned: the 0.04 m side is between the fingers
    assert ok["width_m"] == 0.04 and ok["error"] is None
    turned = P.grasp_geometry([0.45, -0.10, 1.10], np.radians(45), [0.08, 0.08, 0.30], 1.25, 0.90, np.eye(3), CFG)
    assert np.isclose(turned["width_m"], 0.08 * np.sqrt(2), atol=1e-4) and turned["error"]["reason"] == "object_too_wide"


def test_low_objects_are_refused():
    g = P.grasp_geometry([0.45, -0.10, 0.95], 0.0, [0.10, 0.10, 0.10], 1.00, 0.90, np.eye(3), CFG)
    assert g["error"]["reason"] == "object_too_low" and g["min_grasp_z_m"] > 1.00 - CFG.pick.top_margin_m


def test_left_hand_is_the_mirror_image():
    r = P.grasp_geometry([0.45, -0.10, 0.97], 0.2, [0.06, 0.06, 0.14], 1.04, 0.90, _rz(10.0), CFG, "right")
    m = np.diag([1.0, -1.0, 1.0])
    le = P.grasp_geometry([0.45, 0.10, 0.97], -0.2, [0.06, 0.06, 0.14], 1.04, 0.90, m @ _rz(10.0) @ m, CFG, "left")
    assert np.allclose(le["hand_target"], m @ r["hand_target"]) and le["width_m"] == r["width_m"]


# ---------------------------------------------------------------------------------------------------- dwell, retreat
def _moving(n: int = 300, contact: int = 140) -> CanonicalMotion:
    m = CanonicalMotion.standing(n, fps=50.0)
    q, t = m.q.copy(), np.linspace(0.0, 1.0, n)
    q[:, 22], q[:, 25] = -1.2 * np.sin(2.5 * t), 0.8 * t**2  # right shoulder pitch, right elbow
    return m.copy(q=q, contact_frame=contact)


def test_dwell_holds_still_for_the_configured_time_and_never_speeds_up():
    m = _moving()
    d, info = P.with_dwell(m, 2.5, 0.5, {"end": 299, "contact": 140})
    a, b = info["dwell_frames"]
    assert b - a == 125 and info["dwell_s"] == 2.5 and d.contact_frame == a
    assert np.ptp(d.q[a:b + 1], axis=0).max() == 0.0  # exactly still
    assert np.allclose(d.q[a], m.q[140], atol=1e-6)  # ... at the contact pose
    assert np.allclose(d.q[0], m.q[0]) and np.allclose(d.q[-1], m.q[-1])
    assert info["marks"] == {"end": d.num_frames - 1, "contact": a}
    v_in, v_out = np.abs(np.diff(m.q, axis=0)).max(), np.abs(np.diff(d.q, axis=0))
    assert v_out.max() <= v_in * 1.02
    # speed goes smoothly to zero and back: one frame before / after the hold the arm barely moves
    assert v_out[a - 1].max() < 0.02 * v_in and v_out[b].max() < 0.02 * v_in
    acc = np.abs(np.diff(d.q, n=2, axis=0)).max() * 50.0**2
    assert acc < 4 * (v_in * 50.0) / 0.5  # no step in velocity (ease 0.5 s)


def test_dwell_near_the_ends_of_the_clip():
    for contact in (0, 3, 299):
        pos, start = P.dwell_positions(300, contact, 50, 26)
        assert np.all(np.diff(pos) >= 0) and np.diff(pos).max() <= 1.0 and pos[0] == 0 and pos[-1] == 299
        assert np.all(pos[start:start + 51] == contact)


def test_retreat_goes_back_along_the_approach_and_ends_where_the_clip_started():
    m = _moving(200, 100)
    q = m.q.copy()
    q[100:] = q[100]
    q[100:130, 25] += np.linspace(0.0, 0.3, 30)  # "lift": the elbow bends 0.3 rad more
    q[130:, 25] = q[129, 25]
    r, info = P.with_retreat(m.copy(q=q), 1.0, 0.005)
    a, b = info["retreat_frames"]
    assert 120 <= info["lift_end_frame"] <= 129 and a == info["lift_end_frame"] + 51 and b == r.num_frames - 1
    assert np.allclose(r.q[:a], q[:a]) and np.allclose(r.q[-1], q[0], atol=1e-6)
    assert np.abs(np.diff(r.q[a - 1:], axis=0)).max() <= np.abs(np.diff(q[:101], axis=0)).max() + 0.3 * 1.875 / 100 + 1e-6
    mid = a + 49  # halfway back: approach frame 50 plus half of the lift
    assert np.isclose(r.q[mid, 22], q[50, 22], atol=1e-6) and np.isclose(r.q[mid, 25], q[50, 25] + 0.15, atol=0.01)


# ---------------------------------------------------------------------------------------------------- schedule
def test_hand_schedule_has_exactly_the_agreed_shape():
    s = P.hand_schedule({"num_frames": 1500, "duration_s": 30.0, "grasp_frame": 615}, "right", CFG)
    assert s == {"version": 1, "motion": "pick_stand", "fps": 50, "frames": 1500, "duration_s": 30.0, "arm": "right",
                 "before": [{"hand": "right", "action": "open"}],
                 "actions": [{"t_s": 12.3, "frame": 615, "hand": "right", "action": "grasp"}]}  # fmt: skip
    assert list(s) == ["version", "motion", "fps", "frames", "duration_s", "arm", "before", "actions"]
    assert list(s["actions"][0]) == ["t_s", "frame", "hand", "action"] and isinstance(s["fps"], int)
    assert json.loads(json.dumps(s)) == s


def test_release_is_off_by_default_and_configurable():
    info = {"num_frames": 1500, "duration_s": 30.0, "grasp_frame": 615}
    assert [a["action"] for a in P.hand_schedule(info, "left", CFG)["actions"]] == ["grasp"]
    cfg = load_real_config(overrides={**ON, "pick": {"enabled": True, "release": True, "release_before_end_s": 1.0}})
    s = P.hand_schedule(info, "left", cfg)
    assert s["arm"] == "left" and s["before"] == [{"hand": "left", "action": "open"}]
    assert s["actions"][1] == {"t_s": 28.98, "frame": 1449, "hand": "left", "action": "release"}
    assert all(a["action"] in P.SCHEDULE_ACTIONS and a["hand"] == "left" for a in s["actions"])


# ---------------------------------------------------------------------------------------------------- agent
def _decide(cfg, text):
    from agentic_humanoids.real.pick_step import driver_factory
    from agentic_humanoids.real.runtime import RealTabletopPerceiver, rewrite_instruction

    g = RealTabletopPerceiver(synthetic_capture(), cfg).perceive()
    r = driver_factory(cfg)(None).run(rewrite_instruction(text, cfg), g)
    return r.status.value, [s.skill_id for s in r.plan.steps] if r.plan else []


@pytest.mark.parametrize("text", ["pick up the orange box", "grab the box", "grasp the orange thing", "take the box",
                                  "lift the box", "hold the box"])
def test_agent_chooses_the_pick_when_the_hands_are_mounted(text):
    assert _decide(CFG, text) == ("PLAN", ["pick_stand"])


@pytest.mark.parametrize("text", ["touch the orange box", "press the box", "tap the orange thing"])
def test_press_words_still_choose_the_press(text):
    assert _decide(CFG, text) == ("PLAN", ["press_button_stand"])


@pytest.mark.parametrize("over", [{**MOCK, "gripper": {"enabled": False}, "pick": {"enabled": True}},
                                  {**MOCK, "gripper": {"enabled": True}, "pick": {"enabled": False}}])
def test_no_pick_without_the_hands_or_with_the_pick_switched_off(over):
    from agentic_humanoids.real.pick_step import agent_registry

    cfg = load_real_config(overrides=over)
    assert not P.pick_offered(cfg) and "pick_stand" not in agent_registry(cfg).enabled_ids()
    assert _decide(cfg, "pick up the orange box")[0] != "PLAN"
    assert _decide(cfg, "touch the orange box") == ("PLAN", ["press_button_stand"])


def test_claude_provider_is_offered_the_pick_and_falls_back_to_the_same_keywords():
    from agentic_humanoids.real.pick_step import driver_factory

    cfg = load_real_config(overrides={**ON, "agent": {"provider": "claude_code", "claude_command": "no-such-claude-binary"}})
    df = driver_factory(cfg)
    assert df.provider.name == "claude_code" and df.provider.enabled_skills == ["press_button_stand", "pick_stand"]
    assert _decide(cfg, "grab the orange box") == ("PLAN", ["pick_stand"])
    assert df.provider.fallback.keywords["pick_stand"]  # the keyword fallback knows the pick words


def test_api3_request_check_accepts_the_pick_once_registered():
    from agentic_humanoids.orchestrator.execute_skill import validate_request
    from agentic_humanoids.real.pick_step import register_skill
    from agentic_humanoids.schemas import SkillRequest

    register_skill(CFG)
    assert validate_request(SkillRequest(skill_id="pick_stand", target={"position": [0.4, -0.1, 0.95]})) == ("pick_stand", None)
    assert validate_request(SkillRequest(skill_id="pick_stand"))[1].code.value == "INVALID_REQUEST"


# ---------------------------------------------------------------------------------------------------- with the bank
def _perfect_log(tmp, joint_pos_il, lead=60):
    from agentic_humanoids.real.sim_gate import MJ_FROM_IL

    ref = np.asarray(joint_pos_il, float)[:, MJ_FROM_IL]
    q = np.concatenate([np.repeat(ref[:1], lead, 0), ref, np.repeat(ref[-1:], 20, 0)])
    playing = np.r_[np.zeros(lead), np.ones(len(ref)), np.zeros(20)]
    pad = np.zeros((len(q), 5))
    tmp.mkdir(parents=True, exist_ok=True)
    np.savetxt(tmp / "q.csv", np.c_[pad, q], delimiter=",", header="h", comments="")
    np.savetxt(tmp / "motion_playing.csv", np.c_[pad, playing], delimiter=",", header="h", comments="")
    return tmp


@needs_pick_bank
def test_contact_frame_of_a_bank_clip_is_a_side_grasp_at_rest():
    from agentic_humanoids.adapter.fk import effector_pos
    from agentic_humanoids.motiongen.cache import MotionBank
    from agentic_humanoids.motiongen.config import load_config

    bank = MotionBank.from_config(load_config(dict(CFG.executor.motiongen_overrides)))
    entry, _ = bank.nearest("pick_stand", [0.33, -0.2, 1.05])
    m = bank.load(entry)
    c = m.contact_frame
    hand = effector_pos(m.q.astype(float), m.root_pos.astype(float), m.root_quat.astype(float), "right_rubber_hand")
    assert np.allclose(hand[c], entry["target_rb"], atol=1e-3)  # the bank target is the hand at the contact frame
    assert np.linalg.norm(hand[c + 1] - hand[c]) * m.fps < 0.02  # at rest
    assert hand[-1, 2] - hand[c, 2] > 0.03  # lifted afterwards, and still lifted at the end
    R = P.wrist_pose(m.q[c], m.root_pos[c], m.root_quat[c])[1]
    assert np.degrees(np.arccos(np.clip(np.diag(R), -1, 1))).max() < 5.0  # hand along +x, wrist z up


@needs_pick_bank
@pytest.mark.parametrize("y, arm", [(-0.15, "right"), (0.15, "left")])
def test_pick_plan_end_to_end_on_a_rendered_capture(tmp_path, y, arm):
    from agentic_humanoids.real.plan import plan_instruction
    from agentic_humanoids.real.sim_gate import evaluate_gate

    cfg = load_real_config(overrides=TALL)
    cap = synthetic_capture((0.42, y, 0.97), size_m=0.14, cfg=cfg)
    res, s = plan_instruction("pick up the orange thing", cap, cfg, tmp_path, writer=None)
    assert res.status.value == "SUCCEEDED", s["errors"]
    assert [d["skill_id"] for d in s["decisions"]] == ["pick_stand"]
    # summary: the two new keys; press_step still names the step whose reference is gated and pushed
    assert s["skill_id"] == "pick_stand" and s["press_step"] == "step0" and s["hand_schedule"] == "step0/hand_schedule.json"
    assert s["ready"] is False  # no writer: no reference folder
    plan, ex = s["plan"], s["plan"]["export"]
    sched = json.loads((tmp_path / s["hand_schedule"]).read_text())
    assert sched == plan["hand_schedule"] == json.loads((tmp_path / "step0/plan.json").read_text())["hand_schedule"]
    assert list(sched) == ["version", "motion", "fps", "frames", "duration_s", "arm", "before", "actions"]
    assert sched["version"] == 1 and sched["motion"] == cfg.pick.motion_name and sched["fps"] == 50
    assert sched["frames"] == ex["num_frames"] and sched["duration_s"] == ex["duration_s"] and sched["arm"] == arm
    assert sched["before"] == [{"hand": arm, "action": "open"}]
    # the grasp fires at the start of the dwell, in exported motion time
    a, b = ex["dwell_frames"]
    assert sched["actions"] == [{"t_s": round(a / 50, 3), "frame": a, "hand": arm, "action": "grasp"}]
    assert ex["grasp_frame"] == a and b - a == round(cfg.pick.dwell_s * 50) and a < ex["press_frame"] < b
    arrays = np.load(tmp_path / "step0/sonic_arrays.npz")
    jp = arrays["joint_pos"]
    assert len(jp) == ex["num_frames"] and np.ptp(jp[a:b + 1], axis=0).max() == 0.0  # the whole robot is still
    assert np.abs(jp[a - 30] - jp[a]).max() > 0.01 and np.abs(jp[b + 60] - jp[b]).max() > 0.001  # and moves before / after
    # checks: joint speed under the limit, hand (open and closed envelope) and held object clear of the table
    sf = plan["safety"]
    assert sf["passed"] and sf["metrics"]["max_joint_speed_rad_s"] <= cfg.safety.max_joint_speed_rad_s
    assert sf["metrics"]["min_hand_table_clearance_m"] >= cfg.gripper.table_clearance_m
    assert sf["metrics"]["min_object_table_clearance_m"] >= cfg.pick.object_clearance_m
    # geometry: the grasp centre is on the grasp point at the grasp frame, the object's centre raised clear of the table
    assert plan["grasp"]["arm"] == arm == plan["api1"]["arm"]
    assert np.linalg.norm(np.array(ex["grasp_center_at_grasp"]) - plan["grasp_point"]) <= cfg.pick.grasp_tol_m
    assert np.allclose(plan["grasp_point"][:2], plan["box_center"][:2]) and plan["grasp_point"][2] >= plan["grasp"]["min_grasp_z_m"]
    assert plan["grasp_point"][2] <= plan["box_top_z_m"] - cfg.pick.top_margin_m
    # the motion ends where it started (the hand comes back the way it went), after the lift
    assert ex["dwell_frames"][1] < ex["lift_end_frame"] < ex["retreat_frames"][0] < ex["retreat_frames"][1] <= ex["task_frames"][1]
    # sim gate arithmetic on a perfect log of this reference: nothing in it fails for a pick
    gate = evaluate_gate(_perfect_log(tmp_path / "deploy", jp), jp, ex["press_frame"], "", cfg.sim_gate, arm=plan["api1"]["arm"],
                         press_depth_m=cfg.executor.press_depth_m, task_frames=ex["task_frames"])  # fmt: skip
    assert gate["passed"], gate["failures"]
    assert gate["metrics"]["aim_err_m"] < 1e-6 and abs(gate["metrics"]["reach_shortfall_m"]) < 1e-6


@needs_pick_bank
def test_grasp_is_raised_when_the_approach_dips_too_close_to_the_table(tmp_path):
    from agentic_humanoids.real.plan import plan_instruction

    cfg = load_real_config(overrides=TALL)
    res, s = plan_instruction("pick up the orange box", synthetic_capture((0.36, -0.15, 0.97), size_m=0.14, cfg=cfg), cfg, tmp_path, writer=None)
    g, sf = s["plan"]["grasp"], s["plan"]["safety"]
    assert res.status.value == "SUCCEEDED", s["errors"]
    assert len(g["plans"]) == 2 and g["plans"][0]["min_hand_table_clearance_m"] < cfg.gripper.table_clearance_m
    assert 0.0 < g["approach_raise_m"] <= cfg.pick.max_approach_raise_m
    assert np.isclose(s["plan"]["grasp_point"][2], g["min_grasp_z_m"] + g["approach_raise_m"], atol=1e-3)
    assert sf["passed"] and sf["metrics"]["min_hand_table_clearance_m"] >= cfg.gripper.table_clearance_m


@needs_pick_bank
def test_pick_of_the_configured_10cm_box_is_refused_with_a_structured_error(tmp_path):
    from agentic_humanoids.real.plan import plan_instruction

    res, s = plan_instruction("pick up the orange box", synthetic_capture((0.40, -0.15, 0.95), cfg=CFG), CFG, tmp_path, writer=None)
    assert res.status.value != "SUCCEEDED" and s["skill_id"] == "pick_stand"
    assert any(e.startswith("INVALID_REQUEST") and "gripper.max_grasp_width_m" in e for e in s["errors"])
    assert s["hand_schedule"] is None and s["press_step"] is None and not (tmp_path / "step0/hand_schedule.json").exists()
    assert json.loads((tmp_path / "step0/plan.json").read_text())["grasp"]["width_m"] > CFG.gripper.max_grasp_width_m


@needs_pick_bank
def test_far_object_gets_a_walk_before_the_pick(tmp_path):
    from agentic_humanoids.real.plan import plan_instruction

    cfg = load_real_config(overrides={**TALL, "walk": {"enabled": True}})
    _, s = plan_instruction("grab the orange box", synthetic_capture((0.60, -0.15, 0.97), size_m=0.14, cfg=cfg), cfg, tmp_path, writer=None)
    assert [d["skill_id"] for d in s["decisions"]] == ["walk_to", "pick_stand"] and s["skill_id"] == "pick_stand"


@needs_press_bank
def test_press_plan_writes_no_schedule(tmp_path):
    from agentic_humanoids.real.plan import plan_instruction

    cfg = load_real_config(overrides={**MOCK, "gripper": {"enabled": False}})
    res, s = plan_instruction("touch the orange thing", synthetic_capture((0.32, -0.15, 0.95)), cfg, tmp_path, writer=None)
    assert res.status.value == "SUCCEEDED" and s["skill_id"] == "press_button_stand" and s["press_step"] == "step0"
    assert s["hand_schedule"] is None and not list(tmp_path.rglob("hand_schedule.json"))
    assert "hand_schedule" not in s["plan"] and "skill_id" not in json.loads((tmp_path / "step0/plan.json").read_text())


@needs_pick_bank
@needs_press_bank
def test_press_is_still_chosen_and_planned_when_the_pick_is_offered(tmp_path):
    from agentic_humanoids.real.plan import plan_instruction

    _, s = plan_instruction("touch the orange thing", synthetic_capture((0.32, -0.15, 0.95)), CFG, tmp_path, writer=None)
    assert [d["skill_id"] for d in s["decisions"]] == ["press_button_stand"] and s["skill_id"] == "press_button_stand"
    assert s["hand_schedule"] is None and not list(tmp_path.rglob("hand_schedule.json"))
