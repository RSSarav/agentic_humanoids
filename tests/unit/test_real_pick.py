"""HD-08: the ``pick_stand`` skill on the real planning path (``real.pick``, ``real.pick_step``). CPU only; nothing here
talks to a robot or to an LLM.

Tests marked with ``needs_pick_bank`` use the pick entries of the bank (``scripts/real/build_dc_pick_bank.py``) and are
skipped without them; ``needs_top_bank`` the top-grasp entries (``pick_top_stand``, same script). The top grasp
(``real.pick_top``, ``real.pick_top_motion``) is the last section.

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
needs_top_bank = pytest.mark.skipif(not _bank_has("pick_top_stand"), reason="no pick_top_stand bank entries (scripts/real/build_dc_pick_bank.py)")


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
    assert j == g.robot_json()  # gripper.json carries the contact settings (gripper.DEFAULTS has them)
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
    half = -f["points"][:, 2].min()  # lowest hand point below the wrist axis (0.054: URDF hand box + skin)
    assert np.isclose(g["grasp_point"][2], 0.90 + low + 0.029 + half) and np.isclose(g["raised_m"], g["grasp_point"][2] - 0.97)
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
def test_pick_of_the_configured_10cm_box_is_refused_with_a_structured_error(tmp_path, monkeypatch):
    from agentic_humanoids.real import pick_top
    from agentic_humanoids.real.plan import plan_instruction

    off = pick_top.load_pick_top_config(overrides={"enabled": False})  # the side grasp alone, as before the top grasp
    monkeypatch.setattr(pick_top, "load_pick_top_config", lambda *a, **k: off)
    res, s = plan_instruction("pick up the orange box", synthetic_capture((0.40, -0.15, 0.95), cfg=CFG), CFG, tmp_path, writer=None)
    assert res.status.value != "SUCCEEDED" and s["skill_id"] == "pick_stand"
    assert any(e.startswith("INVALID_REQUEST") and "gripper.max_grasp_width_m" in e for e in s["errors"])
    assert s["hand_schedule"] is None and s["press_step"] is None and not (tmp_path / "step0/hand_schedule.json").exists()
    grasp = json.loads((tmp_path / "step0/plan.json").read_text())["grasp"]
    assert grasp["width_m"] > CFG.gripper.max_grasp_width_m
    assert grasp["variant"] == "side" and "pick_top.enabled is false" in grasp["variant_why"]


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


# ---------------------------------------------------------------------------------------------------- top grasp
def _top():
    from agentic_humanoids.real import pick_top

    return pick_top, pick_top.load_pick_top_config()


def _cube(size, x=0.45, y=-0.15, table=0.90):
    return ([x, y, table + size / 2], 0.0, [size] * 3, table + size, table)


def test_top_grasp_puts_a_10cm_cube_between_the_thumb_and_the_fingertips():
    T, top = _top()
    g = T.top_grasp_geometry(*_cube(0.10), T.PALM_DOWN, top, CFG)
    m = g["margins"]
    assert g["error"] is None and np.allclose(g["grasp_point"][:2], [0.45, -0.15]) and g["width_m"] == 0.1
    # the lowest hand point (the straight thumb's tip) is exactly the configured clearance above the table
    assert m["tip_table_clearance_m"] == pytest.approx(CFG.gripper.table_clearance_m + CFG.pick.table_margin_m, abs=1e-4)
    assert m["wrist_above_top_m"] == pytest.approx(0.1123 + 0.025 - 0.10, abs=1e-3)
    # same room on both sides of the cube, the fingertips below its top edge, the open fingers above its top
    assert m["thumb_gap_m"] == pytest.approx(m["finger_pass_gap_m"], abs=2e-4) and m["x_tolerance_m"] >= top.min_x_tolerance_m
    assert m["finger_below_top_m"] >= top.min_finger_below_top_m and m["palm_gap_m"] >= top.palm_gap_m
    assert abs(m["side_offset_m"]) < 1e-4 and m["palm_tilt_deg"] == 0.0
    # the grasp point is where the fingertips meet the far face; the hand target is the rubber-hand origin of that wrist
    assert g["grasp_point"][2] == pytest.approx(1.0 - m["finger_below_top_m"], abs=2e-4) and g["raised_m"] > 0
    assert np.allclose(g["hand_target"], g["wrist"] + T.PALM_DOWN @ T.hand_geometry(top)["origin"])
    assert np.allclose(g["wrist"] + T.PALM_DOWN @ g["offset"], g["grasp_point"])
    again = T.top_margins(g["wrist"], T.PALM_DOWN, *_cube(0.10), top)
    assert again == m


@pytest.mark.parametrize("size, reason", [(0.05, "object_too_low"), (0.06, "object_too_low"), (0.07, None), (0.08, None),
                                          (0.10, None), (0.12, "object_too_wide"), (0.15, "object_too_wide")])  # fmt: skip
def test_top_grasp_takes_cubes_of_7_to_10cm_and_refuses_lower_and_wider_ones(size, reason):
    T, top = _top()
    g = T.top_grasp_geometry(*_cube(size), T.PALM_DOWN, top, CFG)
    assert (g["error"] or {}).get("reason") == reason
    if reason:
        assert "pick_top.min_" in g["error"]["message"]
    else:  # the hand is clear of the table whatever the cube's height
        assert g["margins"]["tip_table_clearance_m"] >= CFG.gripper.table_clearance_m + CFG.pick.table_margin_m - 1e-4


def test_top_grasp_refuses_a_wrist_that_is_not_palm_down_and_measures_the_width_along_the_hand():
    T, top = _top()
    tilt = np.radians(top.max_palm_tilt_deg + 2.0)
    Rx = np.array([[1.0, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    g = T.top_grasp_geometry(*_cube(0.10), Rx @ T.PALM_DOWN, top, CFG)
    assert g["error"]["reason"] == "wrist_not_palm_down" and g["margins"]["palm_tilt_deg"] == pytest.approx(top.max_palm_tilt_deg + 2.0, abs=0.01)
    # a 6 x 12 cm block 12 cm tall: taken across its 6 cm, refused when it lies the other way (the side grasp's width
    # is the footprint's extent along its closing axis; here it is the thickness along the hand)
    c, _, _, tz, table = _cube(0.12)
    assert T.top_grasp_geometry(c, 0.0, [0.06, 0.12, 0.12], tz, table, T.PALM_DOWN, top, CFG)["error"] is None
    assert T.top_grasp_geometry(c, np.pi / 2, [0.06, 0.12, 0.12], tz, table, T.PALM_DOWN, top, CFG)["error"]["reason"] == "object_too_wide"
    assert T.footprint_chord([0.1, 0.1, 0.1], np.radians(10.0), [1, 0]) == pytest.approx(0.1 / np.cos(np.radians(10.0)))


def test_top_grasp_of_the_left_hand_is_the_mirror_image():
    T, top = _top()
    M = np.diag([1.0, -1.0, 1.0])
    r = T.top_grasp_geometry(*_cube(0.10, y=-0.15), T.PALM_DOWN, top, CFG, "right")
    left = T.top_grasp_geometry(*_cube(0.10, y=0.15), M @ T.PALM_DOWN @ M, top, CFG, "left")
    assert np.allclose(left["hand_target"], M @ r["hand_target"]) and np.allclose(left["grasp_point"], M @ r["grasp_point"])
    assert np.allclose(left["offset"], r["offset"]) and left["margins"] == {**r["margins"], "side_offset_m": left["margins"]["side_offset_m"]}
    assert abs(left["margins"]["side_offset_m"]) < 1e-4


def test_top_grasp_type_is_one_with_the_thumb_across_the_palm_and_says_why():
    T, top = _top()
    from agentic_humanoids.real.grasp_library import load_grasp_library, select_grasp

    g = T.top_grasp_type("box", [0.10, 0.10, 0.10], top)
    assert g["grasp_type"] == "tripod" and g["status"] == "guess" and g["select_grasp"] == "NEEDS_BOTH_HANDS"
    assert "thumb across the palm" in g["why"] and 0.10 > g["width_range_m"][1]  # outside the library's guessed range
    assert select_grasp("box", [0.08] * 3, both_hands=False).grasp_type == "power"  # the thumb out while the fingers close
    assert T.top_grasp_type("box", [0.08] * 3, top)["grasp_type"] == "tripod"
    small = T.top_grasp_type("box", [0.05, 0.05, 0.12], top)  # the library's own choice is kept when it fits a top grasp
    assert small["grasp_type"] == "tripod" == small["select_grasp"] and small["why"].startswith("select_grasp: ")
    lib = load_grasp_library()
    assert all(lib.grasps[n].preshape["thumb_rot"] == 0 for n in top.grasp_types)


def test_top_config_changes_only_what_the_pick_reads_for_the_grasp():
    T, top = _top()
    t = T.top_config(CFG, top, [0.222, 0.046, 0.032])
    f = P.hand_frame(t, "left")
    assert f["offset"].tolist() == [0.222, -0.046, 0.032] and f["axis"].tolist() == [1.0, -0.0, 0.0]
    assert np.allclose(f["points"], T.hand_geometry(top, "left")["points"])
    assert f["points"][:, 1].min() == pytest.approx(-0.1123, abs=1e-4)  # the straight thumb's tip: the lowest point
    assert (t.pick.grasp_tol_m, t.pick.refine_iters, t.pick.max_approach_raise_m) == (top.grasp_tol_m, top.refine_iters, top.max_approach_raise_m)
    assert t.pick.dwell_s == CFG.pick.dwell_s
    assert t.executor.motiongen_overrides["bank"] == {**CFG.executor.motiongen_overrides["bank"], "max_distance_m": top.bank_max_distance_m}
    assert t.safety == CFG.safety and t.export == CFG.export and t.sim_gate == CFG.sim_gate and t.pick.skill_id == CFG.pick.skill_id
    assert CFG.pick.grasp_tol_m == 0.005 and "max_distance_m" not in CFG.executor.motiongen_overrides["bank"]  # cfg itself untouched


def test_variant_is_the_side_grasp_when_it_fits_or_the_top_grasp_is_not_to_be_tried():
    T, top = _top()
    box = ([0.45, -0.15, 0.95], 0.0, [0.1] * 3, 1.0, 0.9, "right", CFG)
    assert T.top_variant({"error": None}, *box) == {"variant": "side", "record": {"variant": "side", "variant_why": "the side grasp fits"}}
    low = {"error": {"reason": "object_too_low", "message": "too low"}}
    off = T.top_variant(low, *box, top=T.load_pick_top_config(overrides={"enabled": False}))
    assert off["variant"] == "side" and "pick_top.enabled is false" in off["record"]["variant_why"] and "error" not in off
    other = T.top_variant(low, *box, top=T.load_pick_top_config(overrides={"after_side_refusals": ["object_too_wide"]}))
    assert other["variant"] == "side" and "after_side_refusals" in other["record"]["variant_why"]


def test_hand_schedule_names_the_grasp_type_and_keeps_its_shape():
    info = {"num_frames": 1500, "duration_s": 30.0, "grasp_frame": 615}
    plain, s = P.hand_schedule(info, "right", CFG), P.hand_schedule(info, "right", CFG, "tripod")
    assert s["actions"] == [{"t_s": 12.3, "frame": 615, "hand": "right", "action": "grasp", "grasp": "tripod"}]
    assert list(s) == list(plain) and {k: v for k, v in s.items() if k != "actions"} == {k: v for k, v in plain.items() if k != "actions"}
    assert s["before"] == [{"hand": "right", "action": "open"}]
    assert list(s["actions"][0]) == ["t_s", "frame", "hand", "action", "grasp"]  # the key real.hand_skill_plan writes


def test_pose_shift_moves_the_hand_and_keeps_the_wrist_orientation():
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.real.pick_top_motion import approach_raise, hold_pose_shift

    m = CanonicalMotion.standing(30, fps=20.0)
    q = m.q.copy()
    q[:, 22], q[:, 25] = np.linspace(-0.3, -0.9, 30), 0.8
    off = np.zeros((30, 3))
    off[10:] = [0.03, -0.02, 0.06]
    s, rep = hold_pose_shift(m.copy(q=q), off)
    ch = ArmChain("right")
    (p0, R0), (p1, R1) = ch.tip_pos_rot(q), ch.tip_pos_rot(s.q)
    assert np.allclose(p1[10:] - p0[10:], [0.03, -0.02, 0.06], atol=1e-4) and np.abs(R1 - R0).max() < 1e-3
    assert np.array_equal(s.q[:10], q[:10]) and np.array_equal(np.delete(s.q, ch.free_idx, axis=1), np.delete(q, ch.free_idx, axis=1))
    assert rep["max_pos_err_m"] < 1e-4 and rep["max_rot_err_deg"] < 0.05
    _, far = hold_pose_shift(m.copy(q=q), off * 20.0)  # 1.2 m up: out of reach, reported, not raised
    assert far["max_pos_err_m"] > 0.1
    # the raise is never under the shortfall, and nothing is asked for where no point is over the table
    pos = np.c_[np.linspace(0.0, 0.5, 51), np.zeros(51), np.r_[np.linspace(0.9, 1.0, 26), np.full(25, 1.0)]]
    rot = np.tile(np.eye(3), (51, 1, 1))
    r = approach_raise([(pos, rot, [[0.1, 0.0, -0.07]], 0.02)], 0.9, 0.3, 50, 2)
    over = np.convolve(pos[:, 0] + 0.1 > 0.3, [1, 1, 1], "same") > 0  # over the table in this frame or one next to it
    short = np.where(over, 0.9 + 0.02 - (pos[:, 2] - 0.07), 0.0).clip(0.0)
    assert (r[:50] >= short[:50] - 1e-9).all() and r[50] == 0.0 and r[:10].max() == 0.0 and r.max() <= short.max() + 1e-9


def test_early_arrival_brings_the_hand_to_rest_before_the_contact_frame_without_a_faster_way_down():
    from agentic_humanoids.real.pick_top_motion import early_arrival

    m = CanonicalMotion.standing(40, fps=20.0).copy(contact_frame=24)
    q = m.q.copy()  # still for 10 frames, up for 10, down for 4 at constant speed, stops within one frame, lifts
    q[:, 22] = -np.r_[np.zeros(11), np.linspace(0.04, 0.36, 9), 0.4, 0.3, 0.2, 0.1, np.zeros(7), np.linspace(0.02, 0.2, 9)]
    e, info = early_arrival(m.copy(q=q), 4, 2)
    assert info == {"peak_frame": 20, "lead_frames": 4, "rest_frames": 2}
    assert e.num_frames == 40 and e.contact_frame == 24 and np.array_equal(e.q[24:], q[24:]) and np.array_equal(e.q[:7], q[:7])
    assert np.array_equal(e.q[22:25], np.repeat(q[24:25], 3, axis=0))  # at rest two frames early
    assert np.allclose(e.q[7:17], q[11:21], atol=1e-6)  # the way up, four frames earlier
    down = np.abs(np.diff(e.q[16:25, 22]))
    assert down.max() <= 0.1 + 1e-6 and down[-3] < 0.03 and (down[:-2] > 0).all()  # not faster, and it slows to a stop
    same, none = early_arrival(m.copy(q=q), 0, 0)
    assert same.q is not None and np.array_equal(same.q, q) and none["lead_frames"] == 0 == none["rest_frames"]


@needs_top_bank
def test_contact_frame_of_a_top_bank_clip_is_palm_down_at_rest_then_lifts():
    T, top = _top()
    from agentic_humanoids.adapter.fk import effector_pos
    from agentic_humanoids.motiongen.cache import MotionBank
    from agentic_humanoids.motiongen.config import load_config

    bank = MotionBank.from_config(load_config(dict(CFG.executor.motiongen_overrides)))
    entry, _ = bank.nearest(top.bank_skill_id, [0.33, -0.19, 0.88])
    m = bank.load(entry)
    c = m.contact_frame
    hand = effector_pos(m.q.astype(float), m.root_pos.astype(float), m.root_quat.astype(float), "right_rubber_hand")
    assert np.allclose(hand[c], entry["target_rb"], atol=1e-3)
    assert np.linalg.norm(hand[c + 1] - hand[c]) * m.fps < 0.02 and hand[-1, 2] - hand[c, 2] > 0.04
    assert hand[:c, 2].max() - hand[c, 2] > 0.05  # it comes down on the contact from above
    R = P.wrist_pose(m.q[c], m.root_pos[c], m.root_quat[c])[1]
    assert np.degrees(np.arccos(np.clip(np.sum(R * T.PALM_DOWN, axis=0), -1, 1))).max() < 4.0  # fingers +x, palm down


def _step_files(tmp):
    return sorted(p.name for p in (tmp / "step0").iterdir())


@needs_pick_bank
@needs_top_bank
@pytest.mark.parametrize("y, arm", [(-0.15, "right"), (0.15, "left")])
def test_top_pick_of_the_10cm_cube_end_to_end_on_a_rendered_capture(tmp_path, y, arm):
    T, top = _top()
    from agentic_humanoids.real.plan import plan_instruction
    from agentic_humanoids.real.sim_gate import evaluate_gate

    res, s = plan_instruction("pick up the orange box", synthetic_capture((0.47, y, 0.95), cfg=CFG), CFG, tmp_path, writer=None)
    assert res.status.value == "SUCCEEDED", s["errors"]
    assert [d["skill_id"] for d in s["decisions"]] == ["pick_stand"]  # the agent still asks for pick_stand
    assert s["skill_id"] == "pick_stand" and s["press_step"] == "step0" and s["hand_schedule"] == "step0/hand_schedule.json"
    plan, ex = s["plan"], s["plan"]["export"]
    g, tg = plan["grasp"], plan["grasp"]["top"]
    # which variant and why: the side grasp's refusal is on record
    assert g["variant"] == "top" and g["side_refusal"]["reason"] == "object_too_wide" and "the top grasp fits" in g["variant_why"]
    assert g["arm"] == arm == plan["api1"]["arm"] and plan["api1"]["bank_entry"].startswith(top.bank_skill_id)
    assert g["rotation_from_clip"].startswith(top.bank_skill_id)
    # schedule: the side pick's shape, plus the grasp type on the grasp action
    sched = json.loads((tmp_path / s["hand_schedule"]).read_text())
    assert sched == plan["hand_schedule"] == json.loads((tmp_path / "step0/plan.json").read_text())["hand_schedule"]
    assert list(sched) == ["version", "motion", "fps", "frames", "duration_s", "arm", "before", "actions"]
    assert sched["version"] == 1 and sched["motion"] == CFG.pick.motion_name and sched["fps"] == 50
    assert sched["frames"] == ex["num_frames"] and sched["duration_s"] == ex["duration_s"] and sched["arm"] == arm
    assert sched["before"] == [{"hand": arm, "action": "open"}]
    a, b = ex["dwell_frames"]
    assert sched["actions"] == [{"t_s": round(a / 50, 3), "frame": a, "hand": arm, "action": "grasp", "grasp": "tripod"}]
    assert tg["grasp_type"]["grasp_type"] == "tripod" and tg["grasp_type"]["status"] == "guess"
    # dwell: the pick's length, the press frame in its middle, the whole robot still
    assert ex["grasp_frame"] == a and b - a == round(CFG.pick.dwell_s * 50) and ex["press_frame"] == (a + b) // 2
    arrays = np.load(tmp_path / "step0/sonic_arrays.npz")
    jp = arrays["joint_pos"]
    assert len(jp) == ex["num_frames"] and np.ptp(jp[a:b + 1], axis=0).max() == 0.0
    assert np.abs(jp[a - 30] - jp[a]).max() > 0.01 and np.abs(jp[b + 60] - jp[b]).max() > 0.001
    # checks: joint speed, the hand on the way in, during the dwell and on the way out, the held object's bottom
    sf = plan["safety"]
    assert sf["passed"] and sf["metrics"]["max_joint_speed_rad_s"] <= CFG.safety.max_joint_speed_rad_s
    assert sf["metrics"]["min_hand_table_clearance_m"] >= CFG.gripper.table_clearance_m
    assert sf["metrics"]["min_object_table_clearance_m"] >= CFG.pick.object_clearance_m
    # the same table check with the top grasp's own envelope, recomputed here from the exported arrays
    from agentic_humanoids.real.export import SONIC_BODIES, hand_table_clearance

    min_x = plan["box_center"][0] - plan["box_extents_m"][0] / 2 - CFG.gripper.table_edge_margin_m
    clr = hand_table_clearance(arrays, plan["table_z_m"], T.hand_geometry(top, arm)["points"], (arm,), min_x)
    assert clr["min_clearance_m"] == pytest.approx(sf["metrics"]["min_hand_table_clearance_m"], abs=2e-3)
    still = {k: arrays[k][a:b + 1] for k in ("body_pos_w", "body_quat_w")}
    assert hand_table_clearance(still, plan["table_z_m"], T.hand_geometry(top, arm)["points"], (arm,), min_x)["min_clearance_m"] >= 0.022
    # geometry at the grasp frame: palm down, the cube between the thumb and the fingertips with the planned margins
    m = tg["margins_at_grasp"]
    assert m["palm_tilt_deg"] <= top.max_palm_tilt_deg and m["palm_gap_m"] >= top.palm_gap_m - top.grasp_tol_m
    assert m["x_tolerance_m"] >= top.min_x_tolerance_m and m["finger_below_top_m"] >= top.min_finger_below_top_m
    assert abs(m["side_offset_m"]) <= top.grasp_tol_m and m["tip_table_clearance_m"] >= 0.022
    assert all(abs(m[k] - tg["margins"][k]) <= top.grasp_tol_m for k in ("thumb_gap_m", "finger_pass_gap_m", "finger_below_top_m"))
    # the hand is at rest when the dwell starts: two roundings of the grasp frame do not leave it short of the grasp
    hz = arrays["body_pos_w"][:, SONIC_BODIES.index(f"{arm}_wrist_yaw_link")]
    assert np.abs(hz[a - 3:a] - hz[a]).max() < 5e-4 and tg["ik"]["rest_frames"] == top.descent_rest_frames
    # on the way down the thumb (it travels across the palm) stays in front of the cube's near face
    assert m["thumb_gap_on_the_way_in_m"] >= top.min_x_tolerance_m - top.grasp_tol_m
    assert np.linalg.norm(np.array(ex["grasp_center_at_grasp"]) - plan["grasp_point"]) <= top.grasp_tol_m
    assert np.allclose(plan["grasp_point"][:2], plan["box_center"][:2]) and plan["grasp_point"][2] < plan["box_top_z_m"]
    assert plan["hand_target"][2] > plan["box_top_z_m"]  # the hand is above the cube
    # the wrist comes down on the cube from above and goes back up before it returns
    wz = arrays["body_pos_w"][:, SONIC_BODIES.index(f"{arm}_wrist_yaw_link"), 2]
    assert wz[ex["task_frames"][0]:a].max() - wz[a] > 0.03 and wz[ex["lift_end_frame"]] - wz[b] > 0.04
    assert ex["dwell_frames"][1] < ex["lift_end_frame"] < ex["retreat_frames"][0] < ex["retreat_frames"][1] <= ex["task_frames"][1]
    # sim gate arithmetic on a perfect log of this reference
    gate = evaluate_gate(_perfect_log(tmp_path / "deploy", jp), jp, ex["press_frame"], "", CFG.sim_gate, arm=plan["api1"]["arm"],
                         press_depth_m=CFG.executor.press_depth_m, task_frames=ex["task_frames"])  # fmt: skip
    assert gate["passed"], gate["failures"]
    assert gate["metrics"]["aim_err_m"] < 1e-6 and abs(gate["metrics"]["reach_shortfall_m"]) < 1e-6


@needs_pick_bank
@needs_top_bank
def test_top_pick_keeps_the_step_folder_and_the_summary_keys_of_the_side_pick(tmp_path):
    from agentic_humanoids.real.plan import plan_instruction

    tall = load_real_config(overrides=TALL)
    _, side = plan_instruction("pick up the orange thing", synthetic_capture((0.42, -0.15, 0.97), size_m=0.14, cfg=tall), tall, tmp_path / "side", writer=None)
    _, top = plan_instruction("pick up the orange box", synthetic_capture((0.47, -0.15, 0.95), cfg=CFG), CFG, tmp_path / "top", writer=None)
    assert side["plan"]["grasp"]["variant"] == "side" and side["plan"]["grasp"]["variant_why"] == "the side grasp fits"
    assert "top" not in side["plan"]["grasp"] and "grasp" not in side["plan"]["hand_schedule"]["actions"][0]
    assert top["plan"]["grasp"]["variant"] == "top"
    assert list(top) == list(side) and list(top["plan"]) == list(side["plan"]) and list(top["plan"]["export"]) == list(side["plan"]["export"])
    assert set(side["plan"]["grasp"]) < set(top["plan"]["grasp"])  # the top plan adds keys to "grasp", removes none
    assert _step_files(tmp_path / "top") == _step_files(tmp_path / "side") == ["api1", "hand_schedule.json", "plan.json", "sonic_arrays.npz"]
    assert list(top["plan"]["safety"]["metrics"]) == list(side["plan"]["safety"]["metrics"])


@needs_pick_bank
@needs_top_bank
def test_a_5cm_cube_is_refused_by_both_grasps_with_both_reasons(tmp_path):
    from agentic_humanoids.real.plan import plan_instruction

    cfg = load_real_config(overrides={**ON, "perception": {"box_extents_m": [0.05, 0.05, 0.05]}})
    res, s = plan_instruction("pick up the orange box", synthetic_capture((0.47, -0.15, 0.925), size_m=0.05, cfg=cfg), cfg, tmp_path, writer=None)
    assert res.status.value != "SUCCEEDED" and s["skill_id"] == "pick_stand"
    err = next(e for e in s["errors"] if e.startswith("INVALID_REQUEST"))
    assert "lowest safe grasp height" in err and "top grasp:" in err and "pick_top.min_finger_below_top_m" in err
    assert s["hand_schedule"] is None and s["press_step"] is None and not (tmp_path / "step0/hand_schedule.json").exists()
    g = json.loads((tmp_path / "step0/plan.json").read_text())["grasp"]
    assert g["variant"] is None and g["side_refusal"]["reason"] == "object_too_low" == g["top_refusal"]["reason"]
    assert g["top_refusal"]["margins"]["finger_below_top_m"] < 0.005


@needs_pick_bank
@needs_top_bank
def test_a_cube_too_close_for_a_top_grasp_fails_with_a_structured_error(tmp_path):
    from agentic_humanoids.real.plan import plan_instruction

    res, s = plan_instruction("pick up the orange box", synthetic_capture((0.36, -0.15, 0.95), cfg=CFG), CFG, tmp_path, writer=None)
    assert res.status.value != "SUCCEEDED" and s["hand_schedule"] is None and s["press_step"] is None
    assert any(e.startswith("TARGET_UNREACHABLE") and "top-grasp hand pose" in e for e in s["errors"])
    plan = json.loads((tmp_path / "step0/plan.json").read_text())
    assert plan["grasp"]["variant"] == "top" and plan["api1"]["error"]["detail"]["reason"] == "pose_shift_residual"
