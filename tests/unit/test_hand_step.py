"""``close_hand`` / ``open_hand`` on the real planning path (``real.hand_step``). CPU only; no robot, no LLM: the
multi-step plans come from a stand-in ``claude`` script that prints a fixed reply.

Tests marked ``needs_pick_bank`` / ``needs_press_bank`` use the motion bank and are skipped without it.

    <python> -m pytest -q tests/unit/test_hand_step.py
"""
from __future__ import annotations

import json
import stat

import pytest

from agentic_humanoids.real import hand_step as H
from agentic_humanoids.real.capture import synthetic_capture
from agentic_humanoids.real.config import REPO_ROOT, load_real_config

MOCK = {"agent": {"provider": "mock"}}
ON = {**MOCK, "gripper": {"enabled": True}, "pick": {"enabled": True}, "walk": {"enabled": False},
      "perception": {"box_extents_m": [0.06, 0.06, 0.14]}}  # a block the hand can take from the side
BANK = REPO_ROOT / "runs/motiongen/bank/dc_real_v1/index.json"


def _bank_has(skill: str) -> bool:
    return BANK.exists() and any(e["skill_id"] == skill for e in json.loads(BANK.read_text())["entries"])


needs_pick_bank = pytest.mark.skipif(not _bank_has("pick_stand"), reason="no pick_stand bank entries (scripts/real/build_dc_pick_bank.py)")
needs_press_bank = pytest.mark.skipif(not _bank_has("press_button_stand"), reason="bank dc_real_v1 not built")


def _cap(cfg, x=0.42):
    return synthetic_capture((x, -0.15, 0.97), size_m=0.14, cfg=cfg)


def _scripted(tmp_path, steps, **over):
    """Config whose agent is a stand-in ``claude`` that replies with ``steps`` and saves its arguments to ``argv.json``."""
    reply = {"tool_name": "plan_sequence", "steps": [{"step_id": f"s{i + 1}", "object_id": "box_1", "slow_down_factor": 1.0,
             "depends_on": [], **s} for i, s in enumerate(steps)], "assumptions": [], "reasoning": "scripted"}  # fmt: skip
    exe = tmp_path / "claude_stub.py"
    exe.write_text("#!/usr/bin/env python3\nimport json, sys\n"
                   f"json.dump(sys.argv[1:], open({str(tmp_path / 'argv.json')!r}, 'w'))\n"
                   f"print(json.dumps({{'is_error': False, 'result': json.dumps({reply!r})}}))\n")  # fmt: skip
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return load_real_config(overrides={**ON, **over, "agent": {"provider": "claude_code", "claude_command": str(exe)}})


def _plan(tmp_path, cfg, text="pick up the orange thing"):
    from agentic_humanoids.real.plan import plan_instruction

    return plan_instruction(text, _cap(cfg), cfg, tmp_path / "run", writer=None)


# ---------------------------------------------------------------------------------------------------- agent side
def test_hand_skills_are_offered_only_with_the_hands_mounted_and_the_switch_on():
    assert H.agent_registry(load_real_config(overrides=ON)).enabled_ids() == ["press_button_stand", "pick_stand", "close_hand", "open_hand"]
    for g in ({"enabled": False}, {"enabled": True, "hand_skills": False}):
        cfg = load_real_config(overrides={**ON, "gripper": g})
        assert not H.hand_skills_offered(cfg)
        assert not {"close_hand", "open_hand"} & set(H.agent_registry(cfg).enabled_ids())


def test_keyword_agent_still_chooses_pick_and_press_and_knows_the_hand_words():
    from agentic_humanoids.real.runtime import RealTabletopPerceiver, rewrite_instruction

    cfg = load_real_config(overrides=ON)
    g = RealTabletopPerceiver(_cap(cfg), cfg).perceive()
    drv = H.driver_factory(cfg)(None)

    def skill(text):
        r = drv.run(rewrite_instruction(text, cfg), g)
        return [s.skill_id for s in r.plan.steps] if r.plan else r.status.value

    assert skill("pick up the orange thing") == ["pick_stand"] and skill("grasp the box") == ["pick_stand"]
    assert skill("touch the orange box") == ["press_button_stand"]
    assert skill("close your hand on the box") == ["close_hand"] and skill("squeeze the box") == ["close_hand"]
    assert skill("open your hand over the box") == ["open_hand"] and skill("let go of the box") == ["open_hand"]


def test_claude_provider_gets_the_skill_ids_and_the_hand_text(tmp_path):
    cfg = _scripted(tmp_path, [{"skill_id": "close_hand"}])
    df = H.driver_factory(cfg)
    line = df.provider.enabled_skills[0]
    assert line.startswith("press_button_stand, pick_stand, close_hand, open_hand\n")
    assert "pick_stand on the object, then close_hand on the same object" in line and "hand=right grasp=pinch" in line
    assert all(g in line for g in ("power", "hook", "pinch", "tripod", "clamp"))
    assert df.provider.fallback.keywords["close_hand"]


def test_step_hints_read_the_rationale_before_the_instruction():
    class P:
        last_info = {"raw": {"steps": [{"skill_id": "pick_stand"}, {"skill_id": "close_hand", "rationale": "hand=left grasp=hook"}]}}

    ctx = {"instruction": "pinch it with your right hand", "provider": P}
    assert H.step_hints("close_hand", 1, ctx, ["pinch", "hook"]) == {"hand": "left", "grasp": "hook"}
    assert H.step_hints("close_hand", 0, ctx, ["pinch", "hook"]) == {"hand": "right", "grasp": "pinch"}  # step 0 is the pick
    assert H.step_hints("close_hand", 0, None) == {}


# ---------------------------------------------------------------------------------------------------- standalone
def test_close_hand_alone_is_a_ready_plan_with_the_robot_command(tmp_path):
    cfg = load_real_config(overrides=ON)
    res, s = _plan(tmp_path, cfg, "close your hand on the orange box")
    assert res.status.value == "SUCCEEDED" and [d["skill_id"] for d in s["decisions"]] == ["close_hand"]
    assert s["ready"] is True and s["press_step"] is None and s["reference_dir"] is None and s["hand_schedule"] is None
    (h,) = s["hand_steps"]
    assert (h["step"], h["file"], h["when"], h["skill_id"], h["hands"]) == ("step0", "step0/hand.json", "now", "close_hand", ["right"])
    assert h["command"] == f"grasp --type {h['grasp_type']} --hand right" and h["grasp_type"] == "tripod"  # 6 cm block
    rec = json.loads((tmp_path / "run" / h["file"]).read_text())
    assert rec["status"] == "READY" and rec["object_id"] == "box_1" and rec["executed_on_robot"] is False
    assert rec["tried_on_real_hand"] is False and rec["after_motion_step"] is None


def test_instruction_words_choose_hand_and_grasp_and_open_hand_releases(tmp_path):
    cfg = load_real_config(overrides=ON)
    _, s = _plan(tmp_path, cfg, "close your left hand on the box, power type")
    assert s["hand_steps"][0]["command"] == "grasp --type power --hand left"
    _, s = _plan(tmp_path / "b", cfg, "open both hands over the box")
    assert s["ready"] and s["hand_steps"][0]["command"] == "release --hand both" and s["hand_steps"][0]["hands"] == ["left", "right"]


def test_a_grasp_that_cannot_be_done_is_a_structured_error(tmp_path):
    cfg = load_real_config(overrides=ON)
    res, s = _plan(tmp_path, cfg, "clamp the box with your right hand")  # clamp needs both hands
    assert res.status.value != "SUCCEEDED" and s["ready"] is False and s["hand_steps"] == []
    assert res.errors[-1].detail["reason"] == "NEEDS_BOTH_HANDS"


# ---------------------------------------------------------------------------------------------------- after a motion
@needs_pick_bank
def test_close_hand_after_a_pick_fires_at_the_contact_of_that_motion(tmp_path):
    cfg = _scripted(tmp_path, [{"skill_id": "pick_stand"}, {"skill_id": "close_hand", "rationale": "hand=right grasp=power"}])
    res, s = _plan(tmp_path, cfg)
    assert res.status.value == "SUCCEEDED", s["errors"]
    assert s["agent"]["provider"] == "claude_code" and [d["skill_id"] for d in s["decisions"]] == ["pick_stand", "close_hand"]
    assert "close_hand" in json.loads((tmp_path / "argv.json").read_text())[-1]  # the system prompt carried the hand text
    # the motion step is still the one that is gated and pushed; its schedule now carries the agent's grasp
    assert s["press_step"] == "step0" and s["skill_id"] == "pick_stand" and s["hand_schedule"] == "step0/hand_schedule.json"
    ex = s["plan"]["export"]
    sched = json.loads((tmp_path / "run" / s["hand_schedule"]).read_text())
    assert sched == s["plan"]["hand_schedule"] == json.loads((tmp_path / "run/step0/plan.json").read_text())["hand_schedule"]
    g = ex["grasp_frame"]
    assert sched["actions"] == [{"t_s": round(g / 50, 3), "frame": g, "hand": "right", "action": "grasp", "grasp": "power"}]
    assert sched["before"] == [{"hand": "right", "action": "open"}] and sched["frames"] == ex["num_frames"]
    (h,) = s["hand_steps"]
    assert (h["when"], h["merged_into"], h["command"], h["contact_t_s"]) == ("at_contact", "step0/hand_schedule.json", None, round(g / 50, 3))
    rec = json.loads((tmp_path / "run/step1/hand.json").read_text())
    assert rec["after_motion_step"] == "step0" and rec["hints"] == {"hand": "right", "grasp": "power"} and rec["tried_on_real_hand"]


@needs_pick_bank
def test_without_a_hint_the_grasp_type_comes_from_the_object_and_the_hand_from_the_motion(tmp_path):
    cfg = _scripted(tmp_path, [{"skill_id": "pick_stand"}, {"skill_id": "close_hand"}])
    res, s = _plan(tmp_path, cfg)
    assert res.status.value == "SUCCEEDED", s["errors"]
    (a,) = json.loads((tmp_path / "run/step0/hand_schedule.json").read_text())["actions"]
    assert (a["hand"], a["action"], a["grasp"]) == ("right", "grasp", "tripod")


needs_top_bank = pytest.mark.skipif(not _bank_has("pick_top_stand"), reason="no pick_top_stand bank entries")


@needs_top_bank
def test_close_hand_after_a_top_grasp_keeps_the_top_grasps_type_unless_one_is_asked_for(tmp_path):
    from agentic_humanoids.real.plan import plan_instruction

    def plan(sub, step):
        cfg = _scripted(tmp_path, [{"skill_id": "pick_stand"}, step], perception={"box_extents_m": [0.10, 0.10, 0.10]})
        cap = synthetic_capture((0.47, -0.15, 0.95), size_m=0.10, cfg=cfg)  # the 10 cm cube: side grasp refused, top grasp
        res, s = plan_instruction("pick up the orange thing", cap, cfg, tmp_path / sub, writer=None)
        assert res.status.value == "SUCCEEDED", s["errors"]
        assert s["plan"]["grasp"]["variant"] == "top"
        return json.loads((tmp_path / sub / "step0/hand_schedule.json").read_text())["actions"]

    assert [a["grasp"] for a in plan("a", {"skill_id": "close_hand"})] == ["tripod"]
    assert [a["grasp"] for a in plan("b", {"skill_id": "close_hand", "rationale": "grasp=pinch"})] == ["pinch"]


@needs_pick_bank
def test_close_hand_with_the_hand_that_is_not_at_the_object_is_refused(tmp_path):
    cfg = _scripted(tmp_path, [{"skill_id": "pick_stand"}, {"skill_id": "close_hand", "rationale": "hand=left"}])
    res, s = _plan(tmp_path, cfg)  # the box is on the right: the pick uses the right arm
    assert res.status.value != "SUCCEEDED" and res.errors[-1].detail["reason"] == "HAND_NOT_AT_OBJECT" and s["hand_steps"] == []
    (a,) = json.loads((tmp_path / "run/step0/hand_schedule.json").read_text())["actions"]
    assert a["hand"] == "right" and "grasp" not in a  # the pick's schedule is untouched


def _wide(tmp_path, steps):
    """A two-step plan on a box too wide for one hand (the two-hand pick needs no bank)."""
    from agentic_humanoids.real.plan import plan_instruction

    wide = [0.15, 0.28, 0.20]
    cfg = _scripted(tmp_path, steps, perception={"box_extents_m": wide}, pick_bimanual={"enabled": True})
    return plan_instruction("pick up the orange thing", synthetic_capture((0.40, 0.0, 1.00), size_m=wide, cfg=cfg), cfg,
                            tmp_path / "run", writer=None)  # fmt: skip


def test_close_hand_after_a_two_hand_pick_means_both_hands_and_that_picks_grasp(tmp_path):
    res, s = _wide(tmp_path, [{"skill_id": "pick_stand"}, {"skill_id": "close_hand"}])
    assert res.status.value == "SUCCEEDED", s["errors"]
    sched = json.loads((tmp_path / "run/step0/hand_schedule.json").read_text())
    grasps = [a for a in sched["actions"] if a["action"] == "grasp"]
    assert sched["arm"] == "both" and sorted(a["hand"] for a in grasps) == ["left", "right"]
    assert {a["grasp"] for a in grasps} == {"clamp"} and len({a["frame"] for a in grasps}) == 1  # together, as before
    assert [a["action"] for a in sched["actions"]].count("release") == 2  # the pick's own set-down release is kept
    (h,) = s["hand_steps"]
    assert (h["when"], h["hands"], h["grasp_type"], h["merged_into"]) == ("at_contact", ["left", "right"], "clamp", "step0/hand_schedule.json")


def test_open_hand_after_a_two_hand_pick_opens_both_hands_after_the_motion(tmp_path):
    res, s = _wide(tmp_path, [{"skill_id": "pick_stand"}, {"skill_id": "open_hand"}])
    assert res.status.value == "SUCCEEDED", s["errors"]
    (h,) = s["hand_steps"]
    assert (h["when"], h["command"], h["hands"]) == ("now", "release --hand both", ["left", "right"])


def test_close_hand_with_one_hand_after_a_two_hand_pick_is_refused(tmp_path):
    res, s = _wide(tmp_path, [{"skill_id": "pick_stand"}, {"skill_id": "close_hand", "rationale": "hand=right grasp=power"}])
    assert res.status.value != "SUCCEEDED" and res.errors[-1].detail["reason"] == "HAND_NOT_AT_OBJECT" and s["hand_steps"] == []


@needs_pick_bank
def test_open_hand_after_a_pick_lets_go_once_the_motion_has_finished(tmp_path):
    cfg = _scripted(tmp_path, [{"skill_id": "pick_stand"}, {"skill_id": "open_hand"}])
    res, s = _plan(tmp_path, cfg)
    assert res.status.value == "SUCCEEDED", s["errors"]
    sched = json.loads((tmp_path / "run/step0/hand_schedule.json").read_text())
    assert [a["action"] for a in sched["actions"]] == ["grasp"] and "grasp" not in sched["actions"][0]  # the pick's own
    (h,) = s["hand_steps"]
    assert (h["when"], h["command"], h["merged_into"]) == ("now", "release --hand right", None)
    assert s["press_step"] == "step0" and s["ready"] is False  # no writer: the motion has no reference folder


def test_close_hand_after_a_press_is_refused_and_open_hand_after_it_runs_when_the_motion_is_over(tmp_path):
    import time
    from types import SimpleNamespace

    from agentic_humanoids.schemas import SkillRequest

    press = {"status": "SUCCEEDED", "step_dir": str(tmp_path / "step0"), "api1": {"arm": "left"},
             "export": {"press_frame": 200, "num_frames": 600, "duration_s": 12.0}}  # a press step: no hand schedule
    ex = SimpleNamespace(cfg=load_real_config(overrides=ON), out_dir=tmp_path, perceiver=None, last=dict(press))
    req = SkillRequest(skill_id="close_hand", object_id="box_1", target={"position": [0.4, -0.1, 0.95]})
    res = H.plan_hand_step(ex, req, 1, time.time())
    assert res.status.value == "ERROR" and res.error.detail["reason"] == "NO_GRASP_MOTION" and "pick_stand" in res.error.message
    assert ex.hand_steps == [] and ex.last == press and not list(tmp_path.rglob("*.json"))
    res = H.plan_hand_step(ex, req.model_copy(update={"skill_id": "open_hand"}), 1, time.time())
    rec = res.provenance.extra["hand_step"]
    assert res.status.value == "SUCCEEDED" and (rec["when"], rec["command"], rec["after_motion_step"]) == ("now", "release --hand left", "step0")
    assert ex.last == press and json.loads((tmp_path / "step1/hand.json").read_text())["command"] == "release --hand left"


# ---------------------------------------------------------------------------------------------------- unchanged paths
@needs_press_bank
def test_press_without_the_hands_has_no_hand_keys(tmp_path):
    from agentic_humanoids.real.plan import plan_instruction

    cfg = load_real_config(overrides={**MOCK, "gripper": {"enabled": False}})
    res, s = plan_instruction("touch the orange thing", synthetic_capture((0.32, -0.15, 0.95)), cfg, tmp_path, writer=None)
    assert res.status.value == "SUCCEEDED" and "hand_steps" not in s and not list(tmp_path.rglob("hand.json"))
