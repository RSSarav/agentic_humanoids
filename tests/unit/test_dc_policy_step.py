"""DreamControl's shipped pick policy as a planned-only step of a real-G1 plan (``real.dc_policy_step``). CPU only.

    <python> -m pytest -q tests/unit/test_dc_policy_step.py
"""
from __future__ import annotations

import json

from agentic_humanoids.real import dc_policy_step as D
from agentic_humanoids.real.capture import synthetic_capture
from agentic_humanoids.real.config import load_real_config

ON = {"agent": {"provider": "mock"}, "walk": {"enabled": False}, "gripper": {"enabled": True, "dc_policy_skills": True},
      "perception": {"box_extents_m": [0.05, 0.05, 0.20]}}  # the cuboid the policy was trained on


def _plan(tmp_path, cfg, text, at=(0.39, -0.135, 1.0)):  # near face; the table top is 0.10 m below its centre
    from agentic_humanoids.real.plan import plan_instruction

    return plan_instruction(text, synthetic_capture(at, size_m=0.20, cfg=cfg), cfg, tmp_path, writer=None)


def test_off_by_default_and_only_the_policy_that_works_in_simulation_is_offered():
    assert not D.dc_skills_offered(load_real_config(overrides={"gripper": {"enabled": True}}))
    cfg = load_real_config(overrides=ON)
    assert D.offered_ids() == ["dc_pick_side_ub"] and D.agent_registry(cfg).enabled_ids()[-1] == "dc_pick_side_ub"
    assert "dc_pick_side_ub" not in D.agent_registry(load_real_config(overrides={"gripper": {"enabled": True}})).enabled_ids()


def test_policy_pick_is_planned_with_the_operator_command_and_is_never_ready(tmp_path):
    cfg = load_real_config(overrides=ON)
    res, s = _plan(tmp_path, cfg, "policy pick the orange box")
    assert res.status.value == "SUCCEEDED", s["errors"]
    assert [d["skill_id"] for d in s["decisions"]] == ["dc_pick_side_ub"] and s["ready"] is False and s["press_step"] is None
    (d,) = s["dc_policy_steps"]
    rec = json.loads((tmp_path / d["file"]).read_text())
    x, y, z = rec["target_policy_m"]
    assert 0.34 <= x <= 0.44 and -0.30 <= y <= 0.0 and abs(z - 0.293) <= 0.04 and rec["ok"] and rec["executed_on_robot"] is False
    assert d["real_blockers"] == [] and "dc_policy_launch.py" in d["operator_command"] and "Pick_UB" in d["operator_command"]
    assert s["hand_steps"] == []


def test_a_target_the_policy_was_not_trained_on_is_refused(tmp_path):
    cfg = load_real_config(overrides=ON)
    res, s = _plan(tmp_path, cfg, "policy pick the orange box", at=(0.39, -0.135, 0.90))  # support at 0.80 m: too low
    assert res.status.value != "SUCCEEDED" and s["dc_policy_steps"] == [] and s["ready"] is False
    assert res.errors[-1].code.value == "TARGET_UNREACHABLE" and res.errors[-1].detail["problems"]


def test_pick_and_press_words_are_still_the_other_skills(tmp_path):
    from agentic_humanoids.real.runtime import RealTabletopPerceiver, rewrite_instruction

    cfg = load_real_config(overrides={**ON, "pick": {"enabled": True}})
    g = RealTabletopPerceiver(synthetic_capture(), cfg).perceive()
    drv = D.driver_factory(cfg)(None)
    for text, skill in (("pick up the box", "pick_stand"), ("touch the box", "press_button_stand"),
                        ("close your hand on the box", "close_hand"), ("dreamcontrol pick the box", "dc_pick_side_ub")):
        assert [s_.skill_id for s_ in drv.run(rewrite_instruction(text, cfg), g).plan.steps] == [skill]
