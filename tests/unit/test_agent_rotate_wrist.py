"""rotate_wrist in the agent (wave2): semantics, loop tool schema, fake executor, mock-provider loop, plan validation.

The agent chooses side / axis / angle_deg (semantic parameters, never joint trajectories); the tool's JSON schema bounds
them and an out-of-schema call is rejected before it reaches the executor. Plan mode is unchanged (``plan_sequence``
has no argument field, so the skill is a loop tool only). Run: .envs/sonic/bin/python -m pytest -q tests/unit/test_agent_rotate_wrist.py
"""

from __future__ import annotations

import dataclasses

from agentic_humanoids.agent.config import load_agent_config
from agentic_humanoids.agent.fake_sort import FakeSortExecutor
from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall
from agentic_humanoids.agent.llm.mock_loop import SortPolicyProvider
from agentic_humanoids.agent.loop import AgentLoop
from agentic_humanoids.agent.loop_config import load_loop_config
from agentic_humanoids.agent.models import Plan, Subgoal
from agentic_humanoids.agent.semantics import AgentRegistry, load_agent_registry
from agentic_humanoids.agent.tools import (
    build_tools,
    catalogue_text,
    derive_tools,
    validate_tool_schemas,
)
from agentic_humanoids.agent.validation import validate_plan

WRIST_SKILLS = ["tools.skills=[pick_side_table,place,rotate_wrist]"]
INSTR = "Sort the cubes into the buckets by colour, turning the right wrist 90 degrees before each place."


def test_semantics_object_less_parametric_and_hidden_from_plan_mode():
    reg = load_agent_registry("all_skills")
    s = reg.get("rotate_wrist")
    assert s.in_registry and s.executable and not s.takes_object and s.takes_arguments and not s.takes_motion
    assert (s.requires, s.effects) == (("standing",), ())
    assert not reg.is_enabled("rotate_wrist") and not load_agent_registry("p0").is_enabled("rotate_wrist")
    plan_tools = build_tools(reg, FakeSortExecutor().perceive())
    assert "rotate_wrist" not in str(plan_tools) and "rotate_wrist" not in catalogue_text(reg)


def test_loop_tool_schema_bounds_side_axis_angle():
    cfg = load_loop_config(WRIST_SKILLS)
    tools = derive_tools(load_agent_registry("all_skills"), FakeSortExecutor().perceive(), cfg.tools)
    validate_tool_schemas(tools)
    t = {x.name: x for x in tools}["rotate_wrist"]
    p = t.parameters["properties"]
    assert p["side"]["enum"] == ["left", "right"] and p["axis"]["enum"] == ["roll", "pitch", "yaw"]
    assert (p["angle_deg"]["minimum"], p["angle_deg"]["maximum"]) == (-180, 180)
    assert (p["target_deg"]["minimum"], p["target_deg"]["maximum"]) == (-180, 180)
    assert t.parameters["required"] == ["side", "axis"] and "object_id" not in p   # + exactly one angle (skill-checked)
    assert "oneOf" not in t.parameters and "anyOf" not in t.parameters             # provider schemas reject them
    assert "turns with the hand" in t.description and "Requires: standing." in t.description
    # the default loop profile (the recorded M0f cassette) is unchanged: no rotate_wrist tool
    assert "rotate_wrist" not in [x.name for x in derive_tools(load_agent_registry("all_skills"), FakeSortExecutor().perceive())]


def test_mock_provider_loop_calls_rotate_wrist_between_pick_and_place():
    env = FakeSortExecutor()
    wrist = {"side": "right", "axis": "roll", "angle_deg": 90}
    res = AgentLoop(SortPolicyProvider(wrist=wrist), cfg=load_loop_config(WRIST_SKILLS)).run(INSTR, env)
    assert (res.status, res.n_failures) == ("done", 0) and env.verdict()["success"]
    names = [s.name for s in res.steps]
    assert names == ["pick_side_table", "rotate_wrist", "place", "rotate_wrist"] * 3 + ["done"]  # turn, place, turn back
    w = [s for s in res.steps if s.name == "rotate_wrist"]
    back = {**wrist, "angle_deg": -90}
    assert [s.arguments for s in w] == [wrist, back] * 3 and env.received_args == [("rotate_wrist", wrist), ("rotate_wrist", back)] * 3
    assert [s.result.data["wrist"]["commanded_target_deg"] for s in w] == [90.0, 0.0] * 3
    assert not any(s.result.data["wrist"]["clamped"] for s in w) and all(s.result.ok for s in w)
    assert w[0].result.data["wrist"]["held_object_turned"] == "cube_red" and w[1].result.data["wrist"]["held_object_turned"] is None
    assert w[0].result.data["wrist"]["limits_deg"] == [-111.0, 111.0]           # MJCF roll limit 113 minus the 2 deg margin
    assert w[0].result.data["state"]["wrist_deg"] == {"right_roll": 90.0}         # the model sees the current angle
    assert env.received == [("pick_side_table", "cube_red"), ("place", "bucket_red"), ("pick_side_table", "cube_green"),
                            ("place", "bucket_green"), ("pick_side_table", "cube_blue"), ("place", "bucket_blue")]  # fmt: skip


def test_limit_cut_rotation_fails_and_reports_reached_and_limit_angles():
    """A request the joint limit cuts short is not a success (same rule as orchestrator.wrist); the result tells the
    model where the wrist is and where the limits are so it can choose a smaller angle."""
    env = FakeSortExecutor()
    turn = {"side": "right", "axis": "roll", "angle_deg": 90}
    prov = Scripted([("rotate_wrist", turn), ("rotate_wrist", turn), ("rotate_wrist", {**turn, "angle_deg": -20}),
                     ("done", {"summary": "turned"})])  # fmt: skip
    res = AgentLoop(prov, cfg=load_loop_config(WRIST_SKILLS)).run("turn the right wrist", env)
    r = [s.result for s in res.steps]
    assert [(x.ok, x.error_code) for x in r] == [(True, None), (False, "TARGET_UNREACHABLE"), (True, None), (True, None)]
    assert "beyond the joint limit" in r[1].message
    w = r[1].data["wrist"]
    assert (w["start_deg"], w["requested_target_deg"], w["measured_final_deg"], w["limits_deg"], w["clamped"]) == (
        90.0, 180.0, 111.0, [-111.0, 111.0], True)
    assert (r[2].data["wrist"]["measured_final_deg"], r[2].data["wrist"]["clamped"]) == (91.0, False)  # back inside


class Scripted:
    name, model = "scripted", "scripted-v1"

    def __init__(self, calls):
        self.calls, self.n = calls, 0

    def complete(self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None):
        name, args = self.calls[min(self.n, len(self.calls) - 1)]
        self.n += 1
        return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)])


def test_out_of_schema_wrist_call_is_rejected_before_the_executor():
    env = FakeSortExecutor()
    prov = Scripted([("rotate_wrist", {"side": "right", "axis": "roll", "angle_deg": 400}),
                     ("rotate_wrist", {"side": "up", "axis": "roll", "angle_deg": 10}),
                     ("rotate_wrist", {"side": "left", "axis": "yaw", "angle_deg": -30}),
                     ("done", {"summary": "turned"})])  # fmt: skip
    res = AgentLoop(prov, cfg=load_loop_config(WRIST_SKILLS)).run("turn the left wrist", env)
    ok = [(s.result.ok, s.result.error_code) for s in res.steps]
    assert ok == [(False, "AGENT_INVALID_OUTPUT"), (False, "AGENT_INVALID_OUTPUT"), (True, None), (True, None)]
    assert env.received_args == [("rotate_wrist", {"side": "left", "axis": "yaw", "angle_deg": -30})]
    assert env.wrist_deg == {"left_yaw": -30.0}


def test_plan_validation_accepts_pick_rotate_place_when_enabled():
    from agentic_humanoids.schemas import SceneGraph

    base = load_agent_registry("all_skills")
    skills = dict(base.skills)
    skills["rotate_wrist"] = dataclasses.replace(skills["rotate_wrist"], agent_enabled=True)  # a deployment enables it
    reg = AgentRegistry(skills, "all_skills", base.source, base.version, base.warnings)
    g = SceneGraph.model_validate({"stamp_s": 0, "objects": [
        {"object_id": "mug_red", "class": "mug", "color_name": "red", "centroid": [0.45, -0.1, 0.8], "extents": [0.08] * 3,
         "distance_m": 0.46, "bearing_deg": -12, "reachable": True},
        {"object_id": "basket_1", "class": "basket", "centroid": [0.4, 0.4, 0.5], "extents": [0.3, 0.3, 0.2],
         "distance_m": 0.57, "bearing_deg": 45, "reachable": True}]})  # fmt: skip
    steps = [Subgoal(step_id="s1", skill_id="pick_side_table", object_id="mug_red"),
             Subgoal(step_id="s2", skill_id="rotate_wrist"),
             Subgoal(step_id="s3", skill_id="place", object_id="basket_1")]  # fmt: skip
    rep = validate_plan(Plan(steps=steps), g, "pick up the red mug, turn your wrist, then put it in the basket", reg,
                        load_agent_config(), reachability=lambda *_: True)  # fmt: skip
    assert rep.ok, rep.errors
    after = {t["step_id"]: t["state_after"] for t in rep.trace}
    assert after["s1"]["holding"] == "mug_red" and after["s2"]["holding"] == "mug_red"   # rotating keeps the object
    assert rep.final_state["holding"] is None and "in(mug_red,basket_1)" in rep.final_state["facts"]
    bad = validate_plan(Plan(steps=[Subgoal(step_id="s1", skill_id="rotate_wrist", object_id="mug_red")]), g, "turn",
                        reg, load_agent_config())  # fmt: skip
    assert bad.errors[0].detail["cause"] == "unexpected_object_id"
    off = validate_plan(Plan(steps=[Subgoal(step_id="s1", skill_id="rotate_wrist")]), g, "turn the wrist",
                        load_agent_registry("all_skills"), load_agent_config())  # fmt: skip
    assert off.errors[0].detail["cause"] == "skill_disabled"   # not a plan-mode skill unless a deployment enables it


def test_target_deg_lets_the_agent_avoid_the_joint_limit():
    """A second relative +90 deg roll runs into the 111 deg limit (TARGET_UNREACHABLE); an absolute target inside the
    limit succeeds. Both go through the loop's schema check, then the fake (the real skill's parse + clamp rule)."""
    import jsonschema

    cfg = load_loop_config(WRIST_SKILLS)
    tool = {x.name: x for x in derive_tools(load_agent_registry("all_skills"), FakeSortExecutor().perceive(), cfg.tools)}["rotate_wrist"]
    v = jsonschema.Draft202012Validator(tool.parameters)
    env = FakeSortExecutor()
    first = {"side": "right", "axis": "roll", "angle_deg": 90}
    again = {"side": "right", "axis": "roll", "angle_deg": 90}
    absolute = {"side": "right", "axis": "roll", "target_deg": 100}
    for a in (first, again, absolute):
        assert not list(v.iter_errors(a))
    assert env.run_skill("rotate_wrist", None, first).ok
    r = env.run_skill("rotate_wrist", None, again)
    assert (r.ok, r.error_code, r.data["wrist"]["limits_deg"]) == (False, "TARGET_UNREACHABLE", [-111.0, 111.0])
    r = env.run_skill("rotate_wrist", None, absolute)
    assert r.ok and r.data["wrist"]["measured_final_deg"] == 100.0 and not r.data["wrist"]["clamped"]
    assert env.received_args[-1] == ("rotate_wrist", absolute)           # passed through verbatim
    # exactly one angle: both or neither is refused by the skill (the schema cannot say "one of" for providers)
    for bad in ({"side": "right", "axis": "roll"}, {"side": "right", "axis": "roll", "angle_deg": 5, "target_deg": 5}):
        r = env.run_skill("rotate_wrist", None, bad)
        assert (r.ok, r.error_code) == (False, "INVALID_REQUEST") and "exactly one" in r.message


def test_mock_provider_loop_with_absolute_wrist_target():
    env = FakeSortExecutor()
    wrist = {"side": "right", "axis": "roll", "target_deg": 60}
    res = AgentLoop(SortPolicyProvider(wrist=wrist), cfg=load_loop_config(WRIST_SKILLS)).run(INSTR, env)
    assert (res.status, res.n_failures) == ("done", 0) and env.verdict()["success"]
    turns = [a for sid, a in env.received_args if sid == "rotate_wrist"]
    assert turns[:2] == [wrist, {**wrist, "target_deg": 0.0}]
