"""Agent-controllable skills (M5/M6): the "how" of a skill is a tool argument the agent chooses, never a hard-coded rule.

pick ``hand``; place ``release_height_m`` / ``release_point``; object-less ``return_to_ready`` and ``shift_stance``. The
options are off in the default loop profile (``tools.skill_options: false``) so the recorded M0f cassette keeps its tool
list. Run: .envs/sonic/bin/python -m pytest -q tests/unit/test_agent_skill_options.py
"""

from __future__ import annotations

from agentic_humanoids.agent.fake_sort import FakeSortExecutor
from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall
from agentic_humanoids.agent.loop import AgentLoop
from agentic_humanoids.agent.loop_config import load_loop_config
from agentic_humanoids.agent.semantics import load_agent_registry
from agentic_humanoids.agent.tools import build_tools, derive_tools, validate_tool_schemas

OPTS = ["tools.skill_options=true", "tools.skills=[pick_side_table,place,return_to_ready,shift_stance]"]


class Scripted:
    name, model = "scripted", "scripted-v1"

    def __init__(self, calls):
        self.calls, self.n = calls, 0

    def complete(self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None):
        name, args = self.calls[min(self.n, len(self.calls) - 1)]
        self.n += 1
        return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)])


def _tools(overrides=None):
    cfg = load_loop_config(overrides or [])
    tools = derive_tools(load_agent_registry("all_skills"), FakeSortExecutor().perceive(), cfg.tools)
    validate_tool_schemas(tools)
    return {t.name: t for t in tools}


def test_default_profile_has_no_options_and_no_new_tools():
    t = _tools()
    assert set(t["pick_side_table"].parameters["properties"]) == {"object_id"}
    assert set(t["place"].parameters["properties"]) == {"object_id"}
    assert "shift_stance" not in t and "return_to_ready" not in t


def test_skill_options_expose_hand_and_release_choices():
    from agentic_humanoids.orchestrator.pick.place_exec import RELEASE_POINTS

    t = _tools(OPTS)
    pk, pl = t["pick_side_table"].parameters, t["place"].parameters
    assert pk["properties"]["hand"]["enum"] == ["left", "right"] and pk["required"] == ["object_id"]
    assert pl["properties"]["release_point"]["enum"] == list(RELEASE_POINTS)  # semantics and executor agree
    h = pl["properties"]["release_height_m"]
    assert (h["minimum"], h["maximum"]) == (0.02, 0.8) and pl["required"] == ["object_id"]


def test_return_to_ready_and_shift_stance_tools():
    t = _tools(OPTS)
    r, s = t["return_to_ready"].parameters, t["shift_stance"].parameters
    assert (r["properties"], r["required"]) == ({}, [])
    assert set(s["properties"]) == {"dx_m", "dy_m", "dyaw_deg"} and "object_id" not in s["properties"]
    assert (s["properties"]["dx_m"]["minimum"], s["properties"]["dx_m"]["maximum"]) == (0, 0.25)  # forward clips only
    assert "backward" in t["shift_stance"].description  # the limits are disclosed to the model
    for s in ("FORWARD", "dx 0", "right turns from dx 0.10", "error_detail.available", "MEASURED"):  # measured coverage (pick README "Stance steps")
        assert s in t["shift_stance"].description


def test_new_skills_stay_out_of_plan_mode():
    reg = load_agent_registry("all_skills")
    for sid in ("return_to_ready", "shift_stance"):
        assert reg.get(sid).takes_arguments and not reg.is_enabled(sid)
    assert not reg.get("place").takes_arguments  # an object skill: its arguments are options, not the tool shape
    plan = str(build_tools(reg, FakeSortExecutor().perceive()))
    assert "shift_stance" not in plan and "release_point" not in plan


def test_loop_forwards_options_to_the_skill():
    env = FakeSortExecutor()
    prov = Scripted([("pick_side_table", {"object_id": "cube_red", "hand": "left"}),
                     ("shift_stance", {"dx_m": 0.1, "dy_m": 0.0, "dyaw_deg": 0.0}),
                     ("place", {"object_id": "bucket_red", "release_point": "center", "release_height_m": 0.1}),
                     ("return_to_ready", {}),
                     ("done", {"summary": "red sorted"})])  # fmt: skip
    res = AgentLoop(prov, cfg=load_loop_config(OPTS)).run("put the red cube in the red bucket", env)
    assert res.status == "done" and all(s.result.ok for s in res.steps), [(s.name, s.result.message) for s in res.steps]
    assert env.received_options == [("pick_side_table", "cube_red", {"hand": "left"}),
                                     ("place", "bucket_red", {"release_point": "center", "release_height_m": 0.1})]  # fmt: skip
    assert env.received == [("pick_side_table", "cube_red"), ("place", "bucket_red")]
    assert [a[0] for a in env.received_args] == ["shift_stance", "return_to_ready"]
    assert res.steps[1].result.data["shift_measured_dx_m"] == 0.1


def test_out_of_schema_options_never_reach_the_skill():
    env = FakeSortExecutor()
    prov = Scripted([("pick_side_table", {"object_id": "cube_red", "hand": "both"}),
                     ("shift_stance", {"dx_m": -0.1, "dy_m": 0.0, "dyaw_deg": 0.0}),  # no backward clip
                     ("done", {"summary": "stop"})])  # fmt: skip
    res = AgentLoop(prov, cfg=load_loop_config(OPTS)).run("pick the red cube", env)
    assert [s.result.error_code for s in res.steps[:2]] == ["AGENT_INVALID_OUTPUT"] * 2
    assert env.received == [] and env.received_options == [] and env.received_args == []
