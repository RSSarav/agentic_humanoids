"""Agent-driven sort (plan M6, ``orchestrator.pick.sort.run_agent_sort``) on the kinematic pick fake.

The agent chooses every skill call (here the deterministic ``mock_loop`` double or a scripted call list); the episode is
scored by the SortDetector like the scripted baseline. Needs the pick motion bank (``runs/motiongen/bank_pick/v1``).
Run: .envs/sonic/bin/python -m pytest -q tests/unit/test_agent_sort.py
"""

from __future__ import annotations

import pytest

from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall
from agentic_humanoids.agent.llm.mock_loop import SortPolicyProvider
from agentic_humanoids.orchestrator.pick.config import load_pick_config
from agentic_humanoids.orchestrator.pick.execute import PickRuntime
from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
from agentic_humanoids.orchestrator.pick.scenes import sort_scene, sort_spawn_xy_yaw
from agentic_humanoids.orchestrator.pick.sort import _FallGuardEnv, run_agent_sort


@pytest.fixture(scope="module")
def pcfg():
    return load_pick_config()


def _rt(pcfg, layout=0):
    rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, sort_scene(pcfg, layout)), pcfg=pcfg, walk=False)
    if not rt.ocfg.path("runs/motiongen/bank_pick/v1/index.json").exists():
        pytest.skip("pick motion bank runs/motiongen/bank_pick/v1 not present")
    return rt


class Scripted:
    name, model = "scripted", "scripted-v1"

    def __init__(self, calls):
        self.calls, self.n, self.tools = calls, 0, None

    def complete(self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None):
        self.tools = tools
        name, args = self.calls[min(self.n, len(self.calls) - 1)]
        self.n += 1
        return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)])


def test_mock_agent_drives_a_scored_sort_episode(pcfg, tmp_path):
    rt = _rt(pcfg)
    ep = run_agent_sort(rt, SortPolicyProvider(), seed=0, spawn_xy_yaw=sort_spawn_xy_yaw(pcfg), run_dir=tmp_path)
    ag = ep["agent"]
    assert ag["provider"] == "mock_loop" and ag["loop_status"] in ("done", "infeasible", "budget_exhausted")
    assert ep["steps"] and ep["steps"][0]["skill"] == "pick_side_table" and ep["n_objects"] == 3
    assert set(ep["sort"]["per_object"]) == {"cube_red", "cube_green", "cube_blue"}
    assert (tmp_path / "loop.json").exists() and ep["perception"].startswith("gt")
    assert (ep["failure"] is None) == ep["success"]


def test_agent_options_reach_the_skill(pcfg):
    rt = _rt(pcfg)
    sx = rt.sim.spec.extras["sort"]
    cube = sx["order"][0]
    hand = sx["hand"][cube]
    prov = Scripted([("pick_side_table", {"object_id": cube, "hand": hand}), ("done", {"summary": "picked"})])
    ep = run_agent_sort(rt, prov, seed=0, spawn_xy_yaw=sort_spawn_xy_yaw(pcfg))
    tool = {t["name"]: t for t in prov.tools}
    assert "hand" in tool["pick_side_table"]["parameters"]["properties"]  # sort.agent.loop_set: skill_options on
    assert {"return_to_ready", "shift_stance"} <= set(tool)
    assert "out_of_reach" in tool["place"]["description"]  # sort.agent.notes disclosure reaches the model
    pick = ep["steps"][0]
    assert pick["arguments"] == {"hand": hand} and pick["hand"] == hand, pick  # the hand the skill reports it used


def test_fall_guard_refuses_skills_after_a_fall():
    class Fallen:
        calls: list = []

        def perceive(self):
            return None

        def get_state(self):
            return {"holding": None}

        def run_skill(self, sid, oid, args=None):
            self.calls.append({"status": "ABORTED"})
            from agentic_humanoids.agent.loop import ToolResult

            return ToolResult(ok=False, error_code="ABORTED", message="fell")

    g = _FallGuardEnv(Fallen())
    g.run_skill("pick_side_table", "cube_red")
    r = g.run_skill("shift_stance", None, {"dx_m": 0.1})
    assert g.fell and not r.ok and "fallen" in r.message and len(g.env.calls) == 1


def test_fall_guard_keeps_the_env_ui_hooks(pcfg):
    """The agent loop reads emitter_of(env), env.emits_perception and env.perception_info(): through the fall guard they
    are the wrapped SkillToolEnv's (before, an agent sort lost the M7 events and reported perception as 'unknown')."""
    from agentic_humanoids.common.events import EventEmitter, MemorySink, emitter_of
    from agentic_humanoids.orchestrator.agent_env import SkillToolEnv

    rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, sort_scene(pcfg, 0)), pcfg=pcfg, walk=False)
    em = EventEmitter(MemorySink(), "r")
    inner = SkillToolEnv(rt, events=em)
    g = _FallGuardEnv(inner)
    assert emitter_of(g) is em and g.emits_perception is True
    assert g.perception_info() == inner.perception_info()
    assert g.grasp_mode == inner.grasp_mode


def test_scripted_and_agent_rows_mean_the_same_hand():
    """``hand`` in a scripted row is the hand the skill USED (as in agent rows), ``hand_request`` the hand asked for."""
    from agentic_humanoids.orchestrator.pick.sort import _skill_row
    from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, Provenance, SkillRequest

    req = SkillRequest(skill_id="place", object_id="bucket_red")
    res = ExecutionResult(request_id=req.request_id, skill_id="place", status=ExecutionStatus.SUCCEEDED, metrics={"success": True},
                          provenance=Provenance(skill_id="place", extra={"hand": "left"}))  # place: no hand_request
    row = _skill_row(req, res)
    assert row["hand"] == "left" and row["hand_request"] is None
