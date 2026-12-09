"""SkillToolEnv (wave2/rotate-wrist): the agent loop's ToolEnv backed by API-2 on a pick runtime. Kinematic fakes, no GPU.

The loop's tool calls reach ``execute_skill`` unchanged (object ids never rewritten, rotate_wrist arguments verbatim),
``ok`` mirrors ``SUCCEEDED``, and the model sees the wrist angles, limits and the grasp disclosure.
Run: .envs/sonic/bin/python -m pytest -q tests/unit/test_orchestrator_agent_env.py
"""

from __future__ import annotations

import pytest

from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall
from agentic_humanoids.agent.loop import AgentLoop, ToolEnv
from agentic_humanoids.agent.loop_config import load_loop_config
from agentic_humanoids.frames import Pose
from agentic_humanoids.orchestrator.agent_env import SkillToolEnv


class Scripted:
    name, model = "scripted", "scripted-v1"

    def __init__(self, calls):
        self.calls, self.n = calls, 0

    def complete(self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None):
        name, args = self.calls[min(self.n, len(self.calls) - 1)]
        self.n += 1
        return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)])


@pytest.fixture()
def prt():
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import task_scene

    pcfg = load_pick_config()
    sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe", layout=0))
    sim.reset(0, (-0.5, 0.0, 0.0))
    return PickRuntime.from_config(sim, pcfg=pcfg, walk=False)


def test_is_a_tool_env_and_loop_calls_reach_api2(prt, tmp_path):
    env = SkillToolEnv(prt, run_dir=tmp_path)
    assert isinstance(env, ToolEnv)
    turn = {"side": "right", "axis": "roll", "angle_deg": 90}
    prov = Scripted([("rotate_wrist", turn), ("place", {"object_id": "basket"}), ("rotate_wrist", {**turn, "angle_deg": -90}),
                     ("done", {"summary": "ok"})])  # fmt: skip
    cfg = load_loop_config(["tools.skills=[pick_side_table,place,rotate_wrist]", "tools.extra_accepts={pick_side_table: [cube]}"])
    res = AgentLoop(prov, cfg=cfg).run("turn the wrist", env)
    assert res.status == "done"
    assert [(c["skill_id"], c["object_id"], c["arguments"], c["status"]) for c in env.calls] == [
        ("rotate_wrist", None, turn, "SUCCEEDED"),
        ("place", "basket", {}, env.calls[1]["status"]),                     # hand empty: place cannot succeed
        ("rotate_wrist", None, {**turn, "angle_deg": -90}, "SUCCEEDED")]
    assert env.calls[1]["status"] != "SUCCEEDED" and res.steps[1].result.ok is False
    w = res.steps[0].result.data["wrist"]
    assert (w["side"], w["axis"], w["measured_final_deg"], w["limits_deg"]) == ("right", "roll", 90.0, [-111.0, 111.0])
    assert res.steps[2].result.data["state"]["wrist_deg"]["right_roll"] == 0.0


def test_limit_and_unknown_object_are_failed_tool_results(prt):
    env = SkillToolEnv(prt)
    assert env.run_skill("rotate_wrist", None, {"side": "right", "axis": "roll", "target_deg": 111}).ok
    r = env.run_skill("rotate_wrist", None, {"side": "right", "axis": "roll", "angle_deg": 60})
    assert (r.ok, r.error_code, r.data["wrist"]["achieved_delta_deg"]) == (False, "TARGET_UNREACHABLE", 0.0)
    r = env.run_skill("pick_side_table", "cube_purple")
    assert (r.ok, r.error_code) == (False, "INVALID_REQUEST") and len(env.calls) == 2   # never sent to API-2


def test_held_object_rotation_discloses_the_attachment_grasp(prt):
    sim = prt.sim
    sim._grasp.attached, sim._grasp.rel, sim.window_open = "cube_red", Pose([0.0, -0.04, 0.0]), True  # held (attach grasp)
    sim.hold(0.1)
    r = SkillToolEnv(prt).run_skill("rotate_wrist", None, {"side": "right", "axis": "roll", "angle_deg": 45})
    assert r.ok and r.data["grasp_mode"].startswith("attach (sim weld)") and r.data["state"]["holding"] == "cube_red"
    assert r.data["wrist"]["still_attached"] is True
