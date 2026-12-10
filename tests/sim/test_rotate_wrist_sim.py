"""Sim smoke test of the mechanical ``rotate_wrist`` skill (GPU, Isaac Lab + SONIC; markers ``sim`` and ``gpu``).

One standing right-wrist roll +90 deg and back through API-2 on the real tracker, and the same skill called by the agent
loop through ``orchestrator.agent_env.SkillToolEnv``. Bounds come from the Isaac validation ``standing_v2``
(src/agentic_humanoids/orchestrator/README.md): roll +90 final error 3.75-4.27 deg after 2 corrections, 8.74-8.88 deg
before them, return 0.3-1.05 deg, no fall; the test allows the skill's own ``success_tol_deg`` (10 deg).

Run (one idle GPU, ~3-5 min):
    OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh <gpu> logs/wrist_test_sim.log env PYTHONPATH=src \\
        .envs/sonic/bin/python -m pytest tests/sim/test_rotate_wrist_sim.py -m sim -q -p no:cacheprovider
"""

from __future__ import annotations

import os

import pytest

pytestmark = [pytest.mark.sim, pytest.mark.gpu]


@pytest.fixture(scope="module")
def orch(tmp_path_factory):
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "":
        pytest.skip("needs one GPU (CUDA_VISIBLE_DEVICES)")
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime

    rt = OrchestratorRuntime.from_config(runs_dir=tmp_path_factory.mktemp("wrist"))
    yield rt
    rt.sim.close()


def _req(**options):
    from agentic_humanoids.schemas import SkillRequest

    return SkillRequest(skill_id="rotate_wrist", options=options, seed=0)


def test_standing_right_roll_90_and_back(orch):
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.wrist import load_rotate_wrist_config

    tol = load_rotate_wrist_config().success_tol_deg
    orch.sim.reset(seed=0)
    orch.sim.hold(1.0)
    r1 = execute_skill(_req(side="right", axis="roll", angle_deg=90), orch)
    m = r1.metrics
    assert r1.status.value == "SUCCEEDED", (r1.status, r1.error, m)
    assert m["fell"] is False and m["clamped"] is False and m["final_error_deg"] <= tol
    assert m["profile_error_deg"] <= 20.0 and m["max_tracking_error_deg"] <= 30.0
    assert 80.0 <= m["achieved_delta_deg"] <= 100.0                           # the wrist really turned about 90 deg
    r2 = execute_skill(_req(side="right", axis="roll", angle_deg=-90), orch)
    assert r2.status.value == "SUCCEEDED" and r2.metrics["final_error_deg"] <= tol and r2.metrics["fell"] is False


def test_agent_loop_drives_rotate_wrist_through_api2(orch):
    from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall
    from agentic_humanoids.agent.loop import AgentLoop
    from agentic_humanoids.agent.loop_config import load_loop_config
    from agentic_humanoids.orchestrator.agent_env import SkillToolEnv
    from agentic_humanoids.schemas import SceneGraph

    class Scripted:
        name, model = "scripted", "scripted-v1"

        def __init__(self, calls):
            self.calls, self.n = calls, 0

        def complete(self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None):
            name, args = self.calls[min(self.n, len(self.calls) - 1)]
            self.n += 1
            return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)])

    class NoObjects:
        def perceive(self):
            return SceneGraph(stamp_s=0.0, objects=[])

    orch.sim.reset(seed=1)
    orch.sim.hold(1.0)
    env = SkillToolEnv(orch, NoObjects())
    prov = Scripted([("rotate_wrist", {"side": "right", "axis": "roll", "angle_deg": 90}), ("done", {"summary": "turned"})])
    res = AgentLoop(prov, cfg=load_loop_config(["tools.skills=[rotate_wrist]"])).run("turn the right wrist 90 degrees", env)
    assert res.status == "done" and res.steps[0].name == "rotate_wrist" and res.steps[0].result.ok, res.steps[0].result
    w = res.steps[0].result.data["wrist"]
    assert 80.0 <= w["achieved_delta_deg"] <= 100.0 and res.steps[0].result.data["state"]["wrist_deg"]["right_roll"] > 80.0
    assert env.calls[0]["status"] == "SUCCEEDED" and env.calls[0]["skill_id"] == "rotate_wrist"
