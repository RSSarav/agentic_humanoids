"""Sim integration tests for the orchestrator (GPU, Isaac Lab + SONIC; marker ``sim``). One process launches Isaac once.

Run (one idle GPU, ~4-6 min):
    OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh 6 logs/orch_test_sim.log .envs/sonic/bin/python -m pytest \
        tests/sim/test_orchestrator_sim.py -m sim -q -p no:cacheprovider
"""

from __future__ import annotations

import os

import pytest

pytestmark = [pytest.mark.sim, pytest.mark.gpu]


def test_cli_run_skill_stdout_is_one_json_line(tmp_path):
    """077 on the real simulator path (runs first, before the module fixture launches Isaac in this process): stdout is
    exactly one JSON line; SONIC / Kit progress output goes to ``<out>/sim_stdout.log``."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "":
        pytest.skip("needs one GPU (CUDA_VISIBLE_DEVICES)")
    repo = Path(__file__).resolve().parents[2]
    p = subprocess.run([sys.executable, "-m", "agentic_humanoids.orchestrator.cli", "run-skill", "--skill", "press_button_stand",
                        "--target", "0.50", "-0.20", "1.00", "--seed", "1", "--out", str(tmp_path / "cli")],
                       capture_output=True, text=True, timeout=1200, cwd=str(repo))  # fmt: skip
    lines = p.stdout.strip().splitlines()
    assert len(lines) == 1, p.stdout[-2000:]
    d = json.loads(lines[0])
    assert p.returncode == d["exit_code"] and d["status"] in ("SUCCEEDED", "TASK_FAILED") and p.returncode in (0, 1)
    assert (tmp_path / "cli" / "sim_stdout.log").stat().st_size > 0


@pytest.fixture(scope="module")
def orch(tmp_path_factory):
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "":
        pytest.skip("needs one GPU (CUDA_VISIBLE_DEVICES)")
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime

    rt = OrchestratorRuntime.from_config(runs_dir=tmp_path_factory.mktemp("api2"))
    yield rt
    rt.sim.close()


def _req(skill, pos, frame_pose, **kw):
    from agentic_humanoids.schemas import SkillRequest

    return SkillRequest(skill_id=skill, target={"position": list(pos), "frame": "robot_base", "frame_pose_world": frame_pose},
                        seed=0, options={"place_button": True}, **kw)  # fmt: skip


def _setup(orch, seed=0):
    from agentic_humanoids.orchestrator.geometry import robot_base_pose

    orch.sim.reset(seed=seed)
    orch.sim.hold(orch.cfg.regrounding.settle_s)
    rb = robot_base_pose(orch.sim.pelvis_pose())
    return {"pos": rb.pos.tolist(), "quat_wxyz": rb.quat.tolist()}


def test_api2_three_requests_status_semantics(orch):
    """060.2 acceptance: reachable -> SUCCEEDED or TASK_FAILED; unreachable -> ERROR(TARGET_UNREACHABLE)."""
    from agentic_humanoids.orchestrator.execute_skill import execute_skill

    fp = _setup(orch)
    r1 = execute_skill(_req("press_button_stand", (0.50, -0.20, 1.0), fp), orch)
    assert r1.status.value in ("SUCCEEDED", "TASK_FAILED") and r1.metrics["fell"] is False
    assert r1.metrics["ee_err_world_mm_at_contact"] is not None
    fp = _setup(orch, 1)
    r2 = execute_skill(_req("press_button_stand", (0.50, -0.15, 0.95), fp, slow_down_factor=1.5), orch)
    assert r2.status.value in ("SUCCEEDED", "TASK_FAILED")
    fp = _setup(orch, 2)
    r3 = execute_skill(_req("press_button_stand", (0.9, -0.6, 1.5), fp), orch)
    assert r3.status.value == "ERROR" and r3.error.code.value in ("TARGET_UNREACHABLE", "GENERATION_FAILED")


def test_api3_nl_press_one_seed(orch, tmp_path):
    """081: one seed of the NL button press with the replayed agent returns a valid TaskResult with all timings."""
    from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction

    _setup(orch, 3)
    orch.sim.place_button([0.50, -0.20, 1.0], 0.0)
    rt = InstructionRuntime.from_orchestrator(orch, runs_dir=tmp_path)
    res = execute_instruction("Press the button", None, rt, {"case_id": "direct_002"}, run_dir=tmp_path / "nl")
    assert res.status.value in ("SUCCEEDED", "TASK_FAILED")
    assert all(getattr(res.timings, k) is not None for k in ("perception_s", "llm_s", "generation_s", "execution_s", "total_s"))
    assert res.provenance.extra["agent_source"] == "replay (pre-built outputs)"
