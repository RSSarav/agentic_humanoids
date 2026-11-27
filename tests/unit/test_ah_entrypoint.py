"""``scripts/ah`` dispatcher (issue 013): commands it would run (AH_DRY_RUN=1) and argument errors. No GPU, no Isaac."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AH = REPO / "scripts" / "ah"


def _ah(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, AH_DRY_RUN="1")
    return subprocess.run(["bash", str(AH), *args], capture_output=True, text=True, env=env, timeout=30)


def test_setup_and_test_forward_their_flags() -> None:
    assert _ah("setup", "--no-tests").stdout.strip() == "scripts/setup/check_setup.sh --no-tests"
    assert _ah("test", "-e", "sonic").stdout.strip() == "scripts/ci/run_checks.sh -e sonic"


def test_gpu_commands_go_through_the_job_runner_on_one_gpu() -> None:
    out = _ah("smoke", "8").stdout.strip()
    assert out.startswith("scripts/remote/clifford/run_job.sh 8 logs/ah_smoke.log .envs/sonic/bin/python")
    assert "scripts/sim/smoke_test_isaacsim.py" in out and "--vulkan-gpu 8" in out
    tasks = _ah("smoke", "8", "--tasks").stdout
    assert tasks.count("run_job.sh") == 1 and "DC_GPU=8 scripts/dreamcontrol/smoke_test_tasks.sh" in tasks
    assert _ah("sim-test", "9").stdout.strip().endswith("logs/ah_sim_test.log .envs/sonic/bin/python -m pytest -m sim tests")


def test_bad_arguments_exit_2() -> None:
    assert _ah("smoke").returncode == 2
    assert _ah("sim-test", "x").returncode == 2
    assert _ah("bogus").returncode == 2
    h = _ah("help")
    assert h.returncode == 0 and "scripts/ah smoke <gpu>" in h.stdout
