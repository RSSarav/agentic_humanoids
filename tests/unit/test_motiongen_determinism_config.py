"""generation.deterministic switch (047.1): config parsing and what enable_determinism sets. CPU, any env."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentic_humanoids.motiongen.config import load_config
from agentic_humanoids.motiongen.determinism import (
    XLA_DET_FLAG,
    determinism_plan,
    enable_determinism,
)

REPO = Path(__file__).resolve().parents[2]


def test_plan_from_config_forms():
    assert determinism_plan({"generation": {"deterministic": False}}) == {"torch": False, "xla": False}
    assert determinism_plan({"generation": {"deterministic": True}}) == {"torch": True, "xla": True}
    assert determinism_plan({"generation": {"deterministic": {"torch": True}}}) == {"torch": True, "xla": False}
    plan = determinism_plan(load_config())                       # the shipped config parses
    assert set(plan) == {"torch", "xla"} and all(isinstance(v, bool) for v in plan.values())


def test_xla_flag_appended_once(monkeypatch):
    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/dev/null")
    r1 = enable_determinism(torch=False, xla=True)
    r2 = enable_determinism(torch=False, xla=True)
    assert r1["applied"] == ["xla"] and os.environ["XLA_FLAGS"].count(XLA_DET_FLAG) == 1
    assert os.environ["XLA_FLAGS"].startswith("--xla_dump_to=/dev/null") and r2["XLA_FLAGS"] == r1["XLA_FLAGS"]


def test_torch_switch_in_a_fresh_process():
    torch = pytest.importorskip("torch")  # noqa: F841 - only checks that torch exists in this env
    code = ("import os, torch; from agentic_humanoids.motiongen.determinism import enable_determinism; "
            "r = enable_determinism(torch=True, xla=False); "
            "print(r['applied'], torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic, "
            "os.environ['CUBLAS_WORKSPACE_CONFIG'])")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO / "src"))
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "['torch'] True True :4096:8"
