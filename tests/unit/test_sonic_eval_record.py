"""Tests for the SONIC eval trajectory recorder (scripts/sonic/sonic_eval_record.py + run_sonic_eval_record.sh).

CPU only: the Isaac-dependent recorder is exercised by the GPU smoke run documented in the script header."""
import importlib.util
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "sonic" / "sonic_eval_record.py"
WRAPPER = REPO / "scripts" / "sonic" / "run_sonic_eval_record.sh"


def _load():
    spec = importlib.util.spec_from_file_location("sonic_eval_record", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stack_buffers_matches_the_compat_traj_layout():
    mod = _load()
    steps, envs = 3, 2
    buf = {"robot_q": [np.zeros((envs, 29))] * steps, "ref_q": [np.zeros((envs, 29))] * steps,
           "robot_body": [np.zeros((envs, 14, 3))] * steps, "ref_body": [np.zeros((envs, 14, 3))] * steps,
           "motion_ids": [np.arange(envs)] * steps, "frame": [np.arange(envs)] * steps,
           "terminated": [np.zeros(envs, bool)] * steps}
    out = mod.stack_buffers(buf)
    assert out["robot_q"].shape == (steps, envs, 29)
    assert out["robot_body"].shape == (steps, envs, 14, 3)
    assert out["terminated"].dtype == bool


def test_paths_are_repo_relative():
    mod = _load()
    assert mod.SONIC == REPO / "submodules" / "GR00T-WholeBodyControl"
    assert "/home/" not in SCRIPT.read_text() and "-data/" not in SCRIPT.read_text()


def test_wrapper_prints_usage_without_arguments():
    r = subprocess.run(["bash", str(WRAPPER)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2
    assert "MOTION_PKL OUTPUT_DIR NUM_ENVS" in r.stderr
