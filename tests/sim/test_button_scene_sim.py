"""Sim tests (need GPU 9 + Isaac Lab, ~3 min): button scene probe (064), props (055), detector in the loop (085).

Marked ``sim`` and ``gpu``. Runs scripts/sim/run_sim_eval.sh once (probe mode) into
runs/sim/button_scene_smoke/ unless a recent telemetry already exists, then checks:
  * 5 grid points (z 1.0-1.5, y +-0.4, depth 0.3-0.8 m): no activation from gravity over 10 s, a rigid
    kinematic probe depresses the cap >= 5 mm, the cap returns under the spring in < 0.5 s,
    the detector reports success for a 'hand' and not for the torso;
  * static box stays put, dynamic box falls to the floor (055).
Run: .envs/sonic/bin/python -m pytest tests/sim -m sim -q   (or: pytest tests/sim --run-sim)
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.sim.probe_check import check_probe_run

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/sim/button_scene_smoke"
POINTS = [[0.30, -0.4, 1.0], [0.45, 0.4, 1.0], [0.60, 0.0, 1.25], [0.80, -0.4, 1.5], [0.55, 0.4, 1.5]]
PROPS = [
    {"name": "static_box", "shape": "box", "size": [0.2, 0.2, 0.2], "pos": [1.5, 1.0, 1.0], "static": True},
    {"name": "dyn_box", "shape": "box", "size": [0.2, 0.2, 0.2], "pos": [1.5, -1.0, 1.0], "static": False},
]


@pytest.fixture(scope="module")
def run_dirs():
    if not list(OUT.glob("stand_env*/telemetry.npz")):
        cfg = {"mode": "probe", "out_dir": str(OUT), "scene": {}, "props": PROPS,
               "probe": {"settle": 500, "park": 0.25, "approach_speed": 0.15, "press_depth": 0.009,
                         "hold": 25, "retract_speed": 0.5, "points": POINTS}}
        (ROOT / "runs/sim").mkdir(parents=True, exist_ok=True)
        (ROOT / "runs/sim/probe_cfg.json").write_text(json.dumps(cfg))
        subprocess.run([str(ROOT / "scripts/sim/run_sim_eval.sh"), str(ROOT / "runs/sim/probe_cfg.json"),
                        str(ROOT / "runs/sim/clips_v1/standing.pkl"), str(OUT / "eval"), "5"], check=True)
    return sorted(OUT.glob("stand_env*"))


@pytest.mark.sim
@pytest.mark.gpu
def test_probe_on_five_grid_points(run_dirs):
    assert len(run_dirs) == 5
    for d in run_dirs:
        r = check_probe_run(dict(np.load(d / "telemetry.npz")), settle=500)
        assert r["passed"], (d.name, r)


@pytest.mark.sim
@pytest.mark.gpu
def test_static_box_stays_dynamic_box_falls(run_dirs):
    t = np.load(run_dirs[0] / "telemetry.npz")
    s, dyn = t["prop_static_box_pos"], t["prop_dyn_box_pos"]
    assert np.abs(s[-1] - s[0]).max() < 1e-3
    assert dyn[-1, 2] == pytest.approx(0.1, abs=0.02) and dyn[0, 2] > 0.5
