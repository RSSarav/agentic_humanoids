"""047.1 determinism on the GPU: with the library switch ``generation.deterministic.xla`` on, two identical live K=2
requests in one fresh process give byte-identical joints (047.1 allows pinning the nondeterminism with a flag; the
default is off for latency, see motiongen.md).

Runs in a subprocess so that ``load_models`` applies the switch before CUDA or
XLA start (other GPU tests in the same pytest session would otherwise have started JAX already). Writes
``runs/motiongen/pipeline_tests/determinism.json``. trajgen env, one GPU, ~5 min (the retarget compile dominates).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.slow]

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs/motiongen/pipeline_tests"

CHILD = r"""
import json, sys, time
import numpy as np
from agentic_humanoids.motiongen.api import generate_motion, load_models
from agentic_humanoids.motiongen.config import repo_root
from agentic_humanoids.schemas import load_npz
models = load_models({"generation": {"deterministic": {"xla": True, "torch": False}}})
res, qs, cand = [], [], []
for j in range(2):
    t = time.time()
    r = generate_motion({"request_id": f"gpu_det_test_{j}", "skill_id": "press_button_stand", "seed": 0,
                         "num_candidates": 2, "options": {"save_candidates": True},
                         "target": {"position": [0.30, -0.15, 1.0], "frame": "robot_base",
                                    "frame_pose_world": {"pos": [0, 0, 0]}}}, models=models,
                        cfg={"generation": {"deterministic": {"xla": True, "torch": False}}})
    assert r.state.value == "SUCCEEDED", r.error
    d = repo_root() / r.motion_path
    qs.append(load_npz(d).q)
    cand.append([load_npz(p).q for p in sorted(d.parent.glob("cand_*.npz"))])
    res.append({"s": time.time() - t, "selected": r.selected_index,
                "stage_timings": r.provenance.extra["stage_timings"], "determinism": r.provenance.extra["determinism"]})
same = qs[0].tobytes() == qs[1].tobytes()
same_c = len(cand[0]) == len(cand[1]) and all(a.tobytes() == b.tobytes() for a, b in zip(cand[0], cand[1]))
print("RESULT " + json.dumps({"identical_selected": same, "identical_all_candidates": same_c,
                              "max_abs_dq": float(np.abs(qs[0].astype(float) - qs[1].astype(float)).max()),
                              "applied": models.determinism, "requests": res}))
"""


def test_identical_requests_give_identical_joints():
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, env=env, cwd=REPO, timeout=1800)
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
    assert p.returncode == 0 and line, p.stderr[-3000:]
    r = json.loads(line[7:])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "determinism.json").write_text(json.dumps(r, indent=1))
    assert r["identical_selected"] and r["identical_all_candidates"], r["max_abs_dq"]
