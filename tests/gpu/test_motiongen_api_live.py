"""API-1 with the REAL generator (marker ``gpu``; minutes per test).

* ``test_inprocess_stand_request`` (trajgen env, one GPU): 047.1 integration request, in-process.
* ``test_live_server_from_client_env`` (any env, needs a running service; set ``AH_MOTIONGEN_URL``): 047.3 live request,
  the motion loads (008) and the SONIC exporter (132) accepts it.

Run (repo root; ``run_gpu.sh`` hands the command to the repo's GPU job runner on one idle GPU)::

    services/motiongen_server/run_gpu.sh 3 logs/api1_gpu_inproc_test.log env OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
        .envs/trajgen/bin/python -m pytest -p no:cacheprovider -m gpu tests/gpu/test_motiongen_api_live.py -k inprocess -s
    AH_MOTIONGEN_URL=http://127.0.0.1:8765 .envs/sonic/bin/python -m pytest -m gpu tests/gpu/test_motiongen_api_live.py -k live_server -s

The target is [0.40, -0.15, 1.10] (robot_base), not the spec's [0.45, -0.15, 1.15]: the latter is outside the 037
reachable set of the right arm (margin -3 cm) and API-1 correctly answers TARGET_UNREACHABLE for it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agentic_humanoids.schemas import load_npz
from agentic_humanoids.schemas.api import JobState

pytestmark = pytest.mark.gpu

#: 047.1 bound on the kinematic hand-to-target error of the selected candidate with the IK post-pass on (130)
MAX_KIN_ERR_IK_M = 0.02

REQ = {"skill_id": "press_button_stand", "seed": 0, "num_candidates": 4, "options": {"sampling": {"respacing": "ddim50"}},
       "target": {"position": [0.40, -0.15, 1.10], "frame": "robot_base", "frame_pose_world": {"pos": [0.0, 0.0, 0.0]}}}  # fmt: skip


def _report(res) -> str:
    return json.dumps({"state": res.state.value, "error": None if res.error is None else res.error.model_dump(mode="json"),
                       "candidates": [c.model_dump(mode="json") for c in res.candidates],
                       "timings": res.timings.model_dump(mode="json")}, indent=1)[:4000]  # fmt: skip


def test_inprocess_stand_request(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("jax")
    from agentic_humanoids.motiongen.service.api import generate_motion, load_models

    from agentic_humanoids.motiongen.service.config import repo_path

    req = {**REQ, "request_id": "gpu-inproc", "options": {**REQ["options"], "ik_postpass": True}}
    res = generate_motion(req, models=load_models("real"), out_dir=tmp_path)
    print(_report(res))
    assert res.state is JobState.SUCCEEDED, _report(res)
    path = repo_path(res.motion_path)
    assert path.resolve() == (tmp_path / "gpu-inproc" / "motion.npz").resolve()  # <out_dir>/<request_id>/motion.npz
    m = load_npz(path)
    assert m.q.shape[1] == 29 and m.fps == 20.0 and m.validation["passed"]
    sel = next(c for c in res.candidates if c.index == res.selected_index)
    assert sel.valid and sel.metrics["contact_error_m"] <= MAX_KIN_ERR_IK_M, sel.metrics
    assert sel.ee_error_mm is not None and sel.ee_error_mm <= 1000 * MAX_KIN_ERR_IK_M
    st = res.provenance.extra["stage_timings"]
    assert {"sample_s", "retarget_s", "refine_s"} <= set(st), st
    stages = res.provenance.extra["service"]["stages"]
    assert "retarget:start" in stages and any(s.startswith("refine:") for s in stages), stages  # stage_hook reached


@pytest.mark.skipif(not os.environ.get("AH_MOTIONGEN_URL"), reason="set AH_MOTIONGEN_URL to a running API-1 service")
def test_live_server_from_client_env(tmp_path):
    from agentic_humanoids.adapter.export_sonic import export_motionlib
    from agentic_humanoids.motiongen.service.client import MotionGenClient

    with MotionGenClient(os.environ["AH_MOTIONGEN_URL"], download_dir=tmp_path) as c:
        res = c.generate_motion({**REQ, "request_id": "gpu-live"}, timeout_s=1800)
    print(_report(res))
    assert res.state is JobState.SUCCEEDED, _report(res)
    m = load_npz(res.motion_path)
    assert Path(export_motionlib({"api1": m}, tmp_path / "sonic.pkl")).exists()
