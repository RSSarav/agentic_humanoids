"""API-1 cross-env contract (issue 047.3): golden JSON round-trips identically in py3.10 (trajgen) and py3.11 (sonic),
and a client in THIS env talks to a fake-backend server running in the OTHER env.

Run in both envs::

    CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .envs/trajgen/bin/python -m pytest tests/contract/test_api1_contract.py
    CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .envs/sonic/bin/python   -m pytest tests/contract/test_api1_contract.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agentic_humanoids.common.errors import ErrorCode, ErrorInfo
from agentic_humanoids.motiongen.service.api import generate_motion as local_generate, load_models
from agentic_humanoids.motiongen.service.client import MotionGenClient
from agentic_humanoids.schemas import load_npz
from agentic_humanoids.schemas.api import JobState, MotionRequest, MotionResult

REPO = Path(__file__).resolve().parents[2]
FIX = Path(__file__).parent / "fixtures" / "api1"
OTHER_ENV = {(3, 10): "sonic", (3, 11): "trajgen"}.get(sys.version_info[:2])


def _load(name):
    return json.loads((FIX / f"{name}.json").read_text())


@pytest.mark.parametrize("name, model", [
    ("motion_request", MotionRequest),
    ("motion_result_succeeded", MotionResult),
    ("motion_result_no_feasible", MotionResult),
    ("motion_result_timed_out", MotionResult),
])  # fmt: skip
def test_golden_roundtrip_identical(name, model):
    d = _load(name)
    obj = model.model_validate(d)
    assert obj.model_dump(mode="json") == d  # same canonical JSON in this interpreter / pydantic version
    assert model.model_validate_json(obj.model_dump_json()) == obj


def test_golden_error_body_and_job_status():
    eb = _load("error_body_unknown_skill")
    assert ErrorInfo.model_validate(eb["error"]).code is ErrorCode.UNKNOWN_SKILL
    assert MotionResult.model_validate(eb["result"]).state is JobState.FAILED
    js = _load("job_status_succeeded")
    assert set(js) == {"job_id", "request_id", "status", "state", "stage", "submitted_at", "started_at", "finished_at",
                       "result"}  # fmt: skip
    assert js["status"] == js["state"]  # 047.2 spec key + the MotionResult-style key, same value
    from agentic_humanoids.motiongen.service.errors import CancelToken
    from agentic_humanoids.motiongen.service.jobs import Job

    live = Job("0123456789ab", MotionRequest.model_validate(_load("motion_request")), CancelToken()).to_json()
    assert set(live) == set(js)  # the golden body is what the server sends
    assert MotionResult.model_validate(js["result"]).motion_path.endswith("motion.npz")


def test_golden_semantics():
    req = MotionRequest.model_validate(_load("motion_request"))
    assert req.target.to_world().round(4).tolist() == [1.6389, -0.3232, 1.1]  # 45 deg yaw robot_base at (1.25, -0.5)
    nf = MotionResult.model_validate(_load("motion_result_no_feasible"))
    assert nf.error.retryable is True and [c["index"] for c in nf.error.detail["candidates"]] == [0, 1]


@pytest.fixture(scope="module")
def other_env_server(tmp_path_factory):
    if OTHER_ENV is None:
        pytest.skip(f"no partner env for python {sys.version_info[:2]}")
    py = REPO / ".envs" / OTHER_ENV / "bin" / "python"
    if not py.exists():
        pytest.skip(f"{py} missing")
    d = tmp_path_factory.mktemp("xenv")
    ready = d / "ready.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "JAX_PLATFORMS": "cpu"}  # fmt: skip
    proc = subprocess.Popen(
        [str(py), "services/motiongen_server/app.py", "--backend", "fake", "--port", "0", "--ready-file", str(ready),
         "--log", str(d / "server.jsonl"), "--set", f"server.jobs_dir={d / 'jobs'}"],
        cwd=REPO, env=env, stdout=subprocess.DEVNULL, stderr=open(d / "server.err", "w"),
    )  # fmt: skip
    t0 = time.monotonic()
    while not (ready.exists() and ready.stat().st_size):
        if proc.poll() is not None or time.monotonic() - t0 > 120:
            proc.kill()
            pytest.fail(f"{OTHER_ENV} server did not start: {(d / 'server.err').read_text()[-1500:]}")
        time.sleep(0.2)
    url = json.loads(ready.read_text())["url"]
    c = MotionGenClient(url, download_dir=d / "client", poll_s=0.05)
    while not (isinstance(h := c.health(), dict) and h.get("ready")):
        if time.monotonic() - t0 > 120:
            pytest.fail(f"server never ready: {h}")
        time.sleep(0.2)
    yield {"url": url, "proc": proc, "dir": d, "client": c, "health": h}
    c.close()
    if proc.poll() is None:
        proc.terminate()
        proc.wait(30)


def test_cross_env_generate_matches_local(other_env_server, tmp_path):
    c = other_env_server["client"]
    req = MotionRequest.model_validate(_load("motion_request"))
    tgt = req.target.model_copy(update={"position": [0.3, -0.2, 0.8]})  # where the fake engine's hand can be corrected to
    req = req.model_copy(update={"options": {"sampling": {"respacing": "ddim50"}}, "target": tgt,
                                 "request_id": f"xenv-{sys.version_info[1]}"})
    remote = c.generate_motion(req)
    assert remote.state is JobState.SUCCEEDED, remote.error
    local = local_generate(req, models=load_models("fake"), out_dir=tmp_path)
    assert local.state is JobState.SUCCEEDED
    mr, ml = load_npz(remote.motion_path), load_npz(tmp_path / req.request_id / "motion.npz")
    assert mr.q.shape == ml.q.shape and abs(mr.q - ml.q).max() < 1e-6 and abs(mr.root_pos - ml.root_pos).max() < 1e-6
    assert remote.selected_index == local.selected_index
    for k in ("target_robot_base", "target_world", "robot_base_pose_world", "arm"):
        assert remote.provenance.extra[k] == local.provenance.extra[k]


def test_cross_env_errors_identical(other_env_server):
    c = other_env_server["client"]
    bad = {"skill_id": "fly", "target": {"position": [1.0, 0.0, 1.0]}, "request_id": "xenv-unknown"}
    remote = c.generate_motion(bad)
    local = local_generate(bad, models=load_models("fake"))
    assert remote.error.model_dump() == local.error.model_dump()
    far = {"skill_id": "press_button", "request_id": "xenv-far",
           "target": {"position": [3.0, 0.0, 1.2], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}
    assert c.generate_motion(far).error.code is ErrorCode.TARGET_UNREACHABLE


def test_cross_env_server_stopped_is_service_unavailable(other_env_server):
    proc = other_env_server["proc"]
    proc.terminate()
    proc.wait(30)
    c = MotionGenClient(other_env_server["url"], connect_timeout_s=2.0)
    t0 = time.monotonic()
    res = c.generate_motion({"skill_id": "press_button_stand", "target": {"position": [0.3, -0.2, 0.8],
                             "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}})  # fmt: skip
    assert time.monotonic() - t0 < 2.5
    assert res.state is JobState.FAILED and res.error.code is ErrorCode.SERVICE_UNAVAILABLE
