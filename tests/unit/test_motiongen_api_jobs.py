"""API-1 job service core (issue 047.2): lifecycle, FIFO, cancel (queued / running), deadlines, crash survival.

CPU only, any env; uses stub runners (no generator).
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from agentic_humanoids.common.errors import ErrorCode
from agentic_humanoids.motiongen.service.errors import StageAbort, failed_result
from agentic_humanoids.motiongen.service.jobs import JobManager
from agentic_humanoids.schemas.api import JobState, MotionRequest, MotionResult


def _req(rid="r", timeout_s=None):
    return MotionRequest(request_id=rid, skill_id="press_button", target={"position": [1.5, 0, 1.1]}, timeout_s=timeout_s)


def _ok(req, job_id):
    return MotionResult(request_id=req.request_id, job_id=job_id, state=JobState.SUCCEEDED, motion_path="x/motion.npz")


def staged_runner(n_stages=20, dt=0.05, order=None, release=None):
    """Runner that checks the token at each of ``n_stages`` boundaries (like generate_motion)."""

    def run(req, token, out_dir, job_id, queue_s):
        if order is not None:
            order.append(req.request_id)
        if release is not None:
            release.wait(10)
        try:
            for i in range(n_stages):
                token.check(f"stage:{i}")
                time.sleep(dt)
        except StageAbort as ab:
            return failed_result(req.request_id, ab.info, state=ab.state, job_id=job_id)
        return _ok(req, job_id)

    return run


@pytest.fixture()
def make(tmp_path):
    made = []

    def _m(runner, **kw):
        jm = JobManager(runner, tmp_path / "jobs", watchdog_s=0.05, **kw)
        jm.start()
        made.append(jm)
        return jm

    yield _m
    for jm in made:
        jm.stop()


def test_lifecycle_and_records(make, tmp_path):
    jm = make(staged_runner(3, 0.01))
    job = jm.submit(_req("a"))
    assert job.state in (JobState.QUEUED, JobState.RUNNING)
    res = jm.wait(job.job_id, 5)
    assert res.state is JobState.SUCCEEDED and res.job_id == job.job_id
    d = tmp_path / "jobs" / job.job_id
    assert json.loads((d / "job.json").read_text())["state"] == "SUCCEEDED"
    assert json.loads((d / "request.json").read_text())["request_id"] == "a"
    line = json.loads((tmp_path / "jobs" / "latency.jsonl").read_text().splitlines()[-1])
    assert line["state"] == "SUCCEEDED" and line["total_s"] >= line["run_s"] >= 0


def test_latency_line_has_library_stage_timings(make, tmp_path):
    """049 hook: a SUCCEEDED job through the real library (fake engine) logs the library's per-stage seconds."""
    from agentic_humanoids.motiongen.service.api import generate_motion, load_models

    models = load_models("fake")

    def run(req, token, out_dir, job_id, queue_s):
        return generate_motion(req, models=models, cancel=token, out_dir=out_dir, job_id=job_id, queue_s=queue_s,
                               remote=True)  # fmt: skip

    jm = make(run)
    req = MotionRequest(request_id="lat1", skill_id="press_button_stand", num_candidates=2,
                        target={"position": [0.3, -0.2, 0.8], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}})  # fmt: skip
    job = jm.submit(req)
    assert jm.wait(job.job_id, 60).state is JobState.SUCCEEDED
    lines = [json.loads(x) for x in (tmp_path / "jobs" / "latency.jsonl").read_text().splitlines()]
    line = next(x for x in lines if x["job_id"] == job.job_id)
    st = line["stages_s"]
    assert {"sample_s", "retarget_s", "refine_s", "ik_s", "total_s"} <= set(st), st
    assert all(isinstance(v, (int, float)) and v >= 0 for v in st.values())


def test_job_body_status_alias_and_stage(make):
    jm = make(staged_runner(3, 0.01))
    job = jm.submit(_req("st"))
    jm.wait(job.job_id, 5)
    d = jm.get(job.job_id).to_json()
    assert d["status"] == d["state"] == "SUCCEEDED" and d["stage"] == "stage:2"


def test_fifo_order(make):
    order: list[str] = []
    jm = make(staged_runner(1, 0.01, order))
    jobs = [jm.submit(_req(f"r{i}")) for i in range(5)]
    for j in jobs:
        jm.wait(j.job_id, 5)
    assert order == [f"r{i}" for i in range(5)]


def test_cancel_queued_never_runs(make):
    order: list[str] = []
    gate = threading.Event()
    jm = make(staged_runner(1, 0.01, order, release=gate))
    a, b = jm.submit(_req("a")), jm.submit(_req("b"))
    time.sleep(0.1)
    assert jm.cancel(b.job_id).state is JobState.CANCELLED
    gate.set()
    assert jm.wait(a.job_id, 5).state is JobState.SUCCEEDED
    time.sleep(0.1)
    assert order == ["a"] and jm.get(b.job_id).state is JobState.CANCELLED


def test_cancel_running_stops_at_next_boundary(make):
    jm = make(staged_runner(200, 0.05))
    j = jm.submit(_req("a"))
    time.sleep(0.3)
    assert jm.get(j.job_id).state is JobState.RUNNING
    t0 = time.monotonic()
    assert jm.cancel(j.job_id).state is JobState.CANCELLED
    while jm.running_id is not None:
        time.sleep(0.01)
    assert time.monotonic() - t0 < 0.5  # one 50 ms stage, not the remaining 10 s
    assert jm.get(j.job_id).result.state is JobState.CANCELLED


def test_running_job_past_deadline_times_out(make):
    jm = make(staged_runner(200, 0.05))
    j = jm.submit(_req("a", timeout_s=0.4))
    res = jm.wait(j.job_id, 5)
    assert res.state is JobState.TIMED_OUT and res.error.code is ErrorCode.TIMEOUT
    assert time.time() - jm.get(j.job_id).submitted_at < 1.5


def test_blocked_stage_still_times_out_on_time(make):
    """A stage that never reaches a boundary (long GPU call) still gets TIMED_OUT at the deadline (watchdog)."""
    jm = make(staged_runner(2, 2.0))
    j = jm.submit(_req("a", timeout_s=0.3))
    t0 = time.monotonic()
    res = jm.wait(j.job_id, 5)
    assert res.state is JobState.TIMED_OUT and time.monotonic() - t0 < 0.8
    assert jm.get(j.job_id).stopping is True  # worker still busy until the next boundary


def test_queued_job_past_deadline_times_out(make):
    gate = threading.Event()
    jm = make(staged_runner(1, 0.01, release=gate))
    jm.submit(_req("blocker"))
    j = jm.submit(_req("late", timeout_s=0.2))
    assert jm.wait(j.job_id, 3).state is JobState.TIMED_OUT
    gate.set()


def test_runner_exception_is_internal_and_worker_survives(make):
    calls = {"n": 0}

    def runner(req, token, out_dir, job_id, queue_s):
        calls["n"] += 1
        if req.request_id == "boom":
            raise RuntimeError("bug in the runner")
        return _ok(req, job_id)

    jm = make(runner)
    bad = jm.submit(_req("boom"))
    good = jm.submit(_req("fine"))
    r1, r2 = jm.wait(bad.job_id, 5), jm.wait(good.job_id, 5)
    assert r1.state is JobState.FAILED and r1.error.code is ErrorCode.INTERNAL
    assert r2.state is JobState.SUCCEEDED and calls["n"] == 2


def test_runner_returning_garbage_is_internal(make):
    jm = make(lambda *a: {"not": "a result"})
    assert jm.wait(jm.submit(_req()).job_id, 5).error.code is ErrorCode.INTERNAL


def test_queue_full_is_service_unavailable(make):
    gate = threading.Event()
    jm = make(staged_runner(1, 0.01, release=gate), max_queue=2)
    jm.submit(_req("running"))
    time.sleep(0.1)
    jm.submit(_req("q1"))
    jm.submit(_req("q2"))
    info = jm.submit(_req("q3"))
    assert info.code is ErrorCode.SERVICE_UNAVAILABLE and info.detail["queue_depth"] == 2
    gate.set()


def test_not_ready_holds_jobs(tmp_path):
    jm = JobManager(staged_runner(1, 0.01), tmp_path / "j", watchdog_s=0.05)
    jm.start(ready=False)
    j = jm.submit(_req())
    time.sleep(0.3)
    assert jm.get(j.job_id).state is JobState.QUEUED
    jm.set_ready()
    assert jm.wait(j.job_id, 5).state is JobState.SUCCEEDED
    jm.stop()


def test_stop_cancels_pending(tmp_path):
    jm = JobManager(staged_runner(100, 0.05), tmp_path / "j", watchdog_s=0.05)
    jm.start()
    a, b = jm.submit(_req("a")), jm.submit(_req("b"))
    time.sleep(0.2)
    jm.stop()
    assert jm.get(a.job_id).state is JobState.CANCELLED and jm.get(b.job_id).state is JobState.CANCELLED
    assert jm.submit(_req("c")).code is ErrorCode.SERVICE_UNAVAILABLE
