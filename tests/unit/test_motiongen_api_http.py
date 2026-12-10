"""API-1 HTTP service + client (issues 047.2 / 047.3 / 048) against an in-thread server with the fake backend.

CPU only, any env. Covers: job lifecycle over HTTP, npz download + 008 loader, cancel, timeouts, 404/405/409/413/422
mapping, a 500-free fuzz of malformed bodies, client back-off cap and transport-error mapping (``httpx.MockTransport``).
"""

from __future__ import annotations

import json
import random
import threading
import time

import httpx
import pytest

from agentic_humanoids.common.errors import ErrorCode
from agentic_humanoids.motiongen.service.client import MotionGenClient, generate_motion, local_motion_path
from agentic_humanoids.motiongen.service.config import load_service_config, repo_root
from agentic_humanoids.motiongen.service.server import ServiceApp, make_http_server
from agentic_humanoids.schemas import load_npz
from agentic_humanoids.schemas.api import JobState

STAND = [0.3, -0.2, 0.8]


def _req(**kw):
    base = {"skill_id": "press_button_stand", "seed": 0, "num_candidates": 2,
            "target": {"position": STAND, "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}
    base.update(kw)
    return base


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    d = tmp_path_factory.mktemp("api1")
    cfg = load_service_config(["server.backend=fake", f"server.jobs_dir={d / 'jobs'}", "server.watchdog_s=0.05"])
    app = ServiceApp(cfg)
    app.load_models()
    httpd = make_http_server(app, port=0)
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield app, url, d
    httpd.shutdown()
    httpd.server_close()
    app.stop()


@pytest.fixture()
def client(server):
    app, url, d = server
    with MotionGenClient(url, download_dir=d / "client", poll_s=0.02) as c:
        yield c


def test_health_and_skills(client):
    h = client.health()
    assert h["ready"] is True and h["backend"] == "fake" and h["version"] == "api1/1"
    sk = client.skills()
    assert [s["skill_id"] for s in sk["skills"]] == ["press_button", "press_button_stand", "pick_side_table",
                                                     "pick_top_table", "pick_ground", "free_motion", "squat", "punch",
                                                     "press_table", "place_generated"]   # picks: 038/039/040, free_motion: M3, the rest M14
    assert len(sk["registry_version"]) == 64


def test_generate_over_http_downloads_valid_motion(client, server):
    res = client.generate_motion(_req(request_id="http-ok"))
    assert res.state is JobState.SUCCEEDED and res.job_id
    m = load_npz(local_motion_path(res))  # 008 loader on the client's copy
    assert m.q.shape[1] == 29 and res.motion_path.endswith("http-ok/motion.npz")
    assert res.provenance.extra["server_motion_path"].endswith(f"{res.job_id}/http-ok/motion.npz")


def test_raw_endpoints_and_status_codes(server):
    app, url, _ = server
    with httpx.Client(base_url=url) as h:
        r = h.post("/v1/motions:generate", json=_req())
        assert r.status_code == 202 and r.json()["state"] in ("QUEUED", "RUNNING")
        jid = r.json()["job_id"]
        for _ in range(200):
            st = h.get(f"/v1/jobs/{jid}").json()
            if st["state"] == "SUCCEEDED":
                break
            time.sleep(0.02)
        assert st["result"]["state"] == "SUCCEEDED"
        assert h.get(f"/v1/jobs/{jid}/motion.npz").content[:2] == b"PK"  # npz = zip
        assert h.get("/v1/jobs/0123456789ab").status_code == 404
        assert h.get("/v1/jobs/not-a-job-id").status_code == 404
        assert h.get("/v1/nothing").status_code == 404
        assert h.get("/v1/motions:generate").status_code == 405
        assert h.put(f"/v1/jobs/{jid}").status_code == 405
        bad = h.post("/v1/motions:generate", content=b"{not json")
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "INVALID_REQUEST"
        assert bad.json()["result"]["state"] == "FAILED"
        unk = h.post("/v1/motions:generate", json=_req(skill_id="fly"))
        assert unk.status_code == 422 and unk.json()["error"]["code"] == "UNKNOWN_SKILL"
        far = h.post("/v1/motions:generate", json=_req(skill_id="press_button", target={
            "position": [3.0, 0, 1.2], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}))
        assert far.status_code == 422 and far.json()["error"]["code"] == "TARGET_UNREACHABLE"
        nopose = h.post("/v1/motions:generate", json=_req(target={"position": [0.3, 0, 1.0]}))
        assert nopose.status_code == 422 and nopose.json()["error"]["detail"]["reason"] == "missing_robot_pose"
        outdir = h.post("/v1/motions:generate", json=_req(options={"out_dir": "/etc"}))
        assert outdir.status_code == 422 and outdir.json()["error"]["detail"]["errors"][0]["loc"] == "options.out_dir"
        big = h.post("/v1/motions:generate", content=b"{" + b" " * (2 << 20) + b"}")
        assert big.status_code == 413
        # DELETE of a finished job is a no-op that returns its state
        assert h.delete(f"/v1/jobs/{jid}").json()["state"] == "SUCCEEDED"


def test_unfinished_job_motion_is_409(server):
    app, url, _ = server
    with httpx.Client(base_url=url) as h:
        jid = h.post("/v1/motions:generate", json=_req(options={"fake": {"sleep_s": 0.2}})).json()["job_id"]
        assert h.get(f"/v1/jobs/{jid}/motion.npz").status_code == 409
        assert h.delete(f"/v1/jobs/{jid}").json()["state"] == "CANCELLED"


def test_fault_injection_never_500(server):
    app, url, _ = server
    rng = random.Random(1)
    good = json.dumps(_req()).encode()
    before = app.http_counts[500]
    statuses = set()
    with httpx.Client(base_url=url) as h:
        for i in range(250):
            k = i % 5
            if k == 0:
                body = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 80)))
            elif k == 1:
                body = good[: rng.randrange(len(good))]
            elif k == 2:
                d = _req()
                d[rng.choice(list(d))] = rng.choice([None, -5, "x", [], {}, [1e300] * 3, {"pos": 1}, True])
                body = json.dumps(d).encode()
            elif k == 3:
                d = _req(options={"fake": {"fail_stage": rng.choice(["sample", "retarget", "refine"]),
                                           "raise": rng.choice(["RuntimeError", "MemoryError", "ValueError"])}})
                body = json.dumps(d).encode()
            else:
                body = json.dumps(rng.choice([[], 1, "s", None, {"target": {}}])).encode()
            r = h.post("/v1/motions:generate", content=body)
            statuses.add(r.status_code)
            assert r.status_code != 500
            if r.status_code == 202:  # keep the queue short: the fault-injected jobs themselves are tested elsewhere
                h.delete(f"/v1/jobs/{r.json()['job_id']}")
    assert app.http_counts[500] == before == 0 and statuses <= {202, 413, 422}


def test_injected_generator_failure_reaches_client(client):
    res = client.generate_motion(_req(options={"fake": {"fail_stage": "retarget"}}))
    assert res.state is JobState.FAILED and res.error.code is ErrorCode.GENERATION_FAILED
    assert res.error.detail["substage"] == "retarget:start"


def test_server_side_timeout(client):
    res = client.generate_motion(_req(timeout_s=0.3, options={"fake": {"sleep_s": 0.2}}))
    assert res.state is JobState.TIMED_OUT and res.error.code is ErrorCode.TIMEOUT


def test_client_deadline_cancels_job(client):
    t0 = time.monotonic()
    res = client.generate_motion(_req(options={"fake": {"sleep_s": 0.5}}), timeout_s=0.4)
    assert res.state is JobState.TIMED_OUT and res.error.code is ErrorCode.TIMEOUT
    assert time.monotonic() - t0 < 1.5
    st = client.status(res.job_id)
    assert st["state"] in ("CANCELLED", "TIMED_OUT")


def test_submit_wait_async_style(client):
    jid = client.submit(_req(request_id="async1"))
    assert isinstance(jid, str)
    assert client.wait(jid, request_id="async1").state is JobState.SUCCEEDED


def test_client_side_validation_does_not_hit_server():
    res = generate_motion(_req(num_candidates=99), base_url="http://127.0.0.1:9")
    assert res.error.code is ErrorCode.INVALID_REQUEST  # refused locally, not SERVICE_UNAVAILABLE


# ------------------------------------------------------------------ MockTransport (no sockets)
def _mock_client(handler, **kw):
    return MotionGenClient("http://mock", transport=httpx.MockTransport(handler), **kw)


def test_backoff_is_capped_at_poll_max():
    times = []

    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "abcdefabcdef", "request_id": "r", "state": "QUEUED"})
        times.append(time.monotonic())
        return httpx.Response(200, json={"job_id": "abcdefabcdef", "state": "RUNNING", "result": None})

    c = _mock_client(handler, poll_s=0.5)
    c.cfg = c.cfg.model_copy(update={"poll_max_s": 0.8, "poll_factor": 2.0})
    res = c.generate_motion(_req(), timeout_s=3.0)
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert res.state is JobState.TIMED_OUT and max(gaps) < 0.95 and gaps[0] == pytest.approx(0.5, abs=0.15)


def test_mock_non_json_and_503():
    def handler(request):
        if request.method == "POST":
            return httpx.Response(503, json={"error": {"code": "SERVICE_UNAVAILABLE", "message": "queue full"}})
        return httpx.Response(200, text="not json")

    res = _mock_client(handler).generate_motion(_req())
    assert res.error.code is ErrorCode.SERVICE_UNAVAILABLE
    st = _mock_client(handler).status("abcdefabcdef")
    assert st.code is ErrorCode.INTERNAL


def test_mock_read_timeout_is_retried_until_deadline():
    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "abcdefabcdef"})
        raise httpx.ReadTimeout("slow", request=request)

    res = _mock_client(handler, poll_s=0.05).generate_motion(_req(), timeout_s=0.5)
    assert res.state is JobState.TIMED_OUT


# ------------------------------------------------------------------ fixes from the verification pass
def test_job_status_body_has_spec_status_key_and_stage(client, server):
    app, url, _ = server
    jid = client.submit(_req(request_id="status-key"))
    client.wait(jid, timeout_s=60, download=False)
    with httpx.Client(base_url=url) as h:
        d = h.get(f"/v1/jobs/{jid}").json()
    assert d["status"] == d["state"] == "SUCCEEDED" and d["stage"] == "finish"
    assert "running_stage" in client.health()


def test_non_local_bind_is_refused_from_any_source(server):
    app, _, _ = server
    with pytest.raises(ValueError, match="localhost only"):
        make_http_server(app, host="0.0.0.0", port=0)
    with pytest.raises(Exception, match="localhost only"):
        load_service_config(["server.host=0.0.0.0"])
    import subprocess
    import sys

    for extra in (["--set", "server.host=0.0.0.0"], ["--host", "0.0.0.0"]):
        r = subprocess.run([sys.executable, str(repo_root() / "services/motiongen_server/app.py"), "--backend", "fake",
                            "--port", "0", *extra], capture_output=True, text=True, timeout=60)  # fmt: skip
        assert r.returncode == 2 and "localhost only" in r.stderr, r.stderr[-500:]


def test_generated_request_id_is_the_same_on_server_and_in_result():
    sent = []

    def handler(request):
        if request.method == "POST":
            sent.append(json.loads(request.content)["request_id"])
            return httpx.Response(202, json={"job_id": "abcdefabcdef", "state": "QUEUED"})
        if request.method == "DELETE":
            return httpx.Response(200, json={"job_id": "abcdefabcdef", "state": "CANCELLED"})
        return httpx.Response(200, json={"job_id": "abcdefabcdef", "state": "RUNNING", "result": None})

    req = _req()
    assert "request_id" not in req
    res = _mock_client(handler, poll_s=0.05).generate_motion(req, timeout_s=0.3)
    assert res.state is JobState.TIMED_OUT and res.request_id == sent[0]
    res = _mock_client(lambda r: (_ for _ in ()).throw(httpx.ConnectError("down", request=r))).generate_motion(req)
    assert res.error.code is ErrorCode.SERVICE_UNAVAILABLE and res.request_id != "unknown"


def test_client_motion_path_is_repo_relative_inside_repo(monkeypatch, tmp_path, server):
    """Downloads under the repo root come back repo-relative (no host paths in results / summaries)."""
    from agentic_humanoids.motiongen.service.api import generate_motion as local_generate, load_models

    src = local_generate(_req(request_id="rel-src"), models=load_models("fake"), out_dir=tmp_path / "src")
    data = local_motion_path(src).read_bytes()
    done = src.model_dump(mode="json")

    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "abcdefabcdef", "state": "QUEUED"})
        if request.url.path.endswith("motion.npz"):
            return httpx.Response(200, content=data)
        return httpx.Response(200, json={"job_id": "abcdefabcdef", "state": "SUCCEEDED", "result": done})

    monkeypatch.setenv("AH_ROOT", str(tmp_path))  # pretend tmp_path is the repo root
    res = _mock_client(handler, download_dir=tmp_path / "runs" / "dl").generate_motion(_req(request_id="rel-src"))
    assert res.state is JobState.SUCCEEDED and res.motion_path == "runs/dl/rel-src/motion.npz"
    assert load_npz(local_motion_path(res)).q.shape[1] == 29
