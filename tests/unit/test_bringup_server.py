"""UI server side of the async bring-up: the approval long poll (in-memory event, woken by the POST), the run-log route
(strict names, no path traversal), the async Soft stop, the ApprovalGate long-poll client, and SIGTERM exiting the
server while a camera stream is open (the old hang: uvicorn waited for the never-ending MJPEG response)."""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from agentic_humanoids.common.runs import repo_root

ROOT = repo_root()


class _P:
    pid = 999997

    def __init__(self, argv, **kw):
        _P.argv = argv

    def poll(self):
        return None


def _app(tmp_path: Path):
    from agentic_humanoids.real.head_camera import ReplayHeadCamera
    from agentic_humanoids.ui.config import load_ui_config
    from agentic_humanoids.ui.harness import Harness
    from agentic_humanoids.ui.real_launcher import RealLauncher
    from agentic_humanoids.ui.server import create_app

    cfg = load_ui_config()
    L = RealLauncher(cfg.real, root=tmp_path, dry_run=True, popen=_P)
    return create_app(cfg=cfg, harness=Harness(cfg, L), head_camera=ReplayHeadCamera([], fps=5.0)), cfg


H = {"X-AH-UI": "1"}


def test_approval_long_poll_is_woken_by_the_answer(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    app, cfg = _app(tmp_path)
    with TestClient(app) as c:  # one portal: both requests share the server's event loop, as in production
        job = c.post("/api/action", json={"action": "stand"}).json()["job"]
        run = job["run_dir"].rsplit("/", 1)[-1]
        assert c.get("/api/approval/a0/wait", params={"timeout": 0.1, "run": run}, headers=H).json()["state"] == "pending"
        out: dict = {}

        def waiter() -> None:
            t0 = time.monotonic()
            out["r"] = c.get("/api/approval/a0/wait", params={"timeout": 10, "run": run}, headers=H).json()
            out["dt"] = time.monotonic() - t0

        th = threading.Thread(target=waiter)
        th.start()
        time.sleep(0.3)
        assert c.post("/api/approval/a0", json={"decision": "rejected", "note": "not now"}, headers=H).json()["ok"]
        th.join(5)
        assert out["r"] == {"state": "answered", "approval_id": "a0", "decision": "rejected", "note": "not now"}
        assert 0.25 < out["dt"] < 2.0  # woken by the POST, not by the 10 s timeout
        # already answered: at once
        assert c.get("/api/approval/a0/wait", params={"timeout": 10, "run": run}, headers=H).json()["decision"] == "rejected"
        assert c.get("/api/approval/a0/wait", params={"timeout": 1, "run": "ui_other"}, headers=H).status_code == 409
        assert c.get("/api/approval/x/wait", params={"timeout": 1}, headers=H).status_code == 400
        assert c.get("/api/approval/a0/wait", params={"timeout": 1}).status_code == 403
        assert app.state.approvals.pending() == 0


def test_approval_gate_uses_the_long_poll_end_to_end(tmp_path: Path) -> None:
    """ApprovalGate.ask_async against a real uvicorn server: answered via the server (not the file), immediately."""
    import uvicorn

    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.real.approval import ApprovalGate

    app, cfg = _app(tmp_path)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        import httpx

        url = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                httpx.get(url + "/api/time", timeout=0.5, trust_env=False)
                break
            except httpx.HTTPError:
                time.sleep(0.05)
        job = httpx.post(url + "/api/action", json={"action": "stand"}, trust_env=False).json()["job"]
        run_dir = tmp_path / cfg.real.runs_subdir / job["run_dir"].rsplit("/", 1)[-1]
        gate = ApprovalGate(EventEmitter(MemorySink(), "r"), run_dir, poll_s=5.0, ui_url=url, long_poll_s=10.0)
        threading.Timer(0.3, lambda: httpx.post(url + "/api/approval/a0", json={"decision": "approved"}, headers=H, trust_env=False)).start()
        t0 = time.monotonic()
        assert asyncio.run(gate.ask_async("stand", {}, "stand", always=True)) == (True, None)
        assert gate.via == "server" and time.monotonic() - t0 < 2.0  # the 5 s file poll was never needed
    finally:
        server.should_exit = True
        th.join(10)


def test_approval_gate_falls_back_to_the_file_when_the_server_is_down(tmp_path: Path) -> None:
    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.real.approval import ApprovalGate, write_answer

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # nothing listens here
    gate = ApprovalGate(EventEmitter(MemorySink(), "r"), tmp_path, poll_s=0.02, ui_url=f"http://127.0.0.1:{port}")
    threading.Timer(0.2, lambda: write_answer(tmp_path, "a0", "approved", "ok")).start()
    assert asyncio.run(gate.ask_async("stand", {}, "stand", always=True)) == (True, "ok") and gate.via == "file"


def test_run_log_route_serves_only_named_logs_inside_the_runs_folder(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    app, cfg = _app(tmp_path)
    runs = tmp_path / cfg.real.runs_subdir
    (runs / "ui_1").mkdir(parents=True)
    (runs / "ui_1/bringup.log").write_text("2026-12-10T12:00:00.000+00:00 INFO  [run=ui_1 step=controller cmd=c0001] x\n")
    (runs / "ui_1/events.jsonl").write_text("{}\n")
    secret = tmp_path / "outside"
    secret.mkdir()
    (secret / "job.log").write_text("SECRET")
    (runs / "evil").symlink_to(secret)
    c = TestClient(app)
    r = c.get("/api/run/ui_1/log/bringup.log")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain") and "step=controller" in r.text
    assert c.get("/api/run/ui_1/log/commands.jsonl").status_code == 404  # allowed name, not written yet
    for path in ("/api/run/ui_1/log/events.jsonl", "/api/run/..%2F..%2Foutside/log/job.log", "/api/run/%2E%2E/log/job.log",
                 "/api/run/.hidden/log/job.log", "/api/run/evil/log/job.log", "/api/run/ui_1/log/..%2Fevents.jsonl"):  # fmt: skip
        r = c.get(path)
        assert r.status_code in (400, 404) and "SECRET" not in r.text and "{}" != r.text.strip(), (path, r.status_code, r.text)


def test_soft_stop_route_is_async_and_dry_run_safe(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    app, _ = _app(tmp_path)
    c = TestClient(app)
    assert c.post("/api/soft_stop").status_code == 403
    r = c.post("/api/soft_stop", headers=H).json()
    assert r == {"ok": True, "sent": False, "message": "dry run: no robot, nothing sent"}
    assert asyncio.iscoroutinefunction(next(x for x in app.routes if getattr(x, "path", "") == "/api/soft_stop").endpoint)


def test_sigterm_exits_the_server_with_a_camera_stream_open(tmp_path: Path) -> None:
    """Before: uvicorn's graceful shutdown waited forever for the open /real/camera.mjpg response, so SIGTERM did not
    stop the UI while a browser tab was open."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    p = subprocess.Popen([sys.executable, "-m", "agentic_humanoids.ui", "--real", "--dry-run", "--port", str(port), "--set",
                          "real.ask.enabled=false"], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         start_new_session=True)  # fmt: skip
    try:
        t_end = time.monotonic() + 60
        sock = None
        while time.monotonic() < t_end:
            try:
                sock = socket.create_connection(("127.0.0.1", port), timeout=1)
                break
            except OSError:
                if p.poll() is not None:
                    pytest.fail(p.stdout.read().decode()[-2000:])  # type: ignore[union-attr]
                time.sleep(0.2)
        assert sock is not None
        sock.sendall(b"GET /real/camera.mjpg HTTP/1.1\r\nHost: x\r\n\r\n")
        assert b"200" in sock.recv(4096)[:20]  # the stream is open and stays open
        time.sleep(1.5)  # let the stream run (SIGTERM right after the headers raced the response cycle and hid the hang)
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        rc = p.wait(timeout=15)
        dt = time.monotonic() - t0
        sock.close()
        assert dt < 6.0, f"server took {dt:.1f} s to exit after SIGTERM"
        assert rc in (0, -signal.SIGTERM)  # uvicorn >= 0.29 re-raises the captured signal after its graceful shutdown
        print(f"SIGTERM -> exit {rc} in {dt:.2f} s")
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


@pytest.mark.parametrize("answer", [{"decision": None}, {"decision": "Rejected"}, {"decision": "pending"}, ["approved"], {"note": "x"}])
def test_approval_fails_closed_on_an_unrecognised_answer(tmp_path: Path, answer) -> None:
    """Only the exact decision "approved" approves: a malformed or foreign answer file is a rejection, never approval."""
    import json

    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.real.approval import ApprovalGate, approval_dir

    approval_dir(tmp_path).mkdir(parents=True)
    (approval_dir(tmp_path) / "a0.json").write_text(json.dumps(answer))
    g = ApprovalGate(EventEmitter(MemorySink(), "r"), tmp_path, poll_s=0.01, ui_url="")
    ok, note = asyncio.run(asyncio.wait_for(g.ask_async("stand", {}, "stand", always=True), 5))
    assert ok is False and "unrecognised decision" in note and g.rejections[-1]["tool"] == "stand"


def test_soft_stop_button_is_logged_in_the_active_runs_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Soft stop button is a robot command: its record goes to the running run's commands.jsonl (by ui_server)."""
    import json
    import stat

    from fastapi.testclient import TestClient

    from agentic_humanoids.real import config as real_config

    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text("#!/usr/bin/env bash\nexit 0\n")  # a stand-in: never reaches any robot
    ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(real_config, "load_hosts", lambda *a, **k: {"AH_ROBOT": "u@127.0.0.1"})
    app, cfg = _app(tmp_path)
    with TestClient(app) as c:
        job = c.post("/api/action", json={"action": "stand"}).json()["job"]  # a run is active (the stub never exits)
        app.state.harness.launcher.dry_run = False  # the Real robot side of the header switch (camera untouched)
        r = c.post("/api/soft_stop", headers=H)
    run_dir = tmp_path / cfg.real.runs_subdir / Path(job["run_dir"]).name
    recs = [json.loads(x) for x in (run_dir / "commands.jsonl").read_text().splitlines()]
    assert r.json()["sent"] is True and recs[-1]["step"] == "soft_stop" and recs[-1]["by"] == "ui_server"
    assert "tmux send-keys -t ah_sonic C-c" == recs[-1]["remote"] and recs[-1]["rc"] == 0
