"""Live real-G1 UI (wave7): event stream of a dry run, approval gate, quick actions, head camera, server routes.

No robot, no GPU: the dry run uses the synthetic capture and the keyword agent; API-1 may fail without the bank (the
event sequence is checked either way).
"""

from __future__ import annotations

import json
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.real.approval import ApprovalGate, read_mode, set_mode, write_answer
from agentic_humanoids.real.head_camera import ReplayHeadCamera, RsStreamHeadCamera, encode_jpeg, grab_rs_rgbd
from agentic_humanoids.schemas.ui_events import parse_event

ROOT = repo_root()
UI_RUN = ROOT / "scripts/real/ui_run.py"


def _events(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines() if x.strip()]


def _ui_run(run: Path, *extra: str, timeout: float = 600) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(UI_RUN), "--instruction=touch the orange box", "--out", str(run), "--dry-run",
                           "--set", "agent.provider=mock", *extra], capture_output=True, text=True, timeout=timeout)  # fmt: skip


def test_dry_run_instruction_produces_the_event_sequence(tmp_path):
    run = tmp_path / "ui_dry"
    p = _ui_run(run, "--approval", "off")
    assert p.returncode in (0, 1), p.stderr[-2000:]
    evs = _events(run)
    for e in evs:
        parse_event(json.dumps(e))  # every line is a valid UI event
    kinds = [e["kind"] for e in evs]
    assert kinds[0] == "session_state" and kinds[1] == "user_message" and kinds[-1] == "task_complete"
    assert [e["seq"] for e in evs] == list(range(len(evs)))
    calls = [e["skill"] for e in evs if e["kind"] == "tool_call_start"]
    assert calls[:2] == ["capture", "perceive"] and calls[-1] == "execute_on_robot"
    assert "press_button_stand" in calls, calls
    sensors = {e["sensor"]: e for e in evs if e["kind"] == "sensor_call"}
    cam = sensors["head_rgbd"]
    assert cam["call_id"] and (run / cam["media"][0]["path"]).is_file()
    assert {o["type"] for o in cam["media"][0]["overlays"]} >= {"box", "point"}
    assert sensors["lowstate"]["values"]["pelvis_height_m"] == pytest.approx(0.778, abs=0.01)
    assert "agent_prompt" in kinds and "agent_text" in kinds and "perception_result" in kinds
    stages = [(e["skill"], e["stage"], e["status"]) for e in evs if e["kind"] == "skill_stage"]
    assert ("perceive", "localize", "ok") in stages
    assert any(s[0] == "press_button_stand" and s[1] == "generate" and s[2] != "running" for s in stages)
    assert any(s[1] == "verify" and s[2] == "skipped" for s in stages)  # dry run: no sim gate
    assert ("execute_on_robot", "execute", "skipped") in stages
    assert "approval_request" not in kinds  # approval off


def test_approval_gate_blocks_until_the_page_answers(tmp_path):
    from agentic_humanoids.common.events import EventEmitter, MemorySink

    sink = MemorySink()
    g = ApprovalGate(EventEmitter(sink, "r"), tmp_path, default_on=True, poll_s=0.01)
    threading.Timer(0.1, lambda: write_answer(tmp_path, "a0", "approved")).start()
    t0 = time.monotonic()
    assert g.ask("capture", {}, "capture") == (True, None)
    assert time.monotonic() - t0 >= 0.09
    threading.Timer(0.05, lambda: set_mode(tmp_path, False)).start()  # mode switched off while waiting: runs through
    assert g.ask("press_button_stand", {"object_id": "box_1"}, "press") == (True, None)
    res = [e for e in sink.events if e.kind == "approval_result"]
    assert [r.by for r in res] == ["user", "approval off"] and not read_mode(tmp_path, True)
    with pytest.raises(ValueError):
        write_answer(tmp_path, "../../etc", "approved")


def test_rejected_capture_ends_the_run_and_rejected_step_replans(tmp_path):
    run = tmp_path / "ui_rej"
    p = subprocess.Popen([sys.executable, str(UI_RUN), "--instruction=touch the orange box", "--out", str(run), "--dry-run",
                          "--set", "agent.provider=mock", "--max-replans", "1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # fmt: skip

    def wait_for(aid: str) -> None:
        t_end = time.monotonic() + 300
        while time.monotonic() < t_end:
            if (run / "events.jsonl").exists() and any(e["kind"] == "approval_request" and e["approval_id"] == aid for e in _events(run)):
                return
            assert p.poll() is None, p.communicate()[1][-2000:]
            time.sleep(0.1)
        raise AssertionError(f"no approval request {aid}")

    wait_for("a0")
    write_answer(run, "a0", "approved")  # capture
    wait_for("a1")
    write_answer(run, "a1", "rejected", "not that one")  # the first plan step -> re-plan with the note
    wait_for("a2")
    write_answer(run, "a2", "rejected")  # the re-planned step: no re-plans left
    p.wait(300)
    evs = _events(run)
    msgs = [e["text"] for e in evs if e["kind"] == "user_message"]
    assert len(msgs) == 2 and "not that one" in msgs[1]
    rej = [e for e in evs if e["kind"] == "tool_call_result" and e["status"] == "rejected"]
    assert len(rej) == 2 and rej[0]["error_code"] == "USER_REJECTED"
    assert evs[-1]["kind"] == "task_complete" and evs[-1]["status"] == "rejected"


def test_quick_action_raise_right_arm_dry_run(tmp_path):
    run = tmp_path / "ui_qa"
    p = subprocess.run([sys.executable, str(UI_RUN), "--instruction=Raise right arm", "--action", "raise_right_arm", "--out", str(run),
                        "--dry-run", "--approval", "off"], capture_output=True, text=True, timeout=300)  # fmt: skip
    assert p.returncode in (0, 1), p.stderr[-2000:]
    evs = _events(run)
    stages = [(e["stage"], e["status"]) for e in evs if e["kind"] == "skill_stage" and e["skill"] == "raise_right_arm"]
    assert ("refine", "ok") in stages, stages  # export + joint limit / speed / gantry checks pass
    plan = json.loads((run / "step0/plan.json").read_text())
    assert plan["joint_targets"]["right_shoulder_pitch_joint"] == -1.4 and plan["safety"]["passed"]
    assert json.loads((run / "summary.json").read_text())["press_step"] == "step0"
    assert evs[-1]["kind"] == "task_complete"


def _rs_server(frames: int = 50):
    """A local stand-in for rs_stream_server.py: header, then frames until the client leaves."""
    from PIL import Image

    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(4)
    hdr = json.dumps({"width": 8, "height": 6, "fx": 600.0, "fy": 600.0, "cx": 4.0, "cy": 3.0, "dist": [0] * 5, "depth_scale": 0.001}).encode()
    jpg = encode_jpeg(np.full((6, 8, 3), 200, np.uint8))
    b = __import__("io").BytesIO(); Image.fromarray(np.full((6, 8), 700, np.uint16)).save(b, format="PNG"); png = b.getvalue()

    def serve():
        while True:
            try:
                c, _ = srv.accept()
            except OSError:
                return
            try:
                c.sendall(struct.pack(">I", len(hdr)) + hdr)
                for _ in range(frames):
                    c.sendall(struct.pack(">II", len(jpg), len(png)) + jpg + png)
                    time.sleep(0.01)
            except OSError:
                pass
            finally:
                c.close()

    threading.Thread(target=serve, daemon=True).start()
    return srv


def test_rs_stream_client_panel_and_capture():
    srv = _rs_server()
    port = srv.getsockname()[1]
    f = grab_rs_rgbd("127.0.0.1", port)
    assert f["rgb"].shape == (6, 8, 3) and float(f["depth_m"][0, 0]) == pytest.approx(0.7) and f["K"][0, 2] == 4.0
    cam = RsStreamHeadCamera("127.0.0.1", port)
    t_end = time.monotonic() + 5
    while cam.latest_jpeg() is None and time.monotonic() < t_end:
        time.sleep(0.02)
    assert cam.latest_jpeg()[:2] == b"\xff\xd8" and cam.latest_rgbd()["depth_m"].shape == (6, 8)
    cam.close(); srv.close()


def test_server_real_routes(tmp_path):
    from fastapi.testclient import TestClient

    from agentic_humanoids.ui.config import load_ui_config
    from agentic_humanoids.ui.harness import Harness
    from agentic_humanoids.ui.real_launcher import RealLauncher
    from agentic_humanoids.ui.server import create_app

    class P:
        pid = 999999

        def __init__(self, argv, **kw):
            P.argv = argv

        def poll(self):
            return None

    cfg = load_ui_config()
    L = RealLauncher(cfg.real, root=tmp_path, dry_run=True, popen=P)
    app = create_app(cfg=cfg, harness=Harness(cfg, L), head_camera=ReplayHeadCamera([], fps=5.0))
    c = TestClient(app)
    r = c.get("/api/run").json()
    assert r["head_camera"]["source"] == "synthetic" and r["harness"]["real"]["approval"] is True
    assert [a["name"] for a in r["harness"]["real"]["actions"]] == ["stand", "raise_right_arm"]
    j = c.get("/real/camera.jpg")
    assert j.status_code == 200 and j.content[:2] == b"\xff\xd8"
    assert c.post("/api/approval_mode", json={"on": False}).status_code == 403  # header required
    assert c.post("/api/approval_mode", json={"on": False}, headers={"X-AH-UI": "1"}).json()["approval"] is False
    assert c.post("/api/action", json={"action": "fly"}).status_code == 400
    s = c.post("/api/action", json={"action": "raise_right_arm"}).json()
    assert s["ok"] and P.argv[P.argv.index("--action") + 1] == "raise_right_arm" and P.argv[P.argv.index("--approval") + 1] == "off"
    run_dir = tmp_path / cfg.real.runs_subdir / s["job"]["run_dir"]
    assert c.post("/api/approval/a0", json={"decision": "approved"}, headers={"X-AH-UI": "1"}).json()["ok"]
    assert json.loads((run_dir / "approval/a0.json").read_text())["decision"] == "approved"
    assert c.post("/api/approval/x9", json={"decision": "approved"}, headers={"X-AH-UI": "1"}).status_code == 400
