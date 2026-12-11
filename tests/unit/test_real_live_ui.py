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


def _taskloop_fakes(monkeypatch, script):
    """ui_run's task loop on the taskloop fakes + a scripted Claude (the live classes need a camera, GPU and robot)."""
    from agentic_humanoids.taskloop import fakes, wiring
    from agentic_humanoids.taskloop.brain import ScriptedBrain
    from agentic_humanoids.taskloop.interfaces import RobotStateObs, TargetObs

    bottle = TargetObs(phrase="bottle", point_rb=(0.42, -0.10, 0.80), extents_m=(0.07, 0.07, 0.20), confidence=0.9, frame_id="f1", stamp=0.0)
    state = fakes.FakeStateReader([RobotStateObs(stamp=0.0, q=[0.0] * 29, palm_rb={"right": (0.355, -0.10, 0.80)})])
    brain = ScriptedBrain(script)
    monkeypatch.setattr(wiring, "live_components", lambda w, backend=None: {"perceiver": fakes.FakePerceiver({"bottle": [bottle]}), "state": state,
                                                             "generator": fakes.FakeMotionGenerator(), "monitor": None})  # fmt: skip
    monkeypatch.setattr(wiring, "make_brain", lambda: brain)
    return brain


TL_PLAN = {"tool": "plan_graph", "args": {"task": "reach the bottle", "nodes": [
    {"id": "find", "tool": "locate", "inputs": {"object": "bottle"}, "gate": "C0_target_fresh"},
    {"id": "reach", "tool": "dc_motion", "inputs": {"text": "reach the bottle with the right hand", "kind": "reach", "object": "bottle",
     "hand": "right"}, "gate": "C2_pregrasp"},
    {"id": "end", "tool": "done", "inputs": {"summary": "palm at the bottle"}}]}}
TL_SCRIPT = [TL_PLAN, {"tool": "locate", "args": {}}, {"tool": "dc_motion", "args": {}}, {"tool": "done", "args": {}}]


def test_dry_run_typed_action_runs_the_task_loop_with_cards(tmp_path, monkeypatch):
    """A typed action goes to the task loop (not the press pipeline): plan graph, locate, reach with an always-asked
    approval card (approval mode off does not skip it), verify, done; nothing streamed in a dry run."""
    ui_run = _load_ui_run()
    _taskloop_fakes(monkeypatch, list(TL_SCRIPT))
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "ui_tl"
    stop = threading.Event()
    th = threading.Thread(target=_answer_when_asked, args=(run, [("approved", None)], stop), daemon=True)
    th.start()
    try:
        rc = ui_run.main(["--instruction=reach the bottle", "--out", str(run), "--dry-run", "--ask", "off", "--approval", "off"])
    finally:
        stop.set()
    evs = _events(run)
    for e in evs:
        parse_event(json.dumps(e))
    assert [e["seq"] for e in evs] == list(range(len(evs)))
    calls = [e["skill"] for e in evs if e["kind"] == "tool_call_start"]
    assert rc == 0 and calls == ["plan_graph", "locate", "dc_motion", "done"], calls
    assert "press_button_stand" not in calls and "capture" not in calls
    asks = [e for e in evs if e["kind"] == "approval_request"]
    assert len(asks) == 1 and asks[0]["details"]["moves_robot"] is True and "nothing to the robot" in asks[0]["details"]["execution"]
    assert "approval mode off does not skip it" in asks[0]["details"]["approval"]
    stages = {(e["skill"], e["stage"], e["status"]) for e in evs if e["kind"] == "skill_stage"}
    assert ("dc_motion", "verify", "ok") in stages and ("dc_motion", "generate", "ok") in stages and ("locate", "localize", "ok") in stages
    assert evs[-1]["kind"] == "task_complete" and evs[-1]["status"] == "done" and evs[-1]["success"]
    assert json.loads((run / "taskloop_outcome.json").read_text())["status"] == "done" and (run / "gate_verdicts.jsonl").is_file()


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


def test_a_step_that_moves_the_robot_always_waits_for_an_explicit_approve(tmp_path):
    """Approval mode off (at the start, or switched off while the card waits) never approves a robot motion."""
    from agentic_humanoids.common.events import EventEmitter, MemorySink

    sink = MemorySink()
    g = ApprovalGate(EventEmitter(sink, "r"), tmp_path, default_on=False, poll_s=0.01, timeout_s=0.3)
    assert g.ask("push", {}, "push", {"moves_robot": False}) == (True, None)          # mode off: no card
    assert g.ask("execute_on_robot", {}, "stream", {"moves_robot": True}) == (False, "no answer within 0.3 s")
    req = [e for e in sink.events if e.kind == "approval_request"]
    assert len(req) == 1 and "approval mode off does not skip it" in req[0].details["approval"]
    set_mode(tmp_path, True)
    g.timeout_s = None
    threading.Timer(0.05, lambda: set_mode(tmp_path, False)).start()                 # switched off while waiting
    threading.Timer(0.3, lambda: write_answer(tmp_path, "a1", "approved")).start()
    t0 = time.monotonic()
    assert g.ask("stand", {}, "start", {"moves_robot": True}) == (True, None) and time.monotonic() - t0 >= 0.25
    assert [r.by for r in sink.events if r.kind == "approval_result"] == ["timeout", "user"]


def test_stand_never_starts_the_controller_without_execute_stream(tmp_path, monkeypatch):
    ui_run = _load_ui_run()
    ran: list = []
    monkeypatch.setattr(ui_run, "_sh", lambda *a, **k: ran.append(a) or (0, ""))
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "ui_stand"
    rc = ui_run.main(["--instruction=Stand", "--action", "stand", "--out", str(run), "--execute", "push", "--approval", "off"])
    evs = _events(run)
    assert rc == 1 and not ran and "approval_request" not in [e["kind"] for e in evs]
    assert evs[-1]["kind"] == "task_complete" and "not started (--execute push)" in evs[-1]["summary"]


def _load_ui_run():
    import importlib.util

    spec = importlib.util.spec_from_file_location("ui_run_under_test", UI_RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _answer_when_asked(run: Path, answers: list[tuple[str, str | None]], stop: threading.Event) -> None:
    """Stand-in for the page: answer approval a0, a1, ... in order as each request appears."""
    for i, (decision, note) in enumerate(answers):
        aid = f"a{i}"
        while not stop.is_set():
            if (run / "events.jsonl").exists() and any(e["kind"] == "approval_request" and e["approval_id"] == aid for e in _events(run)):
                write_answer(run, aid, decision, note)
                break
            time.sleep(0.05)


def test_a_rejected_task_loop_motion_ends_the_run(tmp_path, monkeypatch):
    """Only motions wait (plan / perception never ask); a rejection at the approval card stops the task."""
    ui_run = _load_ui_run()
    brain = _taskloop_fakes(monkeypatch, list(TL_SCRIPT))
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "ui_rej"
    stop = threading.Event()
    th = threading.Thread(target=_answer_when_asked, args=(run, [("rejected", "not that one")], stop), daemon=True)
    th.start()
    try:
        rc = ui_run.main(["--instruction=reach the bottle", "--out", str(run), "--dry-run", "--ask", "off"])
    finally:
        stop.set()
    evs = _events(run)
    asks = [e for e in evs if e["kind"] == "approval_request"]
    assert rc == 1 and [a["tool"] for a in asks] == ["reach"] and len(brain.prompts) == 3
    assert evs[-1]["kind"] == "task_complete" and evs[-1]["status"] == "rejected" and "not that one" in evs[-1]["summary"]


def test_advisory_sim_check_never_fails_a_step():
    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.real.live_events import RealRunEvents
    from agentic_humanoids.schemas import ExecutionResult, SkillRequest

    class Ex:
        last: dict = {}

        def __call__(self, req, k):
            self.last = {"export": {"reference_dir": "x/reference"}, "safety": {"passed": True}}
            return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="SUCCEEDED", run_dir="x/step0")

    sink = MemorySink()
    ev = RealRunEvents(EventEmitter(sink, "r"), ".", None, gate=lambda d: ({"passed": False, "failures": ["reach short"]}, None))
    ev.instrument_executor(Ex())(SkillRequest(skill_id="raise_right_arm"), 0)
    res = [e for e in sink.events if e.kind == "tool_call_result"][-1]
    ver = [e for e in sink.events if e.kind == "skill_stage" and e.stage == "verify"][-1]
    assert res.status == "ok" and "FAIL (advisory)" in res.summary and "does not block" in ver.summary and ev.n_failed == 0


def test_a_broken_sim_check_is_a_note_not_an_aborted_run():
    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.real.live_events import RealRunEvents
    from agentic_humanoids.schemas import ExecutionResult, SkillRequest

    class Ex:
        last: dict = {}

        def __call__(self, req, k):
            self.last = {"export": {"reference_dir": "x/reference"}, "safety": {"passed": True}}
            return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="SUCCEEDED", run_dir="x/step0")

    def broken(d):
        raise ValueError("truncated gate.json")

    sink = MemorySink()
    ev = RealRunEvents(EventEmitter(sink, "r"), ".", None, gate=broken)
    res = ev.instrument_executor(Ex())(SkillRequest(skill_id="raise_right_arm"), 0)
    out = [e for e in sink.events if e.kind == "tool_call_result"][-1]
    assert str(getattr(res.status, "value", res.status)) == "SUCCEEDED" and out.status == "ok" and ev.n_failed == 0
    assert ev.gates["step0"] is None


def test_sim_check_is_off_by_default_everywhere():
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.ui.config import load_ui_config

    assert load_real_config().sim_gate.enabled is False and load_ui_config().real.sim_gate is False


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
    assert evs[-1]["kind"] == "task_complete" and evs[-1]["success"] is True
    # the dry run has no deploy writer (no reference folder); the headline reports the export checks, which pass
    assert evs[-1]["summary"].startswith("Raise right arm: checks PASS (dry run: no deploy writer, no reference folder)")


def test_quick_action_waits_only_for_execution_approval(tmp_path):
    run = tmp_path / "ui_qa_appr"
    stop = threading.Event()
    th = threading.Thread(target=_answer_when_asked, args=(run, [("rejected", "not now")], stop), daemon=True)
    th.start()
    try:
        p = subprocess.run([sys.executable, str(UI_RUN), "--instruction=Raise right arm", "--action", "raise_right_arm", "--out", str(run),
                            "--dry-run", "--approval", "on"], capture_output=True, text=True, timeout=300)  # fmt: skip
    finally:
        stop.set()
    evs = _events(run)
    asks = [e for e in evs if e["kind"] == "approval_request"]
    assert p.returncode == 1 and [a["tool"] for a in asks] == ["execute_on_robot"], p.stderr[-2000:]
    assert asks[0]["details"]["checks"] == "PASS"
    assert evs[-1]["status"] == "rejected"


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
    assert r["harness"]["real"]["sim_gate"] is False  # advisory sim check: off by default
    assert c.post("/api/sim_gate_mode", json={"on": True}).status_code == 403
    assert c.post("/api/sim_gate_mode", json={"on": True}, headers={"X-AH-UI": "1"}).json()["sim_gate"] is True and L.sim_gate_on
    assert c.post("/api/action", json={"action": "fly"}).status_code == 400
    s = c.post("/api/action", json={"action": "raise_right_arm"}).json()
    assert s["ok"] and P.argv[P.argv.index("--action") + 1] == "raise_right_arm" and P.argv[P.argv.index("--approval") + 1] == "off"
    run_dir = tmp_path / cfg.real.runs_subdir / s["job"]["run_dir"]
    assert c.post("/api/approval/a0", json={"decision": "approved"}, headers={"X-AH-UI": "1"}).json()["ok"]
    assert json.loads((run_dir / "approval/a0.json").read_text())["decision"] == "approved"
    assert c.post("/api/approval/x9", json={"decision": "approved"}, headers={"X-AH-UI": "1"}).status_code == 400


# --- perception questions (real.ask) and the init checklist (real.init_check) ---


def test_perception_primitives_compose_to_locate():
    from agentic_humanoids.real.ask import Primitives, grounder_for, load_tool_specs, synthetic_rgbd

    p = Primitives(synthetic_rgbd(), grounder_for("hsv"), load_tool_specs()["defaults"])
    d = p.call("detect", {"phrase": "red box"})["detections"][0]
    s = p.call("segment", {"det_id": d["det_id"]})
    xyz = p.call("deproject", {"mask_id": s["mask_id"]})
    loc = p.call("locate", {"phrase": "red box"})["detections"][0]
    assert loc["xyz_cam_m"] == xyz["xyz_cam_m"] == [0.0, 0.0, 0.7] and loc["colour"] == "red" and loc["score"] == d["score"]
    assert p.call("deproject", {"mask_id": "m99"})["error"].startswith("unknown mask_id")


def test_question_events_and_action_routing(tmp_path):
    from agentic_humanoids.common.events import EventEmitter
    from agentic_humanoids.real.ask import KeywordAsker, LocalPerception, answer_question, grounder_for, synthetic_rgbd

    svc = LocalPerception(lambda: synthetic_rgbd(), grounder_for("hsv"))
    em = EventEmitter.for_run(tmp_path, "q")
    r = answer_question("can you see the red box?", svc, KeywordAsker(), em, tmp_path)
    assert r["intent"] == "question" and "0.7 m" in r["answer"]
    evs = _events(tmp_path)
    for e in evs:
        parse_event(json.dumps(e))
    card = next(e for e in evs if e["kind"] == "sensor_call")
    assert card["tool"] == "locate" and (tmp_path / card["media"][0]["path"]).is_file()
    assert {o["type"] for o in card["media"][0]["overlays"]} >= {"mask", "box", "text"}
    em2 = EventEmitter.for_run(tmp_path / "a", "a")
    assert answer_question("touch the red box", svc, KeywordAsker(), em2, tmp_path / "a")["intent"] == "action"


def test_ui_run_dry_question_answers_with_cards(tmp_path):
    run = tmp_path / "ui_q"
    p = subprocess.run([sys.executable, str(UI_RUN), "--instruction=can you see the red box?", "--out", str(run), "--dry-run",
                        "--set", "agent.provider=mock", "--grounder", "hsv"], capture_output=True, text=True, timeout=300)  # fmt: skip
    assert p.returncode == 0, p.stderr[-2000:]
    evs = _events(run)
    for e in evs:
        parse_event(json.dumps(e))
    assert [e["skill"] for e in evs if e["kind"] == "tool_call_start"] == ["look", "locate"]
    assert [e["sensor"] for e in evs if e["kind"] == "sensor_call"][1:] == ["body_imu", "joint_encoders"]
    assert not any(e["kind"] == "approval_request" for e in evs)  # a question moves nothing: no approval
    assert evs[-1]["kind"] == "task_complete" and evs[-1]["success"] is True
    assert json.loads((run / "answer.json").read_text())["intent"] == "question"


def test_init_checklist_dry_run(tmp_path):
    run = tmp_path / "ui_init"
    p = subprocess.run([sys.executable, str(UI_RUN), "--instruction=Init", "--init", "--out", str(run), "--dry-run",
                        "--grounder", "hsv"], capture_output=True, text=True, timeout=300)  # fmt: skip
    assert p.returncode == 0, p.stderr[-2000:]
    evs = _events(run)
    for e in evs:
        parse_event(json.dumps(e))
    res = {e["skill"]: e["summary"].split(":")[0] for e in evs if e["kind"] == "tool_call_result"}
    assert res == {"init_network": "SKIPPED", "init_head_camera": "SKIPPED", "init_lowstate": "PASS", "init_hands": "SKIPPED",
                   "init_perception": "SKIPPED", "init_generation": "SKIPPED", "init_controller": "SKIPPED",
                   "init_locomotion": "SKIPPED", "init_robot_tools": "SKIPPED"}  # fmt: skip
    assert evs[-1]["kind"] == "task_complete" and evs[-1]["success"] is True


def test_init_helpers():
    from agentic_humanoids.real.init_check import port_open, robot_hosts, rs_start_command

    h = robot_hosts({"AH_ROBOT": "u@10.0.0.161", "AH_HAND_RIGHT": "tcp:10.0.0.211", "AH_HAND_LEFT": ""}, None)
    assert h == {"motion PC (AH_ROBOT)": "10.0.0.161", "right hand": "10.0.0.211"}
    assert "setsid nohup python3 rs_stream_server.py" in rs_start_command() and rs_start_command().endswith("&")
    assert port_open("127.0.0.1", 9, 0.2) is False


def test_server_perception_and_mode_routes(tmp_path):
    from fastapi.testclient import TestClient

    from agentic_humanoids.real.ask import PerceptionService, decode_mask, grounder_for, synthetic_rgbd
    from agentic_humanoids.real.head_camera import SwitchableHeadCamera
    from agentic_humanoids.ui.config import load_ui_config
    from agentic_humanoids.ui.harness import Harness
    from agentic_humanoids.ui.real_launcher import RealLauncher
    from agentic_humanoids.ui.server import create_app

    class P:
        pid = 999998

        def __init__(self, argv, **kw):
            P.argv, P.env = argv, kw.get("env", {})

        def poll(self):
            return None

    cfg = load_ui_config()
    cam = SwitchableHeadCamera(lambda: ReplayHeadCamera([], fps=5.0), lambda: ReplayHeadCamera([], fps=5.0), True)
    L = RealLauncher(cfg.real, root=tmp_path, dry_run=True, popen=P)
    L.camera, L.ui_url = cam, "http://127.0.0.1:1"
    svc = PerceptionService(lambda: synthetic_rgbd(), grounder_for("hsv"))
    svc.preload(background=False)
    c = TestClient(create_app(cfg=cfg, harness=Harness(cfg, L), head_camera=cam, perception=svc))
    assert c.get("/api/perception/status").json()["state"] == "ready"
    assert c.get("/api/perception/frame").status_code == 403
    import io

    z = np.load(io.BytesIO(c.get("/api/perception/frame", headers={"X-AH-UI": "1"}).content))
    fid = json.loads(str(z["meta"]))["frame_id"]
    r = c.post("/api/perception/call", json={"frame_id": fid, "tool": "locate", "arguments": {"phrase": "red box"}},
               headers={"X-AH-UI": "1"}).json()  # fmt: skip
    d = r["detections"][0]
    assert d["distance_m"] == 0.7 and decode_mask(r["_masks"][d["mask_id"]]).sum() > 100
    assert c.post("/api/mode", json={"dry_run": False}).status_code == 403
    m = c.post("/api/mode", json={"dry_run": False}, headers={"X-AH-UI": "1"}).json()
    assert m["dry_run"] is False and m["init"]["ok"] and "--init" in P.argv and "--dry-run" not in P.argv
    assert P.env["AH_UI_URL"] == "http://127.0.0.1:1" and cam.dry_run is False
    assert c.post("/api/mode", json={"dry_run": True}, headers={"X-AH-UI": "1"}).status_code == 409  # the init run is active
