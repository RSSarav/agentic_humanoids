"""Tests for the hands of a plan: ``stream_motion.py --hands`` and hand steps (``hand_run.py``), the reviews
(``real/hand_review.py``, ``real/hand_steps.py``), and the hand paths of ``scripts/real/g1_task.sh`` (``g1_hands.sh``).

No robot and no network: the controller is a local ZMQ SUB socket, the hand tool is a stub script that records how it
was called, and ``g1_task.sh`` runs from a copy in a temporary tree with fake ``ssh`` / ``scp`` first on PATH. The fake
ssh runs the "robot" command locally (robot folders are temporary folders), with ``python3`` and ``pgrep`` replaced by
shims there, so the shell logic and its file effects are real and the robot tools are not started.
Stubs, so that only the hand part is under test: ``sim_gate_eval.py`` in the ``review`` tests, ``plan_task.py`` in the
``plan`` test, and ``hand_skill.py`` on the "robot" in the hand-step tests (it records its arguments and writes a
result); one test runs the real ``hand_skill.py`` on the fake hand instead.

Run (CPU):
    python -m pytest tests/unit/test_hand_run.py -q
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
import zmq

from agentic_humanoids.real import hand_review as hr
from agentic_humanoids.real import hand_steps as hsteps
from agentic_humanoids.real.grasp_library import write_robot_json

REPO = Path(__file__).resolve().parents[2]
REAL = REPO / "scripts/real"
STREAM = REAL / "robot/stream_motion.py"

SCHEDULE = {"version": 1, "motion": "pick_stand", "fps": 50, "frames": 100, "duration_s": 2.0, "arm": "right",
            "before": [{"hand": "right", "action": "open"}],
            "actions": [{"t_s": 0.3, "frame": 15, "hand": "right", "action": "grasp"},
                        {"t_s": 1.2, "frame": 60, "hand": "right", "action": "release"}]}
GOOD = {"t0": 1765200000.0, "stopped_early": False, "events": [
    {"event": "start", "t0": 1765200000.0, "seen_late_s": 0.0, "wall": 1765200000.0},
    {"event": "grasp", "t_s": 0.3, "hand": "right", "late_s": 0.03, "held": True, "contact": [0, 1, 1, 1, 1, 0],
     "peak_force": [0, 310, 420, 380, 260, 0], "wall": 1765200003.1},
    {"event": "release", "t_s": 1.2, "hand": "right", "late_s": 0.01, "lowest_force_while_held": 180, "wall": 1765200004.0}]}


def _with(event: int, **changes) -> dict:
    """GOOD with one event changed (a value of ``...`` removes the field)."""
    res = json.loads(json.dumps(GOOD))
    for k, v in changes.items():
        if v is ...:
            res["events"][event].pop(k)
        else:
            res["events"][event][k] = v
    return res


# ---------------------------------------------------------------- hand review

def test_review_good_result_passes():
    r = hr.review_hands(SCHEDULE, GOOD)
    assert r["passed"] and r["problems"] == []
    assert (r["planned"], r["fired"], r["max_late_s"], r["stopped_early"]) == (2, 2, 0.03, False)
    assert r["grasps"] == [{"hand": "right", "t_s": 0.3, "held": True, "late_s": 0.03, "peak_force": 420,
                            "lowest_force_while_held": 180}]
    assert hr.summary_line(r).startswith("HAND REVIEW PASS: 2/2 actions fired, latest 0.03 s late; right grasp at 0.30 s HELD")


def test_review_accepts_the_tools_json_wrapper():
    assert hr.review_hands(SCHEDULE, {"cmd": "track", "stamp": "x", "hands": GOOD})["passed"]


def test_review_late_action_fails():
    r = hr.review_hands(SCHEDULE, _with(1, late_s=2.4))
    assert not r["passed"] and r["fired"] == 2 and r["max_late_s"] == 2.4
    assert r["problems"] == ["right grasp at 0.30 s fired 2.40 s late (limit 0.50 s)"]
    assert hr.review_hands(SCHEDULE, _with(1, late_s=2.4), max_late_s=3.0)["passed"]


def test_review_grasp_not_held_fails():
    r = hr.review_hands(SCHEDULE, _with(1, held=False))
    assert not r["passed"] and r["grasps"][0]["held"] is False
    assert r["problems"] == ["right grasp at 0.30 s did not hold"]
    assert hr.summary_line(r) == "HAND REVIEW FAIL: 2/2 actions fired, latest 0.03 s late; right grasp at 0.30 s did not hold"


def test_review_checks_that_a_typed_grasp_ran_as_that_type():
    typed = {**SCHEDULE, "actions": [{**SCHEDULE["actions"][0], "grasp": "power"}, SCHEDULE["actions"][1]]}
    r = hr.review_hands(typed, _with(1, grasp_type="power"))
    assert r["passed"] and r["grasps"][0]["grasp_type"] == "power"
    assert "right grasp (power) at 0.30 s HELD" in hr.summary_line(r)
    r = hr.review_hands(typed, _with(1, grasp_type="fixed"))       # the tool ran without the grasp library
    assert not r["passed"] and r["problems"] == ["right grasp at 0.30 s: ran as 'fixed', the schedule asks for 'power'"]
    assert hr.review_hands(typed, GOOD)["problems"] == [
        "right grasp at 0.30 s: the result does not say which grasp ran, the schedule asks for 'power'"]
    assert hr.review_hands(SCHEDULE, _with(1, grasp_type="fixed"))["passed"]      # no type asked: nothing to compare


CLAMP = {**SCHEDULE, "arm": "both", "before": [{"hand": "left", "action": "open"}, {"hand": "right", "action": "open"}],
         "actions": [{"t_s": 0.3, "frame": 15, "hand": h, "action": "grasp", "grasp": "clamp"} for h in ("left", "right")]
         + [{"t_s": 1.2, "frame": 60, "hand": h, "action": "release"} for h in ("left", "right")]}


def _clamp_result(**right) -> dict:
    """What ``track --grasps`` reports for CLAMP: both hands pre-shaped at the start, one grasp on both, two releases;
    ``right`` changes the right hand's grasp event."""
    pre = {h: {"event": "preshape", "hand": h, "grasp_type": "clamp", "reached": True, "idle_ok": True, "reason": None,
               "seconds": 0.21, "angle": [900, 900, 900, 900, 1000, 1000], "wall": 1765199999.5} for h in ("left", "right")}
    grasp = {h: {"event": "grasp", "t_s": 0.3, "hand": h, "late_s": 0.01, "grasp_type": "clamp", "idle_check": "skipped",
                 "idle_check_why": "passed at the pre-shape at the start and the hand is still there; it may already touch the object",
                 "together_with": o, "held": True, "contact": [1, 1, 1, 1, 0, 0], "peak_force": [300, 300, 300, 300, 0, 0]}
             for h, o in (("left", "right"), ("right", "left"))}
    grasp["right"].update(right)
    release = [{"event": "release", "t_s": 1.2, "hand": h, "late_s": 0.02, "lowest_force_while_held": 250} for h in ("left", "right")]
    events = [*pre.values(), {"event": "start", "t0": 1765200000.0}, *grasp.values(), *release]
    return {"t0": 1765200000.0, "stopped_early": False, "events": events, "preshaped": pre, "planned": 4, "fired": 4}


def test_review_of_a_two_hand_grasp_reports_the_pre_shapes_and_that_the_hands_closed_together():
    r = hr.review_hands(CLAMP, _clamp_result())
    assert r["passed"] and (r["planned"], r["fired"]) == (4, 4)             # a pre-shape is not a scheduled action
    assert r["preshapes"] == [{"hand": h, "grasp_type": "clamp", "reached": True, "idle_ok": True, "reason": None, "seconds": 0.21}
                              for h in ("left", "right")]
    assert [(g["hand"], g["grasp_type"], g["together_with"], g["idle_check"], g["lowest_force_while_held"]) for g in r["grasps"]] == [
        ("left", "clamp", "right", "skipped", 250), ("right", "clamp", "left", "skipped", 250)]
    line = hr.summary_line(r)
    assert "left grasp (clamp) at 0.30 s HELD together with right (peak force 300)" in line
    assert line.endswith("left pre-shape (clamp) at the start: reached; right pre-shape (clamp) at the start: reached")
    # one hand did not feel the box: neither holds, and the review says why for each
    bad = _clamp_result(held=False, contact=[0] * 6, reason="no contact within 10 s")
    bad["events"][3].update(held=False, reason="the other hand has no contact")
    assert hr.review_hands(CLAMP, bad)["problems"] == ["left grasp at 0.30 s did not hold (the other hand has no contact)",
                                                        "right grasp at 0.30 s did not hold (no contact within 10 s)"]
    alone = hr.review_hands({**CLAMP, "actions": CLAMP["actions"][1:]}, _clamp_result())      # the schedule: right only
    assert "right grasp at 0.30 s ran together with the left hand, which the schedule does not ask for" in alone["problems"]


def test_review_fails_on_a_bad_pre_shape_only_when_the_grasp_was_then_refused():
    typed = {**SCHEDULE, "actions": [{**SCHEDULE["actions"][0], "grasp": "tripod"}]}
    pre = {"right": {"event": "preshape", "hand": "right", "grasp_type": "tripod", "reached": True, "idle_ok": False,
                     "reason": "idle force index 300 > 100", "seconds": 0.3}}
    grasp = {"event": "grasp", "t_s": 0.3, "hand": "right", "late_s": 0.02, "grasp_type": "tripod", "idle_check": "ran",
             "idle_check_why": "the check failed at the pre-shape at the start", "held": True, "peak_force": [0, 0, 300, 300, 300, 0]}
    result = {"t0": 1.0, "stopped_early": False, "events": [pre["right"], {"event": "start"}, grasp], "preshaped": pre}
    r = hr.review_hands(typed, result)                                      # the check passed when the grasp fired
    assert r["passed"] and r["preshapes"][0]["idle_ok"] is False and r["grasps"][0]["idle_check"] == "ran"
    assert "right pre-shape (tripod) at the start: the idle-force check failed (idle force index 300 > 100)" in hr.summary_line(r)
    result["events"][2] = {**grasp, "held": False, "refused": "idle force index 300 > 100"}
    r = hr.review_hands(typed, result)
    assert r["problems"] == ["right grasp at 0.30 s was refused: idle force index 300 > 100; right pre-shape (tripod) at the "
                             "start: the idle-force check failed (idle force index 300 > 100)"]
    assert r["grasps"][0]["refused"] == "idle force index 300 > 100"


def test_review_of_a_tool_that_gave_up_says_the_error_and_where_the_hands_were_held():
    lost = {"cmd": "track", "exit_code": 2, "error": "right: no reply", "held_at": {"right": [700, 700, 700, 700, 800, 0]}}
    r = hr.review_hands(SCHEDULE, lost)
    assert not r["passed"] and r["held_at"] == lost["held_at"] and r["error"] == "right: no reply"
    assert r["problems"] == ["the hand tool stopped with an error: right: no reply; every joint was commanded to its "
                             "measured angle: {'right': [700, 700, 700, 700, 800, 0]}"]
    stopped = {**GOOD, "events": GOOD["events"][:2], "error": "interrupted by SIGTERM", "held_at": {"right": [1, 2, 3, 4, 5, 6]}}
    assert hr.review_hands(SCHEDULE, stopped)["problems"][-1] == "right release at 1.20 s did not fire"


def test_review_missing_fields_do_not_pass():
    r = hr.review_hands(SCHEDULE, _with(1, held=..., late_s=...))
    assert not r["passed"]
    assert r["problems"] == ["right grasp at 0.30 s: the result does not say how late it fired",
                             "right grasp at 0.30 s: the result does not say it held"]
    assert hr.review_hands(SCHEDULE, {"t0": 1.0})["problems"] == ["the hand result has no list of events"]


def test_review_stopped_early_and_action_not_fired():
    res = {"t0": 1.0, "stopped_early": True, "events": GOOD["events"][:2] + [{"event": "playback_stopped", "t_s": 0.9, "not_fired": 1}]}
    r = hr.review_hands(SCHEDULE, res)
    assert not r["passed"] and (r["planned"], r["fired"]) == (2, 1)
    assert r["problems"] == ["the hand tool stopped early (the playback ended first)", "right release at 1.20 s did not fire"]


def test_review_result_of_another_run_fails():
    other = dict(SCHEDULE, actions=[{"t_s": 0.5, "hand": "left", "action": "grasp"}])
    r = hr.review_hands(other, GOOD)
    assert not r["passed"] and r["fired"] == 0
    assert "left grasp at 0.50 s did not fire" in r["problems"] and "2 action(s) that are not in the schedule" in r["problems"][-1]


def test_review_missing_result_file_and_cli(tmp_path, capsys):
    sched, res, out = tmp_path / "hand_schedule.json", tmp_path / "hand_result.json", tmp_path / "hand_review.json"
    sched.write_text(json.dumps(SCHEDULE))
    assert hr.main([str(sched), str(res), "--out", str(out)]) == 1
    assert capsys.readouterr().out.strip() == ("HAND REVIEW FAIL: 0/2 actions fired; no hand result: hand_result.json was not found "
                                               "(the hand tool did not run, or its files were not fetched)")
    assert json.loads(out.read_text())["passed"] is False
    res.write_text("{not json")
    assert hr.main([str(sched), str(res)]) == 1 and "cannot be read" in capsys.readouterr().out
    res.write_text(json.dumps(GOOD))
    assert hr.main([str(sched), str(res), "--out", str(out)]) == 0
    assert capsys.readouterr().out.startswith("HAND REVIEW PASS") and json.loads(out.read_text())["passed"] is True
    assert hr.main([str(sched), "--describe"]) == 0
    assert capsys.readouterr().out.splitlines() == ["before the motion: right open", "0.30 s (frame 15): right grasp",
                                                    "1.20 s (frame 60): right release"]
    assert hr.main([str(tmp_path / "none.json"), str(res)]) == 2


def test_review_schedule_without_actions_needs_no_result():
    assert hr.review_hands({"before": [{"hand": "right", "action": "close"}], "actions": []}, None)["passed"]


def test_review_reads_what_the_hand_tool_writes_today(tmp_path):
    """The fake hand, today's ``track`` (``--hand`` / ``--json``; the ``--config`` / ``--result`` flags are another
    ticket's) on the planner's schedule file: the review must read its events, with and without an object."""
    ih, sim = (_load_robot(n) for n in ("inspire_hand", "inspire_hand_sim"))
    sched = {**SCHEDULE, "actions": [{"t_s": 0.2, "frame": 10, "hand": "right", "action": "grasp"},
                                     {"t_s": 4.0, "frame": 200, "hand": "right", "action": "release"}]}
    (tmp_path / "hand_schedule.json").write_text(json.dumps(sched))
    for block, held in (({1: 400, 2: 380, 4: 500}, True), ({}, False)):
        port, stop = sim.serve_tcp(sim.FakeHand(block=block))
        code = ih.main(["track", "--yes", "--speed", "1000", "--poll", "0.01", "--hand", f"right=tcp:127.0.0.1:{port}",
                        "--track", str(tmp_path / "hand_schedule.json"), "--start-on", "now", "--json", str(tmp_path / "out.json")])
        stop()
        r = hr.review_hands(sched, json.loads((tmp_path / "out.json").read_text()))
        assert (code == 0) is held and r["passed"] is held and r["fired"] == 2 and r["max_late_s"] < 0.2
        assert r["grasps"][0]["held"] is held and r["problems"] == ([] if held else ["right grasp at 0.20 s did not hold"])
        assert ((r["grasps"][0]["lowest_force_while_held"] or 0) >= 150) is held


# ---------------------------------------------------------------- stream_motion.py --hands

STUB_TOOL = """import json, os, sys, time
a = sys.argv[1:]
with open(__file__ + ".calls", "a") as f:
    f.write(json.dumps({"argv": a, "started": time.time()}) + "\\n")
if "--result" in a:
    with open(a[a.index("--result") + 1], "w") as f:
        json.dump({"t0": float(a[a.index("--t0") + 1]), "events": [], "stopped_early": False}, f)
sys.exit(int(os.environ.get("STUB_RC", "0")))
"""


def _load_robot(name: str):
    spec = importlib.util.spec_from_file_location(name, REAL / "robot" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reference(folder: Path, n: int = 100) -> Path:
    """A reference folder as the exporter writes it: n frames, 29 joints."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    for name, arr in (("joint_pos", rng.uniform(-1, 1, (n, 29))), ("joint_vel", rng.uniform(-1, 1, (n, 29))), ("body_quat", quat)):
        np.savetxt(folder / f"{name}.csv", arr, delimiter=",", header=",".join(f"c{i}" for i in range(arr.shape[1])), comments="")
    return folder


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Controller:
    """Stands in for the deploy: a SUB socket connected to the port stream_motion.py binds."""

    def __init__(self):
        self.port = _free_port()
        self.sock = zmq.Context.instance().socket(zmq.SUB)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"pose")
        self.sock.connect(f"tcp://127.0.0.1:{self.port}")

    def receive(self, timeout_s: float):
        """(message, time received) or (None, None)."""
        if self.sock.poll(int(timeout_s * 1000)):
            return self.sock.recv(), time.time()
        return None, None

    def close(self):
        self.sock.close()


@pytest.fixture
def controller():
    c = Controller()
    yield c
    c.close()


@pytest.fixture
def pick(tmp_path):
    """Folders of one streamed pick: the reference, the schedule, the stub hand tool, the hand output folder."""
    motion = _reference(tmp_path / "reference/ah_r1/pick_stand")
    sched = tmp_path / "ah_hand/r1/hand_schedule.json"
    sched.parent.mkdir(parents=True)
    sched.write_text(json.dumps(SCHEDULE))
    tool = tmp_path / "tools/inspire_hand.py"
    tool.parent.mkdir()
    tool.write_text(STUB_TOOL)
    return {"motion": motion, "sched": sched, "tool": tool, "out": tmp_path / "ah_hand/r1", "calls": Path(str(tool) + ".calls")}


def _stream(controller, motion, *args, env=None):
    """Run stream_motion.py; returns (process result, message the controller got or None, time it got it)."""
    proc = subprocess.Popen([sys.executable, str(STREAM), str(motion), "--port", str(controller.port), "--connect-wait-s", "1.0", *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={**os.environ, **(env or {})})
    msg, t_recv, end = None, None, time.time() + 30.0
    while msg is None and time.time() < end:
        msg, t_recv = controller.receive(0.05)
        if msg is None and proc.poll() is not None:      # the script is gone: one last look, nothing can follow
            msg, t_recv = controller.receive(0.5)
            break
    out, err = proc.communicate(timeout=30)
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err), msg, t_recv


def test_stream_with_hands_sends_the_motion_and_starts_the_tool_at_the_send(controller, pick):
    res, msg, t_recv = _stream(controller, pick["motion"], "--hands", str(pick["sched"]), "--hand-out", str(pick["out"]),
                               "--hand-tool", str(pick["tool"]))
    assert res.returncode == 0, res.stderr
    assert msg == _load_robot("stream_motion").pose_message(str(pick["motion"]))[0]          # the whole motion, as without --hands
    calls = [json.loads(line) for line in pick["calls"].read_text().splitlines()]
    assert len(calls) == 1
    argv = calls[0]["argv"]
    t0 = float(argv[argv.index("--t0") + 1])
    assert argv == ["track", "--track", str(pick["sched"]), "--start-on", "epoch", "--t0", f"{t0:.6f}", "--yes",
                    "--log", str(pick["out"] / "hand_log.jsonl"), "--result", str(pick["out"] / "hand_result.json")]
    assert abs(t0 - t_recv) < 0.05                       # time zero = the moment the motion went out
    assert 0.0 <= calls[0]["started"] - t0 < 1.0         # the tool starts after the send, not before
    assert json.loads((pick["out"] / "hand_result.json").read_text())["t0"] == pytest.approx(t0)
    assert json.loads((pick["out"] / "motion_sent.json").read_text()) == {"t_sent": pytest.approx(t0), "frames": 100, "duration_s": 2.0}
    lines = res.stdout.splitlines()
    assert lines[1] == f"hands: 2 timed action(s) from {pick['sched']}; set before the motion: right open"
    assert lines[2:4] == ["  t=  0.30 s  right grasp", "  t=  1.20 s  right release"]
    assert lines.index("  t=  1.20 s  right release") < next(i for i, s in enumerate(lines) if s.startswith("sent ("))


def _typed_grasps(tools: Path, *types: str) -> None:
    """What typed grasps need next to the hand tool: the grasp library with these one-hand types, and hand_skill.py."""
    (tools / "hand_grasps.json").write_text(json.dumps({"grasps": {k: {"stages": [{"name": "close"}]} for k in types}}))
    (tools / "hand_skill.py").write_text("")


def test_stream_passes_config_and_offset_and_drops_an_old_result(controller, pick):
    cfg = pick["tool"].parent / "gripper.json"
    cfg.write_text("{}")
    _typed_grasps(pick["tool"].parent, "pinch")                       # next to the tool: typed grasps can run
    typed = [{**SCHEDULE["actions"][0], "grasp": "pinch"}, SCHEDULE["actions"][1]]
    pick["sched"].write_text(json.dumps({**SCHEDULE, "actions": typed}))
    (pick["out"] / "hand_result.json").write_text('{"old": true}')
    res, msg, t_recv = _stream(controller, pick["motion"], "--hands", str(pick["sched"]), "--hand-tool", str(pick["tool"]),
                               "--hand-config", str(cfg), "--hand-t0-offset", "0.25", env={"STUB_RC": "0"})
    assert res.returncode == 0 and msg is not None
    argv = json.loads(pick["calls"].read_text())["argv"]
    assert argv[:5] == ["track", "--config", str(cfg), "--grasps", str(pick["tool"].parent / "hand_grasps.json")]
    assert "  t=  0.30 s  right grasp (pinch)" in res.stdout.splitlines()
    assert abs(float(argv[argv.index("--t0") + 1]) - 0.25 - t_recv) < 0.05
    assert argv[argv.index("--result") + 1] == str(pick["out"] / "hand_result.json")   # default --hand-out: next to the schedule
    assert "old" not in json.loads((pick["out"] / "hand_result.json").read_text())


def test_stream_refuses_when_the_hand_tool_is_missing(controller, pick):
    res, msg, _ = _stream(controller, pick["motion"], "--hands", str(pick["sched"]), "--hand-tool", str(pick["tool"].parent / "none.py"))
    assert res.returncode == 3 and msg is None           # nothing was sent
    assert "NOT SENT" in res.stderr and "hand tool" in res.stderr and "sent (" not in res.stdout
    assert not pick["calls"].exists()


@pytest.mark.parametrize("change, why", [({"frames": 1500}, "is for 1500 frames, the motion has 100"),
                                         ({"actions": [{"t_s": 9.0, "hand": "right", "action": "grasp"}]}, "after the end of the motion"),
                                         ({"actions": [{"t_s": 0.5, "hand": "right", "action": "squeeze"}]}, "bad action"),
                                         ({"version": 2}, "version 2")])
def test_stream_refuses_a_schedule_that_does_not_fit(controller, pick, change, why):
    pick["sched"].write_text(json.dumps({**SCHEDULE, **change}))
    res, msg, _ = _stream(controller, pick["motion"], "--hands", str(pick["sched"]), "--hand-tool", str(pick["tool"]))
    assert res.returncode == 3 and msg is None and why in res.stderr
    assert not pick["calls"].exists()


@pytest.mark.parametrize("types, skill, why", [(None, True, "hand_grasps.json cannot be read"),
                                               (["power"], True, "hand_grasps.json: no grasp type pinch (it has power)"),
                                               (["pinch"], False, "typed grasps need hand_skill.py")])
def test_stream_refuses_a_typed_grasp_the_robot_cannot_run(controller, pick, types, skill, why):
    """Without the library the hand tool would run its fixed close instead of the planned type: nothing is sent."""
    if types is not None:
        _typed_grasps(pick["tool"].parent, *types)
    if not skill:
        (pick["tool"].parent / "hand_skill.py").unlink()
    pick["sched"].write_text(json.dumps({**SCHEDULE, "actions": [{**SCHEDULE["actions"][0], "grasp": "pinch"}]}))
    res, msg, _ = _stream(controller, pick["motion"], "--hands", str(pick["sched"]), "--hand-tool", str(pick["tool"]))
    assert res.returncode == 3 and msg is None and why in res.stderr and "NOT SENT" in res.stderr
    assert not pick["calls"].exists()


def test_stream_takes_a_two_hand_grasp_only_for_both_hands_at_the_same_time(controller, pick):
    """The hand tool runs a type without closing stages (the clamp) as one grasp on two hands, and refuses it otherwise."""
    (pick["tool"].parent / "hand_grasps.json").write_text(json.dumps({"grasps": {"clamp": {"stages": []}}}))
    (pick["tool"].parent / "hand_skill.py").write_text("")
    for actions, why in ((CLAMP["actions"][1:2], "is scheduled for 1 hand(s)"),
                         ([CLAMP["actions"][0], {**CLAMP["actions"][1], "t_s": 0.4}], "it needs both hands at the same time")):
        pick["sched"].write_text(json.dumps({**CLAMP, "actions": actions}))
        res, msg, _ = _stream(controller, pick["motion"], "--hands", str(pick["sched"]), "--hand-tool", str(pick["tool"]))
        assert res.returncode == 3 and msg is None and "the two-hand grasp type clamp at" in res.stderr and why in res.stderr
    pick["sched"].write_text(json.dumps(CLAMP))                             # "arm": "both", both hands opened before
    res, msg, _ = _stream(controller, pick["motion"], "--hands", str(pick["sched"]), "--hand-tool", str(pick["tool"]))
    assert res.returncode == 0 and msg is not None and len(pick["calls"].read_text().splitlines()) == 1
    assert "set before the motion: left open, right open" in res.stdout and "  t=  0.30 s  left grasp (clamp)" in res.stdout
    res = subprocess.run([sys.executable, str(REAL / "robot/hand_run.py"), "before", str(pick["sched"])], capture_output=True, text=True)
    assert res.stdout == "left:open\nright:open\n"


def test_stream_prints_what_the_hand_tool_reports(controller, pick, monkeypatch):
    lines = _load_robot("hand_run").result_lines(_clamp_result())
    assert lines == ["left pre-shaped for clamp at the start: reached, idle-force check passed",
                     "right pre-shaped for clamp at the start: reached, idle-force check passed",
                     "t=  0.30 s  left grasp (clamp) together with right: HELD, 0.01 s late; idle-force check skipped",
                     "t=  0.30 s  right grasp (clamp) together with left: HELD, 0.01 s late; idle-force check skipped",
                     "t=  1.20 s  left release, 0.02 s late", "t=  1.20 s  right release, 0.02 s late"]
    lost = _load_robot("hand_run").result_lines({"events": [{"event": "grasp", "t_s": 0.3, "hand": "right", "held": False,
                                                             "refused": "idle force index 300 > 100", "late_s": 0.0}],
                                                 "stopped_early": True, "error": "right: no reply", "held_at": {"right": [1] * 6}})
    assert lost == ["t=  0.30 s  right grasp (fixed): REFUSED: idle force index 300 > 100, 0.00 s late",
                    "the tool stopped before every action had fired", "error: right: no reply",
                    "every joint was commanded to its measured angle: {'right': [1, 1, 1, 1, 1, 1]}"]
    pick["tool"].write_text(STUB_TOOL.replace('"events": []', '"events": [{"event": "grasp", "t_s": 0.3, "hand": "right", '
                                                              '"late_s": 0.02, "held": True}]'))
    res, _, _ = _stream(controller, pick["motion"], "--hands", str(pick["sched"]), "--hand-tool", str(pick["tool"]))
    out = res.stdout.splitlines()
    k = out.index(f"hands: the hand tool exited 0; its result {pick['out'] / 'hand_result.json'} says:")
    assert out[k + 1] == "  t=  0.30 s  right grasp (fixed): HELD, 0.02 s late"


def test_stream_says_the_motion_was_sent_when_the_hand_tool_fails(controller, pick):
    res, msg, _ = _stream(controller, pick["motion"], "--hands", str(pick["sched"]), "--hand-tool", str(pick["tool"]),
                          env={"STUB_RC": "1"})
    assert res.returncode == 4 and msg is not None
    assert "HAND TOOL FAILED: exited with code 1" in res.stderr and "THE MOTION WAS ALREADY SENT" in res.stderr


def test_stream_schedule_without_actions_starts_no_tool(controller, pick):
    pick["sched"].write_text(json.dumps({**SCHEDULE, "actions": []}))
    res, msg, _ = _stream(controller, pick["motion"], "--hands", str(pick["sched"]), "--hand-tool", str(pick["tool"].parent / "none.py"))
    assert res.returncode == 0 and msg is not None and not pick["calls"].exists()


def test_stream_without_hands_is_unchanged(controller, pick):
    res, msg, _ = _stream(controller, pick["motion"])
    assert res.returncode == 0 and res.stderr == ""
    assert msg == _load_robot("stream_motion").pose_message(str(pick["motion"]))[0]
    assert res.stdout.splitlines() == [
        f"stream_motion: pick_stand, 100 frames (2.0 s at 50 Hz) -> tcp://127.0.0.1:{controller.port} topic 'pose'",
        f"sent ({len(msg) // 1000} KB); the controller plays it now (if ZMQ streaming mode is on: Enter)"]
    assert not pick["calls"].exists() and not (pick["out"] / "hand_result.json").exists()


def test_hand_run_before_lists_the_states(pick):
    cmd = [sys.executable, str(REAL / "robot/hand_run.py"), "before", str(pick["sched"])]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert (res.returncode, res.stdout) == (0, "right:open\n")
    pick["sched"].write_text(json.dumps({**SCHEDULE, "before": [{"hand": "right", "action": "grasp"}]}))
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 1 and "bad before state" in res.stderr and res.stdout == ""


# ---------------------------------------------------------------- g1_task.sh with fake ssh / scp

FAKE_SSH = """#!/usr/bin/env bash
# fake ssh: log the remote command, then run it here (the "robot" is a temporary folder) with the robot shims on PATH
while [ $# -gt 0 ]; do case "$1" in -o) shift 2 ;; -*) shift ;; *) break ;; esac; done
shift
echo "ssh $*" >> "$FAKE_LOG"
if [ -n "${FAKE_SSH_FAIL:-}" ]; then case "$*" in *"$FAKE_SSH_FAIL"*) exit 255 ;; esac; fi
PATH="$FAKE_ROBOT_BIN:$PATH" exec bash -c "$*"
"""
FAKE_SCP = """#!/usr/bin/env bash
# fake scp: log the arguments, then copy locally (user@host: prefixes dropped, remote globs expanded here)
args=()
while [ $# -gt 0 ]; do case "$1" in -o) shift 2 ;; -*) shift ;; *) args+=("$1"); shift ;; esac; done
echo "scp ${args[*]}" >> "$FAKE_LOG"
n=${#args[@]}; dst="${args[$((n - 1))]}"; srcs=()
for a in "${args[@]:0:$((n - 1))}"; do for f in ${a#*@*:}; do srcs+=("$f"); done; done
exec cp "${srcs[@]}" "${dst#*@*:}"
"""
ROBOT_PYTHON3 = """#!/usr/bin/env bash
# robot python3: hand_run.py really runs (it starts the robot's hand_skill.py, a stub here); the other tools do not
case "$(basename "${1:-}")" in
  hand_run.py) exec "$REAL_PY" "$@" ;;
  gripper.py) exit "${FAKE_GRIPPER_RC:-0}" ;;
esac
exit 0
"""
SIM_GATE_EVAL_STUB = 'print("REAL RUN PASS (stub)")\n'
STUB_SKILL = """import json, os, sys, time
a = sys.argv[1:]
with open(__file__ + ".calls", "a") as f:
    f.write(json.dumps({"argv": a, "started": time.time()}) + "\\n")
verdict = os.environ.get("STUB_VERDICT") or {"grasp": "HELD", "release": "OPEN"}[a[0]]
ok = verdict in ("HELD", "OPEN")
hands = ["left", "right"] if a[a.index("--hand") + 1] == "both" else [a[a.index("--hand") + 1]]
with open(a[a.index("--result") + 1], "w") as f:
    json.dump({"format": "hand_result/1", "cmd": a[0], "ok": ok, "error": None,
               "hands": {h: {"verdict": verdict, "reason": None if ok else "no contact"} for h in hands}}, f)
sys.exit(0 if ok else 1)
"""
CLOSE = {"step": "step0", "file": "step0/hand.json", "when": "now", "skill_id": "close_hand",
         "command": "grasp --type power --hand right", "hands": ["right"], "grasp_type": "power"}
OPEN = {"step": "step1", "file": "step1/hand.json", "when": "now", "skill_id": "open_hand",
        "command": "release --hand right", "hands": ["right"], "grasp_type": None}


class Box:
    """A copy of scripts/real in a temporary tree (its own hosts.env), a temporary "robot", and the fake commands."""

    def __init__(self, tmp: Path, script: str | None = None):
        self.tree, self.robot_dir, self.deploy = tmp / "tree", tmp / "robot/ah", tmp / "robot/deploy"
        self.tools, self.log = self.robot_dir / "ah_tools", tmp / "commands.log"
        real = self.tree / "scripts/real"
        real.mkdir(parents=True)
        (real / "g1_task.sh").write_text(script or (REAL / "g1_task.sh").read_text())
        shutil.copy(REAL / "g1_hands.sh", real)
        shutil.copytree(REAL / "robot", real / "robot")
        shutil.copytree(REAL / "deploy_patches", real / "deploy_patches")
        (real / "sim_gate_eval.py").write_text(SIM_GATE_EVAL_STUB)
        (real / "plan_task.py").write_text('print("plan_task (stub)")\n')
        (self.tree / "src").symlink_to(REPO / "src")
        cfg = yaml.safe_load((REPO / "configs/real/g1_real.yaml").read_text())
        cfg["gripper"]["enabled"] = True       # hands mounted: a press closes the pressing hand first
        cfg.setdefault("sim_gate", {})["enabled"] = True
        (self.tree / "configs/real").mkdir(parents=True)
        (self.tree / "configs/real/g1_real.yaml").write_text(yaml.safe_dump(cfg))
        shutil.copy(REPO / "configs/real/hand_grasps.yaml", self.tree / "configs/real")
        (self.tree / "configs/real/hosts.env").write_text(
            f"AH_ROBOT=tester@robot.invalid\nAH_ROBOT_DIR={self.robot_dir}\nAH_ROBOT_DEPLOY_DIR={self.deploy}\n"
            f"AH_SERVER=local\nAH_PY={sys.executable}\n")
        fake, shims = tmp / "fakebin", tmp / "robotbin"
        for folder, files in ((fake, {"ssh": FAKE_SSH, "scp": FAKE_SCP}), (shims, {"python3": ROBOT_PYTHON3, "pgrep": "#!/bin/sh\nexit 0\n"})):
            folder.mkdir()
            for name, text in files.items():
                (folder / name).write_text(text)
                (folder / name).chmod(0o755)
        self.tools.mkdir(parents=True)
        self.deploy.mkdir(parents=True)
        shutil.copy(REAL / "robot/hand_run.py", self.tools)       # as setup leaves them; hand_skill.py is the stub
        (self.tools / "hand_skill.py").write_text(STUB_SKILL)
        self.skill_calls = Path(str(self.tools / "hand_skill.py") + ".calls")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("AH_")}
        self.env.update(PATH=f"{fake}{os.pathsep}{os.environ['PATH']}", FAKE_LOG=str(self.log), FAKE_ROBOT_BIN=str(shims),
                        REAL_PY=sys.executable, AH_ROOT=str(self.tree))

    def hand_dir(self, run: str) -> Path:
        return self.robot_dir / "logs/ah_hand" / run

    def plan(self, run: str, motion: str | None, schedule: dict | None, hand_steps: list | None = None,
             step: str = "step0", frames: int = 100) -> Path:
        """A planned, gate-passed run on the planning machine (motion None: a hand-only plan); returns the folder of
        its motion step, or the run folder."""
        run_dir = self.tree / "runs/real" / run
        summary = {"ready": True, "press_step": None, "reference_dir": None, "instruction": "x"}
        if hand_steps is not None:
            summary["hand_steps"] = hand_steps
        if motion is None:
            run_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text(json.dumps(summary))
            return run_dir
        _reference(run_dir / step / "reference" / motion, frames)
        (run_dir / step / "sim_gate").mkdir()
        (run_dir / step / "sim_gate/gate.json").write_text(json.dumps({"passed": True, "failures": []}))
        (run_dir / "summary.json").write_text(json.dumps({**summary, "press_step": step, "reference_dir": f"{step}/reference"}))
        if schedule is not None:
            (run_dir / step / "hand_schedule.json").write_text(json.dumps(schedule))
        return run_dir / step

    def pushed(self, run: str, motion: str, schedule: dict | None) -> Path:
        """The robot as push leaves it (written directly, without running push); returns the motion folder."""
        if schedule is not None:
            self.hand_dir(run).mkdir(parents=True)
            (self.hand_dir(run) / "hand_schedule.json").write_text(json.dumps(schedule))
        return _reference(self.deploy / "reference" / f"ah_{run}" / motion)

    def run(self, *args: str, typed: str = "", **env: str) -> subprocess.CompletedProcess:
        """Run g1_task.sh; ``typed`` is what the operator types (stdin)."""
        self.log.write_text("")
        return subprocess.run(["bash", str(self.tree / "scripts/real/g1_task.sh"), *args], env={**self.env, **env},
                              capture_output=True, text=True, timeout=120, input=typed)

    def skill_argvs(self) -> list[list[str]]:
        """Arguments of every hand_skill.py call on the robot, in order."""
        return [json.loads(line)["argv"] for line in self.skill_calls.read_text().splitlines()] if self.skill_calls.exists() else []

    def probe(self, run: str) -> str:
        """The read-only look at the run's hand folder that every push / stream / run starts with."""
        return f"cd {self.hand_dir(run)} 2>/dev/null && ls hand_schedule.json hand_steps.json hand_only 2>/dev/null; echo checked"

    def refresh(self) -> list[str]:
        """The two writes that refresh the grasp library and the hand addresses on the robot."""
        return [f"cat > {self.tools}/{f}.new && mv {self.tools}/{f}.new {self.tools}/{f}" for f in ("hand_grasps.json", "gripper.json")]

    def commands(self, kind: str = "") -> list[str]:
        """Logged commands, optionally only those starting with ``kind`` ('ssh' or 'scp'), prefix removed."""
        lines = self.log.read_text().splitlines()
        return [line[len(kind) + 1:] for line in lines if line.startswith(kind + " ")] if kind else lines


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path)


def test_setup_installs_the_hand_tools(box):
    (box.tree / "runs/motiongen/bank/dc_real_v1").mkdir(parents=True)
    (box.tree / "runs/motiongen/bank/dc_real_v1/index.json").write_text("{}")
    res = box.run("setup")
    assert res.returncode == 0, res.stderr
    for name in ("inspire_hand.py", "hand_run.py", "hand_skill.py", "stream_motion.py"):
        assert (box.tools / name).read_bytes() == (REAL / "robot" / name).read_bytes()


def test_push_copies_the_schedule_next_to_the_run_and_says_what_the_hands_do(box):
    step = box.plan("r1", "pick_stand", SCHEDULE)
    res = box.run("push", "r1")
    assert res.returncode == 0, res.stderr + res.stdout
    hd = box.hand_dir("r1")
    assert json.loads((hd / "hand_schedule.json").read_text()) == SCHEDULE
    assert f"scp {step}/hand_schedule.json tester@robot.invalid:{hd}/hand_schedule.json" in box.commands()
    assert os.listdir(box.deploy / "reference/ah_r1") == ["pick_stand"]      # nothing but the motion folder in there
    assert sorted(os.listdir(box.deploy / "reference/ah_r1/pick_stand")) == ["body_quat.csv", "joint_pos.csv", "joint_vel.csv"]
    ready, hands = res.stdout.split("HANDS:")
    assert f"READY on the robot: {box.deploy}/reference/ah_r1/pick_stand" in ready
    for text in ("before the motion: right open", "0.30 s (frame 15): right grasp", "1.20 s (frame 60): right release",
                 "NOT VERIFIED on the robot", "before pressing T",
                 f"python3 {box.tools}/inspire_hand.py track --config {box.tools}/gripper.json --track {hd}/hand_schedule.json "
                 f"--start-on '{box.robot_dir}/logs/real_*/motion_playing.csv' --yes --log {hd}/hand_log.jsonl --result {hd}/hand_result.json"):
        assert text in hands, text


def test_push_of_a_press_is_as_before_and_drops_a_stale_schedule(box):
    box.plan("r2", "press_stand", None)
    res = box.run("push", "r2")
    assert res.returncode == 0, res.stderr
    assert "HANDS" not in res.stdout and not (box.robot_dir / "logs/ah_hand").exists()
    dst = box.deploy / "reference/ah_r2"
    assert box.commands("ssh") == [box.probe("r2"),                                  # the one added (read-only)
                                   f"mkdir -p {dst}/press_stand", f"test -f {dst}/press_stand/joint_pos.csv"]
    box.hand_dir("r2").mkdir(parents=True)
    (box.hand_dir("r2") / "hand_schedule.json").write_text(json.dumps(SCHEDULE))   # the run name was a pick earlier
    assert box.run("push", "r2").returncode == 0
    assert not (box.hand_dir("r2") / "hand_schedule.json").exists()


def test_stream_of_a_pick_sets_the_hand_then_streams_with_hands(box):
    motion, hd = box.pushed("r1", "pick_stand", SCHEDULE), box.hand_dir("r1")
    res = box.run("stream", "r1")
    assert res.returncode == 0, res.stderr + res.stdout
    ssh = box.commands("ssh")
    assert ssh[3:5] == box.refresh()                                   # grasp library and hand addresses, before anything moves
    assert json.loads((box.tools / "hand_grasps.json").read_text())["format"] == "hand_grasps/1"
    assert ssh[-2] == f"test -s {box.tools}/gripper.json && C=--config\\ {box.tools}/gripper.json; python3 {box.tools}/gripper.py open  --hand right $C"
    assert ssh[-1] == f"python3 {box.tools}/stream_motion.py {motion} --port 5556 --hands {hd}/hand_schedule.json --hand-out {hd}"
    assert not any("gripper.py close" in c for c in ssh)
    assert "right hand open before the motion" in res.stdout


def test_run_of_a_pick_streams_with_manager_and_hands(box):
    motion, hd = box.pushed("r1", "pick_stand", SCHEDULE), box.hand_dir("r1")
    res = box.run("run", "r1")
    assert res.returncode == 0, res.stderr + res.stdout
    assert box.commands("ssh")[-1] == (f"python3 {box.tools}/stream_motion.py {motion} --port 5556 --manager "
                                       f"--hands {hd}/hand_schedule.json --hand-out {hd}")


def test_pick_does_not_stream_when_the_hand_state_cannot_be_set(box):
    box.pushed("r1", "pick_stand", SCHEDULE)
    res = box.run("stream", "r1", FAKE_GRIPPER_RC="1")
    assert res.returncode != 0 and "could not open the right hand: not streaming" in res.stdout
    assert not any("stream_motion.py" in c for c in box.commands())


def test_nothing_streams_when_the_robot_does_not_answer_the_schedule_check(box):
    box.pushed("r1", "pick_stand", SCHEDULE)
    res = box.run("stream", "r1", FAKE_SSH_FAIL="ls hand_schedule.json")
    assert res.returncode != 0 and "a plan must not run without its hand part" in res.stderr
    assert not any("stream_motion.py" in c or "gripper.py" in c for c in box.commands())


@pytest.mark.parametrize("cmd, tail", [("stream", ""), ("run", " --manager")])
def test_press_without_a_schedule_issues_the_commands_it_did_before(box, cmd, tail):
    motion = box.pushed("r2", "press_stand", None)
    res = box.run(cmd, "r2")
    assert res.returncode == 0, res.stderr + res.stdout
    probe = box.probe("r2")                                                                 # added: read-only
    ssh = box.commands("ssh")
    assert ssh.count(probe) == 1 and not box.skill_argvs()
    before = {"stream": [f"ls {motion.parent} 2>/dev/null | head -1", "pgrep -x g1_deploy_onnx_ >/dev/null"],
              "run": ["pgrep -x g1_deploy_onnx_ >/dev/null", f"ls {motion.parent} 2>/dev/null | head -1",
                      f"ls {box.robot_dir}/logs/ah_walk/r2/*.json 2>/dev/null"]}[cmd]
    assert [c for c in ssh if c != probe] == before + [                 # recorded from the script before this change
        f"cat > {box.tools}/gripper.json.new && mv {box.tools}/gripper.json.new {box.tools}/gripper.json",
        f"test -s {box.tools}/gripper.json && C=--config\\ {box.tools}/gripper.json; python3 {box.tools}/gripper.py close  --hand right $C",
        f"python3 {box.tools}/stream_motion.py {motion} --port 5556{tail}"]
    assert box.commands("scp") == [] and "closing the right hand for the press" in res.stdout


def _robot_run_logs(box: Box, run: str, result: dict | None) -> None:
    logs = box.robot_dir / "logs/real_20261208_101500"
    logs.mkdir(parents=True)
    (logs / "motion_playing.csv").write_text("index,time_ms\n")
    (box.hand_dir(run) / "hand_log.jsonl").write_text("{}\n")
    if result is not None:
        (box.hand_dir(run) / "hand_result.json").write_text(json.dumps(result))


@pytest.mark.parametrize("result, code, line", [(GOOD, 0, "HAND REVIEW PASS: 2/2 actions fired"),
                                                (_with(1, held=False), 1, "right grasp at 0.30 s did not hold"),
                                                (None, 1, "no hand result: hand_result.json was not found")])
def test_review_of_a_pick_fetches_and_checks_the_hands(box, result, code, line):
    step = box.plan("r1", "pick_stand", SCHEDULE)
    box.pushed("r1", "pick_stand", SCHEDULE)
    _robot_run_logs(box, "r1", result)
    res = box.run("review", "r1")
    assert res.returncode == code, res.stderr + res.stdout
    assert "REAL RUN PASS (stub)" in res.stdout and line in res.stdout
    assert (step / "robot_logs/motion_playing.csv").exists() and (step / "robot_logs/hand/hand_log.jsonl").exists()
    assert (step / "robot_logs/hand/hand_result.json").exists() == (result is not None)
    assert json.loads((step / "hand_review.json").read_text())["passed"] is (code == 0)


def test_review_of_a_press_does_not_look_at_hands(box):
    step = box.plan("r2", "press_stand", None)
    logs = box.robot_dir / "logs/real_20261208_101500"
    logs.mkdir(parents=True)
    (logs / "motion_playing.csv").write_text("index,time_ms\n")
    res = box.run("review", "r2")
    assert res.returncode == 0, res.stderr + res.stdout
    assert "hand" not in res.stdout.lower() and not (step / "hand_review.json").exists()
    assert box.commands() == [f"ssh ls -1dt {box.robot_dir}/logs/real_* 2>/dev/null | head -1",
                              f"scp tester@robot.invalid:{logs}/*.csv {step}/robot_logs/"]


# ---------------------------------------------------------------- hand steps: close_hand / open_hand

def test_hand_steps_of_a_summary_and_their_review():
    plan = hsteps.plan_hands({"ready": True, "press_step": "step1", "hand_steps": [
        {**OPEN, "step": "step0"}, {"step": "step1", "when": "at_contact", "skill_id": "close_hand"},
        {**CLOSE, "step": "step2", "command": "python3 ah_tools/hand_skill.py grasp --type power --hand right --grasps g.json --config c.json --result r.json --yes"}]})
    assert plan["motion_step"] == "step1" and plan["problems"] == []
    assert [(x["step"], x["action"], x["after_motion"], x["args"]) for x in plan["steps"]] == [
        ("step0", "release", False, ["release", "--hand", "right"]),
        ("step2", "grasp", True, ["grasp", "--type", "power", "--hand", "right"])]
    assert hsteps.describe_steps(plan) == ["before the motion: step0 open_hand: release --hand right",
                                           "after the motion: step2 close_hand: grasp --type power --hand right"]
    good = {"step0": {"ok": True, "error": None, "hands": {"right": {"verdict": "OPEN"}}},
            "step2": {"ok": True, "error": None, "hands": {"right": {"verdict": "HELD"}}}}
    r = hsteps.review_steps(plan, good)
    assert r["passed"] and (r["planned"], r["ran"]) == (2, 2)
    assert hsteps.summary_line(r) == "HAND STEPS PASS: 2/2 ran; step0 open_hand: right OPEN; step2 close_hand (power): right HELD"
    not_held = {**good, "step2": {"ok": False, "error": None, "hands": {"right": {"verdict": "NOT_HELD", "reason": "no contact"}}}}
    assert hsteps.review_steps(plan, not_held)["problems"] == ["step2 close_hand: right hand ended NOT_HELD, not HELD (no contact)"]
    refused = {**good, "step2": {"ok": False, "hands": {}, "error": {"code": "HAND_ERROR", "message": "no reply"}}}
    assert hsteps.review_steps(plan, refused)["problems"] == ["step2 close_hand: HAND_ERROR: no reply"]
    r = hsteps.review_steps(plan, {"step0": good["step0"]})
    assert not r["passed"] and r["ran"] == 1 and "step2 close_hand: no result" in r["problems"][0]


def test_hand_steps_that_cannot_run_are_refused_at_export():
    bad = {"ready": True, "press_step": None, "hand_steps": [{**CLOSE, "command": "calibrate --hand right"}, {**OPEN, "step": "../x"}]}
    assert hsteps.plan_hands(bad)["motion_step"] is None and len(hsteps.plan_hands(bad)["problems"]) == 2
    with pytest.raises(ValueError, match="not a hand_skill.py grasp or release"):
        hsteps.robot_steps(bad)
    with pytest.raises(ValueError, match="plan not ready"):
        hsteps.robot_steps({"ready": False, "hand_steps": [CLOSE]})
    assert hsteps.plan_hands({"ready": True, "press_step": None})["motion_step"] == "step0"     # no hand steps: as before


def _steps_file(folder: Path, steps: list[dict], motion: str | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    summary = {"ready": True, "press_step": motion, "hand_steps": steps}
    (folder / "hand_steps.json").write_text(json.dumps(hsteps.robot_steps(summary)))
    return folder / "hand_steps.json"


def _hand_run(tools: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(tools / "hand_run.py"), "steps", *args], capture_output=True, text=True,
                          env={**os.environ, **env}, timeout=120)


def test_hand_run_steps_runs_in_order_and_stops_at_the_first_failure(box, tmp_path):
    out, calls = tmp_path / "out", box.skill_argvs
    f = _steps_file(out, [CLOSE, OPEN])
    assert _hand_run(box.tools, str(f), "--list").stdout.splitlines() == ["step0 close_hand: grasp --type power --hand right",
                                                                         "step1 open_hand: release --hand right"]
    res = _hand_run(box.tools, str(f), "--out", str(out), "--yes")
    assert res.returncode == 3 and "hand_grasps.json is missing" in res.stderr and not calls()     # no library: nothing runs
    (box.tools / "hand_grasps.json").write_text("{}")
    (out / "step1_result.json").write_text('{"old": true}')
    res = _hand_run(box.tools, str(f), "--out", str(out), "--yes", STUB_VERDICT="NOT_HELD")
    assert res.returncode == 1 and "step0 did not succeed (exit 1)" in res.stderr and "NOT RUN: step1" in res.stderr
    assert [a[0] for a in calls()] == ["grasp"] and not (out / "step1_result.json").exists()        # the old result is gone
    res = _hand_run(box.tools, str(f), "--out", str(out))
    assert res.returncode == 0 and "hand steps: 2/2 done" in res.stdout
    assert calls()[-2:] == [["grasp", "--type", "power", "--hand", "right", "--grasps", str(box.tools / "hand_grasps.json"),
                             "--config", str(box.tools / "gripper.json"), "--result", str(out / "step0_result.json")],
                            ["release", "--hand", "right", "--grasps", str(box.tools / "hand_grasps.json"),
                             "--config", str(box.tools / "gripper.json"), "--result", str(out / "step1_result.json")]]
    (out / "bad.json").write_text(json.dumps({"version": 1, "steps": [{"step": "s", "args": ["calibrate"]}]}))
    assert _hand_run(box.tools, str(out / "bad.json"), "--yes").returncode == 3 and len(calls()) == 3


def test_hand_run_steps_waits_for_the_motion_before_the_steps_after_it(box, tmp_path):
    (box.tools / "hand_grasps.json").write_text("{}")
    f = _steps_file(tmp_path / "out", [{**OPEN, "step": "step0"}, {**CLOSE, "step": "step2"}], motion="step1")
    motion = _reference(tmp_path / "ref/reach", n=40)                       # 0.8 s at 50 Hz
    assert _hand_run(box.tools, str(f), "--phase", "before", "--yes").returncode == 0
    assert [a[:1] for a in box.skill_argvs()] == [["release"]]
    t = time.time()
    res = _hand_run(box.tools, str(f), "--phase", "after", "--motion", str(motion), "--margin-s", "0.2", "--yes")
    started = json.loads(box.skill_calls.read_text().splitlines()[-1])["started"]
    assert res.returncode == 0, res.stderr
    assert "waiting 1.0 s for the motion to finish (reach, 0.8 s + 0.2 s; no send time: counted from now)" in res.stdout
    assert started - t >= 1.0 and [a[0] for a in box.skill_argvs()] == ["release", "grasp"]
    res = _hand_run(box.tools, str(f), "--phase", "after", "--motion", str(tmp_path / "none"), "--yes")
    assert res.returncode == 3 and len(box.skill_argvs()) == 2             # no motion length: no step


def test_a_step_after_the_motion_counts_its_wait_from_the_send_time(box, tmp_path):
    """With the send time of this motion the step starts at its end plus the margin, however long the stream command
    took to return; a send time that is missing, of another motion or in the future never shortens the wait."""
    wait = _load_robot("hand_run").after_motion_wait
    motion, sent = _reference(tmp_path / "ref/pick_stand", n=1352), tmp_path / "motion_sent.json"      # 27.04 s
    assert _load_robot("hand_run").AFTER_MARGIN_S == 1.0
    assert wait(str(motion), None, now=1000.0) == (28.04, "no send time: counted from now")
    sent.write_text(json.dumps({"t_sent": 989.6, "frames": 1352, "duration_s": 27.04}))
    seconds, how = wait(str(motion), str(sent), now=1000.0)
    assert (round(seconds, 2), how) == (17.64, "sent 10.4 s ago")           # 27.04 + 1.0 - 10.4
    assert wait(str(motion), str(sent), margin_s=0.5, now=1100.0) == (0.0, "sent 110.4 s ago")
    for bad in ({"t_sent": 989.6, "frames": 1420}, {"t_sent": 1001.0, "frames": 1352}, {"frames": 1352}, []):
        sent.write_text(json.dumps(bad))
        seconds, how = wait(str(motion), str(sent), now=1000.0)
        assert seconds == 28.04 and how.endswith("counted from now"), bad
    assert wait(str(motion), str(tmp_path / "none.json"), now=1000.0)[0] == 28.04

    (box.tools / "hand_grasps.json").write_text("{}")
    f = _steps_file(tmp_path / "out", [{**OPEN, "step": "step1"}], motion="step0")
    short = _reference(tmp_path / "ref/reach", n=40)                        # 0.8 s; sent 0.5 s ago
    sent.write_text(json.dumps({"t_sent": time.time() - 0.5, "frames": 40, "duration_s": 0.8}))
    t = time.time()
    res = _hand_run(box.tools, str(f), "--phase", "after", "--motion", str(short), "--sent", str(sent), "--margin-s", "0.3", "--yes")
    started = json.loads(box.skill_calls.read_text().splitlines()[-1])["started"]
    said = re.search(r"waiting ([0-9.]+) s for the motion to finish \(reach, 0\.8 s \+ 0\.3 s; sent ([0-9.]+) s ago\)", res.stdout)
    assert res.returncode == 0 and said, res.stdout + res.stderr
    assert float(said[1]) + float(said[2]) == pytest.approx(1.1, abs=0.11) and float(said[2]) >= 0.5   # 0.8 + 0.3 from the send
    assert started - t >= float(said[1]) and started - t < 1.1 + 1.0


def test_hand_run_steps_with_the_real_skill_on_the_fake_hand(tmp_path):
    """Nothing stubbed on the robot side: hand_run.py -> hand_skill.py -> inspire_hand.py -> the fake hand (TCP)."""
    sim, tools = _load_robot("inspire_hand_sim"), tmp_path / "ah_tools"
    tools.mkdir()
    for name in ("hand_run.py", "hand_skill.py", "inspire_hand.py"):
        shutil.copy(REAL / "robot" / name, tools)
    write_robot_json(tools / "hand_grasps.json")
    port, stop = sim.serve_tcp(sim.FakeHand(block={0: 420, 1: 400, 2: 380, 3: 410, 4: 500}))    # an object in the hand
    (tools / "gripper.json").write_text(json.dumps({"hands": {"right": {"ip": "127.0.0.1", "port": port, "unit": 1}}}))
    f = _steps_file(tmp_path / "run", [CLOSE, OPEN])
    res = _hand_run(tools, str(f), "--yes")
    stop()
    assert res.returncode == 0, res.stdout + res.stderr
    assert "GRASP HELD right (power)" in res.stdout and "RELEASE OPEN right" in res.stdout
    (tmp_path / "run/summary.json").write_text(json.dumps({"ready": True, "press_step": None, "hand_steps": [CLOSE, OPEN]}))
    r = hsteps.review_files(tmp_path / "run", tmp_path / "run")
    assert r["passed"] and [x["verdicts"] for x in r["steps"]] == [{"right": "HELD"}, {"right": "OPEN"}]


def test_hand_command_refreshes_the_files_asks_and_runs_the_skill(box):
    res = box.run("hand", "grasp", "--type", "pinch", "--hand", "right", typed="yes\n")
    assert res.returncode == 0, res.stderr + res.stdout
    assert box.commands("ssh") == box.refresh() + [
        f"python3 {box.tools}/hand_skill.py grasp --type pinch --hand right --grasps {box.tools}/hand_grasps.json "
        f"--config {box.tools}/gripper.json --yes"]
    assert sorted(json.loads((box.tools / "hand_grasps.json").read_text())["grasps"]) == ["clamp", "hook", "pinch", "power", "tripod"]
    assert set(json.loads((box.tools / "gripper.json").read_text())["hands"]) == {"left", "right"}
    res = box.run("hand", "release", "--hand", "both", typed="no\n")
    assert res.returncode == 1 and "nothing moved" in res.stdout and box.commands() == []
    res = box.run("hand", "release", "--hand", "both", "--yes")
    assert box.commands("ssh")[-1] == (f"python3 {box.tools}/hand_skill.py release --hand both --yes "
                                       f"--grasps {box.tools}/hand_grasps.json --config {box.tools}/gripper.json")
    res = box.run("hand", "list")
    assert res.returncode == 0 and box.commands("ssh")[-1] == f"python3 {box.tools}/hand_skill.py list --grasps {box.tools}/hand_grasps.json"
    assert box.run("hand", "wave").returncode == 2 and box.commands() == []


def test_push_run_review_of_a_hand_only_plan(box):
    run_dir, hd = box.plan("r3", None, None, [CLOSE, OPEN]), box.hand_dir("r3")
    res = box.run("push", "r3")
    assert res.returncode == 0, res.stderr + res.stdout
    assert box.commands("scp") == [] and not (box.deploy / "reference").exists()           # no motion: no reference copied
    assert sorted(os.listdir(hd)) == ["hand_only", "hand_steps.json"]
    assert json.loads((hd / "hand_steps.json").read_text()) == hsteps.robot_steps(json.loads((run_dir / "summary.json").read_text()))
    for text in ("READY on the robot: the hand steps of plan r3", "the body does not move",
                 "  step0 close_hand: grasp --type power --hand right", "  step1 open_hand: release --hand right",
                 "scripts/real/g1_task.sh run r3"):
        assert text in res.stdout, text

    res = box.run("run", "r3", typed="no\n")
    assert res.returncode != 0 and "not run" in res.stdout and not box.skill_argvs()
    res = box.run("run", "r3", typed="yes\n")
    assert res.returncode == 0, res.stderr + res.stdout
    assert box.commands("ssh") == [box.probe("r3"), f"python3 {box.tools}/hand_run.py steps {hd}/hand_steps.json --list",
                                   *box.refresh(), f"python3 {box.tools}/hand_run.py steps {hd}/hand_steps.json --out {hd} --yes"]
    tail = ["--grasps", str(box.tools / "hand_grasps.json"), "--config", str(box.tools / "gripper.json")]
    assert box.skill_argvs() == [["grasp", "--type", "power", "--hand", "right", *tail, "--result", str(hd / "step0_result.json"), "--yes"],
                                 ["release", "--hand", "right", *tail, "--result", str(hd / "step1_result.json"), "--yes"]]
    assert "Hand steps of plan r3" in res.stdout and "hand steps: 2/2 done" in res.stdout

    res = box.run("review", "r3")
    assert res.returncode == 0, res.stderr + res.stdout
    assert "HAND STEPS PASS: 2/2 ran; step0 close_hand (power): right HELD; step1 open_hand: right OPEN" in res.stdout
    assert "REAL RUN" not in res.stdout                                                   # no motion check for this plan
    assert (run_dir / "robot_logs/hand/step0_result.json").exists()
    assert json.loads((run_dir / "hand_steps_review.json").read_text())["passed"] is True


def test_hand_only_plan_whose_grasp_does_not_hold_fails_run_and_review(box):
    run_dir = box.plan("r3", None, None, [CLOSE, OPEN])
    assert box.run("push", "r3").returncode == 0
    res = box.run("stream", "r3", typed="yes\n", STUB_VERDICT="NOT_HELD")                 # stream runs the steps too
    assert res.returncode != 0 and "step0 did not succeed" in res.stderr and [a[0] for a in box.skill_argvs()] == ["grasp"]
    res = box.run("review", "r3")
    assert res.returncode == 1
    assert "HAND STEPS FAIL: 1/2 ran; step0 close_hand: right hand ended NOT_HELD, not HELD (no contact); step1 open_hand: no result" in res.stdout
    assert json.loads((run_dir / "hand_steps_review.json").read_text())["passed"] is False


def test_the_summary_says_whether_a_plan_has_a_hand_schedule(box, capsys):
    """The planner's ``hand_schedule`` key decides, not a file an earlier plan left in the step folder."""
    step = box.plan("r5", "press_stand", SCHEDULE)
    summary = json.loads((step.parent / "summary.json").read_text())
    for named, code, out in ((..., 0, "step0 0 yes\n"), ("step0/hand_schedule.json", 0, "step0 0 yes\n"), (None, 0, "step0 0 no\n"),
                             ("step0/other.json", 1, ""), ("step1/hand_schedule.json", 1, "")):
        (step.parent / "summary.json").write_text(json.dumps(summary if named is ... else {**summary, "hand_schedule": named}))
        assert (hsteps.main(["kind", str(step.parent)]), capsys.readouterr().out) == (code, out), named
    res = box.run("push", "r5")                                             # the last summary: a schedule that is not there
    assert res.returncode == 1 and "could not read the hand part of plan r5" in res.stderr and box.commands("scp") == []


def test_a_hand_step_before_a_pick_runs_before_the_picks_hand_state_is_set(box):
    box.plan("r6", "pick_stand", SCHEDULE, [{**CLOSE, "step": "step0"}], step="step1")
    assert box.run("push", "r6").returncode == 0
    res = box.run("stream", "r6", typed="yes\n")
    assert res.returncode == 0, res.stderr + res.stdout
    ssh, hd = box.commands("ssh"), box.hand_dir("r6")
    order = [next(i for i, c in enumerate(ssh) if text in c) for text in (
        f"hand_run.py before {hd}/hand_schedule.json", "--phase before", "gripper.py open  --hand right", "stream_motion.py")]
    assert order == sorted(order) and "--hands" in ssh[order[-1]]


def test_push_stops_when_a_hand_step_cannot_run_or_the_plan_is_not_ready(box):
    box.plan("r3", None, None, [{**CLOSE, "command": "calibrate --hand right"}])
    res = box.run("push", "r3")
    assert res.returncode != 0 and "not a hand_skill.py grasp or release" in res.stderr
    assert not (box.hand_dir("r3") / "hand_steps.json").exists()


@pytest.mark.parametrize("cmd, tail", [("stream", ""), ("run", " --manager")])
def test_motion_with_hand_steps_before_and_after(box, cmd, tail):
    steps = [{**OPEN, "step": "step0"}, {**CLOSE, "step": "step2"}]
    step = box.plan("r4", "reach_stand", None, steps, step="step1", frames=30)             # 0.6 s of motion
    res = box.run("push", "r4")
    assert res.returncode == 0, res.stderr + res.stdout
    hd, motion = box.hand_dir("r4"), box.deploy / "reference/ah_r4/reach_stand"
    assert sorted(os.listdir(hd)) == ["hand_steps.json"] and (motion / "joint_pos.csv").exists()
    notes = res.stdout.split("HAND STEPS:")[1]
    assert "before the motion: step0 open_hand: release --hand right" in notes
    assert "after the motion: step2 close_hand: grasp --type power --hand right" in notes and "HANDS:" not in res.stdout

    res = box.run(cmd, "r4", typed="yes\n")
    assert res.returncode == 0, res.stderr + res.stdout
    steps_cmd = f"python3 {box.tools}/hand_run.py steps {hd}/hand_steps.json"
    ssh = box.commands("ssh")
    assert ssh[-2:] == [f"python3 {box.tools}/stream_motion.py {motion} --port 5556{tail}",
                        f"{steps_cmd} --phase after --motion {motion} --out {hd} --yes"]
    assert "gripper.py close  --hand right" in ssh[-3]                      # the press fist: set after the step before it
    assert ssh.index(f"{steps_cmd} --phase before --out {hd} --yes") < len(ssh) - 3
    assert [a[0] for a in box.skill_argvs()] == ["release", "grasp"]
    assert "waiting 1.6 s for the motion to finish (reach_stand, 0.6 s + 1 s; no send time: counted from now)" in res.stdout

    _robot_run_logs(box, "r4", None)
    res = box.run("review", "r4")
    assert res.returncode == 0, res.stderr + res.stdout
    assert "REAL RUN PASS (stub)" in res.stdout and "HAND STEPS PASS: 2/2 ran" in res.stdout and "HAND REVIEW" not in res.stdout
    assert (step / "robot_logs/hand/step2_result.json").exists()


def test_motion_is_not_streamed_when_a_hand_step_before_it_fails_or_is_declined(box):
    box.plan("r4", "reach_stand", None, [{**OPEN, "step": "step0"}], step="step1")
    assert box.run("push", "r4").returncode == 0
    res = box.run("stream", "r4", typed="\n")
    assert res.returncode != 0 and not any("stream_motion.py" in c or "gripper.py" in c for c in box.commands())
    res = box.run("stream", "r4", typed="yes\n", STUB_VERDICT="NOT_OPEN")
    assert res.returncode != 0 and "not streaming" in res.stdout
    assert not any("stream_motion.py" in c for c in box.commands())


def test_push_of_a_press_removes_what_a_hand_plan_left_under_the_same_name(box):
    box.plan("r5", None, None, [CLOSE])
    assert box.run("push", "r5").returncode == 0 and sorted(os.listdir(box.hand_dir("r5"))) == ["hand_only", "hand_steps.json"]
    shutil.rmtree(box.tree / "runs/real/r5")
    box.plan("r5", "press_stand", None)
    assert box.run("push", "r5").returncode == 0
    assert os.listdir(box.hand_dir("r5")) == []
    res = box.run("stream", "r5")
    assert res.returncode == 0 and box.commands("ssh")[-1].endswith("press_stand --port 5556") and not box.skill_argvs()


def test_plan_of_a_hand_only_plan_skips_the_sim_gate(box):
    """plan_task.py is a stub here; the summaries are written by the test."""
    box.plan("r3", None, None, [CLOSE])
    res = box.run("plan", "r3", "close the right hand")
    assert res.returncode == 0 and "sim gate" not in res.stdout, res.stdout + res.stderr
    box.plan("r2", "press_stand", None)
    res = box.run("plan", "r2", "touch the box")
    # a motion plan still runs the (opted-in) sim check, absent here: advisory, reported, never refuses the plan
    assert "== sim gate" in res.stdout and "SIM CHECK did not pass (advisory" in res.stdout and res.returncode == 0
