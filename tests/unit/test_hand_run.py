"""Tests for the hands during a pick run: ``stream_motion.py --hands`` (+ ``hand_run.py``), the hand review, and the
pick paths of ``scripts/real/g1_task.sh`` (``g1_hands.sh``).

No robot and no network: the controller is a local ZMQ SUB socket, the hand tool is a stub script that records how it
was called, and ``g1_task.sh`` runs from a copy in a temporary tree with fake ``ssh`` / ``scp`` first on PATH. The fake
ssh runs the "robot" command locally (robot folders are temporary folders), with ``python3`` and ``pgrep`` replaced by
shims there, so the shell logic and its file effects are real and the robot tools are not started.
In the ``review`` test ``sim_gate_eval.py`` is a stub: only the hand part of ``review`` is under test.

Run (CPU):
    python -m pytest tests/unit/test_hand_run.py -q
"""
from __future__ import annotations

import importlib.util
import json
import os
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
    lines = res.stdout.splitlines()
    assert lines[1] == f"hands: 2 timed action(s) from {pick['sched']}; set before the motion: right open"
    assert lines[2:4] == ["  t=  0.30 s  right grasp", "  t=  1.20 s  right release"]
    assert lines.index("  t=  1.20 s  right release") < next(i for i, s in enumerate(lines) if s.startswith("sent ("))


def test_stream_passes_config_and_offset_and_drops_an_old_result(controller, pick):
    cfg = pick["tool"].parent / "gripper.json"
    cfg.write_text("{}")
    (pick["out"] / "hand_result.json").write_text('{"old": true}')
    res, msg, t_recv = _stream(controller, pick["motion"], "--hands", str(pick["sched"]), "--hand-tool", str(pick["tool"]),
                               "--hand-config", str(cfg), "--hand-t0-offset", "0.25", env={"STUB_RC": "0"})
    assert res.returncode == 0 and msg is not None
    argv = json.loads(pick["calls"].read_text())["argv"]
    assert argv[:3] == ["track", "--config", str(cfg)]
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
# robot python3: hand_run.py really runs (it only reads the schedule); the tools that move things do not
case "$(basename "${1:-}")" in
  hand_run.py) exec "$REAL_PY" "$@" ;;
  gripper.py) exit "${FAKE_GRIPPER_RC:-0}" ;;
esac
exit 0
"""
SIM_GATE_EVAL_STUB = 'print("REAL RUN PASS (stub)")\n'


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
        (self.tree / "src").symlink_to(REPO / "src")
        cfg = yaml.safe_load((REPO / "configs/real/g1_real.yaml").read_text())
        cfg["gripper"]["enabled"] = True       # hands mounted: a press closes the pressing hand first
        (self.tree / "configs/real").mkdir(parents=True)
        (self.tree / "configs/real/g1_real.yaml").write_text(yaml.safe_dump(cfg))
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
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("AH_")}
        self.env.update(PATH=f"{fake}{os.pathsep}{os.environ['PATH']}", FAKE_LOG=str(self.log), FAKE_ROBOT_BIN=str(shims),
                        REAL_PY=sys.executable, AH_ROOT=str(self.tree))

    def hand_dir(self, run: str) -> Path:
        return self.robot_dir / "logs/ah_hand" / run

    def plan(self, run: str, motion: str, schedule: dict | None) -> Path:
        """A planned, gate-passed run on the planning machine; returns its step folder."""
        step = self.tree / "runs/real" / run / "step0"
        _reference(step / "reference" / motion)
        (step / "sim_gate").mkdir()
        (step / "sim_gate/gate.json").write_text(json.dumps({"passed": True, "failures": []}))
        (step.parent / "summary.json").write_text(json.dumps({"ready": True, "press_step": "step0", "instruction": "x"}))
        if schedule is not None:
            (step / "hand_schedule.json").write_text(json.dumps(schedule))
        return step

    def pushed(self, run: str, motion: str, schedule: dict | None) -> Path:
        """The robot as push leaves it (written directly, without running push); returns the motion folder."""
        shutil.copy(REAL / "robot/hand_run.py", self.tools)
        if schedule is not None:
            self.hand_dir(run).mkdir(parents=True)
            (self.hand_dir(run) / "hand_schedule.json").write_text(json.dumps(schedule))
        return _reference(self.deploy / "reference" / f"ah_{run}" / motion)

    def run(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        self.log.write_text("")
        return subprocess.run(["bash", str(self.tree / "scripts/real/g1_task.sh"), *args], env={**self.env, **env},
                              capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)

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
    for name in ("inspire_hand.py", "hand_run.py", "stream_motion.py"):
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
    assert box.commands("ssh") == [f"test -f {box.hand_dir('r2')}/hand_schedule.json && echo yes || echo no",   # the one added (read-only)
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
    res = box.run("stream", "r1", FAKE_SSH_FAIL="hand_schedule.json && echo yes")
    assert res.returncode != 0 and "a pick must not run without its hand schedule" in res.stderr
    assert not any("stream_motion.py" in c or "gripper.py" in c for c in box.commands())


@pytest.mark.parametrize("cmd, tail", [("stream", ""), ("run", " --manager")])
def test_press_without_a_schedule_issues_the_commands_it_did_before(box, cmd, tail):
    motion = box.pushed("r2", "press_stand", None)
    res = box.run(cmd, "r2")
    assert res.returncode == 0, res.stderr + res.stdout
    probe = f"test -f {box.hand_dir('r2')}/hand_schedule.json && echo yes || echo no"       # added: read-only
    ssh = box.commands("ssh")
    assert ssh.count(probe) == 1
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
