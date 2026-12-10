"""The hand chain end to end: the real planner, ``scripts/real/g1_task.sh`` and the real robot tools together.

    real.plan.plan_instruction -> summary.json (hand_steps, hand_schedule) -> g1_task.sh push -> run / stream ->
    stream_motion.py, hand_run.py, hand_skill.py, inspire_hand.py, gripper.py -> the hand -> g1_task.sh review

Stand-ins, and nothing else: ``ssh`` / ``scp`` (local copies, as in ``test_hand_run.py``), the controller (a ZMQ
subscriber that takes the motion; so no sim gate, and the motion half of ``review`` is the stub of ``test_hand_run.py``),
the two hands (``inspire_hand_sim.py`` fake hands on 127.0.0.1) and, for two-step plans, the ``claude`` command (the
fixed-reply script of ``test_hand_step.py``). A motion plan is planned without the deploy's CSV writer, which is not
installed here: the test adds the reference folder the writer would write, with the planned number of frames.
Every "robot" python runs under a guard that records its arguments and refuses any connection off this machine.

The motion tests wait in real time for what they check (a grasp 8 s into the motion, a release after its 27 s), so they
are marked ``slow`` (the file took 241 s on a laptop); the one-hand ones need the motion bank
(``runs/motiongen/bank/dc_real_v1``) and are skipped without it. The two-hand pick needs no bank.

Run (CPU):
    python -m pytest tests/unit/test_hand_chain.py -q
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml
from test_hand_run import REPO, Box, Controller, _load_robot, _reference
from test_hand_step import ON, _cap, _scripted, needs_pick_bank, needs_press_bank

from agentic_humanoids.real.capture import synthetic_capture
from agentic_humanoids.real.config import load_real_config
from agentic_humanoids.real.hand_review import DEFAULT_MAX_LATE_S

MARGIN_S = _load_robot("hand_run").AFTER_MARGIN_S         # a step after a motion starts this long after its last frame

GUARD = '''import json, os, socket, sys
with open(os.environ["FAKE_ROBOT_PYLOG"], "a") as f:
    f.write(json.dumps(sys.argv) + "\\n")
_connect = socket.socket.connect
def _this_machine_only(self, address):
    if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "localhost", "::1"):
        raise OSError("test sandbox: no connection to %r" % (address,))
    return _connect(self, address)
socket.socket.connect = socket.socket.connect_ex = _this_machine_only
'''
ROBOT_PYTHON3 = '#!/usr/bin/env bash\n# robot python3 of the chain tests: every tool really runs, under the guard\nPYTHONPATH="$FAKE_ROBOT_GUARD" exec "$REAL_PY" "$@"\n'
OBJECT = {0: 700, 1: 690, 2: 680, 3: 710, 4: 720}        # an object in the right hand: where it stops each finger
OPEN = [1000, 1000, 1000, 1000, 1000, 0]                 # gripper.open of configs/real/g1_real.yaml
WIDE = [0.15, 0.28, 0.20]                                # a box too wide for one hand: the two-hand pick


def _merge(base: dict, over: dict) -> dict:
    return {**base, **{k: _merge(base.get(k) or {}, v) if isinstance(v, dict) else v for k, v in over.items()}}


class Chain(Box):
    """The sandbox of ``test_hand_run.Box`` with the robot side real: the tools are installed by ``g1_task.sh setup``
    and run by the test's python; the configured hand addresses are two fake hands on this machine."""

    def __init__(self, tmp: Path, paddles: bool = False):
        super().__init__(tmp)
        sim = _load_robot("inspire_hand_sim")
        self.sent_t, self.squeeze_after = None, {}           # see _paddle: when the arms press each hand on the box
        self.hands = {"left": sim.FakeHand(), "right": sim.FakeHand(block=dict(OBJECT))}
        if paddles:
            self.hands = {name: _paddle(sim, self, name) for name in ("left", "right")}
        served = {name: sim.serve_tcp(hand) for name, hand in self.hands.items()}
        self.stops = [stop for _, stop in served.values()]
        self.cfg_file, self.pylog, self.tmp = self.tree / "configs/real/g1_real.yaml", tmp / "robot_python.log", tmp
        self.configure({**ON, "gripper": {"enabled": True, "hands": {
            name: {"ip": "127.0.0.1", "port": port, "unit": 1} for name, (port, _) in served.items()}}})
        (tmp / "guard").mkdir()
        (tmp / "guard/sitecustomize.py").write_text(GUARD)
        (tmp / "robotbin/python3").write_text(ROBOT_PYTHON3)
        self.env.update(FAKE_ROBOT_GUARD=str(tmp / "guard"), FAKE_ROBOT_PYLOG=str(self.pylog))
        (self.tree / "runs/motiongen/bank/dc_real_v1").mkdir(parents=True)      # setup then builds no bank
        (self.tree / "runs/motiongen/bank/dc_real_v1/index.json").write_text("{}")
        res = self.run("setup")
        assert res.returncode == 0, res.stderr + res.stdout

    def configure(self, over: dict):
        """Change the sandbox's configs/real/g1_real.yaml (read by the planner here and by g1_task.sh); returns it loaded."""
        self.cfg_file.write_text(yaml.safe_dump(_merge(yaml.safe_load(self.cfg_file.read_text()), over)))
        return load_real_config(self.cfg_file)

    def instruct(self, run: str, text: str, steps: list[dict] | None = None, capture=_cap) -> dict:
        """Plan ``text`` on a synthetic capture into the sandbox's runs/real/<run>, as plan_task.py --no-writer does;
        ``steps``: the plan the stand-in ``claude`` replies with (None: the keyword agent). Returns the summary."""
        from agentic_humanoids.real.plan import plan_instruction

        agent = {"provider": "mock"}
        if steps is not None:
            (self.tmp / f"claude_{run}").mkdir()
            agent = {"provider": "claude_code", "claude_command": _scripted(self.tmp / f"claude_{run}", steps).agent.claude_command}
        cfg = self.configure({"agent": agent})
        res, s = plan_instruction(text, capture(cfg), cfg, self.tree / "runs/real" / run, writer=None)
        assert res.status.value == "SUCCEEDED", s["errors"]
        assert s == json.loads((self.tree / "runs/real" / run / "summary.json").read_text())
        return s

    def plan_task(self, run: str, text: str) -> subprocess.CompletedProcess:
        """The same plan (keyword agent) through the planning machine's entry point, scripts/real/plan_task.py."""
        self.configure({"agent": {"provider": "mock"}})
        cmd = [sys.executable, str(REPO / "scripts/real/plan_task.py"), "--instruction", text, "--synthetic", "--synthetic-face",
               "0.42,-0.15,0.97", "--no-writer", "--config", str(self.cfg_file), "--out", str(self.tree / "runs/real" / run)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("AH_")}
        return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)

    def writer_part(self, run: str) -> Path:
        """What the deploy's CSV writer adds to a planned motion: the reference folder (here random joint rows, the
        planned number of frames) and with it ``reference_dir`` and ``ready`` in summary.json. Returns the folder."""
        run_dir, cfg = self.tree / "runs/real" / run, load_real_config(self.cfg_file)
        s = json.loads((run_dir / "summary.json").read_text())
        name = cfg.pick.motion_name if s["hand_schedule"] else cfg.export.motion_name
        ref = _reference(run_dir / s["press_step"] / "reference" / name, s["plan"]["export"]["num_frames"])
        s["reference_dir"] = str(ref)
        s["ready"] = bool(s["status"] == "SUCCEEDED" and s["plan"]["safety"]["passed"] and not s["robot_problems"])
        (run_dir / "summary.json").write_text(json.dumps(s, indent=1))
        return ref

    def run(self, *args, **kw):
        self.pylog.write_text("")
        return super().run(*args, **kw)

    def calls(self, tool: str = "") -> list[list[str]]:
        """Arguments of every python started on the "robot" by the last command, in order; ``tool``: only that script."""
        rows = [json.loads(line) for line in self.pylog.read_text().splitlines()]
        return [r[1:] for r in rows if os.path.basename(r[0]) == tool] if tool else rows

    def controller_logs(self) -> None:
        """The log folder the controller leaves on the robot after a motion (the stub motion check reads nothing in it)."""
        logs = self.robot_dir / "logs/real_20261208_101500"
        logs.mkdir(parents=True)
        (logs / "motion_playing.csv").write_text("index,time_ms\n")

    def angles(self, hand: str) -> list[int]:
        return self.hands[hand].read_regs(1546, 6)           # angle_act, as the tools read it

    def close(self) -> None:
        for stop in self.stops:
            stop()


def _paddle(sim, chain: Chain, name: str):
    """A fake hand for the two-hand pick: nothing stops its fingers, and from ``chain.squeeze_after[name]`` seconds
    after the motion went out (never, without that entry) the arms press it on the box: force on its four fingers for
    as long as they are off fully open."""

    class Paddle(sim.FakeHand):
        def step(self, dt=None):
            super().step(dt)
            after = chain.squeeze_after.get(name)
            on = (after is not None and chain.sent_t is not None and time.time() >= chain.sent_t + after
                  and max(self.f["angle_set"][:4]) < 1000)
            self.f["force_act"][:4] = [300] * 4 if on else [0] * 4

    return Paddle()


def _no_real_hand(c: Chain) -> None:
    files = [c.cfg_file, c.pylog] + list(c.tools.glob("gripper.json"))
    assert not [f for f in files if "192.168" in f.read_text()]                     # the sandbox never names a real hand


@pytest.fixture
def chain(tmp_path):
    c = Chain(tmp_path)
    yield c
    c.close()
    _no_real_hand(c)


@pytest.fixture
def wide(tmp_path):
    """The chain with a box too wide for one hand on the table and two free hands the arms can press on it."""
    c = Chain(tmp_path, paddles=True)
    c.configure({"perception": {"box_extents_m": WIDE}, "pick_bimanual": {"enabled": True}})
    yield c
    c.close()
    _no_real_hand(c)


class Arrival(threading.Thread):
    """The controller's side of one stream: takes the motion message, notes when it came and how the hands were, and
    from then on watches the hands (their angles every 50 ms), which is the test's own clock for what a hand did."""

    def __init__(self, chain: Chain):
        super().__init__(daemon=True)
        self.controller, self.chain, self.msg, self.t, self.hands, self.done = Controller(), chain, None, None, None, threading.Event()
        self.port, self.samples, self.samples_left = str(self.controller.port), [], []
        self.start()

    def run(self):
        while self.msg is None and not self.done.is_set():
            msg, t = self.controller.receive(0.05)
            if msg is not None:
                self.hands, self.msg, self.t = {h: self.chain.angles(h) for h in self.chain.hands}, msg, t
                self.chain.sent_t = t
        while not self.done.wait(0.05):
            self.samples.append((time.time() - self.t, self.chain.angles("right")))
            self.samples_left.append((time.time() - self.t, self.chain.angles("left")))

    def _seen(self, pose: list[int], hand: str) -> tuple[list[float], float]:
        samples = list(self.samples if hand == "right" else self.samples_left)
        return [t for t, angles in samples if angles == pose], samples[-1][0]

    def left(self, pose: list[int], hand: str = "right") -> float:
        """Seconds after the motion arrived at which the hand was last seen in ``pose`` before it moved on."""
        seen, last = self._seen(pose, hand)
        assert seen and seen[-1] < last, f"the {hand} hand was never in that pose, or never left it"
        return seen[-1]

    def reached(self, pose: list[int], hand: str = "right") -> float:
        """Seconds after the motion arrived at which the hand was first seen in ``pose``."""
        seen, _ = self._seen(pose, hand)
        assert seen, f"the {hand} hand was never in that pose"
        return seen[0]

    def close(self):
        self.done.set()
        self.join()
        self.controller.close()


@pytest.fixture
def arrival(chain):
    a = Arrival(chain)
    yield a
    a.close()


@pytest.fixture
def wide_arrival(wide):
    a = Arrival(wide)
    yield a
    a.close()


def _tail(chain: Chain, out: Path) -> list[str]:
    """What hand_run.py adds to a hand_skill.py command."""
    return ["--grasps", str(chain.tools / "hand_grasps.json"), "--config", str(chain.tools / "gripper.json"), "--result", str(out), "--yes"]


def test_the_guard_keeps_robot_tools_on_this_machine(chain):
    script = chain.tmp / "dial.py"         # 192.0.2.1: a documentation address, never a robot
    script.write_text("import socket\nsocket.create_connection(('192.0.2.1', 6000), 0.2)\n")
    res = chain.run("gripper", "right", "status")
    assert res.returncode == 0, res.stderr + res.stdout
    assert chain.calls("gripper.py") == [["status", "--hand", "right", "--config", str(chain.tools / "gripper.json")]]
    hands = json.loads((chain.tools / "gripper.json").read_text())["hands"]
    assert {h["ip"] for h in hands.values()} == {"127.0.0.1"} and set(hands) == {"left", "right"}
    res = subprocess.run([str(chain.tmp / "robotbin/python3"), str(script)], env=chain.env, capture_output=True, text=True)
    assert res.returncode != 0 and "test sandbox: no connection to ('192.0.2.1', 6000)" in res.stderr


def test_hand_only_plans_from_the_planner_close_and_open_the_fake_hand(chain):
    s = chain.instruct("h1", "close your hand on the orange box")
    (h,) = s["hand_steps"]
    assert s["ready"] is True and s["press_step"] is None and s["skill_id"] == "close_hand"
    assert (h["step"], h["when"], h["command"]) == ("step0", "now", "grasp --type tripod --hand right")
    res = chain.run("push", "h1")
    assert res.returncode == 0, res.stderr + res.stdout
    hd = chain.hand_dir("h1")
    assert sorted(os.listdir(hd)) == ["hand_only", "hand_steps.json"] and "step0 close_hand: grasp --type tripod --hand right" in res.stdout
    res = chain.run("run", "h1", typed="yes\n")
    assert res.returncode == 0, res.stderr + res.stdout
    assert chain.calls("hand_skill.py") == [["grasp", "--type", "tripod", "--hand", "right", *_tail(chain, hd / "step0_result.json")]]
    result = json.loads((hd / "step0_result.json").read_text())
    assert (result["format"], result["cmd"], result["grasp_type"], result["ok"], result["error"]) == ("hand_result/1", "grasp", "tripod", True, None)
    right = result["hands"]["right"]
    assert right["verdict"] == "HELD" and right["contact"] == ["middle", "index", "thumb_bend"] and list(result["hands"]) == ["right"]
    assert "GRASP HELD right (tripod)" in res.stdout and "hand steps: 1/1 done" in res.stdout
    assert chain.angles("right")[:5] == [1000, 1000, 680, 710, 720] and chain.angles("left") == [1000] * 6   # on the object
    res = chain.run("review", "h1")
    assert res.returncode == 0, res.stderr + res.stdout
    assert "HAND STEPS PASS: 1/1 ran; step0 close_hand (tripod): right HELD" in res.stdout and "REAL RUN" not in res.stdout

    s = chain.instruct("h2", "open your hand over the orange box")          # the hand that now holds the object
    assert s["ready"] is True and s["hand_steps"][0]["command"] == "release --hand right" and s["skill_id"] == "open_hand"
    assert chain.run("push", "h2").returncode == 0
    res = chain.run("stream", "h2", typed="yes\n")                          # stream runs a hand-only plan too
    assert res.returncode == 0, res.stderr + res.stdout
    hd = chain.hand_dir("h2")
    assert chain.calls("hand_skill.py") == [["release", "--hand", "right", *_tail(chain, hd / "step0_result.json")]]
    result = json.loads((hd / "step0_result.json").read_text())
    assert (result["cmd"], result["ok"], result["hands"]["right"]["verdict"]) == ("release", True, "OPEN")
    assert chain.angles("right")[:5] == [1000] * 5
    res = chain.run("review", "h2")
    assert res.returncode == 0 and "HAND STEPS PASS: 1/1 ran; step0 open_hand: right OPEN" in res.stdout
    assert not any("192.168" in " ".join(c) for c in chain.calls())


def test_plan_task_writes_the_same_hand_only_plan_and_says_it_is_ready(chain):
    res = chain.plan_task("h3", "close your hand on the orange box")
    assert res.returncode == 0, res.stderr + res.stdout
    assert "status SUCCEEDED  ready True" in res.stdout and "agent: skill close_hand on box_1" in res.stdout
    s = json.loads((chain.tree / "runs/real/h3/summary.json").read_text())
    assert s["press_step"] is None and s["hand_steps"][0]["command"] == "grasp --type tripod --hand right"
    res = chain.run("push", "h3")
    assert res.returncode == 0 and sorted(os.listdir(chain.hand_dir("h3"))) == ["hand_only", "hand_steps.json"]


def _pushed_motion(chain: Chain, run: str) -> tuple[Path, Path, str]:
    """Add the writer's part to a planned motion and push it; returns (motion folder on the robot, hand folder, output)."""
    ref = chain.writer_part(run)
    res = chain.run("push", run, AH_SKIP_GATE="1")                           # no simulator here: the sim gate is not run
    assert res.returncode == 0, res.stderr + res.stdout
    motion = chain.deploy / "reference" / f"ah_{run}" / ref.name
    assert (motion / "joint_pos.csv").read_bytes() == (ref / "joint_pos.csv").read_bytes()
    return motion, chain.hand_dir(run), res.stdout


def _track_call(chain: Chain, hd: Path) -> float:
    """Check the one ``inspire_hand.py track`` call of the last command; returns its time zero."""
    (argv,) = chain.calls("inspire_hand.py")
    t0 = float(argv[argv.index("--t0") + 1])
    tools = chain.tools
    assert argv == ["track", "--config", str(tools / "gripper.json"), "--grasps", str(tools / "hand_grasps.json"), "--track",
                    str(hd / "hand_schedule.json"), "--start-on", "epoch", "--t0", f"{t0:.6f}", "--yes",
                    "--log", str(hd / "hand_log.jsonl"), "--result", str(hd / "hand_result.json")]
    return t0


@needs_pick_bank
@pytest.mark.slow
@pytest.mark.parametrize("rationale, grasp, cmd, flags", [("hand=right grasp=power", "power", "run", ["--manager"]),
                                                          (None, "tripod", "stream", [])])
def test_pick_then_close_hand_runs_the_typed_grasp_at_the_contact(chain, arrival, rationale, grasp, cmd, flags):
    close = {"skill_id": "close_hand", **({"rationale": rationale} if rationale else {})}
    s = chain.instruct("p1", "pick up the orange thing", [{"skill_id": "pick_stand"}, close])
    run_dir = chain.tree / "runs/real/p1"
    (h,) = s["hand_steps"]
    assert (s["press_step"], s["skill_id"], s["hand_schedule"]) == ("step0", "pick_stand", "step0/hand_schedule.json")
    assert (h["step"], h["when"], h["command"], h["grasp_type"], h["merged_into"]) == ("step1", "at_contact", None, grasp, s["hand_schedule"])
    sched = json.loads((run_dir / s["hand_schedule"]).read_text())
    (action,) = sched["actions"]
    t = action["t_s"]
    assert action == {"t_s": h["contact_t_s"], "frame": round(t * 50), "hand": "right", "action": "grasp", "grasp": grasp}
    assert sched["frames"] == s["plan"]["export"]["num_frames"] and sched["before"] == [{"hand": "right", "action": "open"}]

    motion, hd, out = _pushed_motion(chain, "p1")
    assert sorted(os.listdir(hd)) == ["hand_schedule.json"]                  # merged into the schedule: not a hand step
    assert json.loads((hd / "hand_schedule.json").read_text()) == sched
    assert f"{t:.2f} s (frame {action['frame']}): right grasp ({grasp})" in out and "HAND STEPS:" not in out

    res = chain.run(cmd, "p1", AH_ROBOT_ZMQ_PORT=arrival.port)
    assert res.returncode == 0, res.stderr + res.stdout
    assert arrival.msg == _load_robot("stream_motion").pose_message(str(motion))[0]        # the controller got the motion
    assert arrival.hands == {"left": [1000] * 6, "right": OPEN}                             # ... with the right hand open
    assert chain.calls("gripper.py") == [["open", "--hand", "right", "--config", str(chain.tools / "gripper.json")]]
    assert chain.calls("stream_motion.py") == [[str(motion), "--port", arrival.port, *flags, "--hands", str(hd / "hand_schedule.json"),
                                               "--hand-out", str(hd)]]
    assert not chain.calls("hand_skill.py") and not chain.calls("hand_run.py")[1:]          # only the 'before' reading
    t0 = _track_call(chain, hd)
    assert abs(t0 - arrival.t) < 0.1                                         # time zero: the moment the motion went out

    result = json.loads((hd / "hand_result.json").read_text())
    (g,) = result["grasps"]
    assert (result["exit_code"], result["planned"], result["fired"], result["stopped_early"]) == (0, 1, 1, False)
    assert (g["grasp_type"], g["held"], g["hand"], g["t_s"]) == (grasp, True, "right", t)
    assert 0.0 <= g["late_s"] <= DEFAULT_MAX_LATE_S
    # the tool pre-shapes the hand for its typed grasp as soon as it starts; the hand travels like that and closes at t
    pre = result["preshaped"]["right"]
    assert (pre["grasp_type"], pre["reached"], pre["idle_ok"]) == (grasp, True, True) and list(result["preshaped"]) == ["right"]
    shaped, moved = arrival.reached(pre["angle"]), arrival.left(pre["angle"])    # the fake hand itself, on the test's clock
    assert shaped < t - 1.0 and t - 0.1 <= moved <= t + DEFAULT_MAX_LATE_S, (shaped, moved, t)
    print(f"measured ({grasp}): planned {t:.2f} s, tool late_s {g['late_s']:.3f}, hand in the pre-shape from {shaped:.2f} s "
          f"to {moved:.2f} s after the send, closed {g['wall'] - arrival.t:.2f} s after it")   # shown with pytest -rP
    assert f"right grasp ({grasp})" in res.stdout and f"GRASP HELD right ({grasp})" in res.stdout
    assert f"  right pre-shaped for {grasp} at the start: reached, idle-force check passed" in res.stdout    # hand_run.py
    assert f"  t={t:6.2f} s  right grasp ({grasp}): HELD, {g['late_s']:.2f} s late; idle-force check {g['idle_check']}" in res.stdout
    closed = chain.angles("right")
    assert [closed[i] for i in (2, 3, 4)] == [680, 710, 720] and chain.angles("left") == [1000] * 6

    chain.controller_logs()
    res = chain.run("review", "p1")
    assert res.returncode == 0, res.stderr + res.stdout
    assert f"HAND REVIEW PASS: 1/1 actions fired, latest {g['late_s']:.2f} s late; right grasp ({grasp}) at {t:.2f} s HELD" in res.stdout
    assert f"; right pre-shape ({grasp}) at the start: reached" in res.stdout
    review = json.loads((run_dir / "step0/hand_review.json").read_text())
    assert review["passed"] and review["grasps"][0]["grasp_type"] == grasp and review["late_limit_s"] == DEFAULT_MAX_LATE_S
    assert [(p["hand"], p["grasp_type"], p["reached"], p["idle_ok"]) for p in review["preshapes"]] == [("right", grasp, True, True)]
    assert review["grasps"][0]["idle_check"] == g["idle_check"]
    assert not (run_dir / "hand_steps_review.json").exists()


@needs_pick_bank
@pytest.mark.slow
def test_pick_then_open_hand_lets_go_after_the_motion(chain, arrival):
    s = chain.instruct("p2", "pick up the orange thing", [{"skill_id": "pick_stand"}, {"skill_id": "open_hand"}])
    run_dir, duration = chain.tree / "runs/real/p2", s["plan"]["export"]["duration_s"]
    (h,) = s["hand_steps"]
    assert (h["step"], h["when"], h["command"], s["press_step"]) == ("step1", "now", "release --hand right", "step0")
    (action,) = json.loads((run_dir / s["hand_schedule"]).read_text())["actions"]
    assert action["action"] == "grasp" and "grasp" not in action             # the pick's own grasp, no type

    motion, hd, out = _pushed_motion(chain, "p2")
    assert sorted(os.listdir(hd)) == ["hand_schedule.json", "hand_steps.json"]
    (step,) = json.loads((hd / "hand_steps.json").read_text())["steps"]
    assert (step["step"], step["args"], step["after_motion"]) == ("step1", ["release", "--hand", "right"], True)
    assert "after the motion: step1 open_hand: release --hand right" in out.split("HAND STEPS:")[1]

    res = chain.run("run", "p2", typed="yes\n", AH_ROBOT_ZMQ_PORT=arrival.port)
    assert res.returncode == 0, res.stderr + res.stdout
    assert arrival.msg is not None and arrival.hands["right"] == OPEN
    assert [c[0] for c in chain.calls()] == [str(chain.tools / name) for name in (
        "hand_run.py", "hand_run.py", "hand_run.py", "gripper.py", "stream_motion.py", "inspire_hand.py", "hand_run.py", "hand_skill.py")]
    t0 = _track_call(chain, hd)
    (g,) = json.loads((hd / "hand_result.json").read_text())["grasps"]
    assert (g["grasp_type"], g["held"], g["t_s"]) == ("fixed", True, action["t_s"]) and abs(t0 - arrival.t) < 0.1
    assert chain.calls("hand_skill.py") == [["release", "--hand", "right", *_tail(chain, hd / "step1_result.json")]]
    assert chain.calls("hand_run.py")[-1] == ["steps", str(hd / "hand_steps.json"), "--phase", "after", "--motion", str(motion),
                                              "--sent", str(hd / "motion_sent.json"), "--out", str(hd), "--yes"]
    sent = json.loads((hd / "motion_sent.json").read_text())
    assert sent == {"t_sent": pytest.approx(t0), "frames": round(duration * 50), "duration_s": duration}
    result = json.loads((hd / "step1_result.json").read_text())
    assert (result["cmd"], result["ok"], result["hands"]["right"]["verdict"]) == ("release", True, "OPEN")
    held = next(angles for at, angles in arrival.samples if at >= duration - 1.0)     # the hand as the motion ends
    assert held[:5] == [OBJECT[i] for i in range(5)]                         # ... still closed on the object
    let_go = arrival.left(held)                                              # seconds after the motion went out
    assert duration + MARGIN_S <= let_go < duration + MARGIN_S + 2.0, let_go    # the end of the motion plus the margin
    print(f"measured: motion {duration:.2f} s, hand let go {let_go:.2f} s after the send")
    waited = re.search(r"hand steps: waiting ([0-9.]+) s for the motion to finish \(pick_stand, ([0-9.]+) s \+ 1 s; sent ([0-9.]+) s ago\)",
                       res.stdout)
    assert waited and float(waited[2]) == pytest.approx(duration, abs=0.05)
    assert float(waited[1]) + float(waited[3]) == pytest.approx(duration + MARGIN_S, abs=0.2)   # counted from the send
    assert chain.angles("right")[:5] == [1000] * 5

    chain.controller_logs()
    res = chain.run("review", "p2")
    assert res.returncode == 0, res.stderr + res.stdout
    assert "HAND REVIEW PASS: 1/1 actions fired" in res.stdout
    assert "HAND STEPS PASS: 1/1 ran; step1 open_hand: right OPEN" in res.stdout


@needs_press_bank
@pytest.mark.slow
def test_press_then_open_hand_closes_the_hand_for_the_press_and_opens_it_afterwards(chain, arrival):
    """A motion plan with a hand step and no schedule: the press itself is run as every press (the pressing hand is
    closed first), the hand opens once the motion's duration and the margin have passed since the stream returned."""
    chain.hands["right"].block = {}                                          # nothing in the hand
    s = chain.instruct("p3", "touch the orange thing", [{"skill_id": "press_button_stand"}, {"skill_id": "open_hand"}])
    duration = s["plan"]["export"]["duration_s"]
    (h,) = s["hand_steps"]
    assert (s["press_step"], s["hand_schedule"], s["skill_id"]) == ("step0", None, "press_button_stand")
    assert (h["step"], h["when"], h["command"]) == ("step1", "now", "release --hand right")

    motion, hd, out = _pushed_motion(chain, "p3")
    assert sorted(os.listdir(hd)) == ["hand_steps.json"] and "HANDS:" not in out

    res = chain.run("stream", "p3", typed="yes\n", AH_ROBOT_ZMQ_PORT=arrival.port)
    assert res.returncode == 0, res.stderr + res.stdout
    assert arrival.msg == _load_robot("stream_motion").pose_message(str(motion))[0]
    assert arrival.hands == {"left": [1000] * 6, "right": [0, 0, 0, 0, 200, 0]}              # gripper.closed: the press fist
    assert chain.calls("gripper.py") == [["close", "--hand", "right", "--config", str(chain.tools / "gripper.json")]]
    assert chain.calls("stream_motion.py") == [[str(motion), "--port", arrival.port]] and not chain.calls("inspire_hand.py")
    assert chain.calls("hand_skill.py") == [["release", "--hand", "right", *_tail(chain, hd / "step1_result.json")]]
    result = json.loads((hd / "step1_result.json").read_text())
    assert (result["ok"], result["hands"]["right"]["verdict"]) == (True, "OPEN")
    let_go = arrival.left([0, 0, 0, 0, 200, 0])                              # the fist, until this long after the send
    assert duration + MARGIN_S <= let_go < duration + MARGIN_S + 5.0, let_go
    assert f"({motion.name}, {duration:.1f} s + 1 s; no send time: counted from now)" in res.stdout   # no --hands: no send time
    print(f"measured: motion {duration:.2f} s, fist opened {let_go:.2f} s after the send")
    assert chain.angles("right")[:5] == [1000] * 5

    chain.controller_logs()
    res = chain.run("review", "p3")
    assert res.returncode == 0, res.stderr + res.stdout
    assert "HAND STEPS PASS: 1/1 ran; step1 open_hand: right OPEN" in res.stdout and "HAND REVIEW" not in res.stdout


@pytest.mark.slow
@pytest.mark.parametrize("felt", [("left", "right"), ("left",)], ids=["both hands feel the box", "the right hand feels nothing"])
def test_two_hand_pick_clamps_and_releases_with_both_hands_at_the_scheduled_times(wide, wide_arrival, felt):
    chain, arrival = wide, wide_arrival
    s = chain.instruct("w1", "pick up the orange thing", [{"skill_id": "pick_stand"}],
                       capture=lambda cfg: synthetic_capture((0.40, 0.0, 1.00), size_m=WIDE, cfg=cfg))
    run_dir = chain.tree / "runs/real/w1"
    assert (s["press_step"], s["hand_schedule"], s["hand_steps"], s["plan"]["variant"]) == ("step0", "step0/hand_schedule.json", [], "two_hand")
    sched = json.loads((run_dir / s["hand_schedule"]).read_text())
    t, t_open = s["plan"]["export"]["grasp_time_s"], s["plan"]["export"]["release_time_s"]
    assert sched["arm"] == "both" and sched["before"] == [{"hand": h, "action": "open"} for h in ("left", "right")]
    assert sched["actions"] == [{"t_s": t, "frame": round(t * 50), "hand": h, "action": "grasp", "grasp": "clamp"} for h in ("left", "right")] \
        + [{"t_s": t_open, "frame": round(t_open * 50), "hand": h, "action": "release"} for h in ("left", "right")]

    motion, hd, out = _pushed_motion(chain, "w1")
    assert sorted(os.listdir(hd)) == ["hand_schedule.json"] and json.loads((hd / "hand_schedule.json").read_text()) == sched
    assert "  before the motion: left open\n  before the motion: right open\n" in out
    assert [f"{t:.2f} s (frame {round(t * 50)}): {h} grasp (clamp)" in out for h in ("left", "right")] == [True, True]

    chain.squeeze_after = {h: t - 1.0 for h in felt}                         # the arms close on the box just before the dwell
    res = chain.run("run", "w1", AH_ROBOT_ZMQ_PORT=arrival.port)
    assert arrival.msg == _load_robot("stream_motion").pose_message(str(motion))[0]
    assert arrival.hands == {"left": OPEN, "right": OPEN}                    # both opened before the motion went out
    config = ["--config", str(chain.tools / "gripper.json")]
    assert chain.calls("gripper.py") == [["open", "--hand", "left", *config], ["open", "--hand", "right", *config]]
    assert chain.calls("stream_motion.py") == [[str(motion), "--port", arrival.port, "--manager", "--hands", str(hd / "hand_schedule.json"),
                                               "--hand-out", str(hd)]]
    assert not chain.calls("hand_skill.py") and abs(_track_call(chain, hd) - arrival.t) < 0.1
    assert "hands: 4 timed action(s) from" in res.stdout and "; set before the motion: left open, right open" in res.stdout

    result = json.loads((hd / "hand_result.json").read_text())
    by_hand = {g["hand"]: g for g in result["grasps"]}
    paddle = result["preshaped"]["left"]["angle"]
    assert {h: (p["grasp_type"], p["reached"], p["idle_ok"], p["angle"]) for h, p in result["preshaped"].items()} == {
        "left": ("clamp", True, True, paddle), "right": ("clamp", True, True, paddle)}
    assert {h: (g["grasp_type"], g["together_with"], g["t_s"]) for h, g in by_hand.items()} == {
        "left": ("clamp", "right", t), "right": ("clamp", "left", t)}        # one grasp on both hands
    assert by_hand["left"]["late_s"] == by_hand["right"]["late_s"] and 0.0 <= by_hand["left"]["late_s"] <= DEFAULT_MAX_LATE_S
    assert (result["planned"], result["fired"], result["stopped_early"]) == (4, 4, False)
    # the fake hands themselves, on the test's clock: paddles from the start, open again when the box is back down
    shaped = {h: arrival.reached(paddle, h) for h in ("left", "right")}
    opened = {h: arrival.left(paddle, h) for h in ("left", "right")}
    releases = [e for e in result["events"] if e["event"] == "release"]
    print(f"measured ({len(felt)} hand(s) pressed): grasp planned {t:.2f} s, late_s {by_hand['left']['late_s']:.3f}, verdict "
          f"{by_hand['left']['wall'] - arrival.t:.2f} s after the send; release planned {t_open:.2f} s, late_s "
          f"{[r['late_s'] for r in releases]}; paddles from {shaped} to {opened} s after the send")
    assert max(shaped.values()) < t - 1.0 and [r["hand"] for r in releases] == ["left", "right"]   # paddles before the squeeze
    assert chain.angles("left")[:5] == chain.angles("right")[:5] == [1000] * 5

    chain.controller_logs()
    review = chain.run("review", "w1")
    report = json.loads((run_dir / "step0/hand_review.json").read_text())
    assert [(p["hand"], p["grasp_type"], p["reached"], p["idle_ok"]) for p in report["preshapes"]] == [
        ("left", "clamp", True, True), ("right", "clamp", True, True)]
    assert [(g["hand"], g["grasp_type"], g["together_with"]) for g in report["grasps"]] == [("left", "clamp", "right"), ("right", "clamp", "left")]
    if len(felt) == 2:
        assert res.returncode == 0, res.stderr + res.stdout
        assert result["exit_code"] == 0 and by_hand["left"]["held"] and by_hand["right"]["held"]
        assert t <= by_hand["left"]["wall"] - arrival.t <= t + DEFAULT_MAX_LATE_S + 0.5      # held as soon as it fired
        late = {r["hand"]: r["late_s"] for r in releases}
        # the tool opens both hands at the same time: each fires and is seen leaving the paddle within the limit
        assert all(0.0 <= late[h] <= DEFAULT_MAX_LATE_S and t_open - 0.1 <= opened[h] <= t_open + DEFAULT_MAX_LATE_S
                   for h in ("left", "right")), (late, opened)
        for h, o in (("left", "right"), ("right", "left")):                  # hand_run.py says what the tool reports
            assert f"  {h} pre-shaped for clamp at the start: reached, idle-force check passed" in res.stdout
            assert f"  t={t:6.2f} s  {h} grasp (clamp) together with {o}: HELD, {by_hand[h]['late_s']:.2f} s late" in res.stdout
        assert review.returncode == 0, review.stderr + review.stdout
        assert "HAND REVIEW PASS: 4/4 actions fired" in review.stdout
        assert f"left grasp (clamp) at {t:.2f} s HELD together with right" in review.stdout
        assert "right pre-shape (clamp) at the start: reached" in review.stdout and report["passed"]
    else:                                                                    # held on both or on neither
        assert res.returncode != 0 and "HAND TOOL FAILED: exited with code 1. THE MOTION WAS ALREADY SENT" in res.stderr
        assert result["exit_code"] == 1 and not by_hand["left"]["held"] and not by_hand["right"]["held"]
        # the tool waits for contact until shortly before the release, not the library's hold_wait_s, and says so;
        # both hands then open on time
        wait = json.loads((chain.tools / "hand_grasps.json").read_text())["grasps"]["clamp"]["hold_wait_s"]
        cut, why = by_hand["right"]["wait_s"], f"no contact within {by_hand['right']['wait_s']:g} s, the wait cut short by the schedule (left release at {t_open:.2f} s)"
        assert 0.0 < cut < min(wait, t_open - t) and by_hand["right"]["reason"] == why
        assert by_hand["left"]["wait_cut_short"] == by_hand["right"]["wait_cut_short"] == \
            f"the schedule has left release at {t_open:.2f} s; the library's hold_wait_s is {wait:g} s"
        assert all(0.0 <= r["late_s"] <= DEFAULT_MAX_LATE_S for r in releases), [r["late_s"] for r in releases]
        assert f"  t={t:6.2f} s  right grasp (clamp) together with left: NOT HELD ({why})" in res.stdout
        assert f"  t={t:6.2f} s  left grasp (clamp) together with right: NOT HELD (the other hand has no contact)" in res.stdout
        assert review.returncode != 0 and not report["passed"] and "HAND REVIEW FAIL" in review.stdout
        assert report["problems"] == [f"left grasp at {t:.2f} s did not hold (the other hand has no contact)",
                                      f"right grasp at {t:.2f} s did not hold ({why})"]
        print("review problems:", report["problems"])
