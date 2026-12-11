"""Task-loop motion track (src/agentic_humanoids/taskloop/motion): generation through API-1 (in-process, FakeGenerator
standing in for DreamControl), IK correction, export checks, and the executor against a FAKE robot (a stand-in ssh that
runs commands locally, fake pgrep / ps / tmux / stream_motion.py). No robot, no GPU, no network.

    PYTHONPATH=src .envs/sonic/bin/python -m pytest -q tests/unit/test_taskloop_motion.py
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import threading
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.motiongen.api import LoadedModels
from agentic_humanoids.motiongen.generators.fake import FakeGenerator
from agentic_humanoids.real.bringup_config import BringupConfig
from agentic_humanoids.real.robot_link import FAKE_SSH_SCRIPT, RobotLink
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.fakes import FakeMonitor, FakeStateReader
from agentic_humanoids.taskloop.interfaces import (DCMotionSpec, ExploreMove, Executor, MonitorBreach, Monitor, MotionGenerator,
                                                   RobotStateObs, WalkSpec)  # fmt: skip
from agentic_humanoids.taskloop.motion import DreamControlGenerator, PoseTracker, SonicExecutor, SonicMonitor
from agentic_humanoids.taskloop.motion.backends import GenerationUnavailable, InprocBackend, ServiceBackend
from agentic_humanoids.taskloop.motion.config import load_motion_config
from agentic_humanoids.taskloop.motion.monitor import evaluate_sample
from agentic_humanoids.taskloop.motion.request import plan_request

REACH = DCMotionSpec(text="a person stands in place and grasps the bottle with the right hand", kind="reach",
                     target_rb=(0.45, -0.15, 0.85), hand="right", standoff_m=0.06, grasp_type="power")


def _gen(tmp_path, mc=None, tracker=None) -> DreamControlGenerator:
    be = InprocBackend(LoadedModels(engine=None, generators={"dreamcontrol": FakeGenerator()}),
                       cfg={"generation": {"out_dir": str(tmp_path / "api1")}})
    return DreamControlGenerator(TaskloopConfig(), mc or load_motion_config(), backend=be, out_dir=tmp_path / "motions",
                                 run_tag="t", hosts={}, tracker=tracker or PoseTracker.controller_default())


def test_protocols_are_implemented():
    assert isinstance(DreamControlGenerator(backend=InprocBackend(), hosts={}), MotionGenerator)
    assert isinstance(SonicExecutor(None, None, hosts={}), Executor)
    assert isinstance(SonicMonitor(FakeStateReader()), Monitor)


def test_request_puts_the_inspire_palm_at_the_standoff_point():
    mc = load_motion_config()
    left_top = DCMotionSpec(text="grasp the cup from above", kind="reach", target_rb=(0.4, 0.2, 0.8), standoff_m=0.05,
                            grasp_type="top", goal_shift_rb=(0.01, 0.0, 0.0))
    p = plan_request(left_top, mc)
    assert p.hand == "left" and p.skill_id == "pick_top_table" and p.request.end_effector == "left_rubber_hand"
    assert np.allclose(p.palm_goal_rb, (0.41, 0.2, 0.85))                   # 5 cm above along -approach (down)
    assert np.allclose(p.aim_rb, (0.41, 0.2, 0.85 + 0.1611 - 0.0415))     # rubber tip one palm offset further up
    assert "prompt" not in p.request.options and p.notes                  # pick_top_table takes no request prompt
    free = plan_request(DCMotionSpec(text="a person stands up straight", kind="posture"), mc)
    assert free.skill_id == "free_motion" and free.request.text == "a person stands up straight" and free.request.target is None


def test_generate_reach_live_through_api1_and_export(tmp_path):
    g = _gen(tmp_path)
    feas = asyncio.run(g.feasibility(REACH))
    assert feas.ok, feas.reasons
    m = asyncio.run(g.generate(REACH))
    meta = json.loads(Path(m.meta_path).read_text())
    assert m.source == "dreamcontrol" and m.host == "inproc" and m.fps == 50.0
    assert m.ok, m.checks.messages
    assert meta["skill_id"] == "pick_side_table" and meta["request"]["options"]["mode"] == "live"
    assert meta["start_q_mj"] == [round(x, 6) for x in g.tracker.held.q]          # starts at the held pose
    ref = Path(meta["reference_dir"])
    jp = np.loadtxt(ref / "joint_pos.csv", delimiter=",", skiprows=1)
    assert jp.shape == (m.n_frames, 29) and (ref / "body_quat.csv").exists()
    assert m.checks.peak_joint_speed_rad_s <= m.checks.max_joint_speed_rad_s


def test_whole_body_clip_that_does_not_move_as_asked_is_resampled_then_refused(tmp_path):
    dc = load_motion_config().walk.model_copy(update={"backend": "dreamcontrol"})  # the DreamControl walk path itself
    g = _gen(tmp_path, mc=load_motion_config().model_copy(update={"walk": dc}))
    m = asyncio.run(g.generate(DCMotionSpec(text="a person walks forward", kind="walk", walk=WalkSpec(dx_m=0.5))))
    assert not m.ok
    assert sum(s.startswith("seed ") for s in m.checks.messages) == 3 and "no clip within" in m.checks.messages[-1]   # R12: 3 seeds
    seeds = [c["spec"]["seed"] for c in g.calls if c["tool"] == "generate"]
    assert seeds == [None]


def test_ik_correct_inside_the_hero_window(tmp_path):
    g = _gen(tmp_path)
    base = asyncio.run(g.generate(DCMotionSpec(text="a person stands still", kind="posture")))
    c = asyncio.run(g.ik_correct((0.0, 0.03, -0.02), "right", base=base))
    assert c.source == "ik_correction" and c.ok, c.checks.messages
    assert c.spec.attempt_of == base.spec.fingerprint() and c.spec.fingerprint() != base.spec.fingerprint()
    assert np.allclose(c.spec.goal_shift_rb, (0.0, -0.048, 0.032))
    meta = json.loads(Path(c.meta_path).read_text())
    assert meta["ik"]["residual_m"] < 0.005 and meta["start_q_mj"] == [round(x, 6) for x in g.tracker.held.q]
    q = np.loadtxt(Path(meta["reference_dir"]) / "joint_pos.csv", delimiter=",", skiprows=1)
    assert np.ptp(q[:, :12], axis=0).max() == 0.0                                  # IsaacLab order, but legs still anyway
    assert not asyncio.run(g.ik_correct((0.005, 0.0, 0.0), "right")).ok           # < pass_m: nothing to correct


def test_planner_walk_backend(tmp_path):
    mc = load_motion_config().model_copy(update={"walk": load_motion_config().walk.model_copy(update={"backend": "planner"})})
    g = _gen(tmp_path, mc=mc)
    m = asyncio.run(g.generate(DCMotionSpec(text="walk", kind="walk", walk=WalkSpec(dx_m=0.4))))
    assert m.ok and m.source == "sonic_planner" and json.loads(Path(m.npz_path).read_text())["displacement_m"] == [0.4, 0.0]
    t = asyncio.run(g.generate(DCMotionSpec(text="turn", kind="walk", walk=WalkSpec(dyaw_deg=30))))
    assert t.ok and t.source == "sonic_planner" and json.loads(Path(t.npz_path).read_text())["kind"] == "turn"  # turn in place
    assert load_motion_config().walk.backend == "planner" and load_motion_config().walk.fallback_dreamcontrol  # planner first
    both = asyncio.run(g.generate(DCMotionSpec(text="walk and turn", kind="walk", walk=WalkSpec(dx_m=0.4, dyaw_deg=30))))
    assert both.source == "dreamcontrol" and "DreamControl fallback" in " ".join(json.loads(Path(both.meta_path).read_text())["notes"]
                                                                                if both.ok else both.checks.messages)
    g2 = _gen(tmp_path / "nf", mc=mc.model_copy(update={"walk": mc.walk.model_copy(update={"fallback_dreamcontrol": False})}))
    nf = asyncio.run(g2.generate(DCMotionSpec(text="walk and turn", kind="walk", walk=WalkSpec(dx_m=0.4, dyaw_deg=30))))
    assert not nf.ok and "cannot turn" in nf.checks.messages[0]


# ---------------------------------------------------------------------------------------------------- fake robot
class Gate:
    def __init__(self, answer=True):
        self.answer, self.asked = answer, []

    async def ask_async(self, tool, args, summary, details=None, always=False):
        self.asked.append({"tool": tool, "details": details, "always": always})
        return self.answer, None if self.answer else "no"


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    async def sleep(self, dt):
        self.t += dt


@pytest.fixture
def robot(tmp_path, monkeypatch):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    log = tmp_path / "robot.log"

    def script(name, body):
        p = bin_ / name
        p.write_text("#!/usr/bin/env bash\n" + body + "\n")
        p.chmod(stat.S_IRWXU)

    script("ssh", FAKE_SSH_SCRIPT.split("\n", 1)[1])
    script("pgrep", "exit 0")
    script("ps", "echo 'g1_deploy_onnx_ --input-type zmq_manager'")
    script("tmux", f'echo "tmux $*" >> {log}')
    rdir = tmp_path / "robot"
    (rdir / "ah_tools").mkdir(parents=True)
    (rdir / "ah_tools" / "stream_motion.py").write_text(
        f"import sys, os\nopen({str(log)!r}, 'a').write('stream ' + ' '.join(sys.argv[1:]) + ' ' + str(len(os.listdir(sys.argv[1]))) + '\\n')\n")
    (rdir / "ah_tools" / "sonic_planner.py").write_text(f"import sys\nopen({str(log)!r}, 'a').write('planner ' + ' '.join(sys.argv[1:]) + '\\n')\n")
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    hosts = {"AH_ROBOT_DIR": str(rdir), "AH_ROBOT_DEPLOY_DIR": str(rdir / "deploy")}
    return {"ssh": str(bin_ / "ssh"), "hosts": hosts, "log": log, "rdir": rdir}


class RefReader:
    """Proprioception that tracks the streamed reference perfectly (reads it at the monitor's clock)."""

    def __init__(self, clk):
        self.clk, self.mon, self.ref = clk, None, None

    async def read(self):
        if self.ref is None:
            self.ref = self.mon.ref
        i = min(len(self.ref) - 1, max(0, int((self.clk() - self.mon.t0) * 50.0)))
        return RobotStateObs(stamp=self.clk(), q=[float(x) for x in self.ref[i]])


def _run_exec(robot, tmp_path, motion_spec, gate, monitor=None, tracker=None, clk=None, reader=None, no_monitor=False):
    tracker = tracker or PoseTracker.controller_default()
    if monitor is None and reader is None and not no_monitor:
        monitor = FakeMonitor()
    g = _gen(tmp_path, tracker=tracker)
    clk = clk or Clock()

    async def go():
        m = await g.generate(motion_spec)
        async with RobotLink("u@robot", BringupConfig(), ssh=robot["ssh"]) as link:
            ex = SonicExecutor(link, gate, tracker=tracker, hosts=robot["hosts"], sleep=clk.sleep, clock=clk, reader=reader)
            return m, ex, await ex.approve_and_stream(m, "test motion", {"expect_contact": False}, monitor=monitor)

    return asyncio.run(go())


def test_executor_asks_always_copies_verified_streams_with_manager_and_moves_the_held_pose(robot, tmp_path):
    gate = Gate(True)
    tracker = PoseTracker.controller_default()
    clk = Clock()
    reader = RefReader(clk)
    mon = SonicMonitor(reader, TaskloopConfig(), load_motion_config(), clock=clk, stamp_clock=clk)
    reader.mon = mon
    m, ex, r = _run_exec(robot, tmp_path, DCMotionSpec(text="a person stands still", kind="posture"), gate, mon, tracker, clk)
    assert r.approved and r.streamed and r.completed and r.stop == "none", r
    assert gate.asked[0]["always"] is True and gate.asked[0]["details"]["moves_robot"] is True
    remote = Path(robot["hosts"]["AH_ROBOT_DEPLOY_DIR"]) / "reference" / "ah_taskloop" / m.motion_id
    assert sorted(p.name for p in remote.iterdir()) == sorted(p.name for p in Path(json.loads(Path(m.meta_path).read_text())["reference_dir"]).iterdir())
    line = robot["log"].read_text().strip().splitlines()[-1]
    assert line == f"stream {remote} --port 5556 --manager 6"
    assert "sha256 verified" in r.logs["copy"] and tracker.held.source == m.motion_id
    assert mon.samples > 0.9 * m.duration_s * 50 and mon.ref is not None   # watched the whole motion at poll_hz


def test_executor_rejection_sends_nothing(robot, tmp_path):
    m, ex, r = _run_exec(robot, tmp_path, DCMotionSpec(text="a person stands still", kind="posture"), Gate(False))
    assert not r.approved and r.stop == "rejected" and not robot["log"].exists()
    assert not (Path(robot["hosts"]["AH_ROBOT_DEPLOY_DIR"])).exists()


def test_executor_refuses_a_motion_that_does_not_start_at_the_held_pose(robot, tmp_path):
    tracker = PoseTracker.controller_default()
    g = _gen(tmp_path, tracker=tracker)
    m = asyncio.run(g.generate(DCMotionSpec(text="a person stands still", kind="posture")))
    tracker.hold([0.3] * 29, (1.0, 0.0, 0.0, 0.0), "other")                 # the robot moved on since
    gate = Gate(True)
    r = asyncio.run(SonicExecutor(None, gate, tracker=tracker, hosts=robot["hosts"]).approve_and_stream(m, "x", monitor=FakeMonitor()))
    assert r.stop == "error" and "regenerate" in r.note and gate.asked == []


def test_monitor_breach_soft_stops_and_resets_the_held_pose(robot, tmp_path):
    tracker = PoseTracker.controller_default()
    br = MonitorBreach(monitor="tilt", value=15.0, threshold=12.0, t_s=0.9, detail="IMU tilt 15.0 deg")
    m, ex, r = _run_exec(robot, tmp_path, DCMotionSpec(text="a person stands still", kind="posture"), Gate(True),
                         FakeMonitor([None, None, br]), tracker)
    assert r.stop == "monitor" and r.breach.monitor == "tilt" and not r.completed
    assert "tmux send-keys -t ah_sonic C-c" in robot["log"].read_text()
    assert ex.soft_stops[0]["sent"] and tracker.held.source == "controller_default"


def test_stream_failure_soft_stops_and_counts_as_moved(robot, tmp_path):
    """Review fix: stream_motion.py failing after it may have sent frames -> soft stop, streamed=True, held pose reset."""
    (robot["rdir"] / "ah_tools" / "stream_motion.py").write_text("import sys\nsys.exit(3)\n")
    tracker = PoseTracker.controller_default()
    m, ex, r = _run_exec(robot, tmp_path, DCMotionSpec(text="a person stands still", kind="posture"), Gate(True), tracker=tracker)
    assert r.stop == "error" and r.streamed and not r.completed and "soft-stopped" in r.note
    assert ex.soft_stops and "stream_motion.py failed" in ex.soft_stops[0]["reason"]
    assert "tmux send-keys -t ah_sonic C-c" in robot["log"].read_text() and tracker.held.source == "controller_default"


def test_stale_planner_without_release_does_not_soft_stop(robot, tmp_path):
    """2026-12-11: the robot's sonic_planner.py (another branch's copy) had no 'release'; argparse refused it, nothing
    was sent, yet every motion soft-stopped SONIC. Now: error result, robot untouched, no Ctrl-C, held pose kept."""
    (robot["rdir"] / "ah_tools" / "sonic_planner.py").write_text(
        "import argparse\nap = argparse.ArgumentParser()\nap.add_argument('cmd', choices=['start', 'walk', 'idle', 'stop'])\n"
        "ap.add_argument('--port')\nap.parse_args()\n")
    tracker = PoseTracker.controller_default()
    m, ex, r = _run_exec(robot, tmp_path, DCMotionSpec(text="a person stands still", kind="posture"), Gate(True), tracker=tracker)
    assert r.stop == "error" and not r.streamed and not r.completed, r
    assert "NOTHING was sent" in r.note and "invalid choice: 'release'" in r.note
    assert ex.soft_stops == [] and (not robot["log"].exists() or "C-c" not in robot["log"].read_text())
    assert not any("soft stop" in h for h in tracker.history), tracker.history


def test_no_monitor_is_refused_and_a_hung_reader_soft_stops(robot, tmp_path):
    """Review fixes: no monitor and no reader -> refused before the card; the executor's own SonicMonitor on a reader
    that hangs counts 'stale_state' samples and soft-stops."""
    gate = Gate(True)
    m, ex, r = _run_exec(robot, tmp_path, DCMotionSpec(text="a person stands still", kind="posture"), gate, no_monitor=True)
    assert r.stop == "error" and "no runtime monitor" in r.note and gate.asked == [] and not robot["log"].exists()

    class Hang:
        async def read(self):
            await asyncio.sleep(30)

    mc = load_motion_config()
    m, ex, r = _run_exec(robot, tmp_path / "b", DCMotionSpec(text="a person stands still", kind="posture"), Gate(True), reader=Hang())
    assert r.stop == "monitor" and r.breach.monitor == "stale_state" and r.breach.threshold == mc.monitors.read_timeout_s
    assert ex.soft_stops and ex.soft_stops[0]["sent"]


def test_monitor_flags_an_old_snapshot_and_a_missing_reference(tmp_path):
    t = [0.0]
    old = FakeStateReader([RobotStateObs(stamp=100.0, q=[0.0] * 29)])
    mon = SonicMonitor(old, TaskloopConfig(), load_motion_config(), clock=lambda: t[0], stamp_clock=lambda: 105.0)
    g = _gen(tmp_path)
    m = asyncio.run(g.generate(DCMotionSpec(text="a person stands still", kind="posture")))
    asyncio.run(mon.start(m))
    t[0] = 1.0
    assert asyncio.run(mon.poll()) is None and asyncio.run(mon.poll()).monitor == "stale_state"
    meta = json.loads(Path(m.meta_path).read_text())
    (Path(meta["reference_dir"]).parents[1] / "reference_q.npz").unlink()
    with pytest.raises(FileNotFoundError):
        asyncio.run(mon.start(m))


def test_held_pose_drops_the_turn_yaw_so_feasibility_matches_the_default(tmp_path):
    """Review fix: after a whole-body clip that turned, the held root_quat keeps no yaw (robot_base re-anchors)."""
    import math

    tracker = PoseTracker.controller_default()
    g = _gen(tmp_path, tracker=tracker)
    before = asyncio.run(g.feasibility(REACH))
    tracker.hold(tracker.held.q, (math.cos(math.radians(15)), 0.0, 0.0, math.sin(math.radians(15))), "turn 30")
    after = asyncio.run(g.feasibility(REACH))
    assert tracker.held.root_quat == (1.0, 0.0, 0.0, 0.0)
    assert after.ok == before.ok and after.reasons == before.reasons


def test_ik_correct_error_is_against_the_palm_goal_not_the_object(tmp_path):
    """Review fix: a reach whose measured palm equals its palm goal (at the standoff) has nothing to correct."""
    g = _gen(tmp_path)
    r = asyncio.run(g.generate(REACH))
    goal = json.loads(Path(r.meta_path).read_text())["palm_goal_rb"]
    obj_err = tuple(p - t for p, t in zip(goal, REACH.target_rb))                 # palm - object: the 6 cm standoff
    c = asyncio.run(g.ik_correct(obj_err, "right", base=r, palm_rb=tuple(goal)))
    assert not c.ok and "nothing to correct" in c.checks.messages[0]


def test_real_approval_gate_shows_the_card_with_approval_mode_off(robot, tmp_path):
    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.real.approval import ApprovalGate, set_mode, write_answer

    run = tmp_path / "run"
    sink = MemorySink()
    gate = ApprovalGate(EventEmitter(sink, "r"), run, default_on=False, poll_s=0.01, ui_url="")
    set_mode(run, False)
    threading.Timer(0.3, lambda: write_answer(run, "a0", "approved")).start()
    m, ex, r = _run_exec(robot, tmp_path, DCMotionSpec(text="a person stands still", kind="posture"), gate)
    req = [e for e in sink.events if e.kind == "approval_request"][0]
    assert r.completed and req.details["moves_robot"] is True and "approval" in req.details


def test_tracking_monitor_tolerates_stream_latency_within_the_window():
    cfg, mc = TaskloopConfig(), load_motion_config()
    ref = np.zeros((200, 29))
    ref[100:, 25] = 1.0                                          # right elbow steps at t = 2.0 s
    s = RobotStateObs(stamp=0, q=[0.0] * 25 + [1.0] + [0.0] * 3)
    assert evaluate_sample(s, 1.8, ref, cfg, mc) is None          # 0.2 s early: inside tracking_window_s 0.3
    assert evaluate_sample(s, 1.5, ref, cfg, mc).monitor == "tracking"


def test_service_backend_starts_the_server_only_when_none_answers():
    class Client:
        def __init__(self, up):
            self.up, self.n = up, 0

        def health(self):
            self.n += 1
            return {"ready": True} if self.up or self.n > 1 else __import__("agentic_humanoids.common.errors", fromlist=["x"]).service_unavailable("down")

        def close(self):
            pass

    class Starter:
        def __init__(self):
            self.started = 0

        async def start(self):
            self.started += 1
            return "started"

        async def stop(self):
            pass

    cfg, mc = TaskloopConfig(), load_motion_config()
    s = Starter()
    asyncio.run(ServiceBackend("http://x", cfg, mc, server=s, host="local", client=Client(True)).ensure())
    assert s.started == 0
    b = ServiceBackend("http://x", cfg, mc, server=s, host="local", client=Client(False))
    asyncio.run(b.ensure())
    assert s.started == 1 and b.notes == ["started"]
    off = mc.model_copy(update={"api1": mc.api1.model_copy(update={"autostart": False})})
    with pytest.raises(GenerationUnavailable):
        asyncio.run(ServiceBackend("http://x", cfg, off, server=s, host="local", client=Client(False)).ensure())


def test_explore_look_lower_spec_is_bounded_before_generation(tmp_path):
    g = _gen(tmp_path)
    f = asyncio.run(g.feasibility(DCMotionSpec(text="x", kind="posture", explore=ExploreMove(kind="look_lower", magnitude=0.4))))
    assert not f.ok and "max_look_lower_m" in f.reasons[0]


def test_explore_steps_turns_and_postures_go_to_the_sonic_planner(tmp_path):
    """walk.explore_translate / explore_turn / explore_posture: planner: an explore step back / sidestep is a
    closed-loop planner walk, a turn a planner turn in place, look lower a squat (stand tall: stand); no DreamControl
    request for any of them."""
    import asyncio
    import json

    from agentic_humanoids.taskloop.interfaces import DCMotionSpec, ExploreMove
    from agentic_humanoids.taskloop.motion.backends import InprocBackend
    from agentic_humanoids.taskloop.motion.generator import DreamControlGenerator, explore_step_walk

    class Counting(InprocBackend):
        n = 0

        async def generate(self, req, timeout_s=None):
            Counting.n += 1
            return await super().generate(req, timeout_s)

    g = DreamControlGenerator(backend=Counting(), out_dir=tmp_path, hosts={})
    back = asyncio.run(g.generate(DCMotionSpec(text="step back", kind="explore", explore=ExploreMove(kind="back", magnitude=0.2))))
    assert back.source == "sonic_planner" and back.ok and Counting.n == 0
    plan = json.loads(open(back.npz_path).read())
    assert plan["displacement_m"] == [-0.2, 0.0] and plan["segments"][0]["movement"][:2] == [-1.0, 0.0]
    side = explore_step_walk(DCMotionSpec(text="x", kind="explore", explore=ExploreMove(kind="sidestep", magnitude=0.15)))
    assert (side.dx_m, side.dy_m) == (0.0, 0.15)  # + = left
    assert explore_step_walk(DCMotionSpec(text="x", kind="explore", explore=ExploreMove(kind="turn", magnitude=25))) is None
    assert explore_step_walk(DCMotionSpec(text="x", kind="posture", explore=ExploreMove(kind="look_lower", magnitude=0.1))) is None
    turn = asyncio.run(g.generate(DCMotionSpec(text="turn left", kind="explore", explore=ExploreMove(kind="turn", magnitude=25))))
    tp = json.loads(open(turn.npz_path).read())
    assert turn.source == "sonic_planner" and turn.ok and Counting.n == 0
    assert tp["kind"] == "turn" and tp["turn_deg"] == 25.0 and tp["closed_loop"]["tol_deg"] == 6.0 and tp["step_deg"] == 30.0
    low = asyncio.run(g.generate(DCMotionSpec(text="look lower", kind="explore", explore=ExploreMove(kind="look_lower", magnitude=0.2))))
    lp = json.loads(open(low.npz_path).read())
    assert low.ok and lp["kind"] == "posture" and lp["posture"] == "squat" and lp["mode"] == 4 and lp["height_m"] == 0.589
    tall = asyncio.run(g.generate(DCMotionSpec(text="stand tall", kind="explore", explore=ExploreMove(kind="stand_tall", magnitude=0))))
    assert json.loads(open(tall.npz_path).read())["posture"] == "stand" and Counting.n == 0
    deep = asyncio.run(g.generate(DCMotionSpec(text="x", kind="explore", explore=ExploreMove(kind="look_lower", magnitude=0.25))))
    assert json.loads(open(deep.npz_path).read())["height_m"] == 0.539  # standing 0.789 - 0.25, above min_height_m 0.5


def test_generate_stage_names_the_motion_source():
    """The UI's generate stage says which engine made the motion: DreamControl, SONIC planner or IK correction."""
    import asyncio

    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.taskloop.interfaces import DCMotionSpec, ExploreMove
    from agentic_humanoids.taskloop.loop_events import LoopEvents
    from agentic_humanoids.taskloop.motion.backends import InprocBackend
    from agentic_humanoids.taskloop.motion.generator import DreamControlGenerator

    import tempfile

    g = DreamControlGenerator(backend=InprocBackend(), out_dir=tempfile.mkdtemp(), hosts={})
    turn = asyncio.run(g.generate(DCMotionSpec(text="turn", kind="explore", explore=ExploreMove(kind="turn", magnitude=30))))
    s = MemorySink()
    ev = LoopEvents(EventEmitter(s, "r"))
    cid = ev.tool_start(1, "explore", {"object": "bottle"})
    ev.motion(cid, "explore", turn)
    st = [e for e in s.events if e.kind == "skill_stage"][-1]
    assert st.title == "SONIC planner" and "sonic_planner" in st.summary


# ---------------------------------------------------------------------------------------------- walk trimming
def test_trimmed_walk_matches_the_request_ends_standing_in_double_support_and_passes_export(tmp_path):
    """An overshooting walk (synthetic, 0.15 m steps, 0.83 m in all) asked 0.24 m: cut at the double-support frame whose
    standing end matches, blended to standing and held; same what-was-asked tolerance, export checks pass."""
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.taskloop.motion.export import HeldPose, export_motion
    from agentic_humanoids.taskloop.motion.generator import _off_request, clip_displacement
    from agentic_humanoids.taskloop.motion.trim import demo_walk, double_support, trim_walk

    mc = load_motion_config()
    qd = load_real_config().export.controller_default_q_mj
    m = demo_walk()
    want = (0.24, 0.0, 0.0, 0.0)
    assert _off_request(clip_displacement(m.q, m.root_pos, m.root_quat), want, mc)          # the full clip is refused
    r = trim_walk(m, want, mc.walk.trim, qd, mc.export.slow_down_factor)
    assert r.ok, r.reason
    t = r.motion
    got = clip_displacement(t.q, t.root_pos, t.root_quat)
    assert abs(got[0] - 0.24) <= mc.walk.trim.match_tol_m and abs(got[1]) < 0.02 and abs(got[2]) < 2.0
    assert not _off_request(got, want, mc)
    assert r.n_kept == r.cut_frame + 1 - r.dropped_start < r.n_original and t.num_frames == r.n_total
    assert double_support(t.q, t.root_pos, t.root_quat, t.fps, mc.walk.trim)[r.n_kept - 1:].all()   # feet down from the cut
    hold = int(round(mc.walk.trim.hold_s / mc.export.slow_down_factor * t.fps))
    assert np.ptp(t.q[-hold:], axis=0).max() == 0.0 and np.ptp(t.root_pos[-hold:], axis=0).max() == 0.0  # at rest
    assert np.abs(t.q[-1, 12:] - np.asarray(qd)[12:]).max() < 1e-5                  # controller default upper body
    assert abs(float(t.root_quat[-1, 0]) - 1.0) < 1e-6                              # upright, facing forward
    ex = export_motion(t, HeldPose(list(qd)), "walk", tmp_path, "w0", mc, writer="builtin")
    assert ex.checks.ok, ex.checks.messages


def test_trim_refuses_when_no_double_support_cut_is_close_enough():
    """A request between two stances (0.15 m: stances end at 0.08 / 0.23 m) with a tight tolerance is not trimmed, and
    a cut short of the request never 'passes' it when min_progress_frac asks for all of it."""
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.taskloop.motion.trim import demo_walk, trim_walk

    mc = load_motion_config()
    qd = load_real_config().export.controller_default_q_mj
    m = demo_walk()
    r = trim_walk(m, (0.15, 0.0, 0.0, 0.0), mc.walk.trim.model_copy(update={"match_tol_m": 0.05}), qd)
    assert not r.ok and r.motion is None and "no double-support cut within 0.05 m" in r.reason
    r2 = trim_walk(m, (0.30, 0.0, 0.0, 0.0), mc.walk.trim.model_copy(update={"min_progress_frac": 1.0}), qd)
    assert not r2.ok


def test_generator_trims_an_overshooting_dreamcontrol_walk_and_says_so(tmp_path):
    """End to end through the generator: API-1 returns a 0.83 m walk for a 0.24 m request; the clip is trimmed, passes the
    same check and the export, and the UI's generate stage says TRIMMED with frames kept / generated."""
    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.schemas import save_npz
    from agentic_humanoids.schemas.api import MotionResult
    from agentic_humanoids.taskloop.loop_events import LoopEvents
    from agentic_humanoids.taskloop.motion.trim import demo_walk

    p = save_npz(demo_walk(), tmp_path / "walk.npz")

    class WalkBackend:
        host = "fake"

        async def generate(self, req, timeout_s=None):
            return MotionResult(request_id=req.request_id, state="SUCCEEDED", motion_path=str(p))

        async def close(self):
            return None

    def cfg(backend: str, trim: bool):
        mc = load_motion_config()
        return mc.model_copy(update={"walk": mc.walk.model_copy(update={"backend": backend, "trim": mc.walk.trim.model_copy(
            update={"enabled": trim})})})  # fmt: skip

    spec = DCMotionSpec(text="walk 0.24 meters forward", kind="walk", walk=WalkSpec(dx_m=0.24))
    g = DreamControlGenerator(TaskloopConfig(), cfg("dreamcontrol", True), backend=WalkBackend(), out_dir=tmp_path / "motions",
                              run_tag="t", hosts={}, tracker=PoseTracker.controller_default())
    m = asyncio.run(g.generate(spec))
    assert m.ok, m.checks.messages
    assert m.trim and m.trim["ok"] and m.trim["n_kept"] < m.trim["n_original"] == 161
    assert json.loads(Path(m.meta_path).read_text())["walk_trim"]["cut_frame"] == m.trim["cut_frame"]
    s = MemorySink()
    LoopEvents(EventEmitter(s, "r")).motion(None, "walk", m)
    st = [e for e in s.events if e.kind == "skill_stage"][-1]
    assert "TRIMMED: kept" in st.summary and st.numbers["trim_original_frames"] == 161
    # planner first (the default): a walk that also turns is refused by the planner, the DreamControl fallback is trimmed
    turn = DCMotionSpec(text="walk 0.24 meters forward and turn 3 degrees", kind="walk", walk=WalkSpec(dx_m=0.24, dyaw_deg=3))
    f = asyncio.run(DreamControlGenerator(TaskloopConfig(), cfg("planner", True), backend=WalkBackend(), out_dir=tmp_path / "m3",
                                          run_tag="v", hosts={}).generate(turn))  # fmt: skip
    notes = json.loads(Path(f.meta_path).read_text())["notes"]
    assert f.ok and f.source == "dreamcontrol" and f.trim["ok"] and "DreamControl fallback" in notes[0]
    g2 = DreamControlGenerator(TaskloopConfig(), cfg("dreamcontrol", False), backend=WalkBackend(), out_dir=tmp_path / "m2",
                               run_tag="u", hosts={})  # fmt: skip
    r = asyncio.run(g2.generate(spec))
    assert not r.ok and r.trim is None and "no clip within" in r.checks.messages[-1]      # trimming off (default): refused as before
