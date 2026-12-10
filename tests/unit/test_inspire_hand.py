"""Tests for the Inspire hand bring-up tool (``scripts/real/robot/inspire_hand.py``) against the fake hand
(``inspire_hand_sim.py``): frame bytes checked against Unitree's driver source, then each wire protocol end to end.

Run (CPU, standard library only):
    python -m pytest tests/unit/test_inspire_hand.py -q
"""
from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

import pytest

ROBOT = Path(__file__).resolve().parents[2] / "scripts/real/robot"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROBOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ih, sim = _load("inspire_hand"), _load("inspire_hand_sim")


def test_serial_frames_match_unitree_driver():
    # dfx_inspire_service include/inspire.h: GetPosition, GetForce, ClearError and SetPosition for hand id 1
    assert ih.inspire_frame(1, 0x11, 1546, bytes([12])) == bytes.fromhex("eb900104110a060c32")
    assert ih.inspire_frame(1, 0x11, 1582, bytes([12])) == bytes.fromhex("eb900104112e060c56")
    assert ih.inspire_frame(1, 0x12, ih.REG_CLEAR_ERROR, bytes([1])) == bytes.fromhex("eb90010412ec030107")
    frame = ih.inspire_frame(1, 0x12, 1486, b"\xe8\x03" * 6)
    assert len(frame) == 20 and frame[:7] == bytes.fromhex("eb90010f12ce05") and frame[-1] == sum(frame[2:-1]) & 0xFF


def test_modbus_crc_known_vector():
    assert ih.crc16(bytes.fromhex("01030000000a")) == 0xCDC5   # sent as C5 CD


def test_bad_spec_is_rejected():
    with pytest.raises(ih.HandError):
        ih.parse_spec("usb:/dev/ttyUSB0")


@pytest.fixture(params=["tcp", "serial", "rtu", "serial+echo", "rtu+echo"])
def fake(request):
    """(fake hand, --hand spec) for each wire protocol, with and without an echoing RS-485 adapter."""
    hand = sim.FakeHand(stuck=["ring"])
    kind, _, echo = request.param.partition("+")
    if kind == "tcp":
        port, stop = sim.serve_tcp(hand)
        spec = f"right=tcp:127.0.0.1:{port}"
    else:
        path, stop = sim.serve_pty(hand, kind, echo=bool(echo))
        spec = f"right={kind}:{path}"
    yield hand, spec
    stop()


def test_read_write_roundtrip(fake):
    model, spec = fake
    hand = ih.Hand(spec)
    assert hand.proto.read_id() == 1
    assert hand.read("angle_act") == [1000] * 6 and hand.read("temp") == [30] * 6
    hand.write("speed_set", [1000] * 6)
    hand.write("angle_set", [900, -1, 800, 700, 600, 500])
    assert model.f["angle_set"] == [900, -1, 800, 700, 600, 500]
    act, status = ih.settle(hand, [0, 2, 3, 4, 5], [900, 1000, 800, 700, 600, 500], tol=5, timeout=3.0)
    assert act == [900, 1000, 800, 700, 600, 500] and status == [2] * 6
    with pytest.raises(ih.HandError):
        hand.write("angle_set", [1001] * 6)
    hand.close()


def test_wiggle_reports_each_joint_and_the_stuck_one(fake, tmp_path, capsys):
    model, spec = fake
    out = tmp_path / "wiggle.json"
    code = ih.main(["wiggle", "--yes", "--speed", "1000", "--hand", spec, "--json", str(out)])
    rows = json.loads(out.read_text())["hands"]["right"]
    assert code == 1 and [r["moved"] for r in rows] == [True, False, True, True, True, True]
    assert [r["reached"] for r in rows if r["moved"]] == [800] * 5 and all(r["back"] == 1000 for r in rows)
    assert rows[1]["status"] == 6 and model.f["speed_set"] == [1000] * 6
    text = capsys.readouterr().out
    assert "ring        1000 -> 1000 -> 1000  FAIL  (status 6 stalled)" in text and "WIGGLE FAIL right: 5/6" in text
    assert ih.main(["clear", "--hand", spec]) == 0 and model.clears == 2   # wiggle clears once on start


def test_move_needs_confirmation(fake, monkeypatch):
    model, spec = fake
    monkeypatch.setattr("sys.stdin", open("/dev/null"))
    assert ih.main(["move", "--pose", "close", "--hand", spec]) == 2 and model.f["angle_set"] == [1000] * 6
    assert ih.main(["move", "--pose", "half", "--speed", "1000", "--yes", "--hand", spec]) == 0
    assert model.f["angle_act"] == [500, 1000, 500, 500, 500, 500]   # ring is stuck


def test_no_hand_is_an_error_not_a_hang(capsys):
    assert ih.main(["status", "--hand", "tcp:127.0.0.1:1"]) == 2
    assert ih.main(["probe", "--tcp", "127.0.0.1:1"]) == 1 and "NO HAND FOUND" in capsys.readouterr().out


def test_calibrate_opens_the_hand_and_zeroes_idle_force(tmp_path):
    hand = sim.FakeHand(angles=(382, 219, 115, 175, 71, 981), force=(259, 276, 429, 538, 124, 69))
    port, stop = sim.serve_tcp(hand)
    args = ["--yes", "--speed", "1000", "--wait", "0.1", "--hand", f"right=tcp:127.0.0.1:{port}"]
    out = tmp_path / "cal.json"
    assert ih.main(["calibrate", *args, "--json", str(out)]) == 0
    res = json.loads(out.read_text())["hands"]["right"]
    assert res["angles"] == [1000] * 6 and res["force_before"] == [259, 276, 429, 538, 124, 69]
    assert res["force_after"] == [0] * 6 and hand.f["force_set"] == [1000] * 6
    stop()
    path, stop = sim.serve_pty(sim.FakeHand(), "serial")
    assert ih.main(["calibrate", "--yes", "--hand", f"serial:{path}"]) == 2   # not implemented for that protocol
    stop()


def test_grasp_closes_fingers_before_thumb_and_tells_held_from_empty(tmp_path, capsys):
    cube = sim.FakeHand(block={0: 420, 1: 400, 2: 380, 3: 410, 4: 500})   # an object under the fingers and thumb
    port, stop = sim.serve_tcp(cube)
    out = tmp_path / "grasp.json"
    args = ["grasp", "--yes", "--speed", "1000", "--json", str(out), "--hand", f"right=tcp:127.0.0.1:{port}"]
    assert ih.main(args) == 0 and "GRASP HELD right" in capsys.readouterr().out
    res = json.loads(out.read_text())["hands"]["right"]
    assert res["contact"] == [True, True, True, True, True, False] and res["angle_act"][:5] == [420, 400, 380, 410, 500]
    # every blocked joint ends commanded at its contact angle, well short of the force a full close builds (4000)
    assert cube.f["angle_set"] == [420, 400, 380, 410, 500, 0] and res["contact_angle"][:5] == [420, 400, 380, 410, 500]
    assert 150 <= max(res["peak_force"]) < 1500 and max(cube.f["force_act"]) < 1500
    stop()
    port, stop = sim.serve_tcp(sim.FakeHand())
    assert ih.main(["grasp", "--yes", "--speed", "1000", "--hand", f"right=tcp:127.0.0.1:{port}"]) == 1
    assert "GRASP EMPTY right: contact on no joint" in capsys.readouterr().out
    stop()


def test_fake_hand_force_keeps_rising_while_commanded_into_an_object():
    hand = sim.FakeHand(block={2: 380})   # what the contact stop prevents
    hand.f["speed_set"] = [1000] * 6
    hand.write_regs(1486, [0] * 6)
    hand.step(1.0)
    hand.step(0.5)
    assert hand.f["angle_act"][2] == 380 and hand.f["force_act"][2] == 2500 and hand.f["status"][2] == 3
    hand.write_regs(1486, [0, 0, 380, 0, 0, 0])   # command stops at the contact angle: the force stops rising
    hand.step(1.0)
    assert hand.f["force_act"][2] == 2500


def _deploy_log(path: Path, idle_s: float, play_s: float):
    """Write a deploy-style motion_playing.csv in the background: one stale row, idle, playing, then stopped."""
    path.write_text("index,time_ms,time_realtime_ms,time_monotonic_ms,ros_timestamp,motion_playing\n0,0,0,0,0,1\n")

    def run():
        t0 = time.time()
        with path.open("a") as f:
            while (t := time.time() - t0) < idle_s + play_s + 1.0:
                f.write(f"0,0,{time.time() * 1000:.0f},0,0,{int(idle_s <= t < idle_s + play_s)}\n")
                f.flush()
                time.sleep(0.02)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def test_track_fires_timed_actions_from_the_playback_start(tmp_path, capsys):
    hand = sim.FakeHand(block={1: 400, 2: 380, 4: 500})
    port, stop = sim.serve_tcp(hand)
    csv, log, out = tmp_path / "motion_playing.csv", tmp_path / "hands.jsonl", tmp_path / "track.json"
    writer = _deploy_log(csv, idle_s=0.4, play_s=30.0)
    args = ["track", "--yes", "--speed", "1000", "--poll", "0.01", "--hand", f"right=tcp:127.0.0.1:{port}",
            "--at", "0.2:right:grasp", "--at", "4.0:right:release", "--start-on", str(tmp_path / "motion_*.csv"),
            "--log", str(log), "--json", str(out)]
    t_run = time.time()
    assert ih.main(args) == 0 and "TRACK DONE: 2/2 actions" in capsys.readouterr().out
    res = json.loads(out.read_text())["hands"]
    start, grasp, release = res["events"]
    assert 0.3 < res["t0"] - t_run < 0.8 and start["seen_late_s"] < 0.1   # the stale first row did not start it
    assert grasp["held"] and grasp["late_s"] < 0.1 and release["late_s"] < 0.1
    assert release["lowest_force_while_held"] >= 150 and hand.f["angle_set"] == [1000] * 6
    samples = [json.loads(line) for line in log.read_text().splitlines() if '"sample"' in line]
    assert len(samples) >= 5 and any(min(r["angle"]) < 500 for r in samples)
    stop()
    del writer


def test_track_fires_nothing_after_the_playback_stops(tmp_path, capsys):
    hand = sim.FakeHand(block={1: 400, 4: 500})
    port, stop = sim.serve_tcp(hand)
    csv, out = tmp_path / "motion_playing.csv", tmp_path / "track.json"
    _deploy_log(csv, idle_s=0.2, play_s=0.6)
    args = ["track", "--yes", "--speed", "1000", "--poll", "0.01", "--hand", f"right=tcp:127.0.0.1:{port}",
            "--at", "0.1:right:grasp", "--at", "1.0:right:release", "--start-on", str(csv), "--json", str(out)]
    assert ih.main(args) == 1 and "TRACK STOPPED" in capsys.readouterr().out
    res = json.loads(out.read_text())["hands"]
    assert res["stopped_early"] and [e["event"] for e in res["events"]] == ["start", "grasp", "playback_stopped"]
    assert hand.f["angle_set"][1] == 400 and hand.f["angle_act"][4] == 500   # still closed on the object
    stop()


def test_track_rejects_a_bad_action_and_an_absent_playback(tmp_path):
    port, stop = sim.serve_tcp(sim.FakeHand())
    spec = ["--yes", "--hand", f"right=tcp:127.0.0.1:{port}"]
    assert ih.main(["track", *spec, "--at", "1:left:grasp"]) == 2
    assert ih.main(["track", *spec, "--at", "1:right:wave"]) == 2
    assert ih.main(["track", *spec, "--at", "1:right:grasp", "--start-on", str(tmp_path / "none.csv"), "--wait", "0.3"]) == 2
    stop()


# ---- HD-07: track from a clock time, --result, --config, schedule files with extra keys ----
def _schedule(path: Path, actions: list) -> Path:
    """A hand schedule as the motion export writes it: keys the tool does not use must not be errors."""
    path.write_text(json.dumps({"version": 1, "motion": "pick_stand", "fps": 50, "frames": 1500, "duration_s": 30.0,
                                "arm": "right", "before": [{"hand": "right", "action": "open"}], "actions": actions}))
    return path


def _gripper_json(path: Path, port: int, **extra) -> Path:
    """A gripper.json as GripperCfg.robot_json() writes it, with the right hand on the fake."""
    path.write_text(json.dumps({"hands": {"right": {"ip": "127.0.0.1", "port": port, "unit": 1}},
                                "open": [1000] * 5 + [0], "closed": [0, 0, 0, 0, 200, 0], "timeout_s": 2.0, **extra}))
    return path


def test_track_from_a_clock_time_with_the_call_the_executor_makes(tmp_path, capsys):
    hand = sim.FakeHand(block={1: 400, 2: 380, 4: 500}, angles=(1000, 1000, 1000, 1000, 1000, 0))
    port, stop = sim.serve_tcp(hand)
    cfg = _gripper_json(tmp_path / "gripper.json", port, contact_force=300)
    sched = _schedule(tmp_path / "hand_schedule.json", [{"t_s": 0.6, "frame": 30, "hand": "right", "action": "grasp"}])
    log, result = tmp_path / "hand_log.jsonl", tmp_path / "hand_result.json"
    t0 = time.time() + 0.4   # the prepare step takes 0.2 s: time zero is still ahead when the clock starts
    code = ih.main(["track", "--config", str(cfg), "--track", str(sched), "--start-on", "epoch", "--t0", f"{t0:.3f}",
                    "--yes", "--log", str(log), "--result", str(result)])
    out = capsys.readouterr().out
    assert code == 0 and "TRACK DONE: 1/1 actions" in out and "no playback is watched" in out
    res = json.loads(result.read_text())
    assert res["cmd"] == "track" and res["exit_code"] == 0 and not res["stopped_early"]
    assert res["t0"] == pytest.approx(t0, abs=1e-3) and (res["planned"], res["fired"]) == (1, 1)
    start, grasp = res["events"]
    assert start["event"] == "start" and res["grasps"] == [grasp]
    assert grasp["held"] and grasp["hand"] == "right" and grasp["t_s"] == 0.6 and 0 <= grasp["late_s"] < 0.1
    assert grasp["contact"] == [False, True, True, False, True, False]
    assert max(grasp["peak_force"]) >= 300            # contact_force came from the config file
    assert res["still_holding"]["right"]["joints"] == [1, 2, 4]
    assert hand.f["angle_set"] == [0, 400, 380, 0, 500, 0] and not list(tmp_path.glob("*.tmp"))
    assert json.loads(log.read_text().splitlines()[0])["event"] == "start"
    stop()


def test_track_from_a_past_clock_time_fires_due_actions_at_once_and_records_how_late(tmp_path):
    hand = sim.FakeHand(block={1: 400, 4: 500})
    port, stop = sim.serve_tcp(hand)
    cfg, result = _gripper_json(tmp_path / "gripper.json", port), tmp_path / "result.json"
    args = ["track", "--yes", "--speed", "1000", "--poll", "0.01", "--config", str(cfg), "--result", str(result),
            "--at", "1.0:right:grasp", "--at", "2.0:right:release", "--start-on", "epoch"]
    assert ih.main([*args, "--t0", f"{time.time() - 50.0:.3f}"]) == 0
    res = json.loads(result.read_text())
    start, grasp, release = res["events"]
    assert start["seen_late_s"] >= 50.0 and grasp["late_s"] >= 49.0 and release["late_s"] >= 48.0
    assert grasp["held"] and release["lowest_force_while_held"] >= 150 and res["still_holding"] == {}
    assert hand.f["angle_set"] == [1000] * 6
    # explicit --contact-force and --hand win over the file; an empty grasp is exit 1 with held false in the result
    empty = sim.FakeHand()
    port2, stop2 = sim.serve_tcp(empty)
    code = ih.main(["track", "--yes", "--speed", "1000", "--config", str(cfg), "--hand", f"left=tcp:127.0.0.1:{port2}",
                    "--contact-force", "200", "--at", "0:left:grasp", "--start-on", "epoch", "--t0", f"{time.time():.3f}",
                    "--result", str(result)])
    res = json.loads(result.read_text())
    assert code == 1 and res["exit_code"] == 1 and [g["held"] for g in res["grasps"]] == [False]
    assert empty.f["angle_set"] == [0] * 6 and hand.f["angle_set"] == [1000] * 6   # the file's hand was not used
    stop()
    stop2()


def test_track_epoch_refuses_bad_start_times_and_writes_the_error(tmp_path):
    hand = sim.FakeHand()
    port, stop = sim.serve_tcp(hand)
    cfg, result = _gripper_json(tmp_path / "gripper.json", port), tmp_path / "result.json"
    base = ["track", "--yes", "--config", str(cfg), "--at", "0:right:grasp", "--result", str(result)]
    assert ih.main([*base, "--start-on", "epoch"]) == 2                                  # no --t0
    assert "go together" in json.loads(result.read_text())["error"]
    assert ih.main([*base, "--t0", "1765200000.0"]) == 2                                 # --t0 without epoch
    assert ih.main([*base, "--start-on", "epoch", "--t0", f"{time.time() + 3600:.3f}"]) == 2   # beyond --wait
    res = json.loads(result.read_text())
    assert res["exit_code"] == 2 and "ahead" in res["error"] and hand.f["angle_set"] == [1000] * 6
    assert ih.main(["track", "--yes", "--at", "0:right:grasp"]) == 2                     # neither --hand nor --config
    assert ih.main(["grasp", "--yes", "--config", str(tmp_path / "absent.json")]) == 2
    stop()


def test_grasp_takes_its_hands_and_contact_force_from_a_config(tmp_path, capsys):
    cube = sim.FakeHand(block={0: 420, 1: 400, 2: 380, 3: 410, 4: 500})
    port, stop = sim.serve_tcp(cube)
    cfg, out = _gripper_json(tmp_path / "gripper.json", port, contact_force=400), tmp_path / "grasp.json"
    assert ih.main(["grasp", "--yes", "--speed", "1000", "--config", str(cfg), "--json", str(out)]) == 0
    assert "GRASP HELD right" in capsys.readouterr().out
    assert 400 <= max(json.loads(out.read_text())["hands"]["right"]["peak_force"]) < 1500
    stop()


# ---- HD-07 follow-ups: clean stop on a signal, refusal on unzeroed force sensors, stale --result removed ----
def _interrupt_mid_close(cmd: list, hand, sig, mid=lambda: True, goal=0, joints=(0, 1, 2, 3)):
    """Run the tool as a subprocess, send sig once the fingers are part way closed, return its exit code."""
    import subprocess
    import sys

    proc = subprocess.Popen([sys.executable, str(ROBOT / "inspire_hand.py"), *cmd], stderr=subprocess.PIPE, text=True)
    try:
        end = time.time() + 30.0
        j = joints[0]
        while not (hand.f["angle_set"][j] == goal and hand.f["angle_act"][j] < 900):   # closing, well short of the goal
            assert time.time() < end and proc.poll() is None, "the grasp never started"
            time.sleep(0.01)
        assert mid()
        proc.send_signal(sig)
        return proc.wait(timeout=30), proc.stderr.read()
    finally:
        proc.kill()
        proc.wait()
        proc.stderr.close()


def _assert_held_where_it_was(hand, goal=0, joints=(0, 1, 2, 3)):
    held = list(hand.f["angle_set"])
    assert all(goal < held[i] < 900 for i in joints)     # stopped part way: neither open nor at the goal
    time.sleep(0.3)
    assert hand.read_regs(1546, 6) == held               # and nothing moves any more


def test_sigterm_during_a_track_grasp_holds_every_joint_and_writes_the_result(tmp_path):
    import signal

    hand = sim.FakeHand()
    port, stop = sim.serve_tcp(hand)
    result, log = tmp_path / "hand_result.json", tmp_path / "hand_log.jsonl"
    result.write_text('{"stale": true}')
    cmd = ["track", "--yes", "--speed", "100", "--hand", f"right=tcp:127.0.0.1:{port}", "--at", "0:right:open",
           "--at", "0.1:right:grasp", "--at", "60:right:release", "--result", str(result), "--log", str(log)]
    code, err = _interrupt_mid_close(cmd, hand, signal.SIGTERM, mid=lambda: not result.exists())   # stale file removed
    assert code == 128 + signal.SIGTERM and "INTERRUPTED: interrupted by SIGTERM during 0.1:right:grasp" in err
    _assert_held_where_it_was(hand)
    res = json.loads(result.read_text())
    assert res["exit_code"] == code and res["interrupted"] == "SIGTERM" and res["in_progress"] == "0.1:right:grasp"
    assert res["fired_actions"] == ["0.0:right:open"] and (res["fired"], res["planned"]) == (1, 3)
    assert "1 of 3 actions had fired" in res["error"] and res["held_at"]["right"] == hand.f["angle_set"]
    assert [e["event"] for e in res["events"]] == ["start", "open"]
    assert json.loads(log.read_text().splitlines()[-1])["event"] == "interrupted"
    stop()


def test_sigint_during_a_grasp_holds_every_joint(tmp_path):
    import signal

    hand = sim.FakeHand()
    port, stop = sim.serve_tcp(hand)
    out = tmp_path / "grasp.json"
    cmd = ["grasp", "--yes", "--speed", "100", "--hand", f"right=tcp:127.0.0.1:{port}", "--json", str(out)]
    code, err = _interrupt_mid_close(cmd, hand, signal.SIGINT)
    assert code == 128 + signal.SIGINT and "interrupted by SIGINT" in err
    _assert_held_where_it_was(hand)
    assert json.loads(out.read_text())["hands"]["held_at"]["right"] == hand.f["angle_set"]
    stop()


def test_grasp_is_refused_when_open_fingers_already_read_force(tmp_path, capsys):
    idle = (10, 20, 300, 80, 0, 0)   # nothing in the hand; the limit is 0.5 x 150 = 75
    hand = sim.FakeHand(force=idle)
    port, stop = sim.serve_tcp(hand)
    spec, out, result = ["--yes", "--speed", "1000", "--hand", f"right=tcp:127.0.0.1:{port}"], tmp_path / "g.json", tmp_path / "r.json"
    assert ih.main(["grasp", *spec, "--json", str(out)]) == 2
    text = capsys.readouterr().out
    assert "GRASP REFUSED right, nothing moved" in text and "['middle', 'index']" in text and "run calibrate" in text
    res = json.loads(out.read_text())["hands"]["right"]
    assert not res["held"] and "not zeroed" in res["refused"] and hand.f["angle_set"] == [1000] * 6
    # in track: that grasp is recorded as not held with the reason, later actions still fire, exit code 2
    assert ih.main(["track", *spec, "--at", "0:right:grasp", "--at", "0.2:right:release", "--result", str(result)]) == 2
    assert "TRACK DONE, A GRASP WAS REFUSED: 2/2 actions" in capsys.readouterr().out
    res = json.loads(result.read_text())
    assert res["exit_code"] == 2 and [e["event"] for e in res["events"]] == ["start", "grasp", "release"]
    assert not res["grasps"][0]["held"] and "run calibrate" in res["grasps"][0]["refused"] and res["still_holding"] == {}
    assert hand.f["angle_set"] == [1000] * 6
    # the fraction is an option: at 3.0 the limit is 450 and the grasp runs (and stops at once on the 300 reading)
    assert ih.main(["grasp", *spec, "--idle-fraction", "3.0"]) in (0, 1) and hand.f["angle_set"][0] == 0
    stop()


# ---- HD-07: grasp types from the grasp library in a schedule (--grasps), and joints resting near their goal ----
class _SteppedHand(sim.FakeHand):
    """The fake hand on a virtual clock: every register access advances it by dt seconds, whatever the machine does."""

    def __init__(self, dt, **kw):
        super().__init__(**kw)
        self.dt = dt

    def step(self, dt=None):
        super().step(self.dt if dt is None else dt)


@pytest.fixture(scope="module")
def library(tmp_path_factory) -> dict:
    """The grasp library as exported for the robot (configs/real/hand_grasps.yaml)."""
    from agentic_humanoids.real.grasp_library import write_robot_json

    return json.loads(Path(write_robot_json(tmp_path_factory.mktemp("lib") / "hand_grasps.json")).read_text())


_PRESHAPED = (1000, 1000, 1000, 1000, 1000, 0)        # the tripod pre-shape: fingers open, thumb across the palm
_TRIPOD = {2: 700, 3: 700, 4: 700}                    # an object between middle, index and thumb
_TYPED = [{"t_s": 0.1, "frame": 5, "hand": "right", "action": "grasp", "grasp": "tripod"},
          {"t_s": 0.2, "frame": 10, "hand": "right", "action": "release"}]


def _typed_args(tmp_path, library, port, actions=_TYPED, grasps=True):
    lib = tmp_path / "hand_grasps.json"
    lib.write_text(json.dumps(library))
    args = ["track", "--config", str(_gripper_json(tmp_path / "gripper.json", port)), "--track",
            str(_schedule(tmp_path / "hand_schedule.json", actions)), "--start-on", "epoch", "--t0", f"{time.time():.3f}",
            "--yes", "--speed", "1000", "--result", str(tmp_path / "hand_result.json")]
    return args + (["--grasps", str(lib)] if grasps else []), tmp_path / "hand_result.json"


def test_a_schedule_grasp_with_a_type_runs_that_grasp_from_the_library(tmp_path, library, capsys):
    hand = sim.FakeHand(block=_TRIPOD, angles=_PRESHAPED)
    port, stop = sim.serve_tcp(hand)
    args, result = _typed_args(tmp_path, library, port)
    assert ih.main(args) == 0
    out = capsys.readouterr().out
    assert "GRASP HELD right (tripod): contact on ['middle', 'index', 'thumb_bend']" in out
    res = json.loads(result.read_text())
    grasp, = res["grasps"]
    assert grasp["grasp_type"] == "tripod" and grasp["held"] and grasp["contact"] == [False, False, True, True, True, False]
    assert grasp["angle"] == [1000, 1000, 700, 700, 700, 0]          # only the tripod's joints closed, each to its object
    assert 150 <= max(grasp["peak_force"]) < 1500 and res["events"][-1]["lowest_force_while_held"] >= 150
    assert hand.f["angle_set"] == [1000] * 6 and hand.f["speed_set"] == [1000] * 6   # released; this command's speed is back
    stop()
    # without --grasps the type is ignored: the fixed fingers-then-thumb close, which also closes pinky and ring
    hand = sim.FakeHand(block=_TRIPOD, angles=_PRESHAPED)
    port, stop = sim.serve_tcp(hand)
    args, result = _typed_args(tmp_path, library, port, actions=_TYPED[:1], grasps=False)
    assert ih.main(args) == 0 and "no --grasps was given" in capsys.readouterr().out
    res = json.loads(result.read_text())
    assert res["grasps"][0]["grasp_type"] == "fixed" and hand.f["angle_set"] == [0, 0, 700, 700, 700, 0]
    stop()


def test_typed_grasp_refusals_are_in_the_result_and_nothing_moves(tmp_path, library, capsys):
    hand = sim.FakeHand(angles=_PRESHAPED)
    port, stop = sim.serve_tcp(hand)
    for kind, says in (("suction", "asks for grasp type 'suction'"), ("clamp", "one-hand types")):
        args, result = _typed_args(tmp_path, library, port, actions=[dict(_TYPED[0], grasp=kind)])
        assert ih.main(args) == 2
        res = json.loads(result.read_text())
        assert res["exit_code"] == 2 and says in res["error"] and "'tripod'" in res["error"]
    args, result = _typed_args(tmp_path, library, port)
    (tmp_path / "hand_grasps.json").unlink()                         # the library file is not there
    assert ih.main(args) == 2 and "cannot read the grasp library" in json.loads(result.read_text())["error"]
    (tmp_path / "hand_grasps.json").write_text(json.dumps(dict(library, format="hand_grasps/0")))
    assert ih.main(args) == 2 and "export it again" in json.loads(result.read_text())["error"]
    assert hand.f["angle_set"] == list(_PRESHAPED) and hand.clears == 0   # refused before any hand was written to
    stop()
    # idle force on a joint the type closes: that grasp is refused by the library's check, recorded, exit code 2
    hand = sim.FakeHand(angles=_PRESHAPED, force=(0, 0, 0, 300, 0, 0))
    port, stop = sim.serve_tcp(hand)
    args, result = _typed_args(tmp_path, library, port, actions=_TYPED[:1])
    assert ih.main(args) == 2 and "GRASP REFUSED right (tripod)" in capsys.readouterr().out
    grasp, = json.loads(result.read_text())["grasps"]
    assert not grasp["held"] and grasp["grasp_type"] == "tripod" and "index 300" in grasp["refused"]
    assert hand.f["angle_set"] == list(_PRESHAPED)
    stop()


def test_sigterm_during_a_typed_grasp_holds_every_joint(tmp_path, library):
    import signal

    slow = dict(library, defaults=dict(library["defaults"], speed=50, stage_timeout_s=60.0))   # 16 s for the full stroke
    hand = sim.FakeHand(angles=_PRESHAPED)
    port, stop = sim.serve_tcp(hand)
    args, result = _typed_args(tmp_path, slow, port, actions=_TYPED[:1])
    code, err = _interrupt_mid_close(args, hand, signal.SIGTERM, goal=400, joints=(2, 3, 4))
    assert code == 128 + signal.SIGTERM and "interrupted by SIGTERM during 0.1:right:grasp:tripod" in err
    _assert_held_where_it_was(hand, goal=400, joints=(2, 3, 4))
    res = json.loads(result.read_text())
    assert res["in_progress"] == "0.1:right:grasp:tripod" and res["fired_actions"] == [] and res["exit_code"] == code
    stop()


def test_a_joint_resting_near_its_goal_on_an_object_is_not_left_pushing(tmp_path, capsys):
    # fingers stop on something 20 short of fully closed, inside --tol (30) of the goal; the force builds slowly (10 per
    # register access), so the joints count as arrived before any force reads as contact
    hand = _SteppedHand(0.002, block={0: 20, 1: 20, 2: 20, 3: 20, 4: 770})
    port, stop = sim.serve_tcp(hand)
    out = tmp_path / "grasp.json"
    args = ["grasp", "--yes", "--speed", "1000", "--poll", "0.001", "--hand", f"right=tcp:127.0.0.1:{port}", "--json", str(out)]
    assert ih.main(args) == 1 and "GRASP EMPTY right" in capsys.readouterr().out
    res = json.loads(out.read_text())["hands"]["right"]
    assert res["contact"][:4] == [False] * 4 and res["angle_act"][:4] == [20] * 4
    assert hand.f["angle_set"][:4] == [20] * 4            # commanded to where they rest, not to the goal 0
    hand.step(5.0)                                        # left commanded to 0 the fake hand's force reaches 4000
    assert max(hand.f["force_act"][:4]) < 150
    stop()


# ---- round 3: pre-shape at the start of track, two-hand grasps in a schedule, hold after a lost hand ----
_OPEN = (1000,) * 6


def _fast(library, **defaults) -> dict:
    """The library with full finger speed (0.8 s for a full stroke on the fake hand) and any other defaults given."""
    return dict(library, defaults=dict(library["defaults"], speed=1000, **defaults))


def _track_now(tmp_path, library, ports: dict, actions: list):
    """track from now with --grasps and a gripper.json for the given {hand name: port}; returns (args, result, log)."""
    (tmp_path / "hand_grasps.json").write_text(json.dumps(library))
    (tmp_path / "gripper.json").write_text(json.dumps({"hands": {n: {"ip": "127.0.0.1", "port": p, "unit": 1}
                                                                 for n, p in ports.items()}}))
    result, log = tmp_path / "hand_result.json", tmp_path / "hand_log.jsonl"
    args = ["track", "--config", str(tmp_path / "gripper.json"), "--grasps", str(tmp_path / "hand_grasps.json"),
            "--track", str(_schedule(tmp_path / "hand_schedule.json", actions)), "--yes", "--speed", "1000",
            "--sample", "0.05", "--result", str(result), "--log", str(log)]
    return args, result, log


def test_track_preshapes_a_hand_before_its_first_typed_grasp(tmp_path, library, capsys):
    hand = sim.FakeHand(block=_TRIPOD, angles=_OPEN)       # open, thumb out to the side: not the tripod pre-shape
    port, stop = sim.serve_tcp(hand)
    actions = [dict(_TYPED[0], t_s=0.4), dict(_TYPED[1], t_s=0.5)]
    args, result, log = _track_now(tmp_path, _fast(library), {"right": port}, actions)
    assert ih.main(args) == 0
    assert "PRESHAPE right (tripod) for the grasp at t=0.40: reached in" in capsys.readouterr().out
    res = json.loads(result.read_text())
    assert [e["event"] for e in res["events"]] == ["preshape", "start", "grasp", "release"]
    pre = res["preshaped"]["right"]
    assert (pre["grasp_type"], pre["reached"], pre["idle_ok"], pre["angle"]) == ("tripod", True, True, list(_PRESHAPED))
    assert pre["wall"] <= round(res["t0"], 3) and res["events"][0] == pre and res["grasps"][0]["held"]
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert lines[0]["event"] == "preshape" and lines[0]["hand"] == "right"
    # the hand travels pre-shaped: the readings logged before the grasp fired all show the pre-shape
    before = [r for r in lines if r["event"] == "sample" and r["t_s"] < 0.4]
    assert before and all(r["angle"] == list(_PRESHAPED) for r in before)
    stop()
    # a hand whose first action is not a typed grasp is left alone; the grasp then pre-shapes when it fires, as before
    hand = sim.FakeHand(block=_TRIPOD, angles=_OPEN)
    port, stop = sim.serve_tcp(hand)
    actions = [{"t_s": 0.0, "hand": "right", "action": "open"}, dict(_TYPED[0], t_s=0.1)]
    args, result, log = _track_now(tmp_path, _fast(library), {"right": port}, actions)
    assert ih.main(args) == 0 and "PRESHAPE" not in capsys.readouterr().out
    res = json.loads(result.read_text())
    assert res["preshaped"] == {} and res["grasps"][0]["held"] and res["grasps"][0]["angle"] == [1000, 1000, 700, 700, 700, 0]
    stop()


def test_idle_force_at_the_early_preshape_is_recorded_and_the_grasp_decides_when_it_fires(tmp_path, library, capsys):
    hand = sim.FakeHand(angles=_OPEN, force=(0, 0, 0, 300, 0, 0))    # the index sensor reads 300 with the hand free
    port, stop = sim.serve_tcp(hand)
    actions = [dict(_TYPED[0], t_s=0.2), dict(_TYPED[1], t_s=0.3)]
    args, result, log = _track_now(tmp_path, _fast(library), {"right": port}, actions)
    assert ih.main(args) == 2
    out = capsys.readouterr().out
    assert "PRESHAPE right (tripod) for the grasp at t=0.20: force already index 300" in out
    assert "GRASP REFUSED right (tripod)" in out and "TRACK DONE, A GRASP WAS REFUSED: 2/2 actions" in out
    res = json.loads(result.read_text())
    pre = res["preshaped"]["right"]
    assert pre["reached"] and pre["idle_ok"] is False and "index 300" in pre["reason"]
    assert "index 300" in res["grasps"][0]["refused"] and not res["grasps"][0]["held"]
    assert [e["event"] for e in res["events"]] == ["preshape", "start", "grasp", "release"]   # the release still fired
    assert hand.f["angle_set"] == [1000] * 6
    stop()


class _Paddle(sim.FakeHand):
    """A hand that something presses on (force on the joints in press) once it has rested in a paddle pose, fingers
    off fully open, for `after` register accesses: the arms squeezing a box between two pre-shaped hands. With pose,
    the pose it must rest in instead: a pre-shaped hand brought against an object."""

    def __init__(self, press=None, after=25, pose=None, **kw):
        super().__init__(**kw)
        self.press_on, self.after, self.rested, self.pose = press or {}, after, 0, pose and list(pose)

    def step(self, dt=None):
        super().step(dt)
        at_rest = self.f["angle_act"] == self.f["angle_set"] and (
            self.f["angle_set"] == self.pose if self.pose else max(self.f["angle_set"][:4]) < 1000)
        self.rested = self.rested + 1 if at_rest else 0
        if self.rested >= self.after:
            for i, force in self.press_on.items():
                self.f["force_act"][i] = force


_CLAMP = [{"t_s": 0.3, "frame": 15, "hand": "left", "action": "grasp", "grasp": "clamp"},
          {"t_s": 0.3, "frame": 15, "hand": "right", "action": "grasp", "grasp": "clamp"}]


def test_a_two_hand_grasp_scheduled_for_both_hands_runs_on_both_at_once(tmp_path, library, capsys):
    paddle = [library["grasps"]["clamp"]["preshape"][j] for j in ih.FINGERS]
    left, right = _Paddle({0: 300, 1: 300, 2: 300, 3: 300}), _Paddle({2: 260, 3: 420})
    (lp, stop_l), (rp, stop_r) = sim.serve_tcp(left), sim.serve_tcp(right)
    args, result, _ = _track_now(tmp_path, _fast(library), {"left": lp, "right": rp}, _CLAMP)
    assert ih.main(args) == 0
    out = capsys.readouterr().out
    assert "waiting up to 10 s for contact on both" in out and "TRACK DONE: 2/2 actions" in out
    assert "GRASP HELD left (clamp)" in out and "GRASP HELD right (clamp)" in out
    res = json.loads(result.read_text())
    assert [e["event"] for e in res["events"]] == ["preshape", "preshape", "start", "grasp", "grasp"]
    assert {n: (p["grasp_type"], p["idle_ok"], p["angle"]) for n, p in res["preshaped"].items()} == \
        {"left": ("clamp", True, paddle), "right": ("clamp", True, paddle)}
    by_hand = {g["hand"]: g for g in res["grasps"]}
    assert {n: (g["grasp_type"], g["held"], g["together_with"]) for n, g in by_hand.items()} == \
        {"left": ("clamp", True, "right"), "right": ("clamp", True, "left")}
    assert by_hand["left"]["contact"] == [True, True, True, True, False, False]
    assert by_hand["right"]["contact"] == [False, False, True, True, False, False] and max(by_hand["right"]["peak_force"]) == 420
    assert left.f["angle_set"] == right.f["angle_set"] == paddle       # the fingers never close: the arms squeeze
    assert (res["fired"], res["planned"]) == (2, 2) and sorted(res["still_holding"]) == ["left", "right"]
    stop_l()
    stop_r()


def test_a_two_hand_grasp_needs_contact_on_both_hands_and_both_hands_in_the_schedule(tmp_path, library, capsys):
    left, right = _Paddle({0: 300, 1: 300, 2: 300, 3: 300}), _Paddle()      # nothing ever presses on the right hand
    (lp, stop_l), (rp, stop_r) = sim.serve_tcp(left), sim.serve_tcp(right)
    quick = _fast(dict(library, grasps=dict(library["grasps"], clamp=dict(library["grasps"]["clamp"], hold_wait_s=0.5))))
    args, result, _ = _track_now(tmp_path, quick, {"left": lp, "right": rp}, _CLAMP)
    assert ih.main(args) == 1
    by_hand = {g["hand"]: g for g in json.loads(result.read_text())["grasps"]}
    assert not by_hand["left"]["held"] and not by_hand["right"]["held"]          # held on both or on neither
    assert by_hand["left"]["reason"] == "the other hand has no contact" and by_hand["right"]["reason"] == "no contact within 0.5 s"
    assert by_hand["left"]["contact"][:4] == [True] * 4 and by_hand["right"]["contact"] == [False] * 6
    capsys.readouterr()
    for actions in (_CLAMP[:1], [_CLAMP[0], dict(_CLAMP[1], t_s=0.4)]):          # one hand alone; not at the same time
        left.clears = 0
        args, result, _ = _track_now(tmp_path, quick, {"left": lp, "right": rp}, actions)
        assert ih.main(args) == 2 and left.clears == 0
        assert "for both hands at the same t_s" in json.loads(result.read_text())["error"]
    stop_l()
    stop_r()


def test_a_lost_hand_mid_close_is_held_before_the_error_exit(tmp_path, monkeypatch, capsys):
    def link_dies(hand, target, joints, goal, a, peak):     # command the stage, then lose the hand's reply
        for i in joints:
            target[i] = goal
        hand.write("angle_set", target)
        raise ih.HandError("no reply from 127.0.0.1")

    monkeypatch.setattr(ih, "close_to_contact", link_dies)
    for cmd in ("grasp", "track"):
        hand = _SteppedHand(0.01)                           # 12.5 of 1000 per register access at speed 1000
        port, stop = sim.serve_tcp(hand)
        result = tmp_path / f"{cmd}.json"
        args = [cmd, "--yes", "--speed", "1000", "--hand", f"right=tcp:127.0.0.1:{port}"]
        args += ["--at", "0:right:grasp", "--result", str(result)] if cmd == "track" else []
        assert ih.main(args) == 2
        err = capsys.readouterr().err
        assert "ERROR: no reply from 127.0.0.1" in err and "every joint was commanded to its measured angle" in err
        held = list(hand.f["angle_set"])
        assert all(900 < v < 1000 for v in held[:4])        # caught just after the close began, not left going to 0
        hand.step(5.0)
        assert hand.f["angle_act"] == held
        if cmd == "track":
            res = json.loads(result.read_text())
            assert res["exit_code"] == 2 and res["held_at"] == {"right": held} and "no reply" in res["error"]
        stop()


def test_sigterm_during_the_early_preshape_holds_the_hand(tmp_path, library):
    import signal

    slow = dict(library, defaults=dict(library["defaults"], speed=50, stage_timeout_s=60.0))   # 16 s for the full stroke
    hand = sim.FakeHand(angles=_OPEN)
    port, stop = sim.serve_tcp(hand)
    args, result = _typed_args(tmp_path, slow, port, actions=[dict(_TYPED[0], t_s=30.0)])
    code, err = _interrupt_mid_close(args, hand, signal.SIGTERM, joints=(5,))    # the thumb turning to face the fingers
    assert code == 128 + signal.SIGTERM and "interrupted by SIGTERM during preshape:right:tripod; 0 of 1 actions" in err
    _assert_held_where_it_was(hand, joints=(5,))
    res = json.loads(result.read_text())
    assert res["in_progress"] == "preshape:right:tripod" and res["preshaped"] == {} and res["fired_actions"] == []
    stop()


class _DyingHand(_SteppedHand):
    """Stops answering (its server closes the connection and takes no new one) once the index is below `dies_at`."""

    def step(self, dt=None):
        super().step(dt)
        if self.f["angle_act"][3] < self.dies_at and self.dies:
            self.dies()


def test_a_hand_that_stops_answering_mid_close_ends_the_run_with_the_other_hand_held(tmp_path, capsys):
    left, right = _SteppedHand(0.01), _DyingHand(0.004)      # right: 5 of 1000 per register access at speed 1000
    right.dies_at, right.dies = 800, None
    (lp, stop_l), (rp, right.dies) = sim.serve_tcp(left), sim.serve_tcp(right)
    result = tmp_path / "hand_result.json"
    args = ["track", "--yes", "--speed", "1000", "--hand", f"left=tcp:127.0.0.1:{lp}", "--hand", f"right=tcp:127.0.0.1:{rp}",
            "--at", "0:left:grasp", "--at", "0.1:right:grasp", "--result", str(result)]
    assert ih.main(args) == 2
    err = capsys.readouterr().err
    assert f"ERROR: 127.0.0.1:{rp}" in err and "every joint was commanded to its measured angle" in err
    res = json.loads(result.read_text())
    assert f"127.0.0.1:{rp}" in res["error"]
    assert res["exit_code"] == 2 and res["held_at"]["left"] == left.f["angle_set"] == left.f["angle_act"]
    assert res["held_at"]["right"].startswith("NOT HELD: ")  # said plainly: its last command stands, to fully closed
    assert right.f["angle_set"][:4] == [0] * 4
    stop_l()


# ---- round 4: the idle-force check is not repeated on a hand that passed it at its pre-shape at the start ----
def test_a_preshaped_hand_that_touches_the_object_when_its_grasp_fires_still_grasps(tmp_path, library, capsys):
    # free at the start; once it has rested pre-shaped the index reads 120 (limit 100): it was brought against the object
    hand = _Paddle({3: 120}, pose=_PRESHAPED, block=_TRIPOD, angles=_OPEN)
    port, stop = sim.serve_tcp(hand)
    args, result, _ = _track_now(tmp_path, _fast(library), {"right": port}, [dict(_TYPED[0], t_s=2.0)])
    assert ih.main(args) == 0
    assert "right: idle-force check skipped: passed at the pre-shape at the start" in capsys.readouterr().out
    res = json.loads(result.read_text())
    grasp = res["grasps"][0]
    assert res["preshaped"]["right"]["idle_ok"] and hand.rested == 0       # it did touch, and it closed from there
    assert grasp["held"] and grasp["idle_check"] == "skipped" and "may already touch the object" in grasp["idle_check_why"]
    assert grasp["contact"] == [False, False, True, True, True, False]
    stop()
    # not pre-shaped at the start (its first action is an open): the same touch at the grasp is refused, as before
    hand = _Paddle({3: 120}, after=0, pose=_PRESHAPED, block=_TRIPOD, angles=_OPEN)
    port, stop = sim.serve_tcp(hand)
    actions = [{"t_s": 0.0, "hand": "right", "action": "open"}, dict(_TYPED[0], t_s=0.1)]
    args, result, _ = _track_now(tmp_path, _fast(library), {"right": port}, actions)
    assert ih.main(args) == 2
    grasp = json.loads(result.read_text())["grasps"][0]
    assert "index 120" in grasp["refused"] and not grasp["held"]
    assert (grasp["idle_check"], grasp["idle_check_why"]) == ("ran", "the hand was not pre-shaped at the start")
    assert hand.f["angle_set"] == list(_PRESHAPED)
    stop()


def test_when_the_idle_force_check_is_due_for_a_typed_grasp(tmp_path, library):
    from types import SimpleNamespace

    lib = tmp_path / "hand_grasps.json"
    lib.write_text(json.dumps(library))
    a = SimpleNamespace(skill=ih.load_grasps(str(lib), [(0.0, "right", "grasp", "tripod")]))
    at_pre, away = SimpleNamespace(read=lambda field: list(_PRESHAPED)), SimpleNamespace(read=lambda field: list(_OPEN))
    passed = {"right": {"reached": True, "idle_ok": True}}

    def due(hand, pre, fresh):
        return ih.idle_check_due(hand, "right", "tripod", a, pre, fresh)

    fresh = {"right"}
    assert due(at_pre, passed, fresh)[0] is False and fresh == set()
    assert due(at_pre, passed, fresh) == (True, "the check at the start covers the hand's first grasp only")
    assert due(away, passed, {"right"}) == (True, "the hand is no longer at the pre-shape")
    assert due(at_pre, {}, set()) == (True, "the hand was not pre-shaped at the start")
    assert due(at_pre, {"right": {"reached": True, "idle_ok": False}}, set()) == \
        (True, "the check failed at the pre-shape at the start")
    assert due(at_pre, {"right": {"reached": False, "idle_ok": None}}, set()) == \
        (True, "the pre-shape at the start was not reached")


# ---- round 5: hands due at the same time move together; a two-hand wait ends before the hands' next action ----
def _two_hands(left, right):
    (lp, stop_l), (rp, stop_r) = sim.serve_tcp(left), sim.serve_tcp(right)
    return ["--hand", f"left=tcp:127.0.0.1:{lp}", "--hand", f"right=tcp:127.0.0.1:{rp}"], {"left": lp, "right": rp}, \
        lambda: (stop_l(), stop_r())


def test_actions_of_two_hands_due_at_the_same_time_run_together(tmp_path, capsys):
    # a closed hand takes 0.8 s to open at this speed and 2.4 s to close: one hand after the other, the second hand's
    # action would fire that much late
    left, right = sim.FakeHand(angles=(0,) * 6), sim.FakeHand(angles=(0,) * 6)
    hands, _, stop = _two_hands(left, right)
    result = tmp_path / "hand_result.json"
    args = ["track", "--yes", "--speed", "1000", *hands, "--at", "0.2:left:release", "--at", "0.2:right:open",
            "--at", "1.5:left:grasp", "--at", "1.5:right:grasp", "--result", str(result)]
    assert ih.main(args) == 1                                       # both grasps close on nothing
    res = json.loads(result.read_text())
    acts = [e for e in res["events"] if e["event"] != "start"]
    assert [(e["t_s"], e["hand"], e["event"]) for e in acts] == [
        (0.2, "left", "release"), (0.2, "right", "open"), (1.5, "left", "grasp"), (1.5, "right", "grasp")]
    assert all(0.0 <= e["late_s"] < 0.4 for e in acts), [e["late_s"] for e in acts]
    assert abs(acts[0]["wall"] - acts[1]["wall"]) < 0.4 and abs(acts[2]["wall"] - acts[3]["wall"]) < 0.4
    assert acts[0]["angle"] == acts[1]["angle"] == [1000] * 6 and (res["fired"], res["planned"]) == (4, 4)
    print("measured late_s:", [e["late_s"] for e in acts])
    stop()


def test_hands_with_a_typed_first_grasp_preshape_together_and_then_grasp_together(tmp_path, library, capsys):
    half = dict(library, defaults=dict(library["defaults"], speed=500))    # 1.6 s for the thumb to turn to the fingers
    left, right = sim.FakeHand(block=_TRIPOD, angles=_OPEN), sim.FakeHand(block=_TRIPOD, angles=_OPEN)
    _, ports, stop = _two_hands(left, right)
    actions = [dict(_TYPED[0], hand=h, t_s=0.5) for h in ("left", "right")]
    args, result, _ = _track_now(tmp_path, half, ports, actions)
    assert ih.main(args) == 0
    res = json.loads(result.read_text())
    pre = res["preshaped"]
    assert [e["event"] for e in res["events"]] == ["preshape", "preshape", "start", "grasp", "grasp"]
    assert all(p["reached"] and p["idle_ok"] and p["seconds"] > 1.2 for p in pre.values())
    assert abs(pre["left"]["wall"] - pre["right"]["wall"]) < 0.6           # one after the other: 1.6 s apart
    grasps = {g["hand"]: g for g in res["grasps"]}
    assert all(g["held"] and g["idle_check"] == "skipped" and 0.0 <= g["late_s"] < 0.4 for g in grasps.values())
    assert abs(grasps["left"]["wall"] - grasps["right"]["wall"]) < 0.4
    assert left.f["angle_set"][2:5] == right.f["angle_set"][2:5] == [700] * 3
    print("measured pre-shape seconds:", {h: p["seconds"] for h, p in pre.items()})
    stop()


def test_a_two_hand_wait_ends_in_time_for_the_next_action_of_those_hands(tmp_path, library, capsys):
    wait = library["grasps"]["clamp"]["hold_wait_s"]
    cut = round(2.0 - 2 * library["defaults"]["settle_s"] - 0.5, 2)       # 2 s to the release, two settle pauses, margin
    assert wait == 10.0 and cut == 0.9
    releases = [{"t_s": 2.3, "hand": h, "action": "release"} for h in ("left", "right")]
    left, right = _Paddle({0: 300, 1: 300, 2: 300, 3: 300}), _Paddle()   # nothing ever presses on the right hand
    _, ports, stop = _two_hands(left, right)
    args, result, _ = _track_now(tmp_path, _fast(library), ports, _CLAMP + releases)
    assert ih.main(args) == 1
    res = json.loads(result.read_text())
    by_hand = {g["hand"]: g for g in res["grasps"]}
    said = "the schedule has left release at 2.30 s; the library's hold_wait_s is 10 s"
    assert {h: (g["held"], g["wait_s"], g["wait_cut_short"]) for h, g in by_hand.items()} == {
        "left": (False, cut, said), "right": (False, cut, said)}
    assert by_hand["right"]["reason"] == "no contact within 0.9 s, the wait cut short by the schedule (left release at 2.30 s)"
    assert by_hand["left"]["reason"] == "the other hand has no contact"
    late = [e["late_s"] for e in res["events"] if e["event"] == "release"]
    assert len(late) == 2 and all(0.0 <= v < 0.4 for v in late), late      # with the full 10 s wait: 8 s late
    assert left.f["angle_act"] == right.f["angle_act"] == [1000] * 6 and (res["fired"], res["planned"]) == (4, 4)
    print("measured release late_s after a cut wait:", late)
    stop()
    # both hands feel the object well before that: held, and nothing was cut short
    left, right = _Paddle({2: 300, 3: 300}), _Paddle({2: 300, 3: 300})
    _, ports, stop = _two_hands(left, right)
    args, result, _ = _track_now(tmp_path, _fast(library), ports, _CLAMP + releases)
    assert ih.main(args) == 0
    grasps = json.loads(result.read_text())["grasps"]
    assert [(g["held"], g["wait_s"], "wait_cut_short" in g, g.get("reason")) for g in grasps] == [(True, cut, False, None)] * 2
    stop()


def test_sigterm_while_two_hands_close_together_holds_both(tmp_path):
    import signal

    left, right = sim.FakeHand(), sim.FakeHand()
    hands, _, stop = _two_hands(left, right)
    result = tmp_path / "hand_result.json"
    cmd = ["track", "--yes", "--speed", "100", *hands, "--at", "0.1:left:grasp", "--at", "0.1:right:grasp", "--result", str(result)]
    code, err = _interrupt_mid_close(cmd, right, signal.SIGTERM, mid=lambda: left.f["angle_set"][0] == 0)
    assert code == 128 + signal.SIGTERM and "interrupted by SIGTERM during 0.1:left:grasp, 0.1:right:grasp" in err
    _assert_held_where_it_was(left)
    _assert_held_where_it_was(right)
    res = json.loads(result.read_text())
    assert res["held_at"] == {"left": left.f["angle_set"], "right": right.f["angle_set"]} and res["fired_actions"] == []
    stop()


def test_a_hand_lost_while_two_hands_close_together_stops_the_other_hand_too(tmp_path, capsys):
    left, right = _SteppedHand(0.004), _DyingHand(0.004)     # both 5 of 1000 per register access at speed 1000
    right.dies_at, right.dies = 800, None
    (lp, stop_l), (rp, right.dies) = sim.serve_tcp(left), sim.serve_tcp(right)
    result = tmp_path / "hand_result.json"
    args = ["track", "--yes", "--speed", "1000", "--hand", f"left=tcp:127.0.0.1:{lp}", "--hand", f"right=tcp:127.0.0.1:{rp}",
            "--at", "0:left:grasp", "--at", "0:right:grasp", "--result", str(result)]
    assert ih.main(args) == 2
    assert f"ERROR: 127.0.0.1:{rp}" in capsys.readouterr().err
    res = json.loads(result.read_text())
    held = res["held_at"]["left"]
    assert res["held_at"]["right"].startswith("NOT HELD: ") and f"127.0.0.1:{rp}" in res["error"]
    assert all(300 < v < 1000 for v in held[:4]) and left.f["angle_set"] == held    # caught part way, not left closing
    left.step(5.0)
    assert left.f["angle_act"] == held
    stop_l()
