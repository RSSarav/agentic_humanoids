"""Pulse walks in scripts/real/robot/sonic_planner.py (fake socket + fake odometry, no robot, no sim)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "real" / "robot"))
sp = pytest.importorskip("sonic_planner")


class Sock:
    def __init__(self) -> None:
        self.msgs: list[bytes] = []

    def send(self, m: bytes) -> None:
        self.msgs.append(m)


class Odom:
    """xy follows a scripted sequence per stop; leg joint speed is constant (``dq``)."""

    def __init__(self, stops: list[tuple[float, float]], dq: float = 0.5) -> None:
        self.stops, self.i, self.dq = stops, 0, dq

    def xy(self):
        return np.array(self.stops[min(self.i, len(self.stops) - 1)], float), 10, 0

    def leg_dq_max(self, window_s: float) -> float:
        return self.dq

    def wait_settled(self, dq_max: float, window_s: float, max_s: float):
        self.i += 1  # each settle = the next measured stop
        return self.dq < dq_max, 0.5, self.dq


def plan(dx: float, dy: float = 0.0) -> dict:
    return {"displacement_m": [dx, dy],
            "segments": [{"mode": 1, "movement": [1, 0, 0], "facing": [1, 0, 0], "speed": 0.3, "duration_s": 1.0},
                         {"mode": 0, "movement": [0, 0, 0], "facing": [1, 0, 0], "speed": -1, "duration_s": 0.0}],
            "closed_loop": {"pulse_tol_m": 0.03, "pulse_max": 4, "pulse_drive_above_m": 0.2, "max_corrections": 2,
                            "settle_dq_rad_s": 2.0, "unstable_dq_rad_s": 15.0}}


def _clock(monkeypatch):
    monkeypatch.setattr(sp.time, "sleep", lambda s: None)
    t = iter(np.arange(0, 1000, 0.05))
    monkeypatch.setattr(sp.time, "monotonic", lambda: float(next(t)))


def _log(path):
    import json

    return json.loads(path.read_text())


def test_one_library_pulse_at_a_speed_sonic_steps_at(tmp_path, monkeypatch):
    _clock(monkeypatch)
    log = tmp_path / "log.json"
    sp.walk_pulses(Sock(), plan(0.06), 20, Odom([(0, 0), (0.055, 0.0)]), str(log), {"settled": True})
    d = _log(log)
    assert d["mode"] == "pulses" and d["stop_reason"] == "reached" and [s["kind"] for s in d["stops"]] == ["forward"]
    assert {r[3] for r in d["trace"]["rows"]} == {0.5}  # the library's forward pulse, never 0.12 m/s


def test_overshoot_is_corrected_backwards(tmp_path, monkeypatch):
    _clock(monkeypatch)
    log = tmp_path / "log.json"
    sp.walk_pulses(Sock(), plan(0.10), 20, Odom([(0, 0), (0.17, 0.0), (0.11, 0.0)]), str(log), {})
    d = _log(log)
    assert d["stop_reason"] == "reached" and [s["kind"] for s in d["stops"]] == ["forward", "back"]


def test_large_remainder_is_driven_then_pulsed(tmp_path, monkeypatch):
    _clock(monkeypatch)
    pos = {"xy": [(0, 0)]}
    odom = Odom([(0, 0), (0.22, 0.0), (0.29, 0.0)])

    def fake_drive(sock, seg, hz, o, origin, target, cl, speed, max_s, trace, t00):
        assert np.allclose(target, [0.30, 0.0]) and speed >= 0.2
        return "reached", 4

    monkeypatch.setattr(sp, "_drive", fake_drive)
    log = tmp_path / "log.json"
    sp.walk_pulses(Sock(), plan(0.30), 20, odom, str(log), {})
    d = _log(log)
    assert [s["kind"] for s in d["stops"]] == ["drive", "forward"] and d["stop_reason"] == "reached"


def test_stops_when_no_pulse_improves_and_after_max_rounds(tmp_path, monkeypatch):
    _clock(monkeypatch)
    log = tmp_path / "log.json"
    sp.walk_pulses(Sock(), plan(0.0, 0.045), 20, Odom([(0, 0)]), str(log), {})  # half of the 0.12 m side pulse: stay
    assert _log(log)["stop_reason"] == "best reachable" and _log(log)["stops"] == []
    sp.walk_pulses(Sock(), plan(0.15), 20, Odom([(0, 0)]), str(log), {})  # never moves
    d = _log(log)
    assert d["stop_reason"] == "max_pulses" and len(d["stops"]) == 4 and d["error_m"] == pytest.approx(0.15)


def test_stumble_stops_without_more_pulses(tmp_path, monkeypatch):
    _clock(monkeypatch)
    log = tmp_path / "log.json"
    sp.walk_pulses(Sock(), plan(0.12), 20, Odom([(0, 0), (0.02, 0.1)], dq=30.0), str(log), {})
    d = _log(log)
    assert d["stop_reason"] == "unstable" and len(d["stops"]) == 1 and d["stops"][0]["why"] == "unstable"


def test_mark_writes_only_when_env_set(tmp_path, monkeypatch):
    f = tmp_path / "marks"
    monkeypatch.delenv("AH_PROBE_MARKS", raising=False)
    sp.mark("idle 1.0 s")
    assert not f.exists()
    monkeypatch.setenv("AH_PROBE_MARKS", str(f))
    sp.mark("idle 1.0 s")
    assert f.read_text() == "cmd idle 1.0 s\n"


def test_refuses_to_walk_when_not_standing_still(tmp_path, monkeypatch):
    monkeypatch.setattr(sp.time, "sleep", lambda s: None)
    t = iter(np.arange(0, 1000, 0.05))
    monkeypatch.setattr(sp.time, "monotonic", lambda: float(next(t)))

    class Down(Odom):
        def reset(self, m):
            pass

    sock, log = Sock(), tmp_path / "log.json"
    p = plan(0.05)
    sp.walk_closed_loop(sock, p, 20, Down([(0, 0)], dq=60.0), str(log))
    import json

    d = json.loads(log.read_text())
    assert d["mode"] == "refused" and d["stop_reason"] == "unstable_before_walk"
