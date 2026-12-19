"""Kick-started closed-loop walks in scripts/real/robot/sonic_planner.py (fake socket + fake odometry, no robot, no sim)."""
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
            "closed_loop": {"stop_lead_m": 0.03, "slow_radius_m": 0.10, "speed_min_m_s": 0.12, "brake_s": 0.6,
                            "kick_s": 0.5, "drive_speed_side_m_s": 0.35, "correct_tol_m": 0.03, "max_corrections": 2,
                            "max_s": 5.0, "settle_dq_rad_s": 2.0, "unstable_dq_rad_s": 15.0}}


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def monotonic(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def _decode_speeds(msgs: list[bytes]) -> list[float]:
    """Commanded speeds of the planner messages (the 'speed' field: one float32 after the 1280-byte header)."""
    import json

    out = []
    for m in msgs:
        body = m[len(b"planner"):] if m.startswith(b"planner") else m
        hdr = json.loads(body[:1280].rstrip(b"\0").decode())
        off = 1280
        for f in hdr["fields"]:
            n = int(np.prod(f["shape"])) * (4 if f["dtype"] in ("f32", "i32") else 8)
            if f["name"] == "speed":
                out.append(float(np.frombuffer(body[off:off + n], np.float32 if f["dtype"] == "f32" else np.float64)[0]))
            off += n
    return out


def test_short_drive_is_kick_started_at_the_walk_speed(monkeypatch):
    """A 0.06 m drive would slow to 0.12 m/s at once (inside the slow radius): the first kick_s go at 0.3 m/s."""
    clock = Clock()
    monkeypatch.setattr(sp, "time", clock)

    class Moving(Odom):  # 0.01 m/s along x: never reaches before the kick ends
        def xy(self):
            return np.array([0.01 * clock.t, 0.0]), 10, 0

    sock = Sock()
    seg = plan(0.06)["segments"][0]
    sp._drive(sock, seg, 20.0, Moving([(0, 0)]), np.zeros(2), np.array([0.06, 0.0]), plan(0.06)["closed_loop"], 0.3, 3.0, [], 0.0)
    v = _decode_speeds(sock.msgs)
    assert v[:10] == [pytest.approx(0.3)] * 10  # 0.5 s at 20 Hz
    assert min(v) == pytest.approx(0.12)  # then the slow-down inside the radius
    k = clock.t
    assert k < 3.0


def test_overshoot_is_corrected_backwards_until_within_tolerance(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(sp, "time", clock)
    landings = iter([np.array([0.21, 0.0]), np.array([0.155, 0.0])])
    pos = {"xy": np.zeros(2)}
    targets = []

    class O(Odom):
        def reset(self, m):
            pos["xy"] = np.zeros(2)

        def xy(self):
            return pos["xy"].copy(), 10, 0

    def fake_drive(sock, seg, hz, odom, origin, target, cl, speed, max_s, trace, t00):
        targets.append((np.round(origin, 3).tolist(), speed))
        pos["xy"] = next(landings)
        return "reached", 3

    monkeypatch.setattr(sp, "_drive", fake_drive)
    log = tmp_path / "log.json"
    sp.walk_closed_loop(Sock(), plan(0.15), 20.0, O([(0, 0)], dq=0.1), str(log))
    import json

    d = json.loads(log.read_text())
    assert [s["after"] for s in d["stops"]] == ["walk", "correction 1"] and d["stop_reason"] == "reached"
    assert targets == [([0.0, 0.0], 0.3), ([0.21, 0.0], 0.3)]  # the correction starts from the measured stop


def test_sideways_drive_speed():
    assert sp.drive_speed([0.0, 0.2], {"speed": 0.3}, {"drive_speed_side_m_s": 0.35}) == 0.35


def test_stumble_stops_without_corrections(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(sp, "time", clock)

    class O(Odom):
        def reset(self, m):
            pass

    calls = []

    def fake_drive(*a, **k):
        calls.append(1)
        return "unstable", 2

    monkeypatch.setattr(sp, "_drive", fake_drive)
    log = tmp_path / "log.json"
    sp.walk_closed_loop(Sock(), plan(0.30), 20.0, O([(0, 0)], dq=0.1), str(log))
    import json

    d = json.loads(log.read_text())
    assert d["stop_reason"] == "unstable" and len(calls) == 1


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
