"""Committed short walks in scripts/real/robot/sonic_planner.py (fake socket + fake odometry, no robot, no sim)."""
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
            "closed_loop": {"speed_min_m_s": 0.12, "commit_min_s": 0.2, "commit_gain": 1.0, "correct_tol_m": 0.04,
                            "max_corrections": 2, "settle_dq_rad_s": 2.0, "unstable_dq_rad_s": 15.0}}


def test_committed_step_reaches_without_correction(tmp_path, monkeypatch):
    monkeypatch.setattr(sp.time, "sleep", lambda s: None)
    t = iter(np.arange(0, 1000, 0.05))
    monkeypatch.setattr(sp.time, "monotonic", lambda: float(next(t)))
    log = tmp_path / "log.json"
    sp.walk_committed(Sock(), plan(0.05), 20, Odom([(0, 0), (0.06, 0.0)]), str(log), {"settled": True})
    import json

    d = json.loads(log.read_text())
    assert d["mode"] == "committed" and d["corrections"] == 0 and d["stop_reason"] == "done"
    assert d["stops"][0]["cmd_s"] == pytest.approx(max(0.2, 0.05 / 0.12), abs=0.01)
    assert {r[3] for r in d["trace"]["rows"]} == {0.12}  # one speed, never steered


def test_committed_step_one_correction_at_most(tmp_path, monkeypatch):
    monkeypatch.setattr(sp.time, "sleep", lambda s: None)
    t = iter(np.arange(0, 1000, 0.05))
    monkeypatch.setattr(sp.time, "monotonic", lambda: float(next(t)))
    log = tmp_path / "log.json"
    sp.walk_committed(Sock(), plan(0.20), 20, Odom([(0, 0), (0.08, 0.0), (0.12, 0.0), (0.15, 0)]), str(log), {})
    import json

    d = json.loads(log.read_text())
    assert d["corrections"] == 1  # max_corrections 2 is capped to 1 for committed steps


def test_stumble_stops_without_corrections(tmp_path, monkeypatch):
    monkeypatch.setattr(sp.time, "sleep", lambda s: None)
    t = iter(np.arange(0, 1000, 0.05))
    monkeypatch.setattr(sp.time, "monotonic", lambda: float(next(t)))
    log = tmp_path / "log.json"
    sock = Sock()
    sp.walk_committed(sock, plan(0.30), 20, Odom([(0, 0), (0.02, 0.1)], dq=30.0), str(log), {})
    import json

    d = json.loads(log.read_text())
    assert d["stop_reason"] == "unstable" and d["corrections"] == 0
    assert d["stops"][0]["why"] == "unstable"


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
