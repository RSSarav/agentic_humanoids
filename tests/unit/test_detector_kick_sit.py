"""Unit tests: kick (067.1) and seated (067.2) detectors on scripted traces. GPU-free.

Run: .envs/sonic/bin/python -m pytest tests/unit/test_detector_kick_sit.py -q
"""
import numpy as np
import pytest

from agentic_humanoids.sim.detectors import KickDetector, SeatedDetector
from agentic_humanoids.sim.scenes import build_scene
from agentic_humanoids.sim.scenes.sit import SitConfig

SEAT = {"center_xy": [-0.3, 0.0], "yaw": 0.0, "size_xy": [0.42, 0.45], "top_z": 0.45, "pelvis_above_seat_ref_m": 0.166}
KICK_DIR_ENV3 = [0.408, 0.541, -0.736]          # spec kick_direction of runs/sim/scenes_m3a/kick/env3 (foot velocity)


def kick(traj, d=(1, 0, 0)):
    det = KickDetector(direction=d)
    for k, p in enumerate(traj):
        det.update(k, p, np.zeros(3))
    return det.result()


def test_untouched_ball_not_kicked():
    r = kick([[0.3, 0, 0.07]] * 100)
    assert not r["kicked"] and r["displacement_m"] == 0.0 and r["first_move_time_s"] is None


def test_pushed_ball_kicked_and_backwards_push_not_counted():
    fwd = [[0.3 + min(0.01 * max(k - 10, 0), 0.3), 0, 0.07] for k in range(100)]
    assert kick(fwd)["kicked"]
    back = [[0.3 - min(0.01 * max(k - 10, 0), 0.3), 0, 0.07] for k in range(100)]
    assert not kick(back)["kicked"]
    assert kick(back, d=None)["kicked"]                       # horizontal displacement without a direction


def test_nudged_floating_ball_that_falls_is_not_kicked():
    """A floating ball nudged 6 mm and then falling 0.46 m along -z must not count as a kick (verifier case)."""
    d = np.asarray(KICK_DIR_ENV3) / np.linalg.norm(KICK_DIR_ENV3)
    p0 = np.array([0.95, 0.12, 0.528])
    traj = [p0] * 10
    nudge = p0 + 0.006 * d
    traj += [p0 + (nudge - p0) * k / 5 for k in range(1, 6)]
    for k in range(1, 40):                                    # free fall to the ground (z = r = 0.07), then rest
        traj.append(np.array([nudge[0], nudge[1], max(nudge[2] - 0.5 * 9.81 * (0.02 * k) ** 2, 0.07)]))
    r = kick(traj, d=KICK_DIR_ENV3)
    assert not r["kicked"] and r["displacement_m"] < 0.01, r
    assert r["direction_xy"] == pytest.approx([0.602, 0.798], abs=1e-3)


def test_kick_measured_horizontally_along_3d_direction():
    d = np.asarray(KICK_DIR_ENV3)
    h = np.array([d[0], d[1], 0.0]) / np.linalg.norm(d[:2])
    traj = [np.array([0.95, 0.12, 0.528]) + h * min(0.01 * max(k - 10, 0), 0.2) - [0, 0, min(0.01 * k, 0.45)]
            for k in range(60)]
    r = kick(traj, d=KICK_DIR_ENV3)
    assert r["kicked"] and r["displacement_m"] == pytest.approx(0.2, abs=1e-6)
    straight_down = kick([[0.3, 0, 0.5]] * 5 + [[0.3, 0, 0.07]] * 5, d=(0, 0, -1))   # no horizontal direction
    assert not straight_down["kicked"] and straight_down["direction_xy"] is None


def seated(traj, force=None, seat=SEAT):
    det = SeatedDetector(seat)
    for k, p in enumerate(traj):
        det.update(k, p, seat_force_n=None if force is None else force)
    return det.result()


def test_seated_on_seat_for_1s():
    r = seated([[-0.3, 0, 0.51]] * 60)
    assert r["seated"] and r["first_seated_time_s"] == 0.0


def test_not_seated_beside_chair_or_standing_or_too_short_or_no_force():
    assert not seated([[-0.3, 0.6, 0.11]] * 100)["seated"]            # beside the chair, on the floor
    assert not seated([[-0.3, 0.0, 0.79]] * 100)["seated"]            # standing above the seat (too high)
    assert not seated([[-0.3, 0.0, 0.45 + 0.20]] * 100)["seated"]     # hovering 0.20 m > 0.166 + 0.03 m
    assert not seated([[-0.3, 0.0, 0.51]] * 40)["seated"]             # only 0.8 s
    assert not seated([[-0.3, 0.0, 0.51]] * 100, force=10.0)["seated"]  # measured seat force too low


def test_moving_pelvis_breaks_the_run():
    traj = [[-0.3 + 0.01 * (k % 2), 0, 0.51] for k in range(100)]     # 0.5 m/s jitter
    assert not seated(traj)["seated"]


def test_height_limit_comes_from_the_reference():
    r = seated([[-0.3, 0.0, 0.45 + 0.19]] * 60)
    assert r["seated"] and r["max_pelvis_above_seat_m"] == pytest.approx(0.196)
    low_ref = dict(SEAT, pelvis_above_seat_ref_m=0.10)                 # a lower reference tightens the limit
    assert not seated([[-0.3, 0.0, 0.45 + 0.19]] * 60, seat=low_ref)["seated"]
    no_ref = {k: v for k, v in SEAT.items() if k != "pelvis_above_seat_ref_m"}
    assert SeatedDetector(no_ref).max_above_m == pytest.approx(0.166 + 0.03)   # config fallback


def test_yawed_seat_is_tested_in_its_own_frame():
    yawed = dict(SEAT, center_xy=[0.0, 0.0], yaw=np.pi / 4, size_xy=[0.42, 0.45])
    # inside the yawed world AABB (half-extent 0.31 + 5 cm margin) but outside the seat rectangle + 5 cm margin
    corner = [0.26 / np.sqrt(2) + 0.24 / np.sqrt(2), 0.26 / np.sqrt(2) - 0.24 / np.sqrt(2) + 0.20, 0.56]
    det = SeatedDetector(yawed)
    aabb_half = (0.21 + 0.225) / np.sqrt(2)                               # world AABB half-extent of the yawed seat
    assert np.all(np.abs(corner[:2]) <= aabb_half + 0.05)                 # the old world-AABB test accepted it
    local = det.seat_local_xy(corner)
    assert np.any(np.abs(local) > det.half + 0.05)
    assert not seated([corner] * 60, seat=yawed)["seated"]
    assert seated([[0.05, 0.05, 0.56]] * 60, seat=yawed)["seated"]


def test_from_spec_uses_seat_box_and_motion_reference():
    s = build_scene("sit")
    d = SeatedDetector.from_spec(s)
    assert d.center.tolist() == pytest.approx(list(SitConfig.from_yaml().default_center_xy))
    assert d.ref_above_m == pytest.approx(0.166)                         # default chair: no motion -> fallback
    p = {"seat_top_z": 0.40, "seat_center_xy": np.array([1.13, 0.91]), "yaw": -1.247, "pelvis_pos": [1.15, 0.96, 0.566]}
    d2 = SeatedDetector.from_spec(build_scene("sit", placement=p))
    assert d2.ref_above_m == pytest.approx(0.166) and d2.yaw == pytest.approx(-1.247)
