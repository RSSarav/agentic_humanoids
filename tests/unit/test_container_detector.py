"""ContainerRestDetector (sim.detectors.container) on synthetic trajectories: inside, bounced out, rim-resting,
still falling at the timeout, tipped cube, slow fall-in after resting on the fingers, and the old BasketDetector's
verdict on the same trajectories."""

from __future__ import annotations

import numpy as np

from agentic_humanoids.sim.detectors import (
    BasketDetector,
    BasketState,
    ContainerDetectorConfig,
    ContainerRestDetector,
    ContainerState,
    DetectorsConfig,
)

AABB = [[0.21, -0.57, 0.012], [0.51, -0.27, 0.162]]  # the M0b basket (inner 0.30 x 0.30, rim 0.162)
HALF = (0.03, 0.03, 0.05)  # 6 x 6 x 10 cm cube
UP = np.array([1.0, 0.0, 0.0, 0.0])
SIDE = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])  # tipped onto its side (x-axis rotation 90 deg)


def run(traj, cfg=None, release=10):
    """traj: list of (pos, quat, vel); attached for the first ``release`` steps."""
    det = ContainerRestDetector(AABB, HALF, cfg or ContainerDetectorConfig())
    old = BasketDetector(AABB, max(HALF), DetectorsConfig().basket)
    for k, (p, q, v) in enumerate(traj):
        det.update(ContainerState(k, np.asarray(p, float), np.asarray(q, float), np.asarray(v, float), attached=k < release))
        old.update(BasketState(k, np.asarray(p, float), np.asarray(v, float), attached=k < release))
    return det.result(), old.result()


def fall(xy0, xy1, z0, z_rest, n_fall, n_rest, quat_rest=UP, n_hold=10):
    out = [((xy0[0], xy0[1], z0), UP, (0, 0, 0))] * n_hold
    for i in range(n_fall):
        t = (i + 1) / n_fall
        xy = (1 - t) * np.asarray(xy0) + t * np.asarray(xy1)
        out.append(((xy[0], xy[1], z0 + t * (z_rest - z0)), UP, (0, 0, -3.0)))
    out += [((xy1[0], xy1[1], z_rest), quat_rest, (0, 0, 0))] * n_rest
    return out


def test_inside_released_over_the_wall_counts():
    # released 1 cm inside the wall (outside the old shrunk box), lands on the floor upright
    r, old = run(fall((0.50, -0.42), (0.40, -0.40), 0.35, 0.062, 15, 60))
    assert r["success"] and r["reason"] == "inside" and r["inside_at_release"] is False
    assert not old["success"]  # the 087 rule fails it at the release step


def test_tipped_onto_its_side_counts():
    r, old = run(fall((0.36, -0.42), (0.40, -0.33), 0.35, 0.042, 15, 60, quat_rest=SIDE))
    assert r["success"] and r["final"]["inside"]
    assert not old["success"]  # the old floor bound (z >= floor + 0.05) fails a cube lying on its side


def test_bounced_out_fails():
    r, _ = run(fall((0.36, -0.42), (0.02, -0.35), 0.35, 0.03, 20, 300))
    assert not r["success"] and r["reason"] == "bounced_out" and r["done"]


def test_rim_resting_fails():
    # settled straddling the +x wall (centre over the opening, footprint across the wall), centre above the rim
    r, _ = run(fall((0.36, -0.42), (0.50, -0.42), 0.35, 0.21, 15, 300))
    assert not r["success"] and r["reason"] == "rim_resting"


def test_still_falling_at_timeout():
    cfg = ContainerDetectorConfig(timeout_s=1.0)
    traj = [((0.36, -0.42, 0.35), UP, (0, 0, 0))] * 10 + [((0.36, -0.42, 0.35 - 0.001 * i), UP, (0, 0, -0.5)) for i in range(100)]
    r, _ = run(traj, cfg)
    assert not r["success"] and r["reason"] == "still_moving" and r["done"]


def test_resting_on_the_fingers_then_falling_in_counts():
    # settled OUTSIDE (held up beside the opening) for 1.5 s, then falls in before the timeout
    hold = [((0.53, -0.42, 0.40), UP, (0, 0, 0))] * 75
    traj = [((0.53, -0.42, 0.40), UP, (0, 0, 0))] * 10 + hold + fall((0.53, -0.42), (0.45, -0.42), 0.40, 0.062, 10, 60, n_hold=0)
    r, _ = run(traj)
    assert r["success"] and r["reason"] == "inside"


def test_never_released_is_not_a_place():
    det = ContainerRestDetector(AABB, HALF)
    for k in range(50):
        det.update(ContainerState(k, np.array([0.36, -0.42, 0.062]), UP, np.zeros(3), attached=True))
    assert det.result()["reason"] == "not_released" and not det.result()["success"]


def test_config_from_yaml():
    c = DetectorsConfig.from_yaml().container
    assert c.settle_s > 0 and c.timeout_s > c.settle_s
