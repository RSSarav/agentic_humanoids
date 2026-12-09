"""SortDetector (sim.detectors.sort) on synthetic trajectories: all correct, swapped, on the rim, dropped, still held,
still moving, never placed; plus the per-cube "in the bucket of its colour" rule it inherits from ContainerRestDetector
(any orientation, bounce allowed, only the rest pose counts)."""

from __future__ import annotations

import numpy as np

from agentic_humanoids.sim.detectors import SORT_STATUSES, SortDetector, SortDetectorConfig

UP = np.array([1.0, 0.0, 0.0, 0.0])
SIDE = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])  # lying on its side
HALF = (0.03, 0.03, 0.05)  # 6 x 6 x 10 cm cube
# three 0.22 x 0.22 inner buckets, floor top 0.512, rim 0.662 (0.5 m stands)
BUCKETS = {
    "bucket_red": {"inner_aabb": [[0.20, -0.50, 0.512], [0.42, -0.28, 0.662]], "color": "red"},
    "bucket_green": {"inner_aabb": [[0.20, 0.28, 0.512], [0.42, 0.50, 0.662]], "color": "green"},
    "bucket_blue": {"inner_aabb": [[-0.20, 0.28, 0.512], [0.02, 0.50, 0.662]], "color": "blue"},
}
CUBES = {f"cube_{c}": {"half_extents": HALF, "color": c} for c in ("red", "green", "blue")}
IN = {"red": (0.31, -0.39, 0.562), "green": (0.31, 0.39, 0.562), "blue": (-0.09, 0.39, 0.562)}
TABLE = {"red": (0.6, -0.1, 0.91), "green": (0.6, 0.1, 0.91), "blue": (0.6, 0.0, 0.91)}


def run(frames, held_steps=None):
    """frames: list of {cube_id: (pos, quat, vel)}; held_steps: {step: cube_id} for the held object."""
    det = SortDetector(BUCKETS, CUBES)
    for k, fr in enumerate(frames):
        poses = {o: (np.asarray(p, float), q) for o, (p, q, _) in fr.items()}
        vels = {o: np.asarray(v, float) for o, (_, _, v) in fr.items()}
        det.update(k, poses, vels, (held_steps or {}).get(k))
    return det.result()


def still(pos_by_color, n=40, quat=None):
    return [{f"cube_{c}": (p, (quat or {}).get(c, UP), (0, 0, 0)) for c, p in pos_by_color.items()}] * n


def test_all_correct_is_success():
    r = run(still(IN))
    assert r["success"] and r["n_correct"] == 3 and r["n_objects"] == 3
    assert r["per_object"]["cube_red"]["container"] == "bucket_red"
    assert set(r["counts"]) == set(SORT_STATUSES)


def test_lying_on_its_side_in_the_right_bucket_counts():
    pos = dict(IN, green=(0.31, 0.39, 0.542))
    r = run(still(pos, quat={"green": SIDE}))
    assert r["per_object"]["cube_green"]["status"] == "correct" and r["n_correct"] == 3


def test_swapped():
    pos = dict(IN, red=IN["green"], green=IN["red"])
    r = run(still(pos))
    assert not r["success"] and r["n_correct"] == 1 and r["counts"]["swapped"] == 2
    assert r["per_object"]["cube_red"]["container"] == "bucket_green"


def test_on_the_rim():
    # centre over the red opening, straddling the +x wall, resting above the rim
    pos = dict(IN, red=(0.42, -0.39, 0.71))
    r = run(still(pos))
    assert r["per_object"]["cube_red"]["status"] == "on_rim" and r["n_correct"] == 2


def test_dropped_after_being_held_vs_never_placed():
    frames = still({"red": (0.4, -0.2, 0.95), "green": TABLE["green"], "blue": IN["blue"]}, n=10)
    frames += still({"red": (0.45, -0.2, 0.03), "green": TABLE["green"], "blue": IN["blue"]}, n=40)  # on the floor
    r = run(frames, held_steps={k: "cube_red" for k in range(10)})
    assert r["per_object"]["cube_red"]["status"] == "dropped"
    assert r["per_object"]["cube_green"]["status"] == "not_placed"
    assert r["per_object"]["cube_blue"]["status"] == "correct" and r["n_correct"] == 1


def test_still_held_at_the_end():
    r = run(still(IN, n=40), held_steps={39: "cube_blue"})
    assert r["per_object"]["cube_blue"]["status"] == "held" and r["n_correct"] == 2 and not r["success"]


def test_still_moving_is_not_counted_until_settled():
    cfg = SortDetectorConfig()
    n_settle = int(round(cfg.settle_s / 0.02))
    falling = [{"cube_red": (IN["red"], UP, (0, 0, -1.0))}] * 20
    det = SortDetector(BUCKETS, {"cube_red": CUBES["cube_red"]})
    for k, fr in enumerate(falling):
        det.update(k, {o: (np.asarray(p), q) for o, (p, q, _) in fr.items()}, {o: np.asarray(v) for o, (_, _, v) in fr.items()}, None)
    assert det.result()["per_object"]["cube_red"]["status"] == "moving"
    for k in range(n_settle):  # bounced, now at rest inside: counts
        det.update(20 + k, {"cube_red": (np.asarray(IN["red"]), UP)}, {"cube_red": np.zeros(3)}, None)
    assert det.result()["per_object"]["cube_red"]["status"] == "correct"


def test_cube_wider_than_the_opening_margin_is_not_inside():
    # centre inside the opening but the footprint crosses the wall (2 cm past wall_tol): on the rim, not correct
    pos = dict(IN, red=(0.41, -0.39, 0.562))
    r = run(still(pos))
    assert r["per_object"]["cube_red"]["status"] != "correct"
