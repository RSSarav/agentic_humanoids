"""real.ground_object: the object to pick from the ground, from an organised point image (geometry only)."""

import numpy as np

from agentic_humanoids.real.config import load_real_config
from agentic_humanoids.real.ground_object import locate_in_points


def _scene(box=((0.56, 0.83), (-0.07, 0.07), 0.36), other=None):
    """Top-down point image of the floor (z = 0) with boxes (x range, y range, top) as raised cells, 1 cm grid."""
    x, y = np.meshgrid(np.arange(0.3, 1.8, 0.01), np.arange(-0.6, 0.6, 0.01), indexing="ij")
    z = np.zeros_like(x)
    for (x0, x1), (y0, y1), top in [b for b in (box, other) if b]:
        z[(x > x0) & (x < x1) & (y > y0) & (y < y1)] = top
    return np.stack([x, y, z], -1), np.ones_like(z, bool)


def test_box_top_and_grasp_point():
    r = locate_in_points(*_scene(), load_real_config())
    assert r["error"] is None
    assert abs(r["top_z_m"] - 0.36) < 1e-6 and abs(r["grasp_rb"][1]) < 0.01
    assert abs(r["grasp_rb"][0] - (0.56 + 0.07)) < 0.02  # inset from the near edge of a long top


def test_near_picks_the_expected_object_and_nothing_is_an_error():
    cfg = load_real_config()
    P, ok = _scene(other=((1.2, 1.6), (0.2, 0.5), 0.5))  # a bigger object elsewhere
    assert locate_in_points(P, ok, cfg)["top_z_m"] == 0.5  # largest wins without a hint
    assert locate_in_points(P, ok, cfg, near=[0.7, 0.0])["top_z_m"] == 0.36
    P, ok = _scene(box=None)
    assert "nothing standing" in locate_in_points(P, ok, cfg)["error"]
