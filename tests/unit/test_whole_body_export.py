"""Whole-body export (clips that step or crouch) and its safety limits (real.export)."""

import numpy as np

from agentic_humanoids.real.config import load_real_config
from agentic_humanoids.real.export import safety_check, sonic_arrays
from agentic_humanoids.schemas import CanonicalMotion


def _stepping_clip(dx=0.4, yaw=0.3, drop=0.0, T=80):
    m = CanonicalMotion.standing(T, fps=20.0)
    s = np.linspace(0.0, 1.0, T)
    m.root_pos[:, 0] += dx * s
    m.root_pos[:, 2] -= drop * np.sin(np.pi * s)
    h = yaw * s / 2.0
    m.root_quat = np.stack([np.cos(h), 0 * h, 0 * h, np.sin(h)], axis=1)
    return m


def test_whole_body_export_ends_where_the_clip_ends_without_a_turn_jump():
    cfg = load_real_config()
    a, info = sonic_arrays(_stepping_clip(), cfg.export, whole_body=True)
    rp = info["root_pos"]
    assert rp[-1, 0] > 0.35  # no slide back to the start
    rep = safety_check(a, info, cfg.safety)
    assert rep["metrics"]["root_ang_speed_rad_s"] < 0.5 and rep["metrics"]["root_travel_m"] > 0.35
    assert not any("legs move" in f or "pelvis moves" in f for f in rep["failures"])
    # the standing export of the same clip slides the pelvis back to the start
    _, info2 = sonic_arrays(_stepping_clip(), cfg.export)
    assert abs(info2["root_pos"][-1, 0]) < 0.01


def test_whole_body_limits_catch_a_too_deep_crouch_and_a_long_walk():
    cfg = load_real_config()
    a, info = sonic_arrays(_stepping_clip(dx=1.5, drop=0.4), cfg.export, whole_body=True)
    fails = " ".join(safety_check(a, info, cfg.safety)["failures"])
    assert "min_pelvis_height_m" in fails and "root_travel_m" in fails
