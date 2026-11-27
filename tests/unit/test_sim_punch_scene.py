"""Punch scene (issue 160): pad placed from the wrist path is hit when that path is replayed; misses when it is not."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.sim.detectors import DetectorsConfig, PunchDetector
from agentic_humanoids.sim.scenes import SCENES, build_scene
from agentic_humanoids.sim.scenes.punch import PunchConfig, build_punch, place_pad_from_wrist

DT = 0.02


def _punch_path(direction, reach: float = 0.35, start=(0.1, -0.15, 1.0), n: int = 30) -> np.ndarray:
    """Wrist out along ``direction`` and back in 0.6 s (cosine profile: peak 1.8 m/s, 1.3 m/s at the pad face)."""
    s = 0.5 * (1 - np.cos(np.linspace(0, 2 * np.pi, n)))  # 0 -> 1 -> 0
    return np.asarray(start) + reach * s[:, None] * np.asarray(direction, float)[None]


def _replay(scene, path) -> dict:
    d = PunchDetector(scene.extras["pad"], DetectorsConfig.from_yaml().punch, dt_s=DT)
    vel = np.gradient(path, DT, axis=0)
    for t in range(len(path)):
        d.update(t, path[t], vel[t])
    return d.result()


@pytest.mark.parametrize("yaw_deg", [0.0, 25.0, -40.0])
def test_pad_placed_from_the_wrist_is_hit(yaw_deg: float) -> None:
    y = np.deg2rad(yaw_deg)
    d = np.array([np.cos(y), np.sin(y), 0.0])
    path = _punch_path(d)
    face, dd = place_pad_from_wrist(path, contact_offset_m=PunchConfig.from_yaml().contact_offset_m)
    assert np.allclose(dd, d, atol=1e-6)
    scene = build_punch(PunchConfig.from_yaml(), face, dd)
    assert scene.get("punch_pad").yaw == pytest.approx(y)
    r = _replay(scene, path)
    assert r["hit"] and r["hand_hit"] and r["max_speed_into_pad_mps"] > 1.0


def test_short_punch_misses_the_pad() -> None:
    path = _punch_path([1.0, 0.0, 0.0])
    face, d = place_pad_from_wrist(path)
    scene = build_punch(PunchConfig.from_yaml(), face, d)
    assert not _replay(scene, _punch_path([1.0, 0.0, 0.0], reach=0.25))["hit"]  # 10 cm short


def test_box_centre_is_half_a_depth_behind_the_face() -> None:
    cfg = PunchConfig.from_yaml()
    s = build_punch(cfg, (0.5, 0.0, 1.0), (0.0, 1.0, 0.0))
    assert np.allclose(s.get("punch_pad").pos, (0.5, 0.5 * cfg.pad.depth_m, 1.0))
    assert np.allclose(s.extras["pad"]["normal"], (0.0, -1.0, 0.0))


def test_registered_scene() -> None:
    assert "punch" in SCENES and build_scene("punch").name == "punch"
