"""Punch detector (issue 160): fast hand hit, slow touch, side miss, retreat, pad push, yawed pad, bad normal."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.sim.detectors import DetectorsConfig, PunchDetector

PAD = {"center": [0.5, 0.0, 1.2], "normal": [-1.0, 0.0, 0.0], "size_yz": [0.2, 0.3]}


def _swing(d: PunchDetector, start, vel, steps: int = 40, dt: float = 0.02, pad=None) -> dict:
    p, v = np.asarray(start, float), np.asarray(vel, float)
    for t in range(steps):
        d.update(t, p + v * dt * t, v, None if pad is None else pad(t))
    return d.result()


def _det(pad=PAD) -> PunchDetector:
    return PunchDetector(pad, DetectorsConfig.from_yaml().punch)


def test_fast_straight_punch_hits() -> None:
    r = _swing(_det(), [0.2, 0.0, 1.2], [2.0, 0.0, 0.0])
    assert r["hit"] and r["hand_hit"] and not r["pad_hit"]


def test_slow_touch_is_not_a_punch() -> None:
    r = _swing(_det(), [0.2, 0.0, 1.2], [0.5, 0.0, 0.0], steps=60)
    assert not r["hit"] and r["min_gap_m"] <= 0.0


def test_passing_beside_the_pad_misses() -> None:
    r = _swing(_det(), [0.2, 0.25, 1.2], [2.0, 0.0, 0.0])  # 0.25 m to the side of a 0.2 m wide face
    assert not r["hit"] and r["min_gap_m"] is None


def test_retracting_hand_at_the_face_does_not_count() -> None:
    r = _swing(_det(), [0.5, 0.0, 1.2], [-2.0, 0.0, 0.0])
    assert not r["hit"]


def test_pad_push_counts_without_a_hand_hit() -> None:
    r = _swing(_det(), [0.0, 0.0, 0.5], [0.0, 0.0, 0.0], pad=lambda t: [0.5 + 0.002 * t, 0.0, 1.2])
    assert r["hit"] and r["pad_hit"] and not r["hand_hit"] and r["pad_displacement_m"] == pytest.approx(0.078)


def test_yawed_pad() -> None:
    yaw = np.deg2rad(30.0)
    n = [-np.cos(yaw), -np.sin(yaw), 0.0]
    pad = {"center": [0.5, 0.3, 1.2], "normal": n, "size_yz": [0.2, 0.3]}
    start = np.array(pad["center"]) + 0.3 * np.array(n)
    assert _swing(_det(pad), start, -2.0 * np.array(n))["hand_hit"]


def test_zero_normal_rejected() -> None:
    with pytest.raises(ValueError):
        PunchDetector({"center": [0, 0, 1], "normal": [0, 0, 0]})


def test_yaml_thresholds_are_loaded() -> None:
    c = DetectorsConfig.from_yaml().punch
    assert (c.contact_m, c.min_hand_speed_mps, c.min_pad_displacement_m) == (0.03, 1.0, 0.02)
