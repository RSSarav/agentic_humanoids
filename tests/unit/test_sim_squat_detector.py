"""Squat detector (issue 161): real SONIC squat clip, shallow dip, no recovery, explicit target, config round trip."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.sim.detectors import DetectorsConfig, SquatDetector
from agentic_humanoids.tracking.example_clips import clip_config, load_example_clip


def _run(z, **kw) -> dict:
    d = SquatDetector(DetectorsConfig.from_yaml().squat, **kw)
    for t, zz in enumerate(z):
        d.update(t, [0.0, 0.0, float(zz)])
    return d.result()


@pytest.mark.skipif(not clip_config()["clip_dir"].is_dir(), reason="SONIC submodule not cloned")
def test_sonic_squat_clip_reference_is_a_success() -> None:
    m = load_example_clip("squat_001__A359")
    r = _run(np.concatenate([m.root_pos[:, 2], np.full(50, m.root_pos[-1, 2])]))
    assert r["success"] and r["drop_m"] == pytest.approx(0.515, abs=0.005)


def test_shallow_dip_is_not_a_squat() -> None:
    z = np.concatenate([np.full(20, 0.79), np.linspace(0.79, 0.70, 30), np.linspace(0.70, 0.79, 30), np.full(50, 0.79)])
    r = _run(z)
    assert not r["squatted"] and not r["success"]


def test_staying_down_is_not_a_success() -> None:
    r = _run(np.concatenate([np.full(20, 0.79), np.linspace(0.79, 0.30, 50), np.full(100, 0.30)]))
    assert r["squatted"] and not r["recovered"] and not r["success"]


def test_brief_return_shorter_than_hold_does_not_count() -> None:
    z = np.concatenate([np.full(10, 0.79), np.full(20, 0.40), np.full(10, 0.79), np.full(20, 0.40)])
    assert not _run(z)["recovered"]


def test_explicit_target_height() -> None:
    z = np.concatenate([np.full(10, 0.79), np.full(20, 0.45), np.full(40, 0.79)])
    assert not _run(z, target_z=0.40)["squatted"]
    assert _run(z, target_z=0.50)["success"]


def test_yaml_thresholds_are_loaded() -> None:
    c = DetectorsConfig.from_yaml().squat
    assert (c.min_drop_m, c.recover_margin_m, c.recover_hold_s) == (0.15, 0.05, 0.5)
