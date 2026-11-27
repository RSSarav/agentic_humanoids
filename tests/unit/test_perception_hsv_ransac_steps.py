"""Perception step images (``perception/steps.py``) for any backend, and the twin's demo additions. CPU only.

Run: .envs/sonic/bin/python -m pytest tests/unit/test_perception_hsv_ransac_steps.py -q
"""

from __future__ import annotations

import doctest
import inspect
import json

import numpy as np
import pytest

from agentic_humanoids.perception.backends import make_backend
from agentic_humanoids.perception.config import load_perception_config
from agentic_humanoids.perception.steps import STEP_NAMES, StepRecorder, save_steps
from agentic_humanoids.perception.types import PerceptionFrame


def _cfg():
    return load_perception_config(["localize.min_pixels=10"])


def test_doctests():
    import agentic_humanoids.perception.steps as st

    assert doctest.testmod(st).failed == 0


@pytest.mark.parametrize("name,source,kind", [("hsv_ransac", "backend", "hsv:mask"), ("oracle", "refit", "oracle")])
def test_save_steps_writes_all_five_steps(tmp_path, name, source, kind):
    b = make_backend(_cfg(), name)
    rec = StepRecorder(b)
    f = PerceptionFrame.synthetic_example(320, 240)
    info = save_steps(tmp_path, f, b.observe_detailed(f, "button"), rec, tier=b.describe())
    assert [s["name"] for s in info["steps"]] == list(STEP_NAMES)
    assert all((tmp_path / s["file"]).exists() and s["caption"] for s in info["steps"])
    assert info["source"] == source and info["numbers"]["mask_kind"] == kind and info["numbers"]["err_mm"] < 1.0
    assert json.loads((tmp_path / "steps.json").read_text())["tier"] == b.describe()
    z = np.load(tmp_path / "steps.npz")
    assert {"mask", "points_w", "inliers", "normal_w", "target_w"} <= set(z.files)
    if source == "refit":
        assert info["numbers"]["refit_vs_estimate_mm"] < 0.01  # the re-fit reproduces the estimator


def test_recorder_does_not_change_results_or_other_instances():
    f = PerceptionFrame.synthetic_example()
    a, b = make_backend(_cfg(), "oracle"), make_backend(_cfg(), "oracle")
    rec = StepRecorder(a)
    ra, rb = a.observe_detailed(f, "button"), b.observe_detailed(f, "button")
    assert ra.objects == rb.objects and rec.candidates and "_depth" not in vars(b)


def test_gt_backend_has_no_mask_steps(tmp_path):
    b = make_backend(_cfg(), "gt")
    f = PerceptionFrame.synthetic_example()
    info = save_steps(tmp_path, f, b.observe_detailed(f, "button"), StepRecorder(b))
    assert info["source"] == "none" and [s["name"] for s in info["steps"]] == ["rgb", "detection", "depth", "target"]


def test_twin_hand_option_defaults_to_mjcf_as_shipped():
    from agentic_humanoids.perception.render_twin import MujocoTwin

    sig = inspect.signature(MujocoTwin.__init__)
    assert sig.parameters["hand"].default is None and hasattr(MujocoTwin, "render_state")
