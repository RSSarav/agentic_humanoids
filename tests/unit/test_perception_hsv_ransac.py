"""Opt-in ``hsv_ransac`` perception backend (``perception/interop/hsv_ransac.py``): registry, contract, failure modes,
RANSAC robustness, accuracy on the saved Isaac RTX frame. CPU only.

Run: .envs/sonic/bin/python -m pytest tests/unit/test_perception_hsv_ransac.py -q
"""

from __future__ import annotations

import doctest
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.perception.backends import available_backends, make_backend
from agentic_humanoids.perception.backends.base import optional_backends
from agentic_humanoids.perception.config import load_perception_config
from agentic_humanoids.perception.types import PerceptionFrame

REPO = Path(__file__).resolve().parents[2]
RTX = REPO / "runs/demo/e2e/20261123T193008Z/attempt0_seed0/perception/frame_001.npz"


def _cfg(*extra: str):
    return load_perception_config(["localize.min_pixels=10", *extra])


def test_doctests():
    import agentic_humanoids.perception.backends.base as base
    import agentic_humanoids.perception.interop.hsv_ransac as hr

    for m in (hr, base):
        assert doctest.testmod(m).failed == 0


def test_opt_in_registry_leaves_defaults_unchanged():
    assert available_backends() == ["gt", "hybrid", "learned", "oracle"]
    assert optional_backends() == ["hsv_ransac"]
    assert load_perception_config().backend == "oracle"
    b = make_backend(load_perception_config(["backend=hsv_ransac"]))
    assert b.name == "hsv_ransac" and available_backends() == ["gt", "hybrid", "learned", "oracle"]
    with pytest.raises(AHError) as ei:
        make_backend(load_perception_config(), "nope")
    assert ei.value.code.value == "INVALID_REQUEST" and ei.value.info.detail["optional"] == ["hsv_ransac"]


def test_same_contract_as_other_backends():
    f = PerceptionFrame.synthetic_example()
    r = make_backend(_cfg(), "hsv_ransac").observe_detailed(f, "button")
    o = make_backend(_cfg(), "oracle").observe_detailed(f, "button")
    assert r.scene_graph.frame == "robot_base" and r.scene_graph.ids() == o.scene_graph.ids() == ["button_1"]
    assert set(r.objects["button_1"]) == set(o.objects["button_1"])
    assert np.linalg.norm(np.subtract(r.objects["button_1"]["position_w"], o.objects["button_1"]["position_w"])) < 1e-3
    g = r.scene_graph.objects[0]
    assert (g.class_name, g.color_name) == ("button", "red")
    assert r.errors == [] and {"ground_button", "lift_ransac_button"} <= set(r.timings_ms)


def test_perceiver_tier_and_query_none():
    from agentic_humanoids.perception.perceiver import BackendPerceiver

    p = BackendPerceiver.from_config(_cfg("backend=hsv_ransac"), PerceptionFrame.synthetic_example)
    assert p.tier == "hsv_ransac (HSV colour mask + simulator depth + RANSAC plane)"
    assert p.perceive().ids() == ["button_1"]  # no query -> learned.default_classes


def test_not_found_and_no_depth_are_typed_errors():
    f = PerceptionFrame.synthetic_example()
    f.obs.rgb[:] = 190  # no red anywhere
    r = make_backend(_cfg(), "hsv_ransac").observe_detailed(f, "button")
    assert r.scene_graph.ids() == [] and r.errors[0].code.value == "PERCEPTION_FAILED"
    assert "no button detected" in r.errors[0].message
    f = PerceptionFrame.synthetic_example()
    f.obs.depth[f.obs.instance_ids == 1] = 0.0  # cap visible, no depth under it
    r = make_backend(_cfg(), "hsv_ransac").observe_detailed(f, "button")
    assert r.scene_graph.ids() == [] and "no RANSAC plane" in r.errors[0].message


def test_ransac_rejects_off_plane_points():
    """A 40 deg oblique face with 25% of its pixels 8 mm behind it: the depth MAD band keeps them (the face spans
    0.4 m of depth), RANSAC drops them, and the lifted point lies on the true face."""
    from agentic_humanoids.perception.interop.hse_schema import CameraIntrinsics, Detection2D, RGBDFrame
    from agentic_humanoids.perception.interop.hsv_ransac import FaceRansacCfg, RansacPlaneLifter

    k = CameraIntrinsics(200.0, 200.0, 31.5, 31.5, 64, 64)
    v, u = np.mgrid[0:64, 0:64]
    t = np.tan(np.radians(40.0))
    z = 2.0 / (1.0 - t * (u - k.cx) / k.fx)  # plane z = 2 + t x (camera frame)
    bad = np.random.default_rng(0).random(z.shape) < 0.25
    f = RGBDFrame(np.zeros((64, 64, 3), np.uint8), (z + 0.008 * bad).astype(np.float32), k, np.eye(4), 0.0)
    m = np.zeros((64, 64), bool)
    m[8:56, 8:56] = True
    lifter = RansacPlaneLifter(FaceRansacCfg(axis_mode="none"))
    p = lifter.lift(f, Detection2D((31.5, 31.5), 1.0, mask=m))
    L = lifter.last
    b = bad[L["rows"], L["cols"]]
    assert len(L["rows"]) == int(m.sum())  # nothing dropped by the depth MAD band
    assert not L["inliers"][b].any() and L["inliers"][~b].mean() > 0.99
    c = np.asarray(p.p_cam)
    assert abs(c[2] - t * c[0] - 2.0) / np.hypot(1.0, t) < 2e-4


@pytest.mark.skipif(not RTX.exists(), reason="saved Isaac RTX frame not present")
def test_rtx_frame_accuracy():
    f = PerceptionFrame.load(RTX)
    r = make_backend(load_perception_config(), "hsv_ransac").observe_detailed(f, "button")
    gt = next(g for g in f.gt_objects if g.object_id == "button_1")
    err = 1000.0 * np.linalg.norm(np.subtract(r.objects["button_1"]["position_w"], gt.position_w))
    assert err < 2.0 and r.objects["button_1"]["sources"]["plane"] == "ransac"
