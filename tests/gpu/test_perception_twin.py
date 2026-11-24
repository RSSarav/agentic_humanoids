"""MuJoCo EGL twin (018.2) on an analytic frame: depth convention, camera pose and geometry (GPU, EGL).

Run:  scripts/remote/clifford/run_job.sh <gpu> logs/perception/test_twin.log \
          .envs/sonic/bin/python -m pytest tests/gpu/test_perception_twin.py -m gpu -q
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif("AH_GPU" not in os.environ, reason="run through scripts/remote/clifford/run_job.sh (pins one GPU)"),
]

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")


@pytest.fixture(scope="module")
def twin_frame():
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.render_twin import MujocoTwin
    from agentic_humanoids.perception.types import PerceptionFrame
    from agentic_humanoids.sim.config import ButtonSceneConfig

    src = PerceptionFrame.synthetic_example(640, 480)
    src.obs.K = np.array([[615.0, 0, 320], [0, 615.0, 240], [0, 0, 1]])
    src.gt_objects[0].position_w = [1.2, 0.05, 1.0]
    from agentic_humanoids.perception.types import GTObject

    src.gt_objects.append(GTObject(object_id="block_1", class_name="block", color_name="blue",
                                   position_w=[1.1, 0.3, 1.0], extents=[0.06, 0.08, 0.1]))
    twin = MujocoTwin(load_perception_config(), ButtonSceneConfig.from_yaml())
    try:
        yield src, twin.render_frame(src)
    finally:
        twin.close()


def test_twin_renders_button_and_wall(twin_frame):
    _, t = twin_frame
    assert t.source == "mujoco_twin" and t.obs.rgb.shape == (480, 640, 3)
    assert (t.obs.instance_ids == t.label_index("button_1")).sum() > 1000
    assert (t.obs.instance_ids == t.label_index("wall_1")).sum() > 10000


def test_twin_depth_is_planar_z_on_the_wall(twin_frame):
    from agentic_humanoids.perception.calibration import plane_check
    from agentic_humanoids.sim.config import ButtonSceneConfig

    _, t = twin_frame
    g = t.gt_objects[0]
    r = plane_check(t, "wall_1", g.position_w, g.normal_w, -ButtonSceneConfig.from_yaml().button.protrusion_m)
    assert r["abs_p95_mm"] < 1.0  # z-depth + pose + geometry consistent to < 1 mm


def test_oracle_on_twin_matches_ground_truth(twin_frame):
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.evaluate import object_errors

    _, t = twin_frame
    r = make_backend(load_perception_config(), "oracle").observe_detailed(t)
    row = object_errors(r, t)[0]
    assert row["detected"] and row["err_mm"] < 3.0 and row["normal_err_deg"] < 1.0


def test_twin_props_and_exposure(twin_frame):
    """Props are mirrored, and the config-driven lighting does not saturate (old hard-coded twin: 27.5% white)."""
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.render_twin import srgb_encode

    _, t = twin_frame
    assert (t.obs.instance_ids == t.label_index("block_1")).sum() > 500
    assert (t.obs.rgb >= 250).all(-1).mean() < 0.01
    cap = t.obs.rgb[t.obs.instance_ids == t.label_index("button_1")].astype(float).mean(0) / 255.0
    want = np.array(srgb_encode(load_perception_config().capture.cap_rgb))
    assert np.all(np.abs(cap - want) < 0.25), (cap, want)
