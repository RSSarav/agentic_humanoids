"""Ticket 026.2: SMPL-22 skeleton loader / transform tests (CPU) and a tiny EGL render smoke test (skipped without EGL)."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

# The render package needs mujoco (sonic env; the trajgen env has none). Check without importing it, so the render code
# can still choose its EGL backend before mujoco loads.
if importlib.util.find_spec("mujoco") is None:
    pytest.skip("mujoco is not installed in this env", allow_module_level=True)

from agentic_humanoids.frames import hml3d_from_world  # noqa: E402
from agentic_humanoids.render.smpl_skeleton import (  # noqa: E402
    SMPL22_BONES,
    SMPL22_PARENTS,
    load_dc_results,
    render_skeleton_frames,
    skeleton_world,
)

REPO = Path(__file__).resolve().parents[2]
BP = REPO / "submodules/DreamControl/TrajGen/sample/Button_Press_sim/results.npy"


def test_chain_has_22_joints_and_21_bones():
    assert len(SMPL22_PARENTS) == 22
    assert len(SMPL22_BONES) == 21
    assert SMPL22_PARENTS[0] == -1 and all(0 <= p < c for c, p in SMPL22_BONES)


def test_transform_matches_shared_frame_and_round_trips():
    pts = np.random.default_rng(0).normal(size=(5, 22, 3))
    w = skeleton_world(pts)
    assert np.allclose(w[..., 0], pts[..., 2]) and np.allclose(w[..., 1], pts[..., 0]) and np.allclose(w[..., 2], pts[..., 1])
    assert np.max(np.abs(np.asarray(hml3d_from_world(w)) - pts)) < 1e-12


@pytest.mark.skipif(not BP.exists(), reason="shipped DreamControl results.npy not present (submodule not cloned)")
def test_load_shipped_button_sample_and_hint_markers():
    j, hint, mask = load_dc_results(BP, 0)
    assert j.shape[1:] == (22, 3) and hint.shape == j.shape and mask.shape == j.shape[:2]
    assert mask[:, 21].any(), "button press constrains the right wrist (joint 21)"
    t = int(np.nonzero(mask[:, 21])[0][0])
    hint_w = skeleton_world(hint)
    # the rendered hint marker is exactly the shared transform of the stored hint (spec: within 1e-6 m)
    assert np.linalg.norm(hint_w[t, 21] - skeleton_world(hint[t, 21])) < 1e-6
    # informative only: how close the generated wrist got to its hint (guidance is not exact)
    d = np.linalg.norm(skeleton_world(j)[t, 21] - hint_w[t, 21])
    assert np.isfinite(d)


def test_render_smoke(mujoco_egl_requested):
    # Opt-in by MUJOCO_GL=egl at session start (tests/unit/conftest.py), not os.environ now: render.scene sets
    # MUJOCO_GL=egl at import, after another test module may already have loaded mujoco with its GLFW backend.
    if not mujoco_egl_requested:
        pytest.skip("needs MUJOCO_GL=egl at session start and one visible GPU")
    import mujoco

    assert "egl" in mujoco.GLContext.__module__, mujoco.GLContext   # mujoco loaded with the EGL backend
    j = np.zeros((3, 22, 3))
    j[:, :, 2] = np.linspace(0.1, 1.6, 22)
    frames, fps = render_skeleton_frames(j, size=(64, 48))
    assert frames.shape == (3, 48, 64, 3) and frames.dtype == np.uint8 and fps == 20.0
