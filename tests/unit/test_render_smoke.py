"""Render module smoke tests: real MuJoCo EGL rendering in a tmp dir (marker gpu: run via scripts/remote/clifford/run_job.sh on an idle GPU)."""
import os

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from agentic_humanoids.render import (MotionArrays, fk_body_positions, render_compare, render_frames,  # noqa: E402
                                      render_motion, render_telemetry)
from agentic_humanoids.render.scene import Scene  # noqa: E402
from agentic_humanoids.render.config import load_config  # noqa: E402

pytestmark = pytest.mark.gpu
SIZE = (96, 72)
WALL = [{"name": "button", "type": "sphere", "pos": [0.6, 0.0, 1.0], "size": [0.04], "rgba": [1, 0, 0, 1],
         "travel_axis": [1, 0, 0]}]


def _stand(T=12, dx=0.0):
    pos = np.tile([0, 0, 0.793], (T, 1)) + np.arange(T)[:, None] * [dx, 0, 0]
    return np.zeros((T, 29)), pos, np.tile([1.0, 0, 0, 0], (T, 1))


def test_model_joint_order_matches_contract():
    sc = Scene(load_config({"size": list(SIZE)}), None, ghost=True)
    try:
        assert sc.check_joint_order(0)
        assert sc.model.nq == 72
    finally:
        sc.close()


def test_fk_pelvis_is_root_and_q_moves_hand():
    q, pos, quat = _stand(2)
    q2 = q.copy(); q2[1, 15] = 1.0  # left_shoulder_pitch
    p = fk_body_positions(q2, pos, quat, ["pelvis", "left_wrist_yaw_link"])
    assert np.allclose(p[:, 0], pos)
    assert np.linalg.norm(p[1, 1] - p[0, 1]) > 0.1


def test_render_motion_writes_small_mp4(tmp_path):
    q, pos, quat = _stand()
    out = render_motion(q, pos, quat, 12, str(tmp_path / "m.mp4"), scene_objects=WALL, size=SIZE, label="x",
                        phases=[("reach", 0, 5)])
    assert out.endswith(".mp4") and os.path.getsize(out) > 500


def test_frames_differ_when_motion_differs_and_have_content():
    q, pos, quat = _stand(8, dx=0.0)
    q2 = q.copy(); q2[:, 15] = np.linspace(0, 1.5, 8)
    a, fps = render_frames(MotionArrays(q, pos, quat, 8), size=SIZE, fps_out=8)
    b, _ = render_frames(MotionArrays(q2, pos, quat, 8), size=SIZE, fps_out=8)
    assert a.shape == (8, SIZE[1], SIZE[0], 3) and a.dtype == np.uint8 and fps == 8
    assert a.std() > 5                                    # not a blank frame
    assert np.abs(a[-1].astype(int) - b[-1].astype(int)).sum() > 1000   # arm raised -> different pixels


def test_compare_ghost_visible(tmp_path):
    q, pos, quat = _stand(8)
    ref = dict(q=q + 0.0, root_pos=pos, root_quat=quat, fps=8)
    ex = dict(q=q.copy(), root_pos=pos, root_quat=quat, fps=8)
    ex["q"][:, 15] = 1.2
    ref_only, _ = render_frames(MotionArrays(**ex), size=SIZE, fps_out=8)
    both = render_compare(ref, ex, str(tmp_path / "c.mp4"), size=SIZE, ghost_root="executed")
    assert os.path.getsize(both) > 500
    from agentic_humanoids.render.core import MotionArrays as M
    from agentic_humanoids.render.core import render_frames as rf
    with_ghost, _ = rf(M(**ex), M(**ref), size=SIZE, fps_out=8)
    assert np.abs(with_ghost[3].astype(int) - ref_only[3].astype(int)).sum() > 500


def test_render_telemetry_roundtrip(tmp_path):
    T = 10
    q, pos, quat = _stand(T)
    p = tmp_path / "telemetry.npz"
    np.savez(p, t=np.arange(T) / 50.0, q_ref=q, q=q + 0.05, root_pos=pos, root_quat=quat,
             bodies_pos=np.zeros((T, 14, 3)), button_travel=np.linspace(0, 0.01, T))
    out = render_telemetry(str(p), str(tmp_path / "t.mp4"), scene_objects=WALL, size=SIZE, out_fps=25)
    assert os.path.getsize(out) > 500
    np.savez(tmp_path / "bad.npz", t=np.arange(T))
    with pytest.raises(KeyError):
        render_telemetry(str(tmp_path / "bad.npz"), str(tmp_path / "b.mp4"))


def test_isaac_order_telemetry_is_reordered(tmp_path):
    """A telemetry with explicit joint_names in another order must render identically to MuJoCo order."""
    from agentic_humanoids.render.core import load_telemetry
    from agentic_humanoids.render.joints import MJ_JOINT_ORDER
    T = 4
    q = np.random.default_rng(0).normal(size=(T, 29)) * 0.1
    perm = list(np.random.default_rng(1).permutation(MJ_JOINT_ORDER))
    idx = [MJ_JOINT_ORDER.index(n) for n in perm]
    np.savez(tmp_path / "t.npz", t=np.arange(T) / 50, q=q[:, idx], joint_names=np.array(perm),
             root_pos=np.zeros((T, 3)), root_quat=np.tile([1.0, 0, 0, 0], (T, 1)))
    assert np.allclose(load_telemetry(str(tmp_path / "t.npz"))["q"], q)


def test_render_canonical_motion(tmp_path):
    from agentic_humanoids.render import render_canonical
    from agentic_humanoids.schemas.motion import CanonicalMotion
    m = CanonicalMotion.standing(10)
    out = render_canonical(m, str(tmp_path / "c.mp4"), size=SIZE)
    assert os.path.getsize(out) > 500
