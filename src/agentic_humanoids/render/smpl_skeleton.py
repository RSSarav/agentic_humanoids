"""SMPL-22 skeleton rendering of raw DreamControl (OmniControl) output, with the spatial hint targets (ticket 026.2).

DreamControl's generator writes ``results.npy`` (a pickled dict) with ``motion`` (N, 22, 3, T) joint positions in the
HumanML3D frame (y up, z forward, metres, human scale) and ``hint`` (N, T, 22, 3) target positions (zeros where a joint is
unconstrained). This module turns one sample into robot-world points with the project's shared transform
(:func:`agentic_humanoids.frames.world_from_hml3d`, identical to DreamControl's retarget ``rot_mat``) and renders a
capsule skeleton with MuJoCo EGL: joints as spheres, the 21 bones of the SMPL-22 chain as capsules, hint targets as red
spheres. Kinematic display only. Env: sonic (mujoco). One visible GPU for EGL, or ``AH_ISOLATE=bwrap`` via run_job.sh.

Public interface:
    SMPL22_PARENTS, SMPL22_BONES             the kinematic chain (22 joints, 21 bones)
    load_dc_results(path, idx)               -> (joints_hml (T,22,3), hint_hml (T,22,3), hint_mask (T,22))
    skeleton_world(joints_hml)               -> (T,22,3) robot-world points
    render_skeleton_frames(joints_w, ...)    -> ((N,H,W,3) uint8, fps)
    render_skeleton(results_path, idx, out)  -> mp4 path
    render_skeleton_vs_robot(results_path, idx, motion_npz, out) -> side-by-side mp4 (human sample | retargeted G1)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from agentic_humanoids.frames import world_from_hml3d

# HumanML3D / SMPL-22 parent of each joint (t2m kinematic chain): 0 pelvis, 1 L hip, 2 R hip, 3 spine1, 4 L knee,
# 5 R knee, 6 spine2, 7 L ankle, 8 R ankle, 9 spine3, 10 L foot, 11 R foot, 12 neck, 13 L collar, 14 R collar, 15 head,
# 16 L shoulder, 17 R shoulder, 18 L elbow, 19 R elbow, 20 L wrist, 21 R wrist.
SMPL22_PARENTS: Tuple[int, ...] = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
SMPL22_BONES: Tuple[Tuple[int, int], ...] = tuple((c, p) for c, p in enumerate(SMPL22_PARENTS) if p >= 0)

_FLOOR_XML = """<mujoco><visual><global offwidth="1280" offheight="960"/><headlight ambient=".45 .45 .45" diffuse=".6 .6 .6"/></visual>
<asset><texture name="g" type="2d" builtin="checker" width="256" height="256" rgb1=".85 .87 .9" rgb2=".75 .77 .8"/>
<material name="g" texture="g" texrepeat="8 8"/></asset>
<worldbody><light pos="0 0 4" dir="0 0 -1" diffuse=".8 .8 .8"/><geom type="plane" size="20 20 .1" material="g"/></worldbody>
</mujoco>"""


def load_dc_results(path: str | Path, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load sample ``idx`` of a DreamControl ``results.npy`` (only trust our own or the shipped files: it is a pickle).

    Returns joints (T, 22, 3) and hint (T, 22, 3) in the HumanML3D frame, and the hint mask (T, 22) (True = constrained).

    Example:
        >>> j, h, m = load_dc_results("submodules/DreamControl/TrajGen/sample/Button_Press_sim/results.npy", 0)  # doctest: +SKIP
        >>> j.shape, h.shape, m.any()                                                                           # doctest: +SKIP
        ((196, 22, 3), (196, 22, 3), True)
    """
    d = np.load(str(path), allow_pickle=True).item()
    joints = np.asarray(d["motion"][idx], dtype=np.float64).transpose(2, 0, 1)  # (22,3,T) -> (T,22,3)
    hint = d.get("hint")
    if hint is None:
        hint_hml = np.zeros_like(joints)
    else:
        hint_hml = np.asarray(hint[idx], dtype=np.float64).reshape(joints.shape[0], 22, 3)
    mask = np.abs(hint_hml).sum(-1) != 0
    return joints, hint_hml, mask


def skeleton_world(points_hml: np.ndarray) -> np.ndarray:
    """HumanML3D points (..., 3) -> robot world (z up, x forward) with the shared transform.

    Example:
        >>> skeleton_world(np.array([[0.0, 1.0, 2.0]])).tolist()
        [[2.0, 0.0, 1.0]]
    """
    return np.asarray(world_from_hml3d(np.asarray(points_hml, dtype=np.float64)), dtype=np.float64)


def _add_geom(scene, gtype: int, size: Sequence[float], pos: Sequence[float], rgba: Sequence[float]) -> None:
    import mujoco

    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
    scene.ngeom += 1


def _add_bone(scene, a: np.ndarray, b: np.ndarray, radius: float, rgba: Sequence[float]) -> None:
    import mujoco

    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, np.asarray(a, float), np.asarray(b, float))
    scene.ngeom += 1


def render_skeleton_frames(joints_w: np.ndarray, hint_w: Optional[np.ndarray] = None, hint_mask: Optional[np.ndarray] = None,
                           fps: float = 20.0, size: Tuple[int, int] = (320, 240), distance: float = 3.0,
                           azimuth: float = 135.0, elevation: float = -15.0) -> Tuple[np.ndarray, float]:
    """Render a world-frame skeleton (T, 22, 3) to frames; constrained hint points are drawn as red spheres.

    The camera tracks the pelvis (joint 0) in x/y. Returns ``((T, H, W, 3) uint8, fps)``.

    Example:
        >>> j = np.zeros((3, 22, 3)); j[:, :, 2] = 1.0
        >>> fr, fps = render_skeleton_frames(j, size=(64, 48))     # doctest: +SKIP
        >>> fr.shape, fps                                           # doctest: +SKIP
        ((3, 48, 64, 3), 20.0)
    """
    import mujoco

    joints_w = np.asarray(joints_w, dtype=np.float64)
    if joints_w.ndim != 3 or joints_w.shape[1:] != (22, 3):
        raise ValueError(f"joints_w must be (T, 22, 3), got {joints_w.shape}")
    model = mujoco.MjModel.from_xml_string(_FLOOR_XML)
    data = mujoco.MjData(model)
    w, h = size
    frames = []
    with mujoco.Renderer(model, height=h, width=w, max_geom=200) as r:
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        for t in range(joints_w.shape[0]):
            p = joints_w[t]
            cam.lookat[:] = [p[0, 0], p[0, 1], 0.9]
            r.update_scene(data, camera=cam)
            for c, par in SMPL22_BONES:
                _add_bone(r.scene, p[c], p[par], 0.025, (0.25, 0.45, 0.85, 1.0))
            for j in range(22):
                _add_geom(r.scene, mujoco.mjtGeom.mjGEOM_SPHERE, (0.035, 0, 0), p[j], (0.95, 0.95, 0.95, 1.0))
            if hint_w is not None and hint_mask is not None:
                for j in np.nonzero(hint_mask[t])[0]:
                    _add_geom(r.scene, mujoco.mjtGeom.mjGEOM_SPHERE, (0.05, 0, 0), hint_w[t, j], (0.9, 0.15, 0.15, 0.8))
            frames.append(r.render().copy())
    return np.stack(frames), float(fps)


def render_skeleton(results_path: str | Path, idx: int, out_path: str, size: Tuple[int, int] = (320, 240),
                    fps: float = 20.0) -> str:
    """Render sample ``idx`` of a DreamControl ``results.npy`` (skeleton + hints) to an mp4 and return the path written.

    Example:
        >>> render_skeleton("submodules/DreamControl/TrajGen/sample/Button_Press_sim/results.npy", 0,
        ...                 "/tmp/bp0_skeleton.mp4")                                            # doctest: +SKIP
        '/tmp/bp0_skeleton.mp4'
    """
    from agentic_humanoids.render.video import write_video

    j, hint, mask = load_dc_results(results_path, idx)
    frames, f = render_skeleton_frames(skeleton_world(j), skeleton_world(hint), mask, fps=fps, size=size)
    return write_video(frames, out_path, f)


def render_skeleton_vs_robot(results_path: str | Path, idx: int, motion_npz: str | Path, out_path: str,
                             size: Tuple[int, int] = (320, 240)) -> str:
    """Side-by-side mp4: the generated human sample (left) and its retargeted G1 ``CanonicalMotion`` (right).

    Both are shown at 20 fps; the shorter clip holds its last frame. Different scales are expected (1.74 m human vs
    1.32 m G1); the robot clip also carries DreamControl's 20-frame hold/blend prefix.

    Example:
        >>> render_skeleton_vs_robot("submodules/DreamControl/TrajGen/sample/Button_Press_sim/results.npy", 0,
        ...                          "runs/adapter/shipped/Button_Press/0_n.npz", "/tmp/bp0_side.mp4")  # doctest: +SKIP
        '/tmp/bp0_side.mp4'
    """
    from agentic_humanoids.render.core import MotionArrays, render_frames, side_by_side
    from agentic_humanoids.schemas import load_npz

    j, hint, mask = load_dc_results(results_path, idx)
    left, fps = render_skeleton_frames(skeleton_world(j), skeleton_world(hint), mask, fps=20.0, size=size)
    m = load_npz(str(motion_npz))
    right, _ = render_frames(MotionArrays(m.q, m.root_pos, m.root_quat, float(m.fps)), fps_out=fps, size=size)
    return side_by_side([left, right], out_path, fps, titles=["DreamControl human sample", "retargeted G1"])
