"""SMPL track for SONIC's SMPL encoder (``use_encoder=smpl``, issue 148 / E6): fit a SMPL track to a prepared reference.

SONIC's motion library stores one SMPL record per motion (``{pose_aa (T,72), smpl_joints (T,24,3), transl (T,3), fps}``,
``smpl_y_up: true``) and requires ``smpl_joints`` to have exactly as many frames as the 50 Hz robot motion (it does not
resample them). The tracker prepares a robot reference (resample to 50 Hz, optional time scale, re-grounding yaw,
lead-in, end hold); :func:`smpl_track_for_reference` applies the SAME timeline and heading change to a SMPL track given
at the robot source rate (one SMPL frame per source frame, e.g. from ``adapter.smpl_converter``): lead-in frames hold
the first SMPL frame, motion frames interpolate (joints linear, rotations slerp), hold frames repeat the last one, and
the re-grounding yaw rotates the SMPL root and joints about z (pelvis stays at the rest pelvis ``J0``, SONIC's FK convention).

Pure numpy + scipy (any env).

Example:
    >>> import numpy as np
    >>> tr = demo_track(5)                                   # 5 source frames at 20 Hz
    >>> out = smpl_track_for_reference(tr, src_fps=20.0, n_lead_in=2, n_motion=11, n_total=15)
    >>> out["smpl_joints"].shape, out["pose_aa"].shape, out["fps"]
    ((15, 24, 3), (15, 72), 50.0)
    >>> bool(np.allclose(out["smpl_joints"][0], tr["smpl_joints"][0]) and np.allclose(out["smpl_joints"][-1], tr["smpl_joints"][-1]))
    True
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

__all__ = ["smpl_track_for_reference", "hold_track", "check_track", "standing_smpl_record", "demo_track", "SMPL_KEYS"]

SMPL_KEYS = ("pose_aa", "smpl_joints", "transl", "fps")
_RX90 = Rotation.from_rotvec([np.pi / 2, 0.0, 0.0])  # SMPL y-up -> z-up (SONIC smpl_root_ytoz_up)


def check_track(track: dict[str, Any], n_src: int | None = None) -> None:
    """Validate a SMPL track (keys, shapes, finite, frame count = robot source frames).

    Raises:
        ValueError: with the reason.

    Example:
        >>> check_track(demo_track(4), n_src=4)
        >>> try:
        ...     check_track(demo_track(4), n_src=5)
        ... except ValueError as e:
        ...     print(str(e)[:43])
        SMPL track has 4 frames, robot source has 5
    """
    for k in SMPL_KEYS:
        if k not in track:
            raise ValueError(f"SMPL track misses '{k}' (needs {SMPL_KEYS})")
    pa, sj, tl = (np.asarray(track[k]) for k in ("pose_aa", "smpl_joints", "transl"))
    T = pa.shape[0]
    if pa.shape != (T, 72) or sj.shape != (T, 24, 3) or tl.shape != (T, 3):
        raise ValueError(f"SMPL track shapes pose_aa {pa.shape}, smpl_joints {sj.shape}, transl {tl.shape}; "
                         "want (T,72), (T,24,3), (T,3)")
    if n_src is not None and T != int(n_src):
        raise ValueError(f"SMPL track has {T} frames, robot source has {n_src}: they must be aligned frame by frame")
    if not (np.isfinite(pa).all() and np.isfinite(sj).all() and np.isfinite(tl).all()):
        raise ValueError("SMPL track has NaN/Inf")


def _src_index(n_lead_in: int, n_motion: int, n_total: int, src_fps: float, time_scale: float, out_fps: float,
               n_src: int) -> np.ndarray:
    """Fractional source frame for every output frame (lead-in -> 0, motion -> resampled time, hold -> last)."""
    k = np.arange(n_total, dtype=np.float64)
    j = (k - n_lead_in) * (src_fps * time_scale) / out_fps
    j = np.where(k < n_lead_in, 0.0, j)
    j = np.where(k >= n_lead_in + n_motion, n_src - 1, j)
    return np.clip(j, 0.0, n_src - 1)


def _interp_rot(rv: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Slerp rotation vectors ``rv`` (T,3) at fractional indices ``j``."""
    T = rv.shape[0]
    if T == 1:
        return np.repeat(rv, len(j), axis=0)
    return Slerp(np.arange(T, dtype=np.float64), Rotation.from_rotvec(rv))(j).as_rotvec()


def smpl_track_for_reference(track: dict[str, Any], *, src_fps: float, n_lead_in: int, n_motion: int, n_total: int,
                             time_scale: float = 1.0, yaw_shift: float = 0.0, out_fps: float = 50.0) -> dict[str, Any]:
    """Map a source-rate SMPL track onto a prepared 50 Hz reference timeline (see module doc).

    Args:
        track: ``{pose_aa (T,72) y-up root, smpl_joints (T,24,3) z-up pelvis at J0, transl (T,3), fps}``, one frame per
            robot source frame.
        src_fps: robot source frame rate (the track's ``fps`` must match it).
        n_lead_in, n_motion, n_total: the prepared reference's lead-in / real-motion / total frame counts.
        time_scale: the reference's playback scale (``resample`` at ``src_fps * time_scale``).
        yaw_shift: heading added to the reference by re-grounding / spawn alignment (rad, about world z).
        out_fps: library rate (50).

    Returns:
        SONIC SMPL record ``{pose_aa (n_total,72), smpl_joints (n_total,24,3), transl (n_total,3), fps}`` (float32).

    Example:
        >>> tr = demo_track(3)
        >>> out = smpl_track_for_reference(tr, src_fps=20.0, n_lead_in=0, n_motion=6, n_total=6, yaw_shift=np.pi / 2)
        >>> rel_in = tr["smpl_joints"][0, 15] - tr["smpl_joints"][0, 0]; rel_out = out["smpl_joints"][0, 15] - out["smpl_joints"][0, 0]
        >>> np.allclose(rel_out, [-rel_in[1], rel_in[0], rel_in[2]], atol=1e-6)     # head offset rotated +90 deg about z
        True
    """
    check_track(track)
    if abs(float(track["fps"]) - float(src_fps)) > 1e-6:
        raise ValueError(f"SMPL track fps {track['fps']} != robot source fps {src_fps}")
    pa = np.asarray(track["pose_aa"], dtype=np.float64)
    sj = np.asarray(track["smpl_joints"], dtype=np.float64)
    tl = np.asarray(track["transl"], dtype=np.float64)
    T = pa.shape[0]
    j = _src_index(int(n_lead_in), int(n_motion), int(n_total), float(src_fps), float(time_scale), float(out_fps), T)
    j0 = np.floor(j).astype(int)
    j1 = np.minimum(j0 + 1, T - 1)
    w = (j - j0)[:, None]
    pel = sj[:, :1, :]                                       # SONIC FK: pelvis at the rest pelvis J0 (constant)
    rel = sj - pel
    rel_o = (1 - w[:, :, None]) * rel[j0] + w[:, :, None] * rel[j1]
    pel_o = (1 - w[:, :, None]) * pel[j0] + w[:, :, None] * pel[j1]
    tl_o = (1 - w) * tl[j0] + w * tl[j1]
    root_y = Rotation.from_rotvec(_interp_rot(pa[:, :3], j))
    body = np.stack([_interp_rot(pa[:, 3 + 3 * i: 6 + 3 * i], j) for i in range(23)], axis=1)
    Rz = Rotation.from_euler("z", float(yaw_shift))
    root_z = Rz * (_RX90 * root_y)
    rel_o = Rz.apply(rel_o.reshape(-1, 3)).reshape(rel_o.shape)
    pelvis_world = _RX90.apply(tl_o + pel_o[:, 0])           # SMPL pelvis in the z-up world (transl is not read by the encoder)
    tl_o = _RX90.inv().apply(Rz.apply(pelvis_world)) - pel_o[:, 0]
    pose = np.zeros((len(j), 72))
    pose[:, :3] = (_RX90.inv() * root_z).as_rotvec()
    pose[:, 3:] = body.reshape(len(j), 69)
    return {"pose_aa": pose.astype(np.float32), "smpl_joints": (pel_o + rel_o).astype(np.float32),
            "transl": tl_o.astype(np.float32), "fps": float(out_fps)}


def hold_track(track50: dict[str, Any], n_total: int) -> dict[str, Any]:
    """Constant SMPL record repeating the last frame of a 50 Hz track (the tracker's end-hold extension).

    Example:
        >>> h = hold_track(smpl_track_for_reference(demo_track(3), src_fps=20.0, n_lead_in=0, n_motion=6, n_total=6), 10)
        >>> h["smpl_joints"].shape, h["fps"]
        ((10, 24, 3), 50.0)
    """
    return {k: (np.repeat(np.asarray(track50[k])[-1:], int(n_total), axis=0) if k != "fps" else float(track50["fps"]))
            for k in SMPL_KEYS}


def standing_smpl_record(n_frames: int, fps: float = 50.0, skeleton=None) -> dict[str, Any]:
    """Constant standing SMPL record (rest skeleton facing robot +x, arms lowered 70 deg) for SONIC's launch placeholder
    when only the SMPL encoder is enabled (never tracked: the tracker refuses SMPL-encoder references without a track).

    Example (``skeleton`` defaults to SONIC's, loaded with torch; the demo skeleton keeps this CPU/dependency-free):
        >>> from agentic_humanoids.adapter.smpl_converter import demo_skeleton
        >>> r = standing_smpl_record(4, skeleton=demo_skeleton()); r["pose_aa"].shape, r["smpl_joints"].shape, r["fps"]
        ((4, 72), (4, 24, 3), 50.0)
    """
    from agentic_humanoids.adapter import smpl_converter as sc

    sk = skeleton or sc.load_skeleton()
    G = np.tile(np.eye(3), (1, 22, 1, 1))
    G[0, 0] = sc._R_BASE                                    # z-up world, facing +x
    loc = np.tile(np.eye(3), (21, 1, 1))
    loc[15] = Rotation.from_euler("z", -70, degrees=True).as_matrix()   # left shoulder (16): arm down
    loc[16] = Rotation.from_euler("z", 70, degrees=True).as_matrix()    # right shoulder (17)
    for i in range(1, 22):
        G[0, i] = G[0, sc.SMPL_PARENTS_22[i]] @ loc[i - 1]
    joints = sc.fk_global(G, sk)[0]
    pose = np.zeros(72)
    pose[:3] = (_RX90.inv() * Rotation.from_matrix(G[0, 0])).as_rotvec()
    pose[3:66] = Rotation.from_matrix(loc).as_rotvec().reshape(63)
    n = int(n_frames)
    return {"pose_aa": np.tile(pose, (n, 1)).astype(np.float32), "smpl_joints": np.tile(joints, (n, 1, 1)).astype(np.float32),
            "transl": np.zeros((n, 3), np.float32), "fps": float(fps)}


def demo_track(T: int = 4, fps: float = 20.0) -> dict[str, Any]:
    """Small deterministic SMPL track (for docs/tests): pelvis at a fixed J0, head 0.6 m above, slow root yaw.

    Example:
        >>> sorted(demo_track(2))
        ['fps', 'pose_aa', 'smpl_joints', 'transl']
    """
    sj = np.zeros((T, 24, 3))
    sj[:, :, :] = [0.003, -0.35, 0.012]
    sj[:, 15] += [0.05, 0.0, 0.6]
    sj[:, 20] += np.stack([0.3 + 0.01 * np.arange(T), np.full(T, 0.2), np.full(T, 0.3)], 1)
    pa = np.zeros((T, 72))
    pa[:, 1] = 0.05 * np.arange(T)                           # y-up yaw
    return {"pose_aa": pa, "smpl_joints": sj, "transl": np.zeros((T, 3)), "fps": float(fps)}
