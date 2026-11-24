"""Numpy-only forward kinematics for the SONIC G1-29 MJCF (issue 041).

Vectorised over frames; driven by the generated constants in :mod:`.g1_kinematics` (no XML/URDF/MuJoCo at
runtime), so it runs in the trajgen, sonic and dreamcontrol envs alike. Used by the importer (target at the
contact frame), grounding (042), contact validation (044), exporter round-trip (132).

Frames: world z-up, ``root_pos``/``root_quat`` (wxyz) is the pelvis pose in world, exactly like MuJoCo's
free joint qpos. ``head_link`` and ``*_rubber_hand`` are mesh geoms in the MJCF (MuJoCo reports mesh
centroids for them), so the rubber-hand is defined as a constant offset in the ``*_wrist_yaw_link`` frame
taken from the DC URDF (:data:`RUBBER_HAND_OFFSET`).

Example:
    >>> import numpy as np
    >>> q = np.zeros((1, 29)); p = np.array([[0, 0, 0.793]]); r = np.array([[1.0, 0, 0, 0]])
    >>> out = fk_positions(q, p, r, ["pelvis", "left_ankle_roll_link"])
    >>> out[0, 0].tolist(), out[0, 1].round(4).tolist()  # pelvis, left ankle (y = +0.1185, z = 0.0361)
    ([0.0, 0.0, 0.793], [-0.0, 0.1185, 0.0361])
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from agentic_humanoids.adapter import g1_kinematics as K
from agentic_humanoids.frames import quat_to_mat

__all__ = [
    "BODY_NAMES",
    "RUBBER_HAND_OFFSET",
    "fk_bodies",
    "fk_positions",
    "effector_pos",
    "foot_sole_points",
    "foot_sole_height",
    "DEFAULT_FRAME_LINKS",
]

BODY_NAMES: tuple[str, ...] = K.BODY_NAMES
_IDX = {n: i for i, n in enumerate(BODY_NAMES)}
_PARENT = K.BODY_PARENT
_POS = np.asarray(K.BODY_POS, dtype=np.float64)
_ROT = quat_to_mat(np.asarray(K.BODY_QUAT_WXYZ, dtype=np.float64))  # (30,3,3) child-in-parent
_AXIS = np.asarray(K.JOINT_AXIS, dtype=np.float64)
_JOINT_BODY = K.JOINT_BODY
#: Rubber-hand frame origin in the wrist_yaw_link frame (m), from ``g1_27dof.urdf`` (41.6 mm magnitude).
RUBBER_HAND_OFFSET = {s: np.asarray(v, dtype=np.float64) for s, v in K.RUBBER_HAND_OFFSET.items()}
#: Links the FK-equivalence check against the DC URDF covers (same list as the INV prototype).
DEFAULT_FRAME_LINKS = (
    "pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link", "left_knee_link",
    "right_knee_link", "left_elbow_link", "right_elbow_link", "left_wrist_roll_link",
    "right_wrist_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
)  # fmt: skip


def _rodrigues(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotation matrices (T,3,3) for rotation of ``angle`` (T,) about unit ``axis`` (3,)."""
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (
        c[:, None, None] * np.eye(3)
        + s[:, None, None] * k
        + (1 - c)[:, None, None] * np.outer(axis, axis)
    )


def fk_bodies(
    q: np.ndarray, root_pos: np.ndarray, root_quat_wxyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """World pose of all 30 MJCF bodies.

    Args:
        q: ``(T, 29)`` joint angles, MuJoCo order. A single ``(29,)`` frame is accepted.
        root_pos: ``(T, 3)`` pelvis position (world). root_quat_wxyz: ``(T, 4)`` pelvis orientation.

    Returns:
        ``(pos (T,30,3), rot (T,30,3,3))`` in the order of :data:`BODY_NAMES`.

    Example:
        >>> pos, rot = fk_bodies(np.zeros((2, 29)), np.zeros((2, 3)), np.tile([1.0, 0, 0, 0], (2, 1)))
        >>> pos.shape, rot.shape
        ((2, 30, 3), (2, 30, 3, 3))
    """
    q = np.atleast_2d(np.asarray(q, dtype=np.float64))
    rp = np.atleast_2d(np.asarray(root_pos, dtype=np.float64))
    rq = np.atleast_2d(np.asarray(root_quat_wxyz, dtype=np.float64))
    t = q.shape[0]
    pos = np.zeros((t, len(BODY_NAMES), 3))
    rot = np.zeros((t, len(BODY_NAMES), 3, 3))
    pos[:, 0] = rp
    rot[:, 0] = quat_to_mat(rq)
    jof = {b: j for j, b in enumerate(_JOINT_BODY)}
    for b in range(1, len(BODY_NAMES)):
        par = _PARENT[b]
        r_loc = np.broadcast_to(_ROT[b], (t, 3, 3))
        if b in jof:
            j = jof[b]
            r_loc = r_loc @ _rodrigues(_AXIS[j], q[:, j])
        pos[:, b] = pos[:, par] + np.einsum("tij,j->ti", rot[:, par], _POS[b])
        rot[:, b] = rot[:, par] @ r_loc
    return pos, rot


def fk_positions(
    q: np.ndarray,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    links: Sequence[str] = DEFAULT_FRAME_LINKS,
) -> np.ndarray:
    """World positions ``(T, L, 3)`` of named links. Names may be MJCF bodies or ``{left,right}_rubber_hand``.

    Example:
        >>> q = np.zeros((1, 29))
        >>> out = fk_positions(q, [[0, 0, 0.793]], [[1, 0, 0, 0]], ["right_rubber_hand"])
        >>> out.shape
        (1, 1, 3)
    """
    pos, rot = fk_bodies(q, root_pos, root_quat_wxyz)
    out = np.zeros((pos.shape[0], len(links), 3))
    for k, name in enumerate(links):
        if name.endswith("_rubber_hand"):
            side = name.split("_")[0]
            w = _IDX[f"{side}_wrist_yaw_link"]
            out[:, k] = pos[:, w] + np.einsum("tij,j->ti", rot[:, w], RUBBER_HAND_OFFSET[side])
        else:
            out[:, k] = pos[:, _IDX[name]]
    return out


def effector_pos(
    q: np.ndarray, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, name: str = "right_rubber_hand"
) -> np.ndarray:
    """World position ``(T, 3)`` of one effector/link.

    Example:
        >>> effector_pos(np.zeros((3, 29)), np.zeros((3, 3)), np.tile([1.0, 0, 0, 0], (3, 1))).shape
        (3, 3)
    """
    return fk_positions(q, root_pos, root_quat_wxyz, [name])[:, 0]


def foot_sole_points(
    q: np.ndarray, root_pos: np.ndarray, root_quat_wxyz: np.ndarray
) -> dict[str, np.ndarray]:
    """World positions of the 4 foot contact-sphere centres per foot, ``{'left': (T,4,3), 'right': ...}``.

    The MJCF foot carries four spheres of radius 0.005 m at z = -0.03 in the ankle_roll frame; the sole
    (lowest surface point of a flat foot) is ``centre_z - 0.005`` (see :func:`foot_sole_height`).

    Example:
        >>> pts = foot_sole_points(np.zeros((1, 29)), [[0, 0, 0.793]], [[1, 0, 0, 0]])
        >>> sorted(pts), pts["left"].shape
        (['left', 'right'], (1, 4, 3))
    """
    pos, rot = fk_bodies(q, root_pos, root_quat_wxyz)
    out = {}
    for side in ("left", "right"):
        body = f"{side}_ankle_roll_link"
        centres, _ = K.FOOT_SPHERES[body]
        c = np.asarray(centres, dtype=np.float64)  # (4,3)
        b = _IDX[body]
        out[side] = pos[:, b][:, None, :] + np.einsum("tij,nj->tni", rot[:, b], c)
    return out


def foot_sole_height(
    q: np.ndarray, root_pos: np.ndarray, root_quat_wxyz: np.ndarray
) -> dict[str, np.ndarray]:
    """Lowest sole-surface height per foot, ``{'left': (T,), 'right': (T,)}`` (sphere centre z - radius).

    Example:
        >>> h = foot_sole_height(np.zeros((1, 29)), [[0, 0, 0.793]], [[1, 0, 0, 0]])
        >>> round(float(h["left"][0]), 4)
        0.0011
    """
    pts = foot_sole_points(q, root_pos, root_quat_wxyz)
    rad = {s: K.FOOT_SPHERES[f"{s}_ankle_roll_link"][1] for s in pts}
    return {s: pts[s][..., 2].min(axis=1) - rad[s] for s in pts}
