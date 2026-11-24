"""Pure-numpy frame math for closed-loop pressing (issue 139): pelvis poses, target re-expression, the hand's
contact patch and the predicted contact point.

Conventions: world z-up, x forward, quaternions wxyz, metres. ``Pose`` maps child-frame points into the parent
(``agentic_humanoids.frames.Pose``). The *press tip* is the centroid of the hand's front contact patch expressed in
the ``<side>_wrist_yaw_link`` frame (Dex3 palm + fixed fingers are merged into that link in SONIC's asset).

Example:
    >>> P = Pose([1.0, 0.0, 0.76], quat_from_yaw(np.pi / 2))         # robot at x=1 facing +y
    >>> to_pelvis(P, [1.0, 0.5, 1.0]).round(3).tolist()               # 0.5 m in front, 0.24 m above the pelvis
    [0.5, 0.0, 0.24]
    >>> np.allclose(to_world(P, to_pelvis(P, [0.3, 0.2, 1.1])), [0.3, 0.2, 1.1])
    True
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentic_humanoids.frames import Pose, quat_from_yaw, quat_to_mat, quat_yaw

__all__ = [
    "pelvis_pose", "robot_base_pose", "to_pelvis", "to_world", "press_dir_from_yaw", "yaw_of_dir",
    "ContactPatch", "contact_patch", "hand_points_world", "load_hand_vertices_cached", "Pose", "quat_from_yaw",
]

_HAND_CACHE: dict[str, np.ndarray] = {}


def pelvis_pose(root_pos, root_quat_wxyz) -> Pose:
    """Pelvis pose in world from a state's ``root_pos``/``root_quat``.

    Example:
        >>> pelvis_pose([0, 0, 0.76], [1, 0, 0, 0]).pos.tolist()
        [0.0, 0.0, 0.76]
    """
    return Pose(np.asarray(root_pos, dtype=np.float64), np.asarray(root_quat_wxyz, dtype=np.float64))


def robot_base_pose(pelvis: Pose) -> Pose:
    """Yaw-only ``robot_base`` frame at the pelvis xy, z = 0 (floor).

    Example:
        >>> robot_base_pose(Pose([1, 2, 0.76], quat_from_yaw(0.3))).pos.tolist()
        [1.0, 2.0, 0.0]
    """
    return Pose([pelvis.pos[0], pelvis.pos[1], 0.0], quat_from_yaw(float(quat_yaw(pelvis.quat))))


def to_pelvis(pelvis: Pose, p_world) -> np.ndarray:
    """World point(s) ``(...,3)`` -> pelvis frame.

    Example:
        >>> to_pelvis(Pose([0, 0, 0.8]), [0.4, -0.1, 1.0]).round(3).tolist()
        [0.4, -0.1, 0.2]
    """
    return pelvis.inverse().apply(np.asarray(p_world, dtype=np.float64))


def to_world(pelvis: Pose, p_pelvis) -> np.ndarray:
    """Pelvis-frame point(s) ``(...,3)`` -> world.

    Example:
        >>> to_world(Pose([1, 0, 0.8]), [0.4, 0.0, 0.2]).round(3).tolist()
        [1.4, 0.0, 1.0]
    """
    return pelvis.apply(np.asarray(p_pelvis, dtype=np.float64))


def press_dir_from_yaw(yaw: float) -> np.ndarray:
    """Unit press direction (into the wall) for a wall yaw (0 = press along +x).

    Example:
        >>> press_dir_from_yaw(0.0).tolist()
        [1.0, 0.0, 0.0]
    """
    return np.array([np.cos(yaw), np.sin(yaw), 0.0])


def yaw_of_dir(d) -> float:
    """Heading (rad) of a horizontal direction.

    Example:
        >>> round(yaw_of_dir([0.0, 1.0, 0.0]), 4)
        1.5708
    """
    d = np.asarray(d, dtype=np.float64)
    return float(np.arctan2(d[1], d[0]))


def load_hand_vertices_cached(side: str) -> np.ndarray:
    """Hand collision vertices ``(N,3)`` in the wrist_yaw frame (``configs/sim/hand_collision_vertices.npz``).

    Example:
        >>> load_hand_vertices_cached("right").shape[1]
        3
    """
    if side not in _HAND_CACHE:
        from agentic_humanoids.sim.hand_geometry import load_hand_vertices

        _HAND_CACHE[side] = np.asarray(load_hand_vertices(side), dtype=np.float64)
    return _HAND_CACHE[side]


@dataclass
class ContactPatch:
    """Front contact patch of the hand along a press direction.

    Attributes:
        tip_local: (3,) patch centroid in the wrist_yaw frame (use as the IK tip).
        centroid: (3,) patch centroid in the frame the wrist pose was given in.
        front: (3,) front-most vertex in that frame.
        n_vertices: vertices in the patch.

    Example:
        >>> cp = ContactPatch(np.array([0.213, -0.005, -0.003]), np.array([0.5, -0.2, 0.2]), np.array([0.505, -0.2, 0.2]), 12)
        >>> cp.n_vertices, cp.tip_local.tolist()
        (12, [0.213, -0.005, -0.003])
    """

    tip_local: np.ndarray
    centroid: np.ndarray
    front: np.ndarray
    n_vertices: int


def contact_patch(wrist_pos, wrist_rot, press_dir, vertices, depth_m: float = 0.01) -> ContactPatch:
    """Hand contact patch: vertices within ``depth_m`` of the front-most one along ``press_dir``.

    Args:
        wrist_pos: (3,) wrist_yaw_link origin; wrist_rot: (3,3) its rotation (same frame as ``press_dir``).
        press_dir: (3,) unit direction into the wall.
        vertices: (N,3) hand vertices in the wrist_yaw frame.

    Example:
        >>> V = np.array([[0.1, 0.0, 0.0], [0.1, 0.01, 0.0], [0.0, 0.0, 0.0]])
        >>> cp = contact_patch(np.zeros(3), np.eye(3), [1.0, 0.0, 0.0], V)
        >>> cp.tip_local.round(3).tolist(), cp.n_vertices
        ([0.1, 0.005, 0.0], 2)
    """
    d = np.asarray(press_dir, dtype=np.float64)
    d = d / np.linalg.norm(d)
    rot = np.asarray(wrist_rot, dtype=np.float64)
    pts = np.asarray(vertices, dtype=np.float64) @ rot.T + np.asarray(wrist_pos, dtype=np.float64)
    s = pts @ d
    sel = s >= s.max() - depth_m
    loc = np.asarray(vertices, dtype=np.float64)[sel].mean(axis=0)
    return ContactPatch(loc, pts[sel].mean(axis=0), pts[int(np.argmax(s))], int(sel.sum()))


def hand_points_world(wrist_pos, wrist_quat_wxyz, local_pts) -> np.ndarray:
    """Transform wrist-frame points to world.

    Example:
        >>> hand_points_world([1, 0, 1], [1, 0, 0, 0], [[0.1, 0, 0]]).tolist()
        [[1.1, 0.0, 1.0]]
    """
    r = quat_to_mat(np.asarray(wrist_quat_wxyz, dtype=np.float64))
    return np.asarray(local_pts, dtype=np.float64).reshape(-1, 3) @ r.T + np.asarray(wrist_pos, dtype=np.float64)
