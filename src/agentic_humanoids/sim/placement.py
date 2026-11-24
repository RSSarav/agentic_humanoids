"""Place the button at a motion's own world target (issue 060.1 placement helper).

The button is placed so that, at the motion's *contact frame*, the hand's front-most collision surface
(measured along the press direction) is ``penetration_m`` past the cap's rest face. The lateral
position (y/z for a wall facing +x) is the centroid of the hand's "contact patch" (collision vertices
within ``patch_depth_m`` of the front-most point). Pure numpy; works in any env.

Frames: world z-up, x forward, quaternions wxyz. ``yaw`` rotates the press direction about z
(0 = press along +x, i.e. the wall is in front of a robot that faces +x).

Example (synthetic hand: a 4 cm square plate whose front is at x = 1.0):
    >>> import numpy as np
    >>> V = np.array([[1.0, y, z] for y in (-0.02, 0.02) for z in (0.9, 0.94)] + [[0.95, 0.0, 0.92]])
    >>> p = place_button_from_hand_vertices(V, penetration_m=0.0075)
    >>> np.round(p.face_center, 4).tolist()
    [0.9925, 0.0, 0.92]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ButtonPlacement:
    """World pose of the button assembly root (= rest face centre of the cap).

    Attributes:
        face_center: (3,) world position of the cap's rest front-face centre.
        yaw: wall/press-direction yaw about world z (rad).
        press_dir: (3,) unit vector pointing into the wall (cap travel direction).
        contact_point: (3,) hand contact-patch centroid at the contact frame.
        front_depth_m: how far the hand front is past the rest face at the contact frame.

    Example:
        >>> place_button_from_hand_vertices(np.array([[1.0, 0, 1.0]]), penetration_m=0.01).face_center.round(3).tolist()
        [0.99, 0.0, 1.0]
    """

    face_center: np.ndarray
    yaw: float
    press_dir: np.ndarray
    contact_point: np.ndarray
    front_depth_m: float


def yaw_to_press_dir(yaw: float) -> np.ndarray:
    """Unit press direction for a wall yaw.

    Example:
        >>> yaw_to_press_dir(0.0).tolist()
        [1.0, 0.0, 0.0]
    """
    return np.array([np.cos(yaw), np.sin(yaw), 0.0])


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a wxyz quaternion (normalised).

    Example:
        >>> (np.round(quat_wxyz_to_matrix(np.array([np.sqrt(.5), 0, 0, np.sqrt(.5)])), 3) + 0.0).tolist()
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    """
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def transform_points(local_pts: np.ndarray, pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    """Map body-frame points to the world frame: ``R @ p + pos``.

    Example:
        >>> transform_points(np.array([[1.0, 0, 0]]), np.array([0, 0, 1.0]), np.array([1.0, 0, 0, 0])).tolist()
        [[1.0, 0.0, 1.0]]
    """
    return np.asarray(local_pts) @ quat_wxyz_to_matrix(quat_wxyz).T + np.asarray(pos)


def contact_patch(vertices_world: np.ndarray, press_dir: np.ndarray, patch_depth_m: float = 0.01):
    """Front-most point set of a hand along ``press_dir``.

    Returns:
        (centroid (3,), front_extent s_max (float, projection of the front-most vertex on press_dir)).

    Example:
        >>> V = np.array([[1.0, 0, 0], [0.995, 1.0, 0], [0.5, 0, 0]])
        >>> c, s = contact_patch(V, np.array([1.0, 0, 0]), 0.01)
        >>> np.round(c, 4).tolist(), s
        ([0.9975, 0.5, 0.0], 1.0)
    """
    s = np.asarray(vertices_world) @ press_dir
    s_max = float(s.max())
    sel = s >= s_max - patch_depth_m
    return np.asarray(vertices_world)[sel].mean(axis=0), s_max


def place_button_from_hand_vertices(
    vertices_world: np.ndarray,
    yaw: float = 0.0,
    penetration_m: float = 0.0075,
    patch_depth_m: float = 0.01,
) -> ButtonPlacement:
    """Compute the button pose from the hand collision vertices at the contact frame.

    Args:
        vertices_world: (N, 3) world positions of the hand's collision vertices at the contact frame.
        yaw: wall yaw (press direction = ``yaw_to_press_dir(yaw)``).
        penetration_m: depth of the hand's front surface past the cap's rest face at the contact frame.
        patch_depth_m: thickness of the contact patch used for the lateral centroid.

    Returns:
        :class:`ButtonPlacement`.

    Example:
        >>> V = np.array([[2.0, 0.1, 1.2], [1.95, 0.1, 1.2]])
        >>> p = place_button_from_hand_vertices(V, penetration_m=0.01)
        >>> np.round(p.face_center, 3).tolist(), round(p.front_depth_m, 3)
        ([1.99, 0.1, 1.2], 0.01)
    """
    n = yaw_to_press_dir(yaw)
    c, s_max = contact_patch(vertices_world, n, patch_depth_m)
    face = c + n * (s_max - penetration_m - float(c @ n))
    return ButtonPlacement(face_center=face, yaw=float(yaw), press_dir=n, contact_point=c,
                           front_depth_m=float(s_max - face @ n))


def yaw_quat_wxyz(yaw: float) -> np.ndarray:
    """Quaternion (wxyz) of a rotation about z.

    Example:
        >>> np.round(yaw_quat_wxyz(np.pi), 3).tolist()
        [0.0, 0.0, 0.0, 1.0]
    """
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
