"""Leg odometry for the G1: pelvis displacement from leg joint angles (``rt/lowstate``) and the pelvis IMU.

numpy only and no package imports, so the robot runs this file as is (``g1_task.sh setup`` copies it next to
``sonic_planner.py``). The idea: a foot on the ground does not move. Forward kinematics gives both feet in the pelvis
frame; rotated by the IMU attitude (yaw relative to the start), the lower foot is the stance foot, and the pelvis is
``stance_foot_world - R @ foot_in_pelvis``. When the other foot becomes lower, it is pinned where it is and the chain
continues. Error grows with foot slip and with the stance switch, a few cm over a short walk.

Leg chain: ``gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml`` (GR00T-WholeBodyControl), pelvis to
``*_ankle_roll_link``; joints in SDK/MuJoCo order (``q[0:6]`` left, ``q[6:12]`` right: hip pitch, hip roll, hip yaw,
knee, ankle pitch, ankle roll).

Example (standing still: no displacement; the feet hang about 0.76 m below the pelvis):
    >>> import numpy as np
    >>> pl, pr = foot_positions(np.zeros(29))
    >>> round(float(pl[2]), 3), round(float(pl[1]), 3), round(float(pr[1]), 3)
    (-0.757, 0.119, -0.119)
    >>> odo = LegOdometry()
    >>> for _ in range(5):
    ...     xy = odo.update(np.zeros(29), [1.0, 0.0, 0.0, 0.0])
    >>> [round(float(v), 4) for v in xy], odo.stance
    ([0.0, 0.0], 'left')
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["LEG_CHAIN", "foot_positions", "LegOdometry", "quat_to_rot", "yaw_of"]

_Q = (0.996179, 0.0, -0.0873386, 0.0)  # hip roll link: -10 deg about y
_QK = (0.996179, 0.0, 0.0873386, 0.0)  # knee link: +10 deg about y
#: (body position in parent, body quat wxyz or None, joint axis) from pelvis to the ankle roll link; y flips for right.
LEG_CHAIN: tuple[tuple[tuple[float, float, float], tuple[float, float, float, float] | None, tuple[float, float, float]], ...] = (
    ((0.0, 0.064452, -0.1027), None, (0.0, 1.0, 0.0)),  # hip pitch
    ((0.0, 0.052, -0.030465), _Q, (1.0, 0.0, 0.0)),  # hip roll
    ((0.025001, 0.0, -0.12412), None, (0.0, 0.0, 1.0)),  # hip yaw
    ((-0.078273, 0.0021489, -0.17734), _QK, (0.0, 1.0, 0.0)),  # knee
    ((0.0, -9.4445e-05, -0.30001), None, (0.0, 1.0, 0.0)),  # ankle pitch
    ((0.0, 0.0, -0.017558), None, (1.0, 0.0, 0.0)),  # ankle roll
)


def quat_to_rot(q_wxyz) -> np.ndarray:
    """Rotation matrix of a wxyz quaternion.

    Example:
        >>> quat_to_rot([1, 0, 0, 0]).tolist()
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    """
    w, x, y, z = (float(v) for v in q_wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def _axis_angle(axis, a: float) -> np.ndarray:
    x, y, z = axis
    c, s = math.cos(a), math.sin(a)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])  # fmt: skip


def yaw_of(R: np.ndarray) -> float:
    """Heading (rad) of a rotation matrix's x axis.

    Example:
        >>> round(yaw_of(_axis_angle((0, 0, 1), 0.3)), 3)
        0.3
    """
    return math.atan2(R[1, 0], R[0, 0])


def _foot(q6, side: float) -> np.ndarray:
    R, p = np.eye(3), np.zeros(3)
    for (pos, quat, axis), a in zip(LEG_CHAIN, q6):
        pos = np.array([pos[0], side * pos[1], pos[2]])
        p = p + R @ pos
        if quat is not None:
            R = R @ quat_to_rot(quat)
        R = R @ _axis_angle(axis, float(a))
    return p


def foot_positions(q29) -> tuple[np.ndarray, np.ndarray]:
    """Left and right ankle-roll-link origins in the pelvis frame for joint angles ``q29`` (SDK order, radians).

    Example:
        >>> import numpy as np
        >>> q = np.zeros(29); q[3] = q[9] = 0.6  # knees bent: feet come up
        >>> round(float(foot_positions(q)[0][2]), 3) > -0.757
        True
    """
    q = np.asarray(q29, float)
    return _foot(q[0:6], 1.0), _foot(q[6:12], -1.0)


class LegOdometry:
    """Pelvis xy displacement since the first update, in the start heading frame (x forward, y left at the start).

    ``switch_margin_m``: the swing foot must be this much lower than the stance foot to take over (hysteresis).

    Example (a stride: the pelvis moves 0.10 m forward over the planted left foot, then the right foot takes over):
        >>> import numpy as np
        >>> odo, I = LegOdometry(), np.eye(3)
        >>> _ = odo.update_feet(np.array([0.0, 0.1, -0.75]), np.array([0.0, -0.1, -0.70]), I)
        >>> xy = odo.update_feet(np.array([-0.10, 0.1, -0.75]), np.array([0.10, -0.1, -0.70]), I)
        >>> [round(float(v), 3) for v in xy]
        [0.1, 0.0]
        >>> _ = odo.update_feet(np.array([-0.10, 0.1, -0.70]), np.array([0.10, -0.1, -0.76]), I)  # right foot down
        >>> xy = odo.update_feet(np.array([-0.20, 0.1, -0.70]), np.array([0.0, -0.1, -0.76]), I)
        >>> [round(float(v), 3) for v in xy], odo.stance, odo.switches
        ([0.2, 0.0], 'right', 1)
    """

    def __init__(self, switch_margin_m: float = 0.01) -> None:
        self.switch_margin_m = switch_margin_m
        self.yaw0: float | None = None
        self.stance: str | None = None
        self.anchor = np.zeros(3)  # stance foot position in the start frame
        self.pelvis = np.zeros(3)
        self.start: np.ndarray | None = None
        self.switches = 0
        self.yaw = 0.0  # heading change since the start (rad)

    def update(self, q29, imu_quat_wxyz) -> np.ndarray:
        """One ``rt/lowstate`` sample: joint angles + pelvis IMU quaternion -> pelvis xy displacement (m)."""
        pl, pr = foot_positions(q29)
        return self.update_feet(pl, pr, quat_to_rot(imu_quat_wxyz))

    def update_feet(self, pl: np.ndarray, pr: np.ndarray, R_imu: np.ndarray) -> np.ndarray:
        """Same as :meth:`update` with the feet already in the pelvis frame and the IMU attitude as a matrix."""
        if self.yaw0 is None:
            self.yaw0 = yaw_of(R_imu)
        c, s = math.cos(-self.yaw0), math.sin(-self.yaw0)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R_imu  # attitude in the start heading frame
        self.yaw = yaw_of(R)
        wl, wr = R @ pl, R @ pr  # feet relative to the pelvis, start frame
        if self.stance is None:
            self.stance = "left" if wl[2] <= wr[2] else "right"
            self.anchor = (wl if self.stance == "left" else wr).copy()  # pelvis starts at the origin
        self.pelvis = self.anchor - (wl if self.stance == "left" else wr)  # this sample, from the current stance foot
        if self.stance == "left" and wr[2] < wl[2] - self.switch_margin_m:
            self.stance, self.anchor, self.switches = "right", self.pelvis + wr, self.switches + 1
        elif self.stance == "right" and wl[2] < wr[2] - self.switch_margin_m:
            self.stance, self.anchor, self.switches = "left", self.pelvis + wl, self.switches + 1
        if self.start is None:
            self.start = self.pelvis.copy()
        return (self.pelvis - self.start)[:2]
