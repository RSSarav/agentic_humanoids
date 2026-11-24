"""Waist forward kinematics: ``torso_link`` pose in the ``pelvis`` frame (issue 068 extrinsic chain).

Constants are SONIC's physics URDF (``gear_sonic/.../urdf/g1/main.urdf`` lines 466-543, identical in the MJCF
``g1_29dof_rev_1_0.xml``): ``pelvis -Rz(waist_yaw)-> waist_yaw_link -T(-0.0039635, 0, 0.044) Rx(waist_roll)->
waist_roll_link -Ry(waist_pitch)-> torso_link``. Pure numpy (any env).

Example:
    >>> import numpy as np
    >>> T = torso_in_pelvis(0.0, 0.0, 0.0)
    >>> np.round(T.pos, 4).tolist()
    [-0.004, 0.0, 0.044]
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.frames import Pose, quat_from_axis_angle
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

#: waist_roll_joint origin in waist_yaw_link (= torso_link origin at zero waist angles), metres.
WAIST_ROLL_OFFSET = np.array([-0.0039635, 0.0, 0.044])
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
WAIST_IDX = tuple(G1_JOINT_NAMES.index(j) for j in WAIST_JOINTS)


def torso_in_pelvis(yaw: float, roll: float, pitch: float) -> Pose:
    """Pose of ``torso_link`` in the ``pelvis`` frame for the three waist angles (rad).

    Example:
        >>> import numpy as np
        >>> p = torso_in_pelvis(np.pi / 2, 0.0, 0.0)          # 90 deg waist yaw swings the offset
        >>> (np.round(p.pos, 4) + 0.0).tolist()
        [0.0, -0.004, 0.044]
    """
    yaw_pose = Pose([0.0, 0.0, 0.0], quat_from_axis_angle([0.0, 0.0, 1.0], float(yaw)))
    roll_pose = Pose(WAIST_ROLL_OFFSET, quat_from_axis_angle([1.0, 0.0, 0.0], float(roll)))
    pitch_pose = Pose([0.0, 0.0, 0.0], quat_from_axis_angle([0.0, 1.0, 0.0], float(pitch)))
    return yaw_pose @ roll_pose @ pitch_pose


def torso_in_pelvis_from_q(q29) -> Pose:
    """Same as :func:`torso_in_pelvis` from a 29-joint vector in MuJoCo/SDK order.

    Example:
        >>> import numpy as np
        >>> np.round(torso_in_pelvis_from_q(np.zeros(29)).pos, 4).tolist()
        [-0.004, 0.0, 0.044]
    """
    q = np.asarray(q29, dtype=np.float64).reshape(-1)
    if q.shape[0] != 29:
        raise ValueError(f"expected 29 joint angles, got {q.shape[0]}")
    return torso_in_pelvis(q[WAIST_IDX[0]], q[WAIST_IDX[1]], q[WAIST_IDX[2]])


def torso_in_world(pelvis_w: Pose, q29) -> Pose:
    """``T_world_torso = T_world_pelvis * FK_waist(q)``.

    Example:
        >>> import numpy as np
        >>> p = torso_in_world(Pose([1.0, 0.0, 0.76]), np.zeros(29))
        >>> np.round(p.pos, 4).tolist()
        [0.996, 0.0, 0.804]
    """
    return pelvis_w @ torso_in_pelvis_from_q(q29)
