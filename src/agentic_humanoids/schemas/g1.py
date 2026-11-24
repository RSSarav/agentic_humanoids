"""Unitree G1 (29-DOF) constants shared by every module (issue 008).

* Joint order everywhere in this project is the **MuJoCo/SDK order** (the G1 hardware index order in
  ``gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/robot_parameters.hpp:78-126`` and the MJCF
  ``g1_29dof_rev_1_0.xml``): 6 left leg, 6 right leg, 3 waist, 7 left arm, 7 right arm.
* Isaac Lab (IL) uses a breadth-first order. Maps are **gather indices**:
  ``q_il = q_mj[..., IL_FROM_MJ]`` and ``q_mj = q_il[..., MJ_FROM_IL]``
  (copied from ``gear_sonic/envs/manager_env/robots/g1.py`` ``G1_MUJOCO_TO_ISAACLAB_DOF`` /
  ``G1_ISAACLAB_TO_MUJOCO_DOF``).
* Limits are in :mod:`agentic_humanoids.schemas.g1_limits` (generated from the MJCF).

Example:
    >>> from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, joint_index, NUM_JOINTS
    >>> NUM_JOINTS, G1_JOINT_NAMES[joint_index("right_elbow_joint")]
    (29, 'right_elbow_joint')
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.schemas import g1_limits as _lim

__all__ = [
    "NUM_JOINTS",
    "G1_JOINT_NAMES",
    "G1_JOINT_NAMES_IL",
    "IL_FROM_MJ",
    "MJ_FROM_IL",
    "JOINT_LOWER",
    "JOINT_UPPER",
    "EFFORT_LIMIT",
    "joint_index",
    "mj_to_il",
    "il_to_mj",
    "joint_limit_violation",
    "clip_to_limits",
    "PELVIS_LINK",
    "RIGHT_HAND_LINK",
    "LEFT_HAND_LINK",
]

NUM_JOINTS = 29

#: MuJoCo/SDK order joint names (index = SDK motor index 0..28).
G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

#: Isaac Lab joint order (breadth-first, left/right interleaved).
G1_JOINT_NAMES_IL: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)

#: ``q_il = q_mj[..., IL_FROM_MJ]`` (SONIC ``G1_MUJOCO_TO_ISAACLAB_DOF``).
IL_FROM_MJ = np.array(
    [
        0,
        6,
        12,
        1,
        7,
        13,
        2,
        8,
        14,
        3,
        9,
        15,
        22,
        4,
        10,
        16,
        23,
        5,
        11,
        17,
        24,
        18,
        25,
        19,
        26,
        20,
        27,
        21,
        28,
    ],
    dtype=np.int64,
)
#: ``q_mj = q_il[..., MJ_FROM_IL]`` (SONIC ``G1_ISAACLAB_TO_MUJOCO_DOF``).
MJ_FROM_IL = np.array(
    [
        0,
        3,
        6,
        9,
        13,
        17,
        1,
        4,
        7,
        10,
        14,
        18,
        2,
        5,
        8,
        11,
        15,
        19,
        21,
        23,
        25,
        27,
        12,
        16,
        20,
        22,
        24,
        26,
        28,
    ],
    dtype=np.int64,
)

#: Per-joint lower/upper limit (rad) and actuator torque limit (N*m), MuJoCo order (from the MJCF).
JOINT_LOWER = np.array([lo for lo, _ in _lim.JOINT_LIMITS_RAD], dtype=np.float64)
JOINT_UPPER = np.array([hi for _, hi in _lim.JOINT_LIMITS_RAD], dtype=np.float64)
EFFORT_LIMIT = np.array(_lim.EFFORT_LIMITS_NM, dtype=np.float64)

PELVIS_LINK = "pelvis"
RIGHT_HAND_LINK = "right_rubber_hand"
LEFT_HAND_LINK = "left_rubber_hand"

_NAME_TO_IDX = {n: i for i, n in enumerate(G1_JOINT_NAMES)}


def joint_index(name: str) -> int:
    """Index of ``name`` in the MuJoCo/SDK order.

    Example:
        >>> joint_index("waist_yaw_joint")
        12
    """
    return _NAME_TO_IDX[name]


def mj_to_il(q: np.ndarray) -> np.ndarray:
    """Reorder the last axis from MuJoCo/SDK order to Isaac Lab order.

    Example:
        >>> import numpy as np
        >>> q = np.arange(29.0)
        >>> mj_to_il(q)[:4].tolist()   # IL = lhp, rhp, waist_yaw, lhr
        [0.0, 6.0, 12.0, 1.0]
    """
    return np.asarray(q)[..., IL_FROM_MJ]


def il_to_mj(q: np.ndarray) -> np.ndarray:
    """Inverse of :func:`mj_to_il`.

    Example:
        >>> import numpy as np
        >>> q = np.random.rand(5, 29)
        >>> bool(np.array_equal(il_to_mj(mj_to_il(q)), q))
        True
    """
    return np.asarray(q)[..., MJ_FROM_IL]


def joint_limit_violation(q: np.ndarray) -> np.ndarray:
    """Per-element violation (rad, >= 0) of the MJCF joint limits for ``q`` of shape ``(..., 29)``.

    Example:
        >>> import numpy as np
        >>> v = joint_limit_violation(np.zeros(29)); float(v.max())
        0.0
    """
    q = np.asarray(q)
    return np.maximum(JOINT_LOWER - q, 0.0) + np.maximum(q - JOINT_UPPER, 0.0)


def clip_to_limits(q: np.ndarray) -> np.ndarray:
    """Clip ``q`` (``(..., 29)``) into the MJCF joint limits.

    Example:
        >>> import numpy as np
        >>> float(clip_to_limits(np.full(29, 10.0))[3])   # left knee upper limit
        2.8798
    """
    return np.clip(np.asarray(q), JOINT_LOWER, JOINT_UPPER)
