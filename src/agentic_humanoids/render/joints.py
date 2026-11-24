"""Joint-order helpers. MuJoCo/SDK order = ``g1_29dof_rev_1_0.xml`` joint order (== CanonicalMotion.joint_names).

IsaacLab uses a different (breadth-first) joint order: SONIC ``traj.npz`` files store ``joint_names`` in that
order, so always ``reorder_joints`` by name before rendering.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

_LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
_ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
MJ_JOINT_ORDER: list[str] = (
    [f"left_{j}_joint" for j in _LEG] + [f"right_{j}_joint" for j in _LEG]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + [f"left_{j}_joint" for j in _ARM] + [f"right_{j}_joint" for j in _ARM]
)
#: indices (in the 29-order) that DreamControl's 27-DoF G1 lacks: waist_roll, waist_pitch
DC27_MISSING_IDX = (13, 14)


def dc27_to_29(q27: np.ndarray) -> np.ndarray:
    """DreamControl 27-DoF -> 29-DoF MuJoCo order by inserting zeros at joint indices 13 and 14
    (waist_roll, waist_pitch). Source: ``dreamcontrol_to_sonic_motionlib.py`` (full29 variant).

    Example:
        >>> q = dc27_to_29(np.arange(27, dtype=float)[None])
        >>> q.shape, q[0, 12], q[0, 13], q[0, 14], q[0, 15]
        ((1, 29), 12.0, 0.0, 0.0, 13.0)
    """
    q27 = np.asarray(q27)
    if q27.shape[-1] != 27:
        raise ValueError(f"expected last dim 27, got {q27.shape}")
    return np.insert(q27, [13, 13], 0.0, axis=-1)


def reorder_joints(q: np.ndarray, src_names: Sequence[str], dst_names: Sequence[str] = MJ_JOINT_ORDER) -> np.ndarray:
    """Reorder the last axis of ``q`` from ``src_names`` order to ``dst_names`` order (by name).

    Example:
        >>> q = np.array([[1.0, 2.0, 3.0]])
        >>> reorder_joints(q, ["b", "c", "a"], ["a", "b", "c"]).tolist()
        [[3.0, 1.0, 2.0]]
    """
    src = [str(s) for s in src_names]
    missing = [n for n in dst_names if n not in src]
    if missing:
        raise ValueError(f"joints missing from source order: {missing[:3]}")
    idx = [src.index(n) for n in dst_names]
    return np.asarray(q)[..., idx]
