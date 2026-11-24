"""Left/right mirroring of G1-29 motions about the robot's sagittal (x-z) plane (benchmark rule: left hand for y > 0).

DreamControl only generates **right-hand** presses. For a target with ``y > 0`` the user's rule is to use the left hand,
so a right-hand reference is mirrored (``y -> -y``) and the left arm is then IK-corrected (:mod:`.correct`).

Mirror map (verified by whole-body FK in ``tests/unit/test_motiongen_ik_api.py``; G1-29 is kinematically symmetric):

* joints: swap ``left_*`` <-> ``right_*``; negate every **roll** and **yaw** joint (axes along x or z flip sign under a
  y-reflection); keep **pitch**, knee and elbow joints (axis along y). Waist yaw and waist roll are negated, waist pitch kept.
* root: ``root_pos[:, 1] *= -1``; quaternion ``(w, x, y, z) -> (w, -x, y, -z)``.
* metadata: ``end_effector`` ``right_*`` <-> ``left_*``; ``ee_tip_offset_m`` y negated; ``target`` points y negated;
  ``provenance["mirrored"] = True`` (toggles).

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> m = CanonicalMotion.standing(3).copy(end_effector="right_rubber_hand", contact_frame=1)
    >>> m.q[:, 23] = -0.4                                  # right shoulder roll (outward)
    >>> mm = mirror_motion(m)
    >>> float(mm.q[0, 16]), mm.end_effector, mm.provenance["mirrored"]   # left shoulder roll, outward
    (0.4000000059604645, 'left_rubber_hand', True)
    >>> bool(np.array_equal(mirror_motion(mm).q, m.q))    # an involution
    True
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.schemas import CanonicalMotion
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

__all__ = ["MIRROR_PERM", "MIRROR_SIGN", "mirror_q", "mirror_point", "mirror_motion", "other_side"]


def _build() -> tuple[np.ndarray, np.ndarray]:
    names = list(G1_JOINT_NAMES)
    perm = np.zeros(len(names), dtype=np.int64)
    sign = np.ones(len(names), dtype=np.float64)
    for i, n in enumerate(names):
        if n.startswith("left_"):
            perm[i] = names.index("right_" + n[5:])
        elif n.startswith("right_"):
            perm[i] = names.index("left_" + n[6:])
        else:
            perm[i] = i
        if "_roll_" in n or "_yaw_" in n:
            sign[i] = -1.0
    return perm, sign


#: ``q_mirror[:, i] = MIRROR_SIGN[i] * q[:, MIRROR_PERM[i]]`` (29 joints, MuJoCo/SDK order).
MIRROR_PERM, MIRROR_SIGN = _build()


def other_side(side: str) -> str:
    """``"left"`` <-> ``"right"``.

    Example:
        >>> other_side("right"), other_side("left")
        ('left', 'right')
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    return "left" if side == "right" else "right"


def mirror_q(q: np.ndarray) -> np.ndarray:
    """Mirror joint angles ``(..., 29)`` about the sagittal plane (swap sides, negate roll/yaw joints).

    Example:
        >>> q = np.zeros(29); q[22] = -0.5; q[28] = 0.3; q[12] = 0.2   # right sh. pitch, right wrist yaw, waist yaw
        >>> m = mirror_q(q); [float(m[i]) for i in (15, 21, 12)]          # left sh. pitch, left wrist yaw, waist yaw
        [-0.5, -0.3, -0.2]
    """
    q = np.asarray(q)
    return (q[..., MIRROR_PERM] * MIRROR_SIGN).astype(q.dtype, copy=False)


def mirror_point(p: Any) -> np.ndarray:
    """Reflect points ``(..., 3)`` about the x-z plane (``y -> -y``).

    Example:
        >>> mirror_point([0.3, -0.1, 1.0]).tolist()
        [0.3, 0.1, 1.0]
    """
    a = np.array(p, dtype=np.float64)
    a[..., 1] *= -1.0
    return a


def _mirror_quat(qwxyz: np.ndarray) -> np.ndarray:
    out = np.array(qwxyz, dtype=np.float64)
    out[..., 1] *= -1.0
    out[..., 3] *= -1.0
    return out


def _mirror_target(t: Any) -> Any:
    """Mirror the point entries of a ``CanonicalMotion.target`` dict (``world``, ``pelvis``, ``frame_pose_world``)."""
    if not isinstance(t, dict):
        return t
    out: dict[str, Any] = {}
    for k, v in t.items():
        if k in ("world", "pelvis", "robot_base") and v is not None and np.asarray(v).shape == (3,):
            out[k] = mirror_point(v).tolist()
        elif k == "frame_pose_world" and isinstance(v, dict):
            fp = dict(v)
            if "pos" in fp:
                fp["pos"] = mirror_point(fp["pos"]).tolist()
            if "quat_wxyz" in fp:
                fp["quat_wxyz"] = _mirror_quat(fp["quat_wxyz"]).tolist()
            out[k] = fp
        else:
            out[k] = v
    return out


def mirror_motion(motion: CanonicalMotion) -> CanonicalMotion:
    """Mirror a whole CanonicalMotion (joints, root, effector, target) about the world x-z plane.

    The clip's world frame is mirrored too, so a stand-in-place clip at the origin stays at the origin, and a
    right-hand press at pelvis-frame ``(x, -y, z)`` becomes a left-hand press at ``(x, +y, z)``.

    Example:
        >>> m = CanonicalMotion.standing(2).copy(end_effector="right_rubber_hand", ee_tip_offset_m=(0.0415, -0.003, 0.0))
        >>> mm = mirror_motion(m); mm.end_effector, mm.ee_tip_offset_m
        ('left_rubber_hand', (0.0415, 0.003, 0.0))
    """
    ee = motion.end_effector
    if ee:
        for a, b in (("right_", "left_"), ("left_", "right_")):
            if ee.startswith(a):
                ee = b + ee[len(a) :]
                break
    tip = motion.ee_tip_offset_m
    if tip is not None:
        tip = (float(tip[0]), -float(tip[1]), float(tip[2]))
    prov = dict(motion.provenance)
    prov["mirrored"] = not bool(prov.get("mirrored", False))
    return motion.copy(
        q=mirror_q(motion.q), root_pos=mirror_point(motion.root_pos).astype(np.float32),
        root_quat=_mirror_quat(motion.root_quat).astype(np.float32), end_effector=ee, ee_tip_offset_m=tip,
        target=_mirror_target(motion.target), provenance=prov,
    )  # fmt: skip
