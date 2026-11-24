"""Quaternion (wxyz) and SE(3) ``Pose`` utilities in pure numpy (issue 006).

Conventions: quaternions are ``[w, x, y, z]`` (Hamilton), unit norm, active rotations; SI units. Only the SONIC
motion-lib boundary uses xyzw (:func:`quat_wxyz_to_xyzw`). All ``quat_*`` functions broadcast over leading axes.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.frames.pose import quat_from_axis_angle, quat_rotate
    >>> q = quat_from_axis_angle([0, 0, 1], np.pi / 2)      # +90 deg yaw
    >>> np.round(quat_rotate(q, [1, 0, 0]), 6).tolist()
    [0.0, 1.0, 0.0]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "IDENTITY_QUAT",
    "quat_normalize",
    "quat_mul",
    "quat_conj",
    "quat_inv",
    "quat_rotate",
    "quat_to_mat",
    "mat_to_quat",
    "quat_from_axis_angle",
    "quat_from_yaw",
    "quat_yaw",
    "quat_canonical",
    "quat_angle",
    "quat_wxyz_to_xyzw",
    "quat_xyzw_to_wxyz",
    "Pose",
]

IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0])


def _q(q) -> np.ndarray:
    a = np.asarray(q, dtype=np.float64)
    if a.shape[-1] != 4:
        raise ValueError(f"quaternion must have last dim 4, got shape {a.shape}")
    return a


def quat_normalize(q) -> np.ndarray:
    """Return ``q`` scaled to unit norm.

    Example:
        >>> quat_normalize([2.0, 0, 0, 0]).tolist()
        [1.0, 0.0, 0.0, 0.0]
    """
    a = _q(q)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("zero-norm quaternion")
    return a / n


def quat_mul(a, b) -> np.ndarray:
    """Hamilton product ``a * b`` (apply ``b`` first, then ``a``).

    Example:
        >>> qz = quat_from_axis_angle([0, 0, 1], 0.3)
        >>> np.allclose(quat_mul(qz, quat_conj(qz)), [1, 0, 0, 0])
        True
    """
    a, b = _q(a), _q(b)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_conj(q) -> np.ndarray:
    """Conjugate ``[w, -x, -y, -z]`` (the inverse for unit quaternions).

    Example:
        >>> quat_conj([1, 2, 3, 4]).tolist()
        [1.0, -2.0, -3.0, -4.0]
    """
    a = _q(q)
    return a * np.array([1.0, -1.0, -1.0, -1.0])


def quat_inv(q) -> np.ndarray:
    """Inverse (conjugate divided by squared norm).

    Example:
        >>> np.allclose(quat_mul(quat_inv([0, 1, 0, 0]), [0, 1, 0, 0]), [1, 0, 0, 0])
        True
    """
    a = _q(q)
    return quat_conj(a) / np.sum(a * a, axis=-1, keepdims=True)


def quat_rotate(q, v) -> np.ndarray:
    """Rotate vector(s) ``v`` (``(..., 3)``) by unit quaternion(s) ``q`` (``(..., 4)``).

    Example:
        >>> q = quat_from_axis_angle([1, 0, 0], np.pi / 2)
        >>> np.round(quat_rotate(q, [0, 1, 0]), 6).tolist()
        [0.0, 0.0, 1.0]
    """
    q = _q(q)
    v = np.asarray(v, dtype=np.float64)
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_to_mat(q) -> np.ndarray:
    """Rotation matrix ``(..., 3, 3)`` from a (normalised) quaternion.

    Example:
        >>> np.round(quat_to_mat(quat_from_axis_angle([0, 0, 1], np.pi / 2)), 6).tolist()
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    """
    w, x, y, z = np.moveaxis(quat_normalize(q), -1, 0)
    r = np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    )
    return r.reshape(r.shape[:-1] + (3, 3))


def mat_to_quat(r) -> np.ndarray:
    """Quaternion (wxyz, ``w >= 0``) from a rotation matrix ``(3, 3)`` (Shepperd's method).

    Example:
        >>> q = quat_from_axis_angle([0, 1, 0], 0.7)
        >>> np.allclose(mat_to_quat(quat_to_mat(q)), q)
        True
    """
    m = np.asarray(r, dtype=np.float64)
    if m.shape != (3, 3):
        raise ValueError("mat_to_quat expects a single (3, 3) matrix")
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return quat_canonical(quat_normalize(q))


def quat_from_axis_angle(axis, angle: float) -> np.ndarray:
    """Quaternion for a rotation of ``angle`` rad about ``axis`` (need not be unit).

    Example:
        >>> np.round(quat_from_axis_angle([0, 0, 2], np.pi), 6).tolist()
        [0.0, 0.0, 0.0, 1.0]
    """
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * a])


def quat_from_yaw(yaw) -> np.ndarray:
    """Pure-yaw (about +z) quaternion(s) from angle(s) in rad.

    Example:
        >>> np.round(quat_from_yaw(np.pi / 2), 6).tolist()
        [0.707107, 0.0, 0.0, 0.707107]
    """
    y = np.asarray(yaw, dtype=np.float64)
    z = np.zeros_like(y)
    return np.stack([np.cos(y / 2), z, z, np.sin(y / 2)], axis=-1)


def quat_yaw(q) -> np.ndarray:
    """Heading (rad, about +z) of the body x-axis projected on the ground plane.

    Falls back to the y-axis when the x-axis is (almost) vertical. Equals the usual yaw for
    small roll/pitch.

    Example:
        >>> float(np.round(quat_yaw(quat_from_yaw(0.5)), 6))
        0.5
    """
    r = quat_to_mat(q)
    yaw = np.arctan2(r[..., 1, 0], r[..., 0, 0])
    degenerate = np.hypot(r[..., 0, 0], r[..., 1, 0]) < 1e-6
    alt = np.arctan2(-r[..., 0, 1], r[..., 1, 1])
    return np.where(degenerate, alt, yaw)


def quat_canonical(q) -> np.ndarray:
    """Pick the double-cover representative with ``w >= 0`` (``q`` and ``-q`` are the same rotation).

    Example:
        >>> float(quat_canonical([-1, 0, 0, 0])[0])
        1.0
    """
    a = _q(q)
    return np.where(a[..., :1] < 0, -a, a)


def quat_angle(a, b) -> np.ndarray:
    """Smallest rotation angle (rad, in [0, pi]) between two orientations (double-cover safe).

    Example:
        >>> float(np.round(quat_angle([1, 0, 0, 0], [-1, 0, 0, 0]), 9))
        0.0
    """
    d = np.abs(np.sum(quat_normalize(a) * quat_normalize(b), axis=-1))
    return 2.0 * np.arccos(np.clip(d, -1.0, 1.0))


def quat_wxyz_to_xyzw(q) -> np.ndarray:
    """wxyz -> xyzw (only for the SONIC motion-lib boundary).

    Example:
        >>> quat_wxyz_to_xyzw([1, 2, 3, 4]).tolist()
        [2.0, 3.0, 4.0, 1.0]
    """
    a = _q(q)
    return np.concatenate([a[..., 1:], a[..., :1]], axis=-1)


def quat_xyzw_to_wxyz(q) -> np.ndarray:
    """xyzw -> wxyz (inverse of :func:`quat_wxyz_to_xyzw`).

    Example:
        >>> quat_xyzw_to_wxyz([2, 3, 4, 1]).tolist()
        [1.0, 2.0, 3.0, 4.0]
    """
    a = _q(q)
    return np.concatenate([a[..., 3:], a[..., :3]], axis=-1)


@dataclass(frozen=True)
class Pose:
    """Rigid transform: position (m) + orientation (wxyz). ``Pose`` maps child-frame points into the parent.

    ``(a @ b)`` composes: apply ``b`` first, then ``a``. ``p.apply(x)`` = ``R x + t``.

    Example:
        >>> a = Pose([1, 0, 0], quat_from_yaw(np.pi / 2))
        >>> np.round(a.apply([1, 0, 0]), 6).tolist()
        [1.0, 1.0, 0.0]
        >>> np.allclose((a @ a.inverse()).pos, 0)
        True
    """

    pos: np.ndarray
    quat: np.ndarray

    def __init__(self, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)):
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        q = quat_normalize(np.asarray(quat, dtype=np.float64).reshape(4))
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise ValueError("Pose must be finite")
        object.__setattr__(self, "pos", p)
        object.__setattr__(self, "quat", q)

    @staticmethod
    def identity() -> Pose:
        """The identity transform."""
        return Pose()

    @staticmethod
    def from_matrix(t) -> Pose:
        """Build from a 4x4 homogeneous matrix.

        Example:
            >>> p = Pose([1, 2, 3], quat_from_yaw(0.4)); np.allclose(Pose.from_matrix(p.matrix()).pos, p.pos)
            True
        """
        t = np.asarray(t, dtype=np.float64)
        return Pose(t[:3, 3], mat_to_quat(t[:3, :3]))

    @staticmethod
    def from_rotation(r) -> Pose:
        """Pure rotation from a 3x3 matrix.

        Example:
            >>> Pose.from_rotation(np.eye(3)).quat.tolist()
            [1.0, 0.0, 0.0, 0.0]
        """
        return Pose((0, 0, 0), mat_to_quat(r))

    def matrix(self) -> np.ndarray:
        """4x4 homogeneous matrix."""
        t = np.eye(4)
        t[:3, :3] = quat_to_mat(self.quat)
        t[:3, 3] = self.pos
        return t

    def inverse(self) -> Pose:
        """Inverse transform."""
        qi = quat_conj(self.quat)
        return Pose(-quat_rotate(qi, self.pos), qi)

    def __matmul__(self, other: Pose) -> Pose:
        return Pose(self.pos + quat_rotate(self.quat, other.pos), quat_mul(self.quat, other.quat))

    def apply(self, points) -> np.ndarray:
        """Transform points ``(..., 3)`` from the child frame into the parent frame."""
        return quat_rotate(self.quat, points) + self.pos

    def rotate(self, vectors) -> np.ndarray:
        """Rotate free vectors/directions ``(..., 3)`` (no translation)."""
        return quat_rotate(self.quat, vectors)

    def to_dict(self) -> dict:
        """JSON form ``{"pos": [x,y,z], "quat_wxyz": [w,x,y,z]}`` (used for ``frame_pose_world``).

        Example:
            >>> Pose([1, 2, 3]).to_dict()
            {'pos': [1.0, 2.0, 3.0], 'quat_wxyz': [1.0, 0.0, 0.0, 0.0]}
        """
        return {"pos": [float(x) for x in self.pos], "quat_wxyz": [float(x) for x in self.quat]}

    @staticmethod
    def from_dict(d: dict) -> Pose:
        """Inverse of :meth:`to_dict`.

        Example:
            >>> Pose.from_dict({"pos": [1, 2, 3], "quat_wxyz": [1, 0, 0, 0]}).pos.tolist()
            [1.0, 2.0, 3.0]
        """
        return Pose(d["pos"], d["quat_wxyz"])

    def almost_equal(self, other: Pose, tol: float = 1e-9) -> bool:
        """Position within ``tol`` and orientation within ``tol`` rad (double-cover safe)."""
        return bool(
            np.allclose(self.pos, other.pos, atol=tol)
            and float(quat_angle(self.quat, other.quat)) <= max(tol, 1e-7)
        )
