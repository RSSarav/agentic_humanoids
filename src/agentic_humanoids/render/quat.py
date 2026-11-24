"""Quaternion helpers (numpy). Convention: **wxyz** everywhere except where a function says xyzw.

The only xyzw boundary in the project is SONIC's motion-lib; ``quat_xyzw_to_wxyz`` converts at it.
"""
from __future__ import annotations

import numpy as np


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalise quaternions along the last axis (zero-norm rows become identity wxyz).

    Example:
        >>> quat_normalize(np.array([[2.0, 0, 0, 0]])).tolist()
        [[1.0, 0.0, 0.0, 0.0]]
    """
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    out = q / np.where(n < 1e-12, 1.0, n)
    bad = (n[..., 0] < 1e-12)
    if np.any(bad):
        out = out.copy()
        out[bad] = [1.0, 0.0, 0.0, 0.0]
    return out


def quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    """Reorder xyzw -> wxyz.

    Example:
        >>> quat_xyzw_to_wxyz(np.array([0.0, 0.0, 0.0, 1.0])).tolist()
        [1.0, 0.0, 0.0, 0.0]
    """
    q = np.asarray(q)
    return q[..., [3, 0, 1, 2]]


def quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    """Reorder wxyz -> xyzw.

    Example:
        >>> quat_wxyz_to_xyzw(np.array([1.0, 0.1, 0.2, 0.3])).tolist()
        [0.1, 0.2, 0.3, 1.0]
    """
    q = np.asarray(q)
    return q[..., [1, 2, 3, 0]]


def _canon_sign(q: np.ndarray) -> np.ndarray:
    """Flip each quaternion so consecutive ones lie in the same hemisphere (shortest-path slerp)."""
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def quat_slerp_resample(quat_wxyz: np.ndarray, t_in: np.ndarray, t_out: np.ndarray) -> np.ndarray:
    """Slerp a (T,4) wxyz quaternion track sampled at ``t_in`` onto times ``t_out`` (clamped).

    Example:
        >>> q = np.array([[1.0, 0, 0, 0], [0.0, 0, 0, 1.0]])  # 0 and 180 deg about z
        >>> out = quat_slerp_resample(q, np.array([0.0, 1.0]), np.array([0.5]))
        >>> np.round(out, 4).tolist()   # 90 deg about z
        [[0.7071, 0.0, 0.0, 0.7071]]
    """
    q = _canon_sign(quat_normalize(quat_wxyz))
    t_in = np.asarray(t_in, dtype=np.float64)
    t_out = np.clip(np.asarray(t_out, dtype=np.float64), t_in[0], t_in[-1])
    if len(q) == 1:
        return np.repeat(q, len(t_out), axis=0)
    i1 = np.clip(np.searchsorted(t_in, t_out, side="right"), 1, len(t_in) - 1)
    i0 = i1 - 1
    span = np.maximum(t_in[i1] - t_in[i0], 1e-12)
    u = ((t_out - t_in[i0]) / span)[:, None]
    a, b = q[i0], q[i1]
    dot = np.clip(np.sum(a * b, axis=1, keepdims=True), -1.0, 1.0)
    theta = np.arccos(dot)
    s = np.sin(theta)
    small = s < 1e-6
    w0 = np.where(small, 1 - u, np.sin((1 - u) * theta) / np.where(small, 1, s))
    w1 = np.where(small, u, np.sin(u * theta) / np.where(small, 1, s))
    return quat_normalize(w0 * a + w1 * b)


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Rotation matrices (...,3,3) -> unit quaternions wxyz (...,4), w >= 0.

    Example:
        >>> Rz90 = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        >>> np.round(rotmat_to_quat_wxyz(Rz90), 4).tolist()
        [0.7071, 0.0, 0.0, 0.7071]
    """
    R = np.asarray(R, dtype=np.float64)
    lead = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    out = np.zeros((len(R), 4))
    for n, m in enumerate(R):
        tr = m[0, 0] + m[1, 1] + m[2, 2]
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
        q = np.asarray(q)
        out[n] = q if q[0] >= 0 else -q
    return quat_normalize(out).reshape(*lead, 4)


def quat_rotate(quat_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors ``v`` (...,3) by unit quaternions wxyz (...,4).

    Example:
        >>> q = np.array([0.7071068, 0, 0, 0.7071068])      # +90 deg about z
        >>> (np.round(quat_rotate(q, np.array([1.0, 0, 0])), 3) + 0.0).tolist()
        [0.0, 1.0, 0.0]
    """
    q = quat_normalize(quat_wxyz)
    w, u = q[..., :1], q[..., 1:]
    v = np.asarray(v, dtype=np.float64)
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)
