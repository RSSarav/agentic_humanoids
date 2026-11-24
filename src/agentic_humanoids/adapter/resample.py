"""Smooth resampling to 50 Hz (issue 045): linear (== SONIC's loader) or cubic splines with analytic velocity.

* ``linear``: lerp for joints / root position and slerp for the root quaternion on the grid
  ``t_i = i / fps_out`` (``i < T'``), reproducing ``Humanoid_Batch.interploate_pose``
  (``gear_sonic/utils/motion_lib/torch_humanoid_batch.py:342-358``, ``times = arange(0, duration, 1/target_fps)``).
  ``T' = ceil(float32((T-1)/fps) * fps_out)``: 215 frames @ 20 Hz -> 535 (the issue text says ``floor``; they agree whenever
  ``(T-1)*fps_out/fps`` is an integer, and ``ceil`` is what SONIC's ``arange`` does otherwise).
* ``cubic``: not-a-knot ``CubicSpline`` per joint and for root position, C2 ``RotationSpline`` for the root
  rotation; joint overshoot beyond the MJCF limits is clamped and counted (``provenance.resampled.clamped``).

Velocities: ``resample(..., return_qd=True)`` also returns ``qd (T',29)`` (rad/s). For ``cubic`` it is the analytic
spline derivative; for ``linear`` it is the forward finite difference that SONIC's loader computes
(piecewise constant over each source interval). ``CanonicalMotion`` has no ``qd`` field (008), so it is returned
beside the motion, never inside the ``.npz``. Whether cubic helps tracking is an A/B for 059/063.

Example:
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> m = CanonicalMotion.standing(215, fps=20.0)
    >>> r = resample(m, 50.0)
    >>> r.num_frames, r.fps
    (535, 50.0)
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp

from agentic_humanoids.adapter.validate import limits_table
from agentic_humanoids.schemas import CanonicalMotion, Phase

__all__ = ["resample", "output_length", "map_phase_indices", "resample_arrays"]


def output_length(num_frames: int, fps: float, fps_out: float) -> int:
    """Number of output frames, matching SONIC's ``torch.arange(0, float32((T-1)/fps), 1/fps_out)`` count
    (including its float32 rounding, e.g. T=3 gives 6, not 5).

    Example:
        >>> output_length(215, 20.0, 50.0), output_length(100, 20.0, 50.0)
        (535, 248)
    """
    dur32 = float(np.float32((num_frames - 1) / fps))  # SONIC computes ``duration`` in float32
    return int(math.ceil(dur32 / (1.0 / fps_out)))


def map_phase_indices(
    phases: list[Phase], contact_frame: int | None, ratio: float, n_out: int
) -> tuple[list[Phase], int | None]:
    """Scale phase boundaries and ``contact_frame`` by ``ratio`` (= fps_out/fps), keeping them monotone and in range.

    Example:
        >>> ph, c = map_phase_indices([Phase("hold", 0, 10), Phase("contact", 40, 41)], 40, 2.5, 200)
        >>> [p.to_json() for p in ph], c
        ([['hold', 0, 25], ['contact', 100, 102]], 100)
    """
    out, prev = [], 0
    for p in phases:
        s = max(prev, int(round(p.start * ratio)))
        e = min(n_out, int(round(p.end * ratio)))
        if e > s:
            out.append(Phase(p.name, s, e))
            prev = e
    c = None if contact_frame is None else min(n_out - 1, int(round(contact_frame * ratio)))
    return out, c


def _slerp_wxyz(quat_wxyz: np.ndarray, t_src: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    r = Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]])
    out = Slerp(t_src, r)(t_new).as_quat()[:, [3, 0, 1, 2]]
    return _hemisphere(out)


def _hemisphere(q: np.ndarray) -> np.ndarray:
    """Make consecutive quaternions continuous (flip signs so dot >= 0)."""
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] *= -1
    return q


def resample_arrays(
    q: np.ndarray, root_pos: np.ndarray, root_quat: np.ndarray, t_src: np.ndarray, t_new: np.ndarray,
    method: str = "linear",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Evaluate the motion arrays at times ``t_new`` (clipped to ``[t_src[0], t_src[-1]]``).

    Returns ``(q, root_pos, root_quat_wxyz, qd)`` (float64). ``qd`` is the analytic derivative for ``cubic`` and
    the source-interval finite difference for ``linear``.

    Example:
        >>> t = np.arange(5) / 20.0
        >>> q = np.tile(np.linspace(0, 1, 5)[:, None], (1, 29))
        >>> out = resample_arrays(q, np.zeros((5, 3)), np.tile([1.0, 0, 0, 0], (5, 1)), t, np.array([0.0, 0.05, 0.1]))
        >>> out[0][:, 0].round(3).tolist(), round(float(out[3][1, 0]), 3)
        ([0.0, 0.25, 0.5], 5.0)
    """
    tn = np.clip(t_new, t_src[0], t_src[-1])
    if method == "linear":
        qi = np.stack([np.interp(tn, t_src, q[:, j]) for j in range(q.shape[1])], axis=1)
        pi = np.stack([np.interp(tn, t_src, root_pos[:, j]) for j in range(3)], axis=1)
        ri = _slerp_wxyz(root_quat, t_src, tn)
        dq = np.diff(q, axis=0) / np.diff(t_src)[:, None]
        dq = np.vstack([dq, dq[-1:]])
        idx = np.minimum(np.searchsorted(t_src, tn, side="right") - 1, len(dq) - 1)
        return qi, pi, ri, dq[np.maximum(idx, 0)]
    if method != "cubic":
        raise ValueError("method must be 'linear' or 'cubic'")
    cs = CubicSpline(t_src, q, bc_type="not-a-knot", axis=0)
    cp = CubicSpline(t_src, root_pos, bc_type="not-a-knot", axis=0)
    rot = Rotation.from_quat(_hemisphere(root_quat)[:, [1, 2, 3, 0]])
    rs = RotationSpline(t_src, rot)
    ri = _hemisphere(rs(tn).as_quat()[:, [3, 0, 1, 2]])
    return cs(tn), cp(tn), ri, cs(tn, 1)


def resample(
    motion: CanonicalMotion,
    fps_out: float = 50.0,
    method: str = "linear",
    return_qd: bool = False,
    clamp: bool = True,
) -> CanonicalMotion | tuple[CanonicalMotion, np.ndarray]:
    """Resample ``motion`` to ``fps_out`` Hz.

    Args:
        method: ``linear`` (default; identical to SONIC's own resampling) or ``cubic``.
        return_qd: also return the ``(T', 29)`` joint velocity array (rad/s).
        clamp: clamp joints to the MJCF limits after interpolation (cubic overshoot); count in provenance.

    Example:
        >>> m = CanonicalMotion.standing(41, fps=20.0)               # 2 s
        >>> r, qd = resample(m, 50.0, "cubic", return_qd=True)
        >>> r.num_frames, qd.shape, r.provenance["resampled"]["method"]
        (100, (100, 29), 'cubic')
    """
    t = motion.num_frames
    n_out = output_length(t, motion.fps, fps_out)
    t_src = np.arange(t) / motion.fps
    t_new = np.arange(n_out) / fps_out
    qi, pi, ri, qd = resample_arrays(
        motion.q.astype(np.float64), motion.root_pos.astype(np.float64),
        motion.root_quat.astype(np.float64), t_src, t_new, method,
    )  # fmt: skip
    clamped = 0
    if clamp:
        lo, hi = limits_table()
        c = np.clip(qi, lo, hi)
        clamped = int((c != qi).sum())
        qi = c
    phases, cf = map_phase_indices(motion.phases, motion.contact_frame, fps_out / motion.fps, n_out)
    out = motion.copy(q=qi, root_pos=pi, root_quat=ri, fps=fps_out, phases=phases, contact_frame=cf)
    out.provenance["resampled"] = {
        "method": method, "fps_in": motion.fps, "fps_out": fps_out, "frames_in": t,
        "frames_out": n_out, "clamped": clamped,
    }  # fmt: skip
    return (out, qd) if return_qd else out
