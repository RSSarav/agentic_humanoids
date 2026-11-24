"""Time scaling / ``slow_down_factor`` (issue 046): a consistent re-timing, factor >= 1 slows the motion.

DreamControl slows real-robot references by 1.5-2.5x (``motion_lib_base.py:357-377``: pick_real ``2.5/20``,
hit_pos_real and punch_pos_real ``1.5/20``, kick_real ``2/20``), i.e. ``dt = factor / 20``.

Mechanics: the output time of source time ``s`` is ``tau(s) = integral_0^s r(u) du`` where ``r`` is the slow-down
ratio. A constant ``factor`` gives ``r = factor``. A ``{phase: factor}`` dict gives a piecewise-constant ``r`` per
phase that is smoothed with a cosine window of ``ramp_s`` seconds, so ``r`` (hence the velocity ``q'(s)/r``) is
continuous at phase boundaries. Output frames at the *same fps* are obtained by inverting ``tau`` numerically
and evaluating the source spline (``cubic``, default) or interpolant (``linear``) there. ``qd`` (analytic) is
divided by ``r``. Factors outside ``[1, 3]`` -> ``INVALID_REQUEST``.

Limitation: ``contact_frame`` is mapped through ``tau`` and rounded to the output grid; the pose at the rounded
frame equals the source contact pose exactly only when ``tau(c) * fps`` is an integer (always true for integer
global factors), otherwise it is within half an output frame.

Example:
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> m = CanonicalMotion.standing(101, fps=20.0)               # 5 s
    >>> s = time_scale(m, 2.0)
    >>> s.num_frames, round(s.duration_s, 2), s.provenance["slow_down"]["factor"]
    (201, 10.05, 2.0)
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.adapter.config import AdapterConfig, load_adapter_config
from agentic_humanoids.adapter.resample import resample_arrays
from agentic_humanoids.adapter.validate import limits_table
from agentic_humanoids.common.errors import AHError, ErrorCode, make_error
from agentic_humanoids.schemas import CanonicalMotion, Phase

__all__ = ["time_scale", "SlowDownError"]


class SlowDownError(AHError):
    """Factor outside the allowed range (``INVALID_REQUEST``).

    Example:
        >>> try: time_scale(CanonicalMotion.standing(20), 0.5)
        ... except SlowDownError as e: e.code.value
        'INVALID_REQUEST'
    """

    def __init__(self, message: str, **detail):
        super().__init__(
            make_error(ErrorCode.INVALID_REQUEST, message, stage="adapter.timescale", detail=detail)
        )


def _ratio_per_frame(motion: CanonicalMotion, factors: dict[str, float]) -> np.ndarray:
    r = np.ones(motion.num_frames)
    for p in motion.phases:
        if p.name in factors:
            r[p.start : p.end] = factors[p.name]
    return r


def _smooth(r: np.ndarray, width: int) -> np.ndarray:
    if width < 2:
        return r
    k = 0.5 * (1 - np.cos(2 * np.pi * (np.arange(width) + 0.5) / width))  # Hann window, C1
    k /= k.sum()
    pad = np.pad(r, (width, width), mode="edge")
    return np.convolve(pad, k, mode="same")[width:-width]


def time_scale(
    motion: CanonicalMotion,
    factor: float | dict[str, float],
    method: str = "cubic",
    return_qd: bool = False,
    cfg: AdapterConfig | None = None,
) -> CanonicalMotion | tuple[CanonicalMotion, np.ndarray]:
    """Re-time ``motion`` (same fps, new length): ``duration' ~= factor * duration``, joint speeds ``/ factor``.

    Args:
        factor: global slow-down (>= 1) or ``{phase_name: factor}`` for phase-only scaling (other phases 1.0).
        method: ``cubic`` (default, analytic velocity) or ``linear``.
        return_qd: also return joint velocities ``(T', 29)`` in rad/s (already divided by the local ratio).

    Raises:
        SlowDownError: any factor outside ``[timescale.min_factor, timescale.max_factor]`` (default [1, 3]).

    Example:
        >>> m = CanonicalMotion.standing(101, fps=20.0)
        >>> m = m.copy(phases=[Phase("reach", 0, 50), Phase("contact", 50, 51), Phase("retract", 51, 101)])
        >>> s = time_scale(m, {"reach": 2.0})                 # slow only the reach
        >>> [p.name for p in s.phases], s.num_frames > m.num_frames
        (['reach', 'contact', 'retract'], True)
    """
    cfg = cfg or load_adapter_config()
    lo, hi = cfg.timescale.min_factor, cfg.timescale.max_factor
    facs = (
        {"_all": float(factor)}
        if not isinstance(factor, dict)
        else {k: float(v) for k, v in factor.items()}
    )
    for k, v in facs.items():
        if not (lo <= v <= hi) or not np.isfinite(v):
            raise SlowDownError(
                f"slow_down factor {v} for {k!r} outside [{lo}, {hi}]", factor=v, min=lo, max=hi
            )
    t, fps = motion.num_frames, motion.fps
    if isinstance(factor, dict):
        r_frame = _ratio_per_frame(motion, facs)
        r = _smooth(r_frame, int(round(cfg.timescale.ramp_s * fps)))
    else:
        r = np.full(t, float(factor))
    # tau(s_k): output time at source frame k (trapezoid integral of the ratio); monotone since r >= 1
    s_frames = np.arange(t) / fps
    tau = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) / fps)])
    n_out = int(np.floor(tau[-1] * fps + 1e-9)) + 1
    t_out = np.arange(n_out) / fps
    s_new = np.interp(t_out, tau, s_frames)  # source time of every output frame
    r_new = np.interp(s_new, s_frames, r)
    q, p, rq, qd = resample_arrays(motion.q.astype(np.float64), motion.root_pos.astype(np.float64),
                                   motion.root_quat.astype(np.float64), s_frames, s_new, method)  # fmt: skip
    qd = qd / r_new[:, None]
    lo_q, hi_q = limits_table()
    clamped = int((np.clip(q, lo_q, hi_q) != q).sum())
    q = np.clip(q, lo_q, hi_q)
    # phases and contact frame through tau
    to_out = lambda idx: int(round(float(np.interp(idx / fps, s_frames, tau)) * fps))  # noqa: E731
    phases, prev = [], 0
    for ph in motion.phases:
        a, b = max(prev, to_out(ph.start)), min(n_out, to_out(ph.end))
        if b > a:
            phases.append(Phase(ph.name, a, b))
            prev = b
    cf = None if motion.contact_frame is None else min(n_out - 1, to_out(motion.contact_frame))
    out = motion.copy(q=q, root_pos=p, root_quat=rq, phases=phases, contact_frame=cf)
    out.provenance["slow_down"] = {
        "factor": factor if not isinstance(factor, dict) else None,
        "phases": factor if isinstance(factor, dict) else None,
        "method": method, "frames_in": t, "frames_out": n_out, "clamped": clamped,
    }  # fmt: skip
    return (out, qd) if return_qd else out
