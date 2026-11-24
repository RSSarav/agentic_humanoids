"""Hand clearance from the button face during the reach (reach lead-in fix, part c).

The press is planned as "reach to a pre-press point ``press.standoff_m`` in front of the target, then a straight
stroke along the press normal". The hand must not approach the cap any other way: on the way to the pre-press point
its front-most point (Dex3 collision vertices, :func:`~.press_clip.front_depths`) stays at least ``press.clearance_m``
behind the button's face plane; during the stroke the contact tip stays on the press line. :func:`enforce_clearance`
checks the planned clip (pelvis frame, the frame the plan is made in) and pulls violating frames back along the press
normal with per-frame arm IK (smooth cosine envelope); :func:`stroke_lateral_max` reports the stroke's deviation from
the press line.

Example (pure numpy; synthetic clip whose fingertip patch reaches 2 cm *past* the pre-press depth mid-reach):
    >>> import numpy as np
    >>> from agentic_humanoids.orchestrator.fakes import synthetic_press_clip, TIP_LOCAL
    >>> m = synthetic_press_clip((0.42, -0.18, 0.15))                  # tip at x = 0.42 at frame 30 (the "pre-press" frame)
    >>> face = np.array([0.43, -0.18, 0.15])                           # face plane only 1 cm in front of it
    >>> out, rep = enforce_clearance(m, "right", TIP_LOCAL, face, [1, 0, 0], 0.03, until_frame=30)
    >>> rep["min_before_m"] < 0.03 <= rep["min_after_m"] + 0.002 or rep["effective_m"] < 0.03, rep["applied"]
    (True, True)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["path_clearance", "enforce_clearance", "stroke_lateral_max"]


def path_clearance(m: CanonicalMotion, side: str, face_pelvis, press_dir_pelvis, frames) -> np.ndarray:
    """Distance (m) of the hand's front-most point *behind* the face plane per frame (pelvis frame; < 0 = past it).

    Example:
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> c = path_clearance(CanonicalMotion.standing(3), "right", [0.6, -0.2, 0.1], [1, 0, 0], [0, 2])
        >>> c.shape, [round(float(x), 3) for x in c]                       # standing arm: 18 cm behind a face 0.6 m ahead
        ((2,), [0.183, 0.183])
    """
    from agentic_humanoids.orchestrator.press_clip import front_depths

    d = np.asarray(press_dir_pelvis, dtype=np.float64)
    d = d / np.linalg.norm(d)
    return float(np.asarray(face_pelvis, dtype=np.float64) @ d) - front_depths(m, side, d, frames)


def _envelope(s: np.ndarray, ramp: int) -> np.ndarray:
    """Smallest-effort smooth cover of ``s`` (>= s): max over frames of ``s_g * cosine bump(|f - g| / ramp)``."""
    n = len(s)
    out = np.zeros(n)
    k = np.arange(-ramp, ramp + 1)
    bump = 0.5 + 0.5 * np.cos(np.pi * k / (ramp + 1))
    for g in np.nonzero(s > 0)[0]:
        lo, hi = max(0, g - ramp), min(n, g + ramp + 1)
        out[lo:hi] = np.maximum(out[lo:hi], s[g] * bump[lo - g + ramp : hi - g + ramp])
    return out


def enforce_clearance(m: CanonicalMotion, side: str, tip_local, face_pelvis, press_dir_pelvis, clearance_m: float,
                      until_frame: int, *, ramp_frames: int = 6, tol_m: float = 0.002,
                      passes: int = 2) -> tuple[CanonicalMotion, dict[str, Any]]:  # fmt: skip
    """Keep frames ``[0, until_frame)`` at least ``clearance_m`` behind the face plane (see module docstring).

    The required clearance is capped at the clearance of frame ``until_frame`` (the pre-press pose) minus ``tol_m``, so
    the constraint never conflicts with the planned pre-press point. Violating frames get a smooth shift back along
    the press normal (cosine envelope over ``ramp_frames``) applied to the contact tip by arm IK (warm-started at the
    frame's own joints); up to ``passes`` passes. ``clearance_m <= 0`` disables it.

    Returns:
        ``(motion, report)``; report keys: ``required_m``, ``effective_m``, ``min_before_m``, ``min_after_m``,
        ``frames_corrected``, ``max_shift_m``, ``applied``, ``ok``.

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import synthetic_press_clip, TIP_LOCAL
        >>> m = synthetic_press_clip((0.40, -0.18, 0.15))
        >>> out, rep = enforce_clearance(m, "right", TIP_LOCAL, [0.50, -0.18, 0.15], [1, 0, 0], 0.03, until_frame=30)
        >>> out is m, rep["applied"], rep["ok"]                             # already >= 3 cm behind: unchanged
        (True, False, True)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    u = int(np.clip(until_frame, 0, m.num_frames - 1))
    rep: dict[str, Any] = {"required_m": float(clearance_m), "until_frame": u, "applied": False, "frames_corrected": 0,
                           "max_shift_m": 0.0}  # fmt: skip
    if clearance_m <= 0 or u < 1:
        return m, rep | {"ok": True, "effective_m": 0.0, "min_before_m": None, "min_after_m": None}
    d = np.asarray(press_dir_pelvis, dtype=np.float64)
    d = d / np.linalg.norm(d)
    frames = np.arange(0, u + 1)
    cl = path_clearance(m, side, face_pelvis, d, frames)
    eff = float(min(clearance_m, cl[-1] - tol_m))
    rep |= {"effective_m": round(eff, 4), "pre_press_clearance_m": round(float(cl[-1]), 4), "min_before_m": round(float(cl[:-1].min()), 4)}
    s = np.maximum(0.0, eff - cl[:-1])
    if float(s.max()) <= tol_m:
        return m, rep | {"ok": True, "min_after_m": rep["min_before_m"]}
    ch = ArmChain(side, tuple(np.asarray(tip_local, dtype=float).tolist()))
    q = np.asarray(m.q, dtype=np.float64).copy()
    cur, total = m, np.zeros(u)
    for _ in range(max(1, passes)):
        shift = _envelope(s, ramp_frames)
        idx = np.nonzero(shift > 1e-5)[0]
        if len(idx) == 0:
            break
        tips = ch.tip_pos(q[idx])
        q_new, _ = ch.ik_position(q[idx], tips - shift[idx, None] * d[None], iters=60)
        q[idx] = q_new
        total += shift
        cur = m.copy(q=q.astype(np.float32))
        cl = path_clearance(cur, side, face_pelvis, d, frames)
        s = np.maximum(0.0, eff - cl[:-1])
        if float(s.max()) <= tol_m:
            break
    prov = dict(cur.provenance)
    rep |= {"applied": True, "frames_corrected": int(np.count_nonzero(total > 1e-5)), "max_shift_m": round(float(total.max()), 4),
            "min_after_m": round(float(cl[:-1].min()), 4), "ok": bool(float(s.max()) <= tol_m)}  # fmt: skip
    prov["clearance"] = rep
    return cur.copy(provenance=prov), rep


def stroke_lateral_max(m: CanonicalMotion, side: str, tip_local, target_pelvis, press_dir_pelvis) -> float | None:
    """Largest distance (m) of the contact tip from the press line (through the target, along the normal) over the
    stroke frames of a clip made by :func:`~.press_clip.insert_press_stroke` (None without a stroke).

    Example:
        >>> from agentic_humanoids.orchestrator.press_clip import insert_press_stroke
        >>> from agentic_humanoids.orchestrator.fakes import synthetic_press_clip, TIP_LOCAL
        >>> m, _ = insert_press_stroke(synthetic_press_clip((0.40, -0.18, 0.15)), "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0])
        >>> stroke_lateral_max(m, "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0]) < 1e-3
        True
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    rep = (m.provenance or {}).get("press_stroke")
    if not rep:
        return None
    c, n = int(rep["contact_frame"]), int(rep["stroke_frames"])
    d = np.asarray(press_dir_pelvis, dtype=np.float64)
    d = d / np.linalg.norm(d)
    tips = ArmChain(side, tuple(np.asarray(tip_local, dtype=float).tolist())).tip_pos(np.asarray(m.q[c - n : c + 1], dtype=np.float64))
    e = tips - np.asarray(target_pelvis, dtype=np.float64)
    lat = e - (e @ d)[:, None] * d[None]
    return float(np.linalg.norm(lat, axis=1).max())
