"""Static balance of whole-body poses: centre of mass (CoM) and how far it sits inside the feet's support polygon.

Slow motions (the planted ground pick crouches over ~2 s and holds) need the CoM over the feet in every frame: SONIC
tracks the pose it is given, and DreamControl's top-grasp clip is *not* balanced by itself (at its grasp frame it stands
on one foot with the CoM 0.11 m ahead of it; docs/real_robot.md "Known problem"). Masses: ``real.g1_mass`` (SONIC MJCF,
33.3 kg, rubber hands) plus ``wrist_extra_mass_kg`` at each wrist for the Inspire hands (an estimate, not weighed).

Example (the controller's standing pose: CoM just ahead of the ankles, well inside the feet):
    >>> import numpy as np
    >>> from agentic_humanoids.real.config import load_real_config
    >>> q = np.asarray(load_real_config().export.controller_default_q_mj)[None]
    >>> com = com_positions(q, [[0.0, 0.0, 0.757]], [[1.0, 0.0, 0.0, 0.0]])
    >>> m = support_margin(com, q, [[0.0, 0.0, 0.757]], [[1.0, 0.0, 0.0, 0.0]])
    >>> round(float(com[0, 2]), 2), bool(m[0] > 0.05)
    (0.67, True)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
from agentic_humanoids.adapter.g1_kinematics import FOOT_SPHERES
from agentic_humanoids.real.g1_mass import BODY_COM, BODY_MASS

__all__ = ["com_positions", "support_polygon", "support_margin", "com_shift_xy"]

_M = np.asarray(BODY_MASS, float)
_C = np.asarray(BODY_COM, float)
_WRISTS = [BODY_NAMES.index("left_wrist_yaw_link"), BODY_NAMES.index("right_wrist_yaw_link")]
_FEET = {BODY_NAMES.index(n): np.asarray(FOOT_SPHERES[n][0], float) for n in FOOT_SPHERES}


def com_positions(q: Any, root_pos: Any, root_quat: Any, wrist_extra_mass_kg: float = 0.0,
                  wrist_extra_offset_m: float = 0.08) -> np.ndarray:  # fmt: skip
    """Whole-robot CoM ``(T, 3)`` (world) for joint angles ``q`` (T, 29, MuJoCo order) and pelvis poses (wxyz).

    ``wrist_extra_mass_kg`` is added at each wrist_yaw link, ``wrist_extra_offset_m`` along its x axis (the hand).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> q = np.asarray(load_real_config().export.controller_default_q_mj)[None]
        >>> a = com_positions(q, [[0, 0, 0.757]], [[1, 0, 0, 0]])
        >>> b = com_positions(q, [[0, 0, 0.757]], [[1, 0, 0, 0]], wrist_extra_mass_kg=0.5)
        >>> bool(abs(b[0, 0] - a[0, 0]) < 0.01), bool(b[0, 2] > a[0, 2])  # the hands hang above the CoM
        (True, True)
    """
    pos, rot = fk_bodies(np.atleast_2d(q), np.atleast_2d(root_pos), np.atleast_2d(root_quat))
    pts = pos + np.einsum("tbij,bj->tbi", rot, _C)
    tot = (pts * _M[None, :, None]).sum(1)
    mass = _M.sum()
    if wrist_extra_mass_kg > 0:
        for b in _WRISTS:
            tot += wrist_extra_mass_kg * (pos[:, b] + rot[:, b, :, 0] * wrist_extra_offset_m)
        mass += 2 * wrist_extra_mass_kg
    return tot / mass


def _hull(p: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise) of 2D points (monotone chain)."""
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(pts: np.ndarray) -> list:
        h: list = []
        for x in pts:
            while len(h) >= 2 and np.cross(h[-1] - h[-2], x - h[-2]) <= 0:
                h.pop()
            h.append(x)
        return h

    lo, up = half(p), half(p[::-1])
    return np.array(lo[:-1] + up[:-1])


def support_polygon(q: Any, root_pos: Any, root_quat: Any, max_height_m: float = 0.04) -> list[np.ndarray]:
    """Per frame, the convex hull (K, 2) of the foot contact spheres lower than ``max_height_m`` (feet on the floor).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> q = np.asarray(load_real_config().export.controller_default_q_mj)[None]
        >>> h = support_polygon(q, [[0, 0, 0.757]], [[1, 0, 0, 0]])[0]
        >>> len(h), round(float(np.ptp(h[:, 0])), 2)   # 4 corners, heel to toe 0.17 m
        (4, 0.17)
    """
    pos, rot = fk_bodies(np.atleast_2d(q), np.atleast_2d(root_pos), np.atleast_2d(root_quat))
    out = []
    for t in range(len(pos)):
        pts = np.concatenate([pos[t, b] + loc @ rot[t, b].T for b, loc in _FEET.items()])
        pts = pts[pts[:, 2] < max_height_m][:, :2]
        out.append(_hull(pts) if len(pts) >= 3 else pts)
    return out


def support_margin(com: Any, q: Any, root_pos: Any, root_quat: Any) -> np.ndarray:
    """Signed distance (m) of each frame's CoM (xy) inside its support polygon: > 0 inside, < 0 outside.

    Example (shift the CoM 0.3 m forward: outside the feet):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> q = np.asarray(load_real_config().export.controller_default_q_mj)[None]
        >>> rp, rq = [[0, 0, 0.757]], [[1, 0, 0, 0]]
        >>> c = com_positions(q, rp, rq)
        >>> bool(support_margin(c + [0.3, 0, 0], q, rp, rq)[0] < 0)
        True
    """
    com = np.atleast_2d(np.asarray(com, float))
    out = np.empty(len(com))
    for t, h in enumerate(support_polygon(q, root_pos, root_quat)):
        if len(h) < 3:
            out[t] = -np.inf
            continue
        e = np.roll(h, -1, axis=0) - h
        n = np.stack([e[:, 1], -e[:, 0]], axis=1) / np.linalg.norm(e, axis=1, keepdims=True)  # outward (CCW hull)
        out[t] = float(-((com[t, :2] - h) * n).sum(1).max())
    return out


def com_shift_xy(motion: Any, frame: int, ref_frame: int = 0, wrist_extra_mass_kg: float = 0.0) -> np.ndarray:
    """How far the whole-body CoM moves (xy, world) from ``ref_frame`` to ``frame`` of a reference motion. SONIC
    keeps the CoM over the feet, so a stand-in-place reach that moves the CoM forward by ``d`` moves the body (and the
    hand with it) back by about ``d``: ``real.executor.plan_press`` aims ``executor.lean_gain * d`` further.

    Example (the right arm raised forward: the CoM moves forward):
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> m = CanonicalMotion.standing(2, pelvis_height_m=0.78)
        >>> m.q[1, 22] = -1.4
        >>> d = com_shift_xy(m, 1, 0, wrist_extra_mass_kg=0.5); bool(0.005 < d[0] < 0.02)
        True
    """
    c = com_positions(np.asarray(motion.q)[[ref_frame, frame]], np.asarray(motion.root_pos)[[ref_frame, frame]],
                      np.asarray(motion.root_quat)[[ref_frame, frame]], wrist_extra_mass_kg)  # fmt: skip
    return c[1, :2] - c[0, :2]
