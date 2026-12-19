"""Static pose IK of one G1 arm: a hand point AND the wrist orientation, multi-start (numpy, either env, no GPU).

``motiongen.ik.arm_chain.ArmChain.ik_position`` solves a point only; a planned grasp also fixes the hand's orientation
(``taskloop.grasp_plan``: closing axis across the box, fingers along the approach). :func:`arm_pose_ik` solves the 7 arm
joints (waist / legs / pelvis untouched) for a point rigidly attached to ``*_wrist_yaw_link`` (``tip``, wrist frame) at
``p_tgt`` and the wrist rotation ``R_tgt``, both in the PELVIS frame, inside the hard joint limits minus a margin:
batched damped least squares on the 6-vector ``[position error, w_rot x rotation vector error]`` with the analytic
Jacobians of ``ArmChain.tip_pose_jac``, from several starts (the given poses + seeded random ones). Among the starts
that converge (position <= ``pos_tol_m``, rotation <= ``rot_tol_deg``) the solution closest to ``prefer`` (joint
space) is returned, so the choice is repeatable (``candidates``: every distinct converged solution in that order);
when none converges the best miss is returned with ``ok=False`` (the numbers say by how much the grasp is out of
reach).

:func:`line_ik` then follows a straight hand path from a solved pose (the final approach onto the grasp along the
fingers' axis), each step warm-started at the previous one, so the arm never changes branch on the way.

Example (the hand 5 cm forward and 5 cm down from the standing pose, same orientation):
    >>> import numpy as np
    >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    >>> tip = (0.16, 0.0, 0.0); ch = ArmChain("right", tip); q0 = np.zeros(29); q0[25] = 0.6
    >>> p0, R0 = (x[0] for x in ch.tip_pos_rot(q0[None]))
    >>> s = arm_pose_ik(q0, "right", tip, p0 + [0.05, 0.0, -0.05], R0, starts=[q0], n_random=4)
    >>> s.ok, s.pos_res_m < 1e-3, s.rot_res_deg < 0.5, bool(np.allclose(s.candidates[0], s.q))
    (True, True, True, True)
    >>> far = arm_pose_ik(q0, "right", tip, p0 + [0.9, 0.0, 0.0], R0, starts=[q0], n_random=4)
    >>> far.ok, far.pos_res_m > 0.3
    (False, True)
    >>> q, res, rot = line_ik(s.q, "right", tip, p0 + [0.05, 0.0, -0.05], p0 + [0.0, 0.0, -0.05], R0, 5)
    >>> q.shape, bool(res.max() < 1e-3), bool(rot.max() < 0.5), bool(np.allclose(q[0], s.q))
    ((5, 29), True, True, True)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["PoseIK", "arm_pose_ik", "line_ik"]


@dataclass
class PoseIK:
    """Result of :func:`arm_pose_ik`: joints ``q`` (29), residuals, ``ok``, how many starts converged, and whether
    the solution sits on a joint bound (``at_limit``). Example: see the module docstring."""

    q: np.ndarray
    pos_res_m: float
    rot_res_deg: float
    ok: bool
    n_ok: int = 0
    n_starts: int = 0
    at_limit: bool = False
    #: every distinct converged solution (K, 29), the preferred one first (``q`` is its first row); empty when none
    candidates: np.ndarray = field(default_factory=lambda: np.zeros((0, 29)))


def _eval(ch: Any, Q: np.ndarray, p: np.ndarray, R: np.ndarray, w_rot: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Error ``(N, 6)``, Jacobian ``(N, 6, 7)``, position residual (m) and rotation residual (rad) per sample."""
    from scipy.spatial.transform import Rotation

    tip, rot, jp, jr = ch.tip_pose_jac(Q)
    n, nv = len(Q), jp.shape[2]
    rv = Rotation.from_matrix(R[None] @ np.transpose(rot, (0, 2, 1))).as_rotvec().reshape(n, 3)
    dR = np.transpose(jr, (0, 2, 1)).reshape(n, nv, 3, 3)  # d R / d q_j = [a_j]x R
    S = dR @ np.transpose(rot, (0, 2, 1))[:, None]         # [a_j]x
    ja = np.stack([S[..., 2, 1], S[..., 0, 2], S[..., 1, 0]], axis=-1)  # (N, nv, 3): the joint axes (pelvis frame)
    e = np.concatenate([p[None] - tip, w_rot * rv], axis=1)
    J = np.concatenate([jp, w_rot * np.transpose(ja, (0, 2, 1))], axis=1)
    return e, J, np.linalg.norm(p[None] - tip, axis=1), np.linalg.norm(rv, axis=1)


def _solve(ch: Any, Q: np.ndarray, p: np.ndarray, R: np.ndarray, lo: np.ndarray, hi: np.ndarray, w_rot: float,
           iters: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Batched damped least squares from the rows of ``Q`` (N, 29): ``(Q, position residual, rotation residual)``."""
    idx = ch.free_idx
    Q = np.array(Q, float)
    Q[:, idx] = np.clip(Q[:, idx], lo, hi)
    lam = np.full(len(Q), 0.05)
    e, J, ep, er = _eval(ch, Q, p, R, w_rot)
    cost = np.sum(e**2, axis=1)
    eye = np.eye(6)
    for _ in range(iters):
        jjt = J @ np.transpose(J, (0, 2, 1)) + (lam**2)[:, None, None] * eye
        dx = np.einsum("nji,nj->ni", J, np.linalg.solve(jjt, e[..., None])[..., 0])
        Qn = Q.copy()
        Qn[:, idx] = np.clip(Q[:, idx] + dx, lo, hi)
        en, Jn, epn, ern = _eval(ch, Qn, p, R, w_rot)
        cn = np.sum(en**2, axis=1)
        better = cn < cost
        Q = np.where(better[:, None], Qn, Q)
        e, J = np.where(better[:, None], en, e), np.where(better[:, None, None], Jn, J)
        ep, er, cost = np.where(better, epn, ep), np.where(better, ern, er), np.where(better, cn, cost)
        lam = np.where(better, np.maximum(lam * 0.5, 1e-4), np.minimum(lam * 4.0, 10.0))
        if cost.max() < 1e-12:
            break
    return Q, ep, er


def arm_pose_ik(q0: Any, hand: str, tip: Any, p_tgt: Any, R_tgt: Any, *, starts: list[Any] | None = None,
                prefer: Any | None = None, joint_margin_rad: float = 0.05, w_rot: float = 0.3, iters: int = 150,
                n_random: int = 32, pos_tol_m: float = 0.005, rot_tol_deg: float = 10.0, seed: int = 0,
                waist_yaw_max_rad: float = 0.0) -> PoseIK:  # fmt: skip
    """Arm joints of ``hand`` that put the wrist-frame point ``tip`` at ``p_tgt`` with the wrist rotation ``R_tgt``
    (pelvis frame); the other joints are those of ``q0`` (29). ``starts``: arm poses to start from (29-vectors; default
    ``q0``), plus ``n_random`` seeded random arm poses inside the limits. ``prefer`` (29; default ``q0``): among the
    converged solutions the closest to it in joint space is returned. ``w_rot`` weighs 1 rad against 1 m.
    ``waist_yaw_max_rad`` > 0 also frees the waist yaw, within that much of ``q0``'s (the torso turns toward the grasp).

    Example: see the module docstring.
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    q0 = np.asarray(q0, float).reshape(29)
    ch = ArmChain(hand, np.asarray(tip, float), free_waist_yaw=waist_yaw_max_rad > 0)
    idx = ch.free_idx
    lo, hi = ch.lower + joint_margin_rad, ch.upper - joint_margin_rad
    if waist_yaw_max_rad > 0:  # the waist is the last free variable
        lo[-1], hi[-1] = max(lo[-1], q0[idx[-1]] - waist_yaw_max_rad), min(hi[-1], q0[idx[-1]] + waist_yaw_max_rad)
    p, R = np.asarray(p_tgt, float).reshape(3), np.asarray(R_tgt, float).reshape(3, 3)
    S = [np.asarray(s, float).reshape(29)[idx] for s in (starts if starts else [q0])]
    if n_random > 0:
        S += list(np.random.default_rng(seed).uniform(lo, hi, (n_random, len(idx))))
    Q = np.tile(q0, (len(S), 1))
    Q[:, idx] = np.asarray(S)
    Q, ep, er = _solve(ch, Q, p, R, lo, hi, w_rot, iters)
    erd = np.degrees(er)
    good = (ep <= pos_tol_m) & (erd <= rot_tol_deg)
    ref = (q0 if prefer is None else np.asarray(prefer, float).reshape(29))[idx]
    cands = np.zeros((0, 29))
    if good.any():
        order = sorted(np.flatnonzero(good), key=lambda i: float(np.linalg.norm(Q[i, idx] - ref)))
        keep: list[int] = []
        for i in order:  # distinct arm configurations only (starts that fell into the same solution count once)
            if all(np.abs(Q[i, idx] - Q[j, idx]).max() > 0.05 for j in keep):
                keep.append(int(i))
        k, cands = keep[0], Q[keep]
    else:
        k = int(np.argmin(ep + w_rot * er))
    x = Q[k, idx]
    at_limit = bool(np.any(x <= lo + 1e-6) or np.any(x >= hi - 1e-6))
    return PoseIK(Q[k], float(ep[k]), float(erd[k]), bool(good[k]), int(good.sum()), len(S), at_limit, cands)


def line_ik(q_start: Any, hand: str, tip: Any, p_from: Any, p_to: Any, R_tgt: Any, n: int, *, joint_margin_rad: float = 0.05,
            w_rot: float = 0.3, iters: int = 40, waist_yaw_max_rad: float = 0.0,
            waist_yaw_ref: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """``n`` arm poses along the straight hand path ``p_from`` -> ``p_to`` (pelvis frame, wrist rotation ``R_tgt``
    throughout, min-jerk spacing), the first one ``q_start`` (which must already be at ``p_from``), each warm-started
    at the previous. ``waist_yaw_max_rad`` > 0: the waist yaw may move too, within that much of ``waist_yaw_ref``
    (default ``q_start``'s). Returns ``(q (n, 29), position residual (n,) m, rotation residual (n,) deg)``.

    Example: see the module docstring.
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    q = np.asarray(q_start, float).reshape(29)
    ch = ArmChain(hand, np.asarray(tip, float), free_waist_yaw=waist_yaw_max_rad > 0)
    lo, hi = ch.lower + joint_margin_rad, ch.upper - joint_margin_rad
    if waist_yaw_max_rad > 0:
        ref = float(q[ch.free_idx[-1]] if waist_yaw_ref is None else waist_yaw_ref)
        lo[-1], hi[-1] = max(lo[-1], ref - waist_yaw_max_rad), min(hi[-1], ref + waist_yaw_max_rad)
    a, b, R = np.asarray(p_from, float), np.asarray(p_to, float), np.asarray(R_tgt, float).reshape(3, 3)
    s = np.linspace(0.0, 1.0, max(int(n), 1))
    s = s**3 * (10 - 15 * s + 6 * s**2)
    out = np.zeros((len(s), 29))
    res_p, res_r = np.zeros(len(s)), np.zeros(len(s))
    out[0] = q
    for k in range(1, len(s)):
        Q, ep, er = _solve(ch, q[None], a + s[k] * (b - a), R, lo, hi, w_rot, iters)
        q = Q[0]
        out[k], res_p[k], res_r[k] = q, float(ep[0]), float(np.degrees(er[0]))
    return out, res_p, res_r
