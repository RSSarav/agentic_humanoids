"""Blend from the robot's measured state into a reference (issue 133).

Problem: in SONIC evaluation the environment *teleports* the robot to the reference start: under
``is_evaluating`` the reset sets ``motion_start_time_steps = 0``
(``gear_sonic/envs/manager_env/mdp/commands.py:2856-2867``; in training the same happens with
``start_from_first_frame``, ``:2903``) and then writes joint and root state from the reference
(``:3040-3083``). That is unacceptable mid-task. :func:`blend_from_state` instead produces a reference whose
**frame 0 is the robot's current state** and which smoothly joins the (re-anchored) motion.

Method (default ``minjerk``)
1. ``k`` = first *active* frame = end of the ``blend`` phase (20 for DC motions); 0 if absent.
2. Re-anchor: the SE(2) transform mapping the reference root xy + yaw at ``k`` onto the robot's current xy + yaw
   is applied to the whole reference root path (z, roll, pitch unchanged); the target is moved rigidly with it.
3. Joints: quintic Hermite from ``q_now`` (start velocity ``qd_now``, default 0) to ``q_ref[k]`` (end velocity =
   central-difference reference velocity at ``k``), zero accelerations at both ends. The blend lasts
   ``duration_s`` (default 1 s), automatically lengthened (x1.1 steps) until every joint's peak speed is below
   ``max(max_joint_speed_rad_s, 1.5 x its start/end speed)`` (2 rad/s for a quasi-static start and an
   end that is nearly still).
4. Root: xy and yaw held at the current values during the blend; z and tilt (yaw-free rotation) interpolated by a
   quintic smoothstep / slerp.
5. Output frames = ``n_blend`` blend frames then ``ref[k:]``; phases are shifted by ``n_blend - k`` and a new
   ``blend`` phase ``[0, n_blend)`` is added; ``provenance["blend"]`` records the inputs.

Strict waist rule: ``q_now`` is the robot's *measured* state, so its waist roll/pitch (SONIC moves the soft waist ~0.04 rad)
is kept in the blend frames, which decay to the zero-waist reference. With ``strict.allow_measured_blend`` (default) the
validator and the SONIC exporter treat those frames (``blend`` phase at 0 + ``provenance["blend"]``) as a ``WAIST_NONZERO``
warning, not an error; every later frame must still be 27 + zeros (see :mod:`agentic_humanoids.adapter.strict`).

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> ref = CanonicalMotion.standing(60, fps=20.0, phases=[])
    >>> q_now = np.zeros(29); q_now[3] = 0.3
    >>> out = blend_from_state(ref, q_now, ([1.0, 2.0, 0.793], [1.0, 0, 0, 0]))
    >>> out.num_frames > ref.num_frames, np.allclose(out.q[0], q_now, atol=1e-6), out.root_pos[0].tolist()
    (True, True, [1.0, 2.0, 0.7929999828338623])
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.adapter.config import AdapterConfig, load_adapter_config
from agentic_humanoids.adapter.fk import effector_pos
from agentic_humanoids.adapter.validate import limits_table
from agentic_humanoids.frames import quat_from_yaw, quat_mul, quat_normalize, quat_to_mat, quat_yaw
from agentic_humanoids.schemas import CanonicalMotion, Phase

__all__ = ["blend_from_state", "quintic_hermite"]


def quintic_hermite(
    p0: np.ndarray, v0: np.ndarray, p1: np.ndarray, v1: np.ndarray, duration: float, tau: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Quintic with ``p(0)=p0, p'(0)=v0, p(D)=p1, p'(D)=v1`` and zero acceleration at both ends.

    Args:
        p0, v0, p1, v1: arrays ``(J,)``; duration: ``D`` s; tau: times ``(N,)`` in ``[0, D]``.

    Returns:
        ``(p (N,J), v (N,J))``.

    Example:
        >>> p, v = quintic_hermite(np.zeros(1), np.zeros(1), np.ones(1), np.zeros(1), 1.0, np.array([0.0, 0.5, 1.0]))
        >>> p[:, 0].round(3).tolist(), v[:, 0].round(3).tolist()
        ([0.0, 0.5, 1.0], [0.0, 1.875, 0.0])
    """
    d = duration
    dp = p1 - p0
    # coefficients of p(t) = p0 + v0 t + c3 t^3 + c4 t^4 + c5 t^5 (a0 = a1 = 0)
    c3 = (10 * dp - (6 * v0 + 4 * v1) * d) / d**3
    c4 = (-15 * dp + (8 * v0 + 7 * v1) * d) / d**4
    c5 = (6 * dp - 3 * (v0 + v1) * d) / d**5
    t = np.asarray(tau)[:, None]
    p = p0 + v0 * t + c3 * t**3 + c4 * t**4 + c5 * t**5
    v = v0 + 3 * c3 * t**2 + 4 * c4 * t**3 + 5 * c5 * t**4
    return p, v


def _smoothstep5(s: np.ndarray) -> np.ndarray:
    return s**3 * (10 - 15 * s + 6 * s**2)


def _slerp_batch(q0: np.ndarray, q1: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Slerp wxyz ``q0 -> q1`` for fractions ``s (N,)``."""
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        out = q0[None] + s[:, None] * (q1 - q0)[None]
        return out / np.linalg.norm(out, axis=1, keepdims=True)
    th = np.arccos(np.clip(d, -1, 1))
    return (np.sin((1 - s) * th)[:, None] * q0 + np.sin(s * th)[:, None] * q1) / np.sin(th)


def blend_from_state(
    motion: CanonicalMotion,
    q_now: np.ndarray,
    root_pose_now: tuple[np.ndarray, np.ndarray] | np.ndarray,
    qd_now: np.ndarray | None = None,
    duration_s: float | None = None,
    method: str = "minjerk",
    return_qd: bool = False,
    cfg: AdapterConfig | None = None,
) -> CanonicalMotion | tuple[CanonicalMotion, np.ndarray]:
    """Return ``motion`` re-anchored to the robot's state, prefixed by a smooth blend (see module docstring).

    Args:
        q_now: ``(29,)`` measured joint angles (MuJoCo order, rad).
        root_pose_now: ``(pos (3,), quat_wxyz (4,))`` or a 7-vector ``[x y z qw qx qy qz]``; world frame.
        qd_now: measured joint velocities (default zeros: robot quasi-static at the segment start).
        duration_s: blend length (default ``blend.duration_s``); auto-extended to respect the speed cap.
        method: only ``minjerk`` is implemented.
        return_qd: also return analytic ``qd (T', 29)`` (blend: derivative of the quintic; reference part:
            central difference), used for the junction-continuity check.

    Example:
        >>> ref = CanonicalMotion.standing(60, fps=20.0, phases=[Phase("hold", 0, 10), Phase("blend", 10, 20),
        ...                                                      Phase("reach", 20, 50), Phase("contact", 50, 51)],
        ...                                contact_frame=50, end_effector="right_rubber_hand")
        >>> out, qd = blend_from_state(ref, np.zeros(29), ([0.5, 0, 0.793], [1.0, 0, 0, 0]), return_qd=True)
        >>> [p.name for p in out.phases][:2], out.provenance["blend"]["k"]
        (['blend', 'reach'], 20)
    """
    if method != "minjerk":
        raise ValueError("only method='minjerk' is implemented")
    cfg = cfg or load_adapter_config()
    fps, t = motion.fps, motion.num_frames
    q_now = np.asarray(q_now, dtype=np.float64).reshape(29)
    if isinstance(root_pose_now, np.ndarray) and root_pose_now.shape == (7,):
        pos_now, quat_now = root_pose_now[:3], root_pose_now[3:]
    else:
        pos_now, quat_now = (np.asarray(x, dtype=np.float64) for x in root_pose_now)
    quat_now = quat_normalize(quat_now)
    qd0 = np.zeros(29) if qd_now is None else np.asarray(qd_now, dtype=np.float64).reshape(29)

    # 1. first active frame
    k = 0
    for p in motion.phases:
        if p.name == "blend":
            k = p.end
    k = int(min(k, t - 1))
    q_ref = motion.q.astype(np.float64)
    rp = motion.root_pos.astype(np.float64)
    rq = motion.root_quat.astype(np.float64)

    # 2. SE(2) re-anchoring of the reference root path
    yaw_ref, yaw_now = float(quat_yaw(rq[k])), float(quat_yaw(quat_now))
    dyaw = yaw_now - yaw_ref
    c, s = np.cos(dyaw), np.sin(dyaw)
    rot2 = np.array([[c, -s], [s, c]])
    rp2 = rp.copy()
    rp2[:, :2] = pos_now[:2] + (rp[:, :2] - rp[k, :2]) @ rot2.T
    qz = quat_from_yaw(dyaw)
    rq2 = np.stack([quat_mul(qz, q) for q in rq])

    # 3. joint blend duration (speed cap)
    v_ref_k = (
        (q_ref[min(k + 1, t - 1)] - q_ref[max(k - 1, 0)]) * fps / (2.0 if 0 < k < t - 1 else 1.0)
    )
    dur = float(duration_s if duration_s is not None else cfg.blend.duration_s)
    # speed cap per joint: the configured cap, but never below what the end conditions themselves demand
    cap = np.maximum(
        cfg.blend.max_joint_speed_rad_s, 1.5 * np.maximum(np.abs(qd0), np.abs(v_ref_k))
    )
    cap_met = False
    for _ in range(80):
        n_b = max(2, int(round(dur * fps)))
        tau = np.arange(n_b) / fps
        _, vel = quintic_hermite(q_now, qd0, q_ref[k], v_ref_k, n_b / fps, tau)
        if (np.abs(vel).max(axis=0) <= cap + 1e-9).all():
            cap_met = True
            break
        dur *= 1.1
    n_b = max(2, int(round(dur * fps)))
    d_eff = n_b / fps  # blend ends exactly on reference frame k (index n_b)
    tau = np.arange(n_b) / fps
    qb, vb = quintic_hermite(q_now, qd0, q_ref[k], v_ref_k, d_eff, tau)

    # 4. root blend: xy/yaw fixed at "now", z and tilt interpolated
    sfrac = _smoothstep5(tau / d_eff)
    pb = np.tile(pos_now, (n_b, 1))
    pb[:, 2] = pos_now[2] + sfrac * (rp2[k, 2] - pos_now[2])
    inv_yaw = lambda q, y: quat_mul(quat_from_yaw(-y), q)  # noqa: E731
    tilt0 = inv_yaw(quat_now, yaw_now)
    tilt1 = inv_yaw(rq2[k], yaw_now)
    tb = _slerp_batch(tilt0, tilt1, sfrac)
    rb = np.stack([quat_mul(quat_from_yaw(yaw_now), q) for q in tb])
    rb[0] = quat_now

    # 5. assemble
    shift = n_b - k
    phases = [Phase("blend", 0, n_b)]
    for p in motion.phases:
        a, b = max(p.start, k), p.end
        if b > a:
            phases.append(Phase(p.name, a + shift, b + shift))
    out_q = np.vstack([qb, q_ref[k:]])
    out_p = np.vstack([pb, rp2[k:]])
    out_r = np.vstack([rb, rq2[k:]])
    cf = None if motion.contact_frame is None else max(0, motion.contact_frame + shift)
    lo, hi = limits_table()
    over = float(np.maximum(out_q - hi, lo - out_q).max())
    target = dict(motion.target)
    out = motion.copy(
        q=out_q, root_pos=out_p, root_quat=out_r, phases=phases, contact_frame=cf, target=target
    )
    if motion.end_effector and cf is not None and "world" in motion.target:
        ee = effector_pos(out.q[cf : cf + 1].astype(np.float64), out.root_pos[cf : cf + 1].astype(np.float64),
                          out.root_quat[cf : cf + 1].astype(np.float64), motion.end_effector)[0]  # fmt: skip
        r0 = quat_to_mat(out.root_quat[0].astype(np.float64))
        out.target = {
            "world": ee.tolist(),
            "pelvis": (r0.T @ (ee - out.root_pos[0].astype(np.float64))).tolist(),
            "frame_pose_world": {"pos": out.root_pos[0].astype(float).tolist(), "quat_wxyz": out.root_quat[0].astype(float).tolist()},
        }  # fmt: skip
    out.provenance["blend"] = {
        "method": method, "duration_s": d_eff, "requested_duration_s": float(duration_s or cfg.blend.duration_s),
        "k": k, "n_blend": n_b, "dyaw_rad": dyaw, "q_now": q_now.tolist(),
        "root_now": {"pos": pos_now.tolist(), "quat_wxyz": quat_now.tolist()},
        "peak_blend_speed_rad_s": float(np.abs(vb).max()), "speed_cap_met": cap_met, "max_limit_overshoot_rad": max(over, 0.0),
    }  # fmt: skip
    if return_qd:
        v_ref = np.vstack([np.gradient(q_ref, 1.0 / fps, axis=0)])[k:]
        return out, np.vstack([vb, v_ref])
    return out
