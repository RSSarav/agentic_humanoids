"""Straight final approach for a touch: the last ``standoff_m`` before the contact runs along the face normal with the
hand orientation held, then (optionally) a dwell at the contact, and the hand backs out the same way.

Why: a DreamControl press clip reaches its contact point along a curve. The robot's hand never ends exactly where the
plan says (SONIC tracks joints, not the hand; the pelvis leans), so on a curved path a depth error becomes a sideways
error at the moment of contact, and the hand can brush the object's top or side, or the table edge, on the way in. On
a straight normal approach the contact point does not depend on how deep the hand goes, and the hand arrives in front
of the face, so nothing but the tool can touch first.

Method (arm joints only; legs, pelvis, waist and the other arm unchanged): with ``c`` the contact frame, ``R_c`` the
hand rotation there (optionally turned so the hand's x axis points into the face: ``align_hand``) and ``p_c`` the tip
target, the desired tip path is

* ``[c - A - B, c - A)``: blend (min-jerk weight) from the clip's own path to the standoff point ``p_c - s n``, held
  ``settle_s``; with ``clear_back_m`` / ``clear_lift_m`` > 0 that hold is at a clear point that much further back and
  higher instead (where the hand is out of the table's way even before anything has measured its error: the reach
  servo's first hold), followed by ``clear_move_s`` to the standoff point;
* ``[c - A, c]``: straight from the standoff point to ``p_c`` (min-jerk in distance), rotation ``R_c``; the standoff
  point may sit ``standoff_rise_m`` higher (a gently descending approach: the arm sags more near the body); with
  ``near_m`` > 0 the straight part stops ``near_m`` before ``p_c`` for ``near_hold_s`` (the reach servo measures and
  corrects there, in nearly the touch pose) and covers the last ``near_m`` in ``near_approach_s``;
* dwell: ``dwell_s`` of frames holding the contact pose inserted after ``c`` (all joints copied);
* ``(c, c + A']``: straight back out to the standoff point, then ``B'`` frames blending into the clip's path.

and one damped least-squares pose solve per frame (``motiongen.ik.ArmChain.tip_pose_jac``), warm-started from the
previous frame, gives the arm joints. Durations are seconds on the robot: the export plays the clip
``export.slow_down_factor`` times slower than its own fps (:func:`_frames`).

Example (a synthetic reach: shoulder pitch sweeps the hand forward; shaped onto a target 2 cm further, normal -x):
    >>> from agentic_humanoids.real.config import load_real_config
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> m = CanonicalMotion.standing(80, fps=20.0, pelvis_height_m=0.78)
    >>> m.q[:, 25] = 1.2; m.q[:, 22] = -0.9 * np.sin(np.linspace(0, np.pi, 80)) ** 2
    >>> m = m.copy(contact_frame=40, end_effector="right_rubber_hand",
    ...            phases=[Phase("reach", 5, 40), Phase("contact", 40, 41), Phase("retract", 41, 80)])
    >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    >>> tip = ArmChain("right").tip_pos(m.q[40:41])[0] + m.root_pos[40]
    >>> cfg = load_real_config(overrides={"executor": {"approach": {"enabled": True, "dwell_s": 0.0}}})
    >>> out, rep = shape_approach(m, tip + [-0.03, -0.02, 0.02], [-1.0, 0.0, 0.0], cfg)
    >>> rep["ok"], rep["max_tip_err_m"] < 0.002, rep["straightness_m"] < 0.002, out.num_frames == m.num_frames
    (True, True, True, True)
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["shape_approach", "standoff_for"]


def _minjerk(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10.0 - 15.0 * x + 6.0 * x**2)


def _frames(seconds: float, fps: float, slow_down: float) -> int:
    """Clip frames for ``seconds`` on the robot (the export plays the clip ``slow_down`` times slower)."""
    return max(1, int(round(seconds * fps / max(slow_down, 1e-9))))


def _align(R: np.ndarray, into: np.ndarray) -> np.ndarray:
    """``R`` turned by the smallest rotation that takes its x axis onto ``into``."""
    x = R[:, 0]
    v = np.cross(x, into)
    s, c = np.linalg.norm(v), float(np.dot(x, into))
    if s < 1e-9:
        return R
    k = v / s
    K_ = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return (np.eye(3) + np.sin(np.arctan2(s, c)) * K_ + (1 - np.cos(np.arctan2(s, c))) * K_ @ K_) @ R


def _slerp(Ra: np.ndarray, Rb: np.ndarray, w: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation, Slerp

    return Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([Ra, Rb])))([w]).as_matrix()[0]


def _solve(chain: Any, q0: np.ndarray, p: np.ndarray, R: np.ndarray, rot_w: float, iters: int, lo: np.ndarray,
           hi: np.ndarray, q_post: np.ndarray | None = None, post_gain: float = 0.0) -> tuple[np.ndarray, float, float]:  # fmt: skip
    """One frame of damped least-squares pose IK (pelvis frame): ``(q, pos_err_m, rot_err_rad)``. ``post_gain`` (0..1)
    moves the free joints toward ``q_post`` (the clip's own posture) in the null space of the pose task only: the
    7-DoF arm's redundant direction, so the tip pose is never traded for it."""
    q = q0.copy()
    lam = 1e-2
    idx = chain.free_idx

    def resid(qq):
        tip, rot, jp, jr = chain.tip_pose_jac(qq[None])
        return np.r_[p - tip[0], rot_w * (R - rot[0]).reshape(9)], np.vstack([jp[0], rot_w * jr[0]])

    e, J = resid(q)
    cost = float(e @ e)
    for _ in range(iters):
        dx = np.linalg.solve(J.T @ J + lam * np.eye(len(idx)), J.T @ e)
        if post_gain > 0.0 and q_post is not None:
            N = np.eye(len(idx)) - np.linalg.pinv(J, rcond=1e-3) @ J
            dx = dx + N @ (post_gain * (q_post[idx] - q[idx]))
        qn = q.copy()
        qn[idx] = np.clip(q[idx] + dx, lo, hi)
        en, Jn = resid(qn)
        cn = float(en @ en)
        if cn <= cost + 1e-12:
            q, e, J, cost, lam = qn, en, Jn, cn, max(lam * 0.5, 1e-6)
        else:
            lam = min(lam * 4.0, 1e3)
    tip, rot = chain.tip_pos_rot(q[None])
    rerr = float(np.arccos(np.clip((np.trace(R.T @ rot[0]) - 1.0) / 2.0, -1.0, 1.0)))
    return q, float(np.linalg.norm(p - tip[0])), rerr


def _axis_angle(axis: np.ndarray, ang: float) -> np.ndarray:
    """Rotation matrix of ``ang`` rad about unit ``axis`` (Rodrigues)."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * K @ K


def standoff_for(press: Any, aim: Any, normal: Any, table_edge_x: float, cfg: Any) -> float:
    """Length of the straight approach (tip, from the aim back along the outward ``normal``) so that it starts with the
    tool's front ``approach.edge_margin_m`` behind the table's near edge ``table_edge_x`` (motion-frame x): the hand
    gets up to the press height in free space, and only the straight, level approach crosses over the table. At least
    ``approach.standoff_m``.

    Example (face 0.07 m beyond the table edge, the tool front aimed 0.02 m into it, margin 0.03 m):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> standoff_for([0.35, -0.1, 0.96], [0.28, -0.1, 0.96], [-1, 0, 0], 0.28, load_real_config())
        0.12
    """
    ac = cfg.executor.approach
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    fwd = -n
    p = np.asarray(press, float)
    gap = max(0.0, (p[0] - table_edge_x) / max(abs(fwd[0]), 0.5))  # face -> edge, along the approach line
    off = cfg.gripper.press_contact_offset_m if cfg.gripper.enabled else cfg.executor.hand_contact_offset_m
    front_depth = float((np.asarray(aim, float) - p) @ fwd) + off  # how far the tool front ends past the face
    return round(float(max(ac.standoff_m, gap + front_depth + ac.edge_margin_m)), 4)


def shape_approach(motion: Any, tip_target_world: Any, normal_world: Any, cfg: Any, side: str | None = None,
                   standoff_m: float | None = None) -> tuple[Any, dict[str, Any]]:  # fmt: skip
    """Shape ``motion`` (a stand clip with ``contact_frame``; constant pelvis) so its tip reaches
    ``tip_target_world`` (the rubber-hand origin target, motion/world frame) along ``-normal_world`` (the face's
    outward normal), see module doc. ``cfg``: a ``RealConfig`` (``executor.approach``, ``export.slow_down_factor``).
    ``standoff_m``: the straight segment's length (default ``approach.standoff_m``; :func:`standoff_for` makes it
    start behind the table's edge); its duration scales with it (constant approach speed).
    Returns ``(motion, report)``; ``report["ok"]`` False (tip error above ``approach.max_tip_err_m`` or a window that
    does not fit in the clip) returns the motion unchanged.

    Example: see the module doc.
    """
    from agentic_humanoids.frames import quat_to_mat
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.motiongen.ik.arm_chain import joint_limits
    from agentic_humanoids.schemas import Phase

    ac = cfg.executor.approach
    rep: dict[str, Any] = {"ok": False, "enabled": bool(ac.enabled)}
    if not ac.enabled:
        return motion, rep
    c = motion.contact_frame
    if c is None:
        rep["error"] = "motion has no contact_frame"
        return motion, rep
    side = side or ("left" if (motion.end_effector or "").startswith("left") else "right")
    fps, sd = float(motion.fps), float(cfg.export.slow_down_factor)
    so = float(standoff_m or ac.standoff_m)
    A, B = _frames(ac.approach_s * so / ac.standoff_m, fps, sd), _frames(ac.blend_s, fps, sd)
    near = min(float(ac.near_m), 0.8 * so) if ac.near_m > 0 and ac.near_hold_s > 0 else 0.0
    A1 = A2 = Hn = 0
    if near > 0:  # the straight part in two moves with a hold `near` in front of the face (the reach servo's fine step)
        A1 = _frames(ac.approach_s * (so - near) / ac.standoff_m, fps, sd)
        Hn, A2 = _frames(ac.near_hold_s, fps, sd), _frames(ac.near_approach_s, fps, sd)
        A = A1 + Hn + A2
    Ar, Br = _frames(ac.retract_s * so / ac.standoff_m, fps, sd), _frames(ac.blend_s, fps, sd)
    H = _frames(ac.settle_s, fps, sd) if ac.settle_s > 0 else 0  # hold at the standoff point: the hand's lag settles
    clear = ac.clear_back_m > 0 or ac.clear_lift_m > 0
    M = _frames(ac.clear_move_s, fps, sd) if clear else 0  # the hold is at the clear point; then M frames to the standoff
    H += M  # (the window arithmetic below treats hold + move as one block)
    B += M  # the blend in goes further (to the clear point): as much more time as the move back from it
    D = int(round(ac.dwell_s * fps / sd)) if ac.dwell_s > 0 else 0
    T = motion.num_frames
    # The window does not fit before the contact: the hold(s) and the straight approach get time of their own (copies
    # of the contact pose inserted before it; the arm is re-solved there anyway), so the clip's reach keeps its speed
    # and the blend-in stays its last B frames. A clip too short at either end holds its first / last pose longer.
    mid = A + H if c - A - H - B < 1 else 0
    pre = max(0, B + 1 - c) if mid else 0
    post = max(0, (c + pre + mid) + Ar + Br + 2 - (T + pre + mid))
    if pre or mid or post:
        if (pre + mid + post) > ac.max_pad_s * fps / sd:
            rep["error"] = f"approach window [{c - A - H - B}, {c + Ar + Br}] does not fit the clip (0..{T - 1})"
            return motion, rep
        def pad(a):
            a = np.asarray(a, float)
            return np.concatenate([np.repeat(a[:1], pre, axis=0), a[:c], np.repeat(a[c: c + 1], mid, axis=0), a[c:],
                                   np.repeat(a[-1:], post, axis=0)])
        mv = lambda f: f + pre + (mid if f >= c else 0) + (post if f >= T - 1 else 0) if f > 0 else 0
        ph = [Phase(p.name, mv(p.start), mv(p.end)) for p in motion.phases]
        motion = motion.copy(q=pad(motion.q), root_pos=pad(motion.root_pos), root_quat=pad(motion.root_quat), phases=ph,
                             contact_frame=c + pre + mid)
        c, T = c + pre + mid, T + pre + mid + post
        rep["padded_frames"] = {"start": int(pre), "before_contact": int(mid), "end": int(post)}
    chain = ArmChain(side)
    Rroot = quat_to_mat(np.asarray(motion.root_quat[c], float))
    to_pel = lambda p: Rroot.T @ (np.asarray(p, float) - np.asarray(motion.root_pos[c], float))
    n = Rroot.T @ (np.asarray(normal_world, float) / np.linalg.norm(normal_world))
    p_c = to_pel(tip_target_world)
    q = np.array(motion.q, float)
    tips, rots = chain.tip_pos_rot(q)
    R_c = _align(rots[c], -n) if ac.align_hand else rots[c]
    tilt = np.radians(np.asarray(cfg.executor.aim_model.tilt_deg, float))
    if np.any(tilt):  # feed-forward pre-tilt: nose down about the face's lateral axis, then right about vertical
        up = Rroot.T @ np.array([0.0, 0.0, 1.0])
        lat = np.cross(up, -n)
        lat /= np.linalg.norm(lat)
        R_c = _axis_angle(up, -tilt[1]) @ _axis_angle(lat, tilt[0]) @ R_c
    up_p = Rroot.T @ np.array([0.0, 0.0, 1.0])
    p_s = p_c + so * n + ac.standoff_rise_m * up_p  # a rise makes the straight approach descend onto the contact
    lo_all, hi_all = joint_limits()
    lo = lo_all[chain.free_idx] + ac.joint_margin_rad
    hi = hi_all[chain.free_idx] - ac.joint_margin_rad
    lo, hi = np.minimum(lo, q[:, chain.free_idx].min(0)), np.maximum(hi, q[:, chain.free_idx].max(0))
    # corridor: the clip's own tip path, pushed out along n to >= standoff_m before the face plane (smooth max), so
    # that the only way into the near zone is the straight approach below
    path = tips.copy()
    push = np.zeros(T)
    if ac.corridor:
        s_ = (tips - p_c) @ n
        eps = ac.corridor_smooth_m
        s_new = 0.5 * (s_ + so + np.sqrt((s_ - so) ** 2 + eps**2))
        push = s_new - s_
        path = tips + push[:, None] * n
    targets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k in range(T):  # corridor outside the shaped window (only where it moves the tip noticeably)
        if not (c - A - H - B <= k <= c + Ar + Br) and push[k] > 5e-4:
            targets[k] = (path[k], rots[k])
    p_h = p_s + ac.clear_back_m * n + ac.clear_lift_m * up_p if clear else p_s  # where the hand holds first
    for k in range(c - A - H - B, c - A - H):  # blend in (to the hold point)
        w = float(_minjerk(np.array((k - (c - A - H - B) + 1) / B)))
        targets[k] = (path[k] * (1 - w) + p_h * w, _slerp(rots[k], R_c, w))
    for k in range(c - A - H, c - A - M):  # settle at the hold point
        targets[k] = (p_h, R_c)
    for k in range(c - A - M, c - A):  # clear point -> standoff point
        targets[k] = (p_h + (p_s - p_h) * float(_minjerk(np.array((k - (c - A - M) + 1) / M))), R_c)
    p_n = p_c + (p_s - p_c) * (near / so)  # the near hold, on the same straight line
    for k in range(c - A, c + 1):  # straight in (with the near hold: in, hold, in)
        j = k - (c - A)
        if not near:
            targets[k] = (p_s + (p_c - p_s) * float(_minjerk(np.array(j / A))), R_c)
        elif j <= A1:
            targets[k] = (p_s + (p_n - p_s) * float(_minjerk(np.array(j / A1))), R_c)
        elif j <= A1 + Hn:
            targets[k] = (p_n, R_c)
        else:
            targets[k] = (p_n + (p_c - p_n) * float(_minjerk(np.array((j - A1 - Hn) / A2))), R_c)
    for k in range(c + 1, c + Ar + 1):  # straight out
        u = float(_minjerk(np.array((k - c) / Ar)))
        targets[k] = (p_c + (p_s - p_c) * u, R_c)
    for k in range(c + Ar + 1, c + Ar + Br + 1):  # blend out
        w = 1.0 - float(_minjerk(np.array((k - (c + Ar)) / Br)))
        targets[k] = (path[k] * (1 - w) + p_s * w, _slerp(rots[k], R_c, w))
    perr, rerr = [], []
    out_q = q.copy()
    fixed = np.setdiff1d(np.arange(29), chain.free_idx)
    prev = None
    for k in sorted(targets):
        p, R = targets[k]
        qk = q[k].copy() if prev is None or prev != k - 1 else qk  # warm start: the last solution, or the clip
        qk[fixed] = q[k, fixed]
        qk, pe, re = _solve(chain, qk, p, R, ac.rot_weight_m, ac.ik_iters, lo, hi, q[k], ac.posture_gain)
        out_q[k, chain.free_idx] = qk[chain.free_idx]
        perr.append(pe)
        rerr.append(re)
        prev = k
    tip_new = chain.tip_pos(out_q)
    seg = tip_new[c - A: c + 1]
    d = p_c - p_s
    lateral = (seg - p_s) - np.outer((seg - p_s) @ d / (d @ d), d)
    rep.update(max_tip_err_m=round(float(max(perr)), 5), max_rot_err_deg=round(float(np.degrees(max(rerr))), 2),
               straightness_m=round(float(np.linalg.norm(lateral, axis=1).max()), 5),
               align_deg=round(float(np.degrees(np.arccos(np.clip(rots[c][:, 0] @ -n, -1, 1)))), 2),
               max_joint_change_rad=round(float(np.abs(out_q - q).max()), 4),
               corridor_push_m=round(float(np.r_[push[: c - A - H - B], push[c + Ar + Br + 1:], 0.0].max()), 4),
               max_joint_speed_rad_s=round(float(np.abs(np.diff(out_q[:, chain.free_idx], axis=0)).max() * fps / sd), 3),
               frames={"blend_in": [c - A - H - B, c - A - H], "settle": [c - A - H, c - A - M],
                       "to_standoff": [c - A - M, c - A] if M else None, "approach": [c - A, c],
                       "near_hold": [c - A + A1, c - A + A1 + Hn] if near else None,
                       "retract": [c, c + Ar], "blend_out": [c + Ar, c + Ar + Br], "dwell": D},
               standoff_m=round(so, 4), near_m=round(near, 4),
               clear_point_m=[round(ac.clear_back_m, 4), round(ac.clear_lift_m, 4)] if clear else None)  # fmt: skip
    if max(perr) > ac.max_tip_err_m or np.degrees(max(rerr)) > ac.max_rot_err_deg:
        rep["error"] = f"pose IK misses by {max(perr) * 1000:.1f} mm / {np.degrees(max(rerr)):.1f} deg"
        return motion, rep
    rp, rq = np.array(motion.root_pos, float), np.array(motion.root_quat, float)
    phases = [Phase(p.name, p.start, p.end) for p in motion.phases]
    if D:  # dwell: repeat the contact frame D times; later phase bounds move by D, the contact phase grows by D
        ins = lambda a: np.concatenate([a[: c + 1], np.repeat(a[c: c + 1], D, axis=0), a[c + 1:]])
        out_q, rp, rq = ins(out_q), ins(rp), ins(rq)
        mv = lambda f: f + D if f > c else f
        phases = [Phase(p.name, mv(p.start), mv(p.end)) for p in phases]
    rep["ok"] = True
    return motion.copy(q=out_q, root_pos=rp, root_quat=rq, phases=phases), rep
