"""Arm motion of a top grasp: move a released top-pick clip onto the hand target with the palm kept down.

The clips of ``Pick_Top_real1`` rest 0.87-0.89 m above the floor and start their reach 0.06-0.10 m below that. Over a
0.90 m table the hand has to rest about 0.15 m higher, and API-1's arm IK (``motiongen.ik.correct``: correction blended
in over the reach, hand position only after the contact window) then brings the fingers in under the table top and
turns the wrist by 20 deg and more at the end of the contact window (measured on the bank clips). :func:`top_pick_ik`
is what ``real.pick_step.bank_pick_motion`` hands to API-1's bank path for a top grasp instead:

0. :func:`early_arrival`: the clip's way down is re-timed to end at rest a few frames before the contact frame (the
   clips stop at the contact frame from 0.5 m/s, and the export's grasp frame can be a frame early).
1. :func:`approach_offsets`: the whole hand path is moved by the correction, complete when the clip's reach phase
   starts and kept through the lift, so the descent, the rest and the lift keep the clip's shape.
2. :func:`descent_offsets`: the last part of the way down is made straight, above where the hand rests (the thumb
   travels across the palm and comes down in front of the object's near face).
3. :func:`approach_raise`: where a hand point is over the table lower than allowed on the way in or on the way back
   (the approach played backwards with what is left of the lift, ``real.pick.with_retreat``), or the held object's
   bottom on the way back, the approach is raised by the shortfall, smoothed in time.
4. :func:`hold_pose_shift`: per frame, the arm joints that put the hand on the moved path **with the clip's wrist
   orientation** (position and rotation, damped least squares, warm-started from the previous frame's correction).
5. ``motiongen.pick.ik_carry.correct_pick_motion`` on the result: workspace check and the usual report; what is left
   for it to correct is below a millimetre.

Pure numpy; nothing here drives the robot.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> m = CanonicalMotion.standing(40, fps=20.0).copy(contact_frame=30, phases=[Phase("blend", 5, 10), Phase("reach", 10, 30)])
    >>> off, info = approach_offsets(m, [0.02, 0.0, 0.05])
    >>> off.shape, off[5].tolist(), off[10].tolist(), off[39].tolist(), info
    ((40, 3), [0.0, 0.0, 0.0], [0.02, 0.0, 0.05], [0.02, 0.0, 0.05], {'ramp_frames': [5, 10]})
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["early_arrival", "approach_offsets", "descent_offsets", "approach_raise", "hold_pose_shift", "top_pick_ik"]


def _quintic(u: Any) -> np.ndarray:
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    return 10 * u**3 - 15 * u**4 + 6 * u**5


def early_arrival(motion: CanonicalMotion, lead_frames: int, rest_frames: int, side: str = "right") -> tuple[CanonicalMotion, dict[str, Any]]:
    """Re-time the way down of a pick clip: the ``side`` hand reaches its contact pose ``rest_frames`` frames before
    the contact frame, with zero speed, and the motion up to the highest point of the approach starts up to
    ``lead_frames`` earlier, taken from the still frames at the start of the clip, so the way down is not faster.
    Frames after the contact frame, the frame count and the contact frame are unchanged. Returns the motion and
    ``{"peak_frame", "lead_frames", "rest_frames"}`` (what was applied; 0 and 0 when the clip has no way down).

    The released top-pick clips come down at 0.5 m/s and stop within one frame (measured), and the exported grasp
    frame is rounded twice (``real.pick.slowed_50hz``), up to one clip frame early: 0.003 m high in a sample plan.

    Example (still for 6 frames, up for 5, down for 5 at constant speed to the contact frame 15):
        >>> m = CanonicalMotion.standing(20, fps=20.0).copy(contact_frame=15)
        >>> q = m.q.copy(); q[:, 22] = -np.r_[np.zeros(6), 0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1, np.zeros(5)]
        >>> e, info = early_arrival(m.copy(q=q), 2, 1)
        >>> info, [round(float(-v), 3) for v in e.q[2:17, 22]]
        ({'peak_frame': 10, 'lead_frames': 2, 'rest_frames': 1}, [0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.394, 0.281, 0.175, 0.085, 0.023, 0.0, 0.0, 0.0])
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    c, n = int(motion.contact_frame or 0), motion.num_frames
    q = motion.q.astype(np.float64)
    pk = int(np.argmax(ArmChain(side).tip_pos(q[:c + 1])[:, 2]))
    moving = np.nonzero(np.abs(q - q[0]).max(axis=1) > 1e-9)[0]
    still = int(moving[0]) - 1 if len(moving) else n - 1  # the last frame equal to the first
    rest = min(int(rest_frames), max(c - pk - 1, 0))
    lead = max(min(int(lead_frames), still, pk, 2 * (c - pk) + rest), 0)
    if c - pk < 1 or (rest == 0 and lead == 0):
        return motion, {"peak_frame": pk, "lead_frames": 0, "rest_frames": 0}
    a, b = pk - lead, c - rest
    src = np.arange(n, dtype=np.float64)
    src[still - lead + 1:a] += lead
    u, r = (np.arange(a, b + 1) - a) / float(b - a), (b - a) / float(c - pk)  # r: time now taken / time in the clip
    src[a:b + 1] = pk + (c - pk) * (r * u + (3.0 - 2.0 * r) * u**2 + (r - 2.0) * u**3)  # clip speed at a, 0 at b
    src[b:c + 1] = c
    i0 = np.clip(np.floor(src).astype(int), 0, n - 1)
    i1, f = np.minimum(i0 + 1, n - 1), (src - i0)[:, None]
    out = motion.copy(q=((1.0 - f) * q[i0] + f * q[i1]).astype(motion.q.dtype))
    return out, {"peak_frame": pk, "lead_frames": lead, "rest_frames": rest}


def approach_offsets(motion: CanonicalMotion, delta: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Offsets ``(T, 3)`` that move the hand path of ``motion`` by ``delta``: 0 until the phase before ``reach``
    starts (the arm hangs), growing over that phase (minimum jerk) to ``delta`` at the start of ``reach``, and
    ``delta`` from there to the last frame. Without those phases the ramp is the first half of the frames before the
    contact frame. Also returns ``{"ramp_frames": [first, last]}``.

    Example:
        >>> from agentic_humanoids.schemas import Phase
        >>> m = CanonicalMotion.standing(40, fps=20.0).copy(contact_frame=30, phases=[Phase("blend", 5, 10), Phase("reach", 10, 30)])
        >>> off, info = approach_offsets(m, [0.0, 0.0, 0.1])
        >>> np.round(off[[5, 7, 8, 10, 30], 2], 3).tolist(), info
        ([0.0, 0.032, 0.068, 0.1, 0.1], {'ramp_frames': [5, 10]})
    """
    c = int(motion.contact_frame or 0)
    ph = list(motion.phases)
    i = next((k for k, p in enumerate(ph) if p.name == "reach"), None)
    s1 = int(ph[i].start) if i is not None else c // 2
    s0 = int(ph[i - 1].start) if i else 0
    s1 = max(s1, s0 + 1)
    w = _quintic((np.arange(motion.num_frames, dtype=float) - s0) / (s1 - s0))
    return w[:, None] * np.asarray(delta, float)[None, :], {"ramp_frames": [s0, s1]}


def descent_offsets(motion: CanonicalMotion, straight_m: float, start: int = 0, side: str = "right") -> np.ndarray:
    """Offsets ``(T, 3)`` (pelvis frame) that make the last part of the way down to the contact frame straight:
    from the frame after the approach's highest point at which the hand is less than ``straight_m`` above its rest
    height, the hand is exactly above where it rests and never below it; from frame ``start`` to that frame the
    sideways part is blended in (minimum jerk). 0 from the contact frame on.

    The released top-pick clips move up to 0.027 m sideways and 0.018 m below their rest height in the 0.3 s before
    they rest (measured); the thumb passes the object's near face with millimetres to spare.

    Example (a hand that comes down to its rest height two frames early, 2 cm to the side, and goes below it):
        >>> m = CanonicalMotion.standing(12, fps=20.0).copy(contact_frame=10)
        >>> q = m.q.copy(); q[:, 22] = -0.6 - np.r_[0.0, 0.1, 0.2, 0.3, 0.4, 0.3, 0.2, 0.1, -0.02, -0.02, 0.0, 0.0]; q[:9, 23] = -0.1
        >>> off = descent_offsets(m.copy(q=q), 0.03, start=4)
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> tip = ArmChain("right").tip_pos(q) + off
        >>> bool(np.allclose(tip[8:10, :2], tip[10, :2])), bool((tip[8:10, 2] >= tip[10, 2] - 1e-9).all()), float(np.abs(off[[4, 10, 11]]).max())
        (True, True, 0.0)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    c = int(motion.contact_frame or 0)
    tip = ArmChain(side).tip_pos(motion.q.astype(np.float64))
    off = np.zeros_like(tip)
    if c < 2:
        return off
    pk = int(np.argmax(tip[:c + 1, 2]))
    near = np.nonzero(tip[pk:c, 2] - tip[c, 2] < straight_m)[0]
    t1 = pk + int(near[0]) if len(near) else c
    t0 = min(int(start), t1 - 1)
    g = _quintic((np.arange(t0, c) - t0) / max(t1 - t0, 1))
    off[t0:c, :2] = g[:, None] * (tip[c, :2] - tip[t0:c, :2])
    off[t1:c, 2] = np.maximum(0.0, tip[c, 2] - tip[t1:c, 2])
    return off


def approach_raise(views: list[tuple[Any, Any, Any, float]], table_z: float, min_x: float, contact: int,
                   smooth_frames: int) -> np.ndarray:  # fmt: skip
    """How much higher ``(T,)`` the approach has to be before the contact frame so that every point stays clear of
    the table.

    ``views``: ``[(pos (T, 3), rot (T, 3, 3), points (N, 3), need)]``: wrist poses indexed by approach frame (the way
    in, or the same frames on the way back), points in the wrist frame and the height above ``table_z`` they must keep
    wherever they are over the table (x > ``min_x``, as ``real.export.hand_table_clearance``; a point over the table
    in a frame counts as over it in the frames next to it as well). The per-frame shortfall is widened by
    ``2 * smooth_frames`` and averaged twice over ``2 * smooth_frames + 1`` frames, which never goes below it; what
    that adds to the shortfall itself fades out over the frames before ``contact``.

    Example (a wrist coming in level, 0.10 m over the table, with a point 0.12 m under it that needs 0.02 m; it is
    over the table from frame 21):
        >>> pos = np.c_[np.linspace(0.0, 0.5, 51), np.zeros(51), np.full(51, 1.0)]; rot = np.tile(np.eye(3), (51, 1, 1))
        >>> r = approach_raise([(pos, rot, [[0.0, 0.0, -0.12]], 0.02)], 0.9, 0.2, 50, 2)
        >>> np.round(r[[10, 17, 21, 30, 41]], 3).tolist(), float(r[50]), bool((r[20:42] >= 0.04 - 1e-9).all())
        ([0.0, 0.03, 0.04, 0.04, 0.04], 0.0, True)
    """
    n, c, h = len(views[0][0]), int(contact), int(smooth_frames)
    r = np.zeros(n)
    for pos, rot, pts, need in views:
        w = np.asarray(pos, float)[:, None, :] + np.einsum("tij,nj->tni", np.asarray(rot, float), np.asarray(pts, float).reshape(-1, 3))
        over = np.pad(w[..., 0] > min_x, ((1, 1), (0, 0)), mode="edge")
        over = over[:-2] | over[1:-1] | over[2:]  # also one frame before and after: the edge is crossed between frames
        low = np.where(over, w[..., 2], np.inf).min(axis=1)
        r = np.maximum(r, np.where(np.isfinite(low), float(table_z) + float(need) - low, 0.0))
    r[c:] = 0.0
    r[r < 1e-4] = 0.0
    if h < 1 or not r.any():
        return r
    wide = np.max(np.lib.stride_tricks.sliding_window_view(np.pad(r, 4 * h), 4 * h + 1), axis=1)  # widened by 2h
    box = np.ones(2 * h + 1) / (2 * h + 1)
    out = np.convolve(np.convolve(wide, box, mode="valid"), box, mode="valid")
    return np.maximum(r, out * (1.0 - _quintic((np.arange(n) - (c - 4 * h)) / (4.0 * h))))


def hold_pose_shift(motion: CanonicalMotion, offsets: Any, side: str = "right", iters: int = 20, rot_weight: float = 0.1,
                    joint_margin_rad: float = 0.05) -> tuple[CanonicalMotion, dict[str, Any]]:  # fmt: skip
    """``motion`` with ``side``'s hand moved by ``offsets`` ``(T, 3)`` (pelvis frame) and its wrist orientation kept.

    Only the seven arm joints change. Each frame is solved for hand position and rotation together (damped least
    squares on ``motiongen.ik.arm_chain.ArmChain.tip_pose_jac``; a rotation-matrix error of 1 weighs ``rot_weight``
    metres), starting from the clip's joints plus the previous frame's correction; joints stay ``joint_margin_rad``
    inside their limits unless the clip itself is closer. Frames with a zero offset are returned unchanged. The
    report holds ``max_pos_err_m``, ``max_rot_err_deg`` (worst frame), ``worst_frame`` and ``solve_s``.

    Example (the hand 5 cm higher over the second half of a clip, orientation unchanged):
        >>> m = CanonicalMotion.standing(20, fps=20.0)
        >>> q = m.q.copy(); q[:, 22], q[:, 25] = -0.6, 0.8
        >>> off = np.zeros((20, 3)); off[10:, 2] = 0.05
        >>> s, rep = hold_pose_shift(m.copy(q=q), off)
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> ch = ArmChain("right"); (p0, R0), (p1, R1) = ch.tip_pos_rot(q), ch.tip_pos_rot(s.q)
        >>> np.round(p1[15] - p0[15], 4).tolist(), bool(np.abs(R1 - R0).max() < 1e-4), bool(np.array_equal(s.q[:10], q[:10]))
        ([0.0, 0.0, 0.05], True, True)
        >>> rep["max_pos_err_m"] < 1e-5, rep["max_rot_err_deg"] < 0.01
        (True, True)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    t0 = time.time()
    ch = ArmChain(side)
    q0, off = motion.q.astype(np.float64), np.asarray(offsets, float)
    p0, r0 = ch.tip_pos_rot(q0)
    fi, eye = ch.free_idx, np.eye(ch.nv)
    lo_h, hi_h = ch.lower + joint_margin_rad, ch.upper - joint_margin_rad
    q, d, perr, rerr, worst = q0.copy(), np.zeros(ch.nv), 0.0, 0.0, None

    def residual(t: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        qq = q0[t].copy()
        qq[fi] = x
        p, r, jp, jr = ch.tip_pose_jac(qq[None])
        ep, er = p0[t] + off[t] - p[0], r0[t] - r[0]
        return (np.concatenate([ep, rot_weight * er.reshape(9)]), np.concatenate([jp[0], rot_weight * jr[0]]),
                float(np.linalg.norm(ep)), float(np.linalg.norm(er)))  # fmt: skip

    for t in range(len(q0)):
        if not np.any(off[t]):
            d = np.zeros(ch.nv)
            continue
        lo, hi = np.minimum(lo_h, q0[t, fi]), np.maximum(hi_h, q0[t, fi])
        x = np.clip(q0[t, fi] + d, lo, hi)
        res, jac, ep, er = residual(t, x)
        lam = 1e-3
        for _ in range(int(iters)):
            if res @ res < 1e-14:
                break
            xn = np.clip(x + np.linalg.solve(jac.T @ jac + lam * eye, jac.T @ res), lo, hi)
            rn, jn, epn, ern = residual(t, xn)
            if rn @ rn < res @ res:
                x, res, jac, ep, er, lam = xn, rn, jn, epn, ern, max(lam / 2.0, 1e-8)
            else:
                lam *= 4.0
        q[t, fi], d = x, x - q0[t, fi]
        worst = t if ep > perr else worst
        perr, rerr = max(perr, ep), max(rerr, er)
    rep = {"max_pos_err_m": perr, "max_rot_err_deg": float(np.degrees(2.0 * np.arcsin(min(1.0, rerr / np.sqrt(8.0))))),
           "worst_frame": worst, "solve_s": round(time.time() - t0, 3)}  # fmt: skip
    return motion.copy(q=q.astype(motion.q.dtype)), rep


def top_pick_ik(motion: CanonicalMotion, target_pelvis: Any, top: Any, table: dict[str, Any] | None = None,
                straight_m: float | None = None) -> Any:  # fmt: skip
    """The arm IK of a top grasp (module docs): ``(motion, target_pelvis) -> IKResult``, the contract of API-1's bank
    path (``motiongen.cache.bank_generate`` ``ik_fn``). ``motion`` is a right-handed bank clip, ``target_pelvis`` the
    hand target (rubber-hand origin) in the pelvis frame at the contact frame, ``top`` the ``PickTopCfg``.

    ``table`` (frame of the clip: for the left arm the scene mirrored in y), for :func:`approach_raise`: ``{"z",
    "min_x", "hand_points" (wrist frame), "hand_need_m", "object_bottom" (the object's bottom corners, or None),
    "object_need_m", "hold_lifted_s", "lift_settle_m"}``. The hand points are checked on the way in and on the way
    back, the object's corners (fixed to the wrist from the contact frame) on the way back, which is built as the
    export builds it (``real.pick.with_retreat``). Raising the approach changes the way back, so the raise is
    computed at most ``top.approach_iters`` times. It stops at
    ``top.approach_max_raise_m``; what is then still too low is left to the checks of the export.

    ``straight_m``: the height above the rest from which the way down is straight (:func:`descent_offsets`; default
    ``top.descent_straight_m``).

    Fails with ``TARGET_UNREACHABLE`` (``detail.reason = "pose_shift_residual"``) when a frame cannot hold the moved
    hand pose within ``top.shift_max_pos_err_m`` / ``top.shift_max_rot_err_deg``. ``report["shift"]`` holds the
    :func:`hold_pose_shift` report, the ramp frames and ``approach_raise_m`` (the largest raise).

    Example (needs the top-grasp entries of the bank)::

        r = top_pick_ik(bank.load(entry), [0.27, -0.19, 0.26], load_pick_top_config())
        r.ok, r.report["shift"]["max_rot_err_deg"] < 0.1                      # (True, True)
    """
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
    from agentic_humanoids.common.errors import target_unreachable
    from agentic_humanoids.frames.pose import quat_to_mat
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.motiongen.ik.correct import IKResult
    from agentic_humanoids.motiongen.pick.ik_carry import correct_pick_motion
    from agentic_humanoids.real.pick import with_retreat

    motion, early = early_arrival(motion, top.descent_lead_frames, top.descent_rest_frames)
    c, n = int(motion.contact_frame or 0), motion.num_frames
    delta = np.asarray(target_pelvis, float) - ArmChain("right").tip_pos(motion.q[c:c + 1].astype(np.float64))[0]
    off, info = approach_offsets(motion, delta)
    off += descent_offsets(motion, top.descent_straight_m if straight_m is None else straight_m, info["ramp_frames"][1])
    up = np.einsum("tji,j->ti", np.stack([quat_to_mat(v) for v in motion.root_quat.astype(np.float64)]), [0.0, 0.0, 1.0])
    j = BODY_NAMES.index("right_wrist_yaw_link")

    def wrist(m: CanonicalMotion) -> tuple[np.ndarray, np.ndarray]:
        pos, rot = fk_bodies(m.q.astype(np.float64), m.root_pos.astype(np.float64), m.root_quat.astype(np.float64))
        return pos[:, j], rot[:, j]

    r = np.zeros(n)
    tries = top.approach_iters if table is not None and table.get("z") is not None else 0
    for i in range(tries + 1):
        moved, rep = hold_pose_shift(motion, off + r[:, None] * up, iters=top.shift_iters, rot_weight=top.shift_rot_weight_m)
        if i == tries:
            break
        pos, rot = wrist(moved)
        back, rt = with_retreat(moved, table["hold_lifted_s"], table["lift_settle_m"], "right")
        bpos, brot = wrist(back)
        k = rt["retreat_frames"][0] - 1 + np.clip(c - np.arange(n), 0, c)  # approach frame t on the way back
        views = [(pos, rot, table["hand_points"], table["hand_need_m"]), (bpos[k], brot[k], table["hand_points"], table["hand_need_m"])]
        if table.get("object_bottom") is not None:
            local = (np.asarray(table["object_bottom"], float).reshape(-1, 3) - pos[c]) @ rot[c]
            views.append((bpos[k], brot[k], local, table["object_need_m"]))
        more = approach_raise(views, table["z"], table["min_x"], c - early["rest_frames"], top.approach_smooth_frames)
        if not more.any():
            break
        r = np.minimum(r + more, top.approach_max_raise_m)
    shift = {**info, **early, **rep, "delta_m": float(np.linalg.norm(delta)), "approach_raise_m": round(float(r.max()), 4)}
    if rep["max_pos_err_m"] > top.shift_max_pos_err_m or rep["max_rot_err_deg"] > top.shift_max_rot_err_deg:
        msg = (f"the arm cannot hold the top-grasp hand pose {np.linalg.norm(delta):.3f} m from the clip's (approach raised "
               f"{r.max():.3f} m): worst frame {rep['worst_frame']} is {rep['max_pos_err_m']:.4f} m, {rep['max_rot_err_deg']:.1f} deg off")
        return IKResult(motion, {"status": "pose_shift_residual", "delta_m": shift["delta_m"], "shift": shift},
                        target_unreachable(msg, stage="ik_correct", detail={"reason": "pose_shift_residual", **shift}))  # fmt: skip
    res = correct_pick_motion(moved, target_pelvis)
    return IKResult(res.motion, {**res.report, "shift": shift}, res.error)
