"""Trim an overshooting DreamControl walk clip to the asked displacement and end it standing still.

Why: API-1 generates every walk over a fixed 196 frames (9.8 s at 20 Hz; ``configs/motiongen/motiongen.yaml``
``sampler.n_frames``, no per-request length in ``MotionRequest``), and DreamControl keeps walking for all of them:
on the robot (run ``ui_20261210_200209``) requests of 0.10-0.20 m came back as clips moving 1.8-4.4 m, which the
what-was-asked check refuses. :func:`trim_walk` keeps the start of such a clip and ends it standing:

0. **Start jump**: leading frames whose pelvis moves faster than ``start_jump_m_s`` to the next frame (at most
   ``max_start_drop``) are dropped: API-1 walk clips jump ~5 cm between frames 0 and 1 (~1 m/s, over
   ``safety.whole_body.max_root_lin_speed_m_s`` after the export's slow-down).
1. **Double support** (:func:`double_support`): frames where both feet are low (lowest sole point below
   ``contact_height_m``) and slow (sole centre slower than ``contact_speed_m_s`` in the generated clip's time,
   before the export's slow-down). Numpy FK: :func:`agentic_humanoids.adapter.fk.foot_sole_points`.
2. **Where the robot would end** if the clip were cut there: the stance centre (ankle midpoint) plus the standing
   pelvis offset of the controller's default pose, facing the mean of the two feet's yaws; measured like
   :func:`~.generator.clip_displacement` (first frame's yaw frame). A stance is usable when its fore/aft stagger is at
   most ``max_stagger_m`` and its width within ``min_width_m``..``max_width_m``. Candidates are ranked by
   ``|xy error| + yaw_weight_m_per_deg * |yaw error|``.
3. **Tail** (:func:`stand_tail`): from the cut frame, ``blend_s`` (time on the robot, i.e. after
   ``export.slow_down_factor``) to the standing pose -- pelvis by a cubic Hermite from the clip's pelvis velocity to
   rest at the end pose, upright, facing the stance; waist and arms min-jerk to ``controller_default_q_mj``; feet
   kept where they are (flattened to the floor) by re-solving the 12 leg joints every frame
   (:func:`agentic_humanoids.real.planted.solve_legs`) -- then ``hold_s`` of the last frame.
4. **Accept** the best-ranked candidate whose trimmed clip, measured again with ``clip_displacement``, is within
   ``match_tol_m`` / ``match_tol_deg`` of the request, covers at least ``min_progress_frac`` of it, and whose leg
   solve keeps the feet within ``leg_ik_tol_m``. Else nothing is trimmed (the generator refuses as before).

The generator then runs the SAME what-was-asked check and export checks on the trimmed clip.

Example (a synthetic walk of 0.15 m steps, asked 0.24 m forward):
    >>> from agentic_humanoids.taskloop.motion.config import WalkTrimCfg
    >>> from agentic_humanoids.real.config import load_real_config
    >>> m = demo_walk()
    >>> r = trim_walk(m, (0.24, 0.0, 0.0, 0.0), WalkTrimCfg(), load_real_config().export.controller_default_q_mj)
    >>> r.ok, r.cut_frame, r.n_original, [round(x, 2) for x in r.after[:2]]
    (True, 56, 161, [0.23, 0.0])
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agentic_humanoids.adapter import g1_kinematics as K
from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies, foot_sole_points
from agentic_humanoids.frames import mat_to_quat, quat_to_mat
from agentic_humanoids.schemas import CanonicalMotion
from agentic_humanoids.schemas.g1 import JOINT_LOWER, JOINT_UPPER
from agentic_humanoids.taskloop.motion.config import WalkTrimCfg

__all__ = ["TrimResult", "double_support", "stand_tail", "trim_walk", "demo_walk"]

_FEET = (BODY_NAMES.index("left_ankle_roll_link"), BODY_NAMES.index("right_ankle_roll_link"))


@dataclass
class TrimResult:
    """Outcome of :func:`trim_walk`: the trimmed motion (``ok``) or why none was made (``reason``).

    ``before`` / ``after``: ``clip_displacement`` of the original / trimmed clip ``(dx_m, dy_m, dyaw_deg, drop_m)``.
    ``cut_frame``: in the original clip; ``n_kept``: frames of the original clip kept (``dropped_start`` jumping
    leading frames are not); ``n_total``: kept + blend + hold.

    Example:
        >>> TrimResult(False, None, "no double-support frame", n_original=196).summary()["reason"]
        'no double-support frame'
    """

    ok: bool
    motion: CanonicalMotion | None
    reason: str = ""
    cut_frame: int | None = None
    n_original: int = 0
    n_kept: int = 0
    n_total: int = 0
    before: tuple[float, float, float, float] | None = None
    after: tuple[float, float, float, float] | None = None
    foot_error_m: float | None = None
    dropped_start: int = 0
    candidates: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """JSON-friendly summary (meta.json, the UI's generate stage).

        Example: see the class docstring.
        """
        rnd = (lambda t: None if t is None else [round(float(x), 3) for x in t])  # noqa: E731
        return {"ok": self.ok, "reason": self.reason, "cut_frame": self.cut_frame, "n_original": self.n_original,
                "n_kept": self.n_kept, "n_total": self.n_total, "dropped_start": self.dropped_start, "before": rnd(self.before), "after": rnd(self.after),
                "foot_error_m": None if self.foot_error_m is None else round(self.foot_error_m, 4),
                "candidates": self.candidates[:5]}  # fmt: skip


def _yaw_of(R: np.ndarray) -> float:
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def _rz(y: float) -> np.ndarray:
    c, s = math.cos(y), math.sin(y)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s**3 * (10 - 15 * s + 6 * s * s)


def _slerp(Ra: np.ndarray, Rb: np.ndarray, w: float) -> np.ndarray:
    qa, qb = mat_to_quat(Ra), mat_to_quat(Rb)
    qb = qb if float(np.dot(qa, qb)) >= 0 else -qb
    ang = float(np.arccos(np.clip(np.dot(qa, qb), -1.0, 1.0)))
    if ang < 1e-9:
        return Ra.copy()
    q = (np.sin((1 - w) * ang) * qa + np.sin(w * ang) * qb) / np.sin(ang)
    return quat_to_mat(q / np.linalg.norm(q))


def double_support(q: Any, root_pos: Any, root_quat: Any, fps: float, cfg: WalkTrimCfg) -> np.ndarray:
    """``(T,)`` bool: both feet low (``contact_height_m``) and slow (``contact_speed_m_s``, the larger of the backward
    and forward frame differences, so the frame before a lift-off does not count).

    Example:
        >>> m = CanonicalMotion.standing(5, pelvis_height_m=0.7919)
        >>> double_support(m.q, m.root_pos, m.root_quat, m.fps, WalkTrimCfg()).tolist()
        [True, True, True, True, True]
    """
    pts = foot_sole_points(q, root_pos, root_quat)
    ok = None
    for s in ("left", "right"):
        rad = K.FOOT_SPHERES[f"{s}_ankle_roll_link"][1]
        z = pts[s][..., 2].min(axis=1) - rad
        cen = pts[s].mean(axis=1)
        d = np.linalg.norm(np.diff(cen, axis=0), axis=1) * fps if len(cen) > 1 else np.zeros(0)
        sp = np.maximum(np.r_[d[:1] if len(d) else [0.0], d], np.r_[d, d[-1:] if len(d) else [0.0]])
        f = (z < cfg.contact_height_m) & (sp < cfg.contact_speed_m_s)
        ok = f if ok is None else ok & f
    return ok


def _standing_ref(default_q: np.ndarray) -> dict[str, Any]:
    """The controller's standing pose with the soles on the floor: pelvis height, pelvis offset from the ankle
    midpoint, flat ankle heights / rotations (yaw 0)."""
    rq = np.array([[1.0, 0.0, 0.0, 0.0]])
    pts = foot_sole_points(default_q[None], np.zeros((1, 3)), rq)
    rad = K.FOOT_SPHERES["left_ankle_roll_link"][1]
    h = -min(float(pts[s][0, :, 2].min()) - rad for s in pts)
    pos, rot = fk_bodies(default_q[None], np.array([[0.0, 0.0, h]]), rq)
    mid = pos[0, list(_FEET)].mean(axis=0)
    return {"pelvis_z": h, "offset_xy": np.array([-mid[0], -mid[1]]), "ankle_z": pos[0, list(_FEET), 2],
            "ankle_rot": rot[0, list(_FEET)]}  # fmt: skip


def _end_pose(pos_k: np.ndarray, rot_k: np.ndarray, ref: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """End pelvis position / rotation of a stance (ankle poses ``pos_k`` (2, 3), ``rot_k`` (2, 3, 3)) and its shape."""
    yl, yr = _yaw_of(rot_k[0]), _yaw_of(rot_k[1])
    yaw = math.atan2(math.sin(yl) + math.sin(yr), math.cos(yl) + math.cos(yr))
    R = _rz(yaw)
    mid = pos_k[:, :2].mean(axis=0)
    p = np.array([*(mid + R[:2, :2] @ ref["offset_xy"]), ref["pelvis_z"]])
    lr = R.T[:2, :2] @ (pos_k[0, :2] - pos_k[1, :2])  # left - right in the stance frame
    return p, R, {"yaw": yaw, "stagger_m": float(lr[0]), "width_m": float(lr[1])}


def stand_tail(q_k: np.ndarray, rp_k: np.ndarray, rq_k: np.ndarray, v_root: np.ndarray, end_pos: np.ndarray,
               end_rot: np.ndarray, default_q: np.ndarray, n_blend: int, n_hold: int, fps: float,
               ref: dict[str, Any] | None = None, ik_iters: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:  # fmt: skip
    """Frames after the cut frame: blend to standing (feet planted and flattened, legs re-solved) then hold.

    Returns ``(q (n_blend + n_hold, 29), root_pos, root_quat, max foot error m)``.

    Example (standing already: the tail stays put):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> qd = np.asarray(load_real_config().export.controller_default_q_mj, float)
        >>> ref = _standing_ref(qd)
        >>> q, rp, rq, err = stand_tail(qd, np.array([0.0, 0.0, ref["pelvis_z"]]), np.array([1.0, 0, 0, 0]), np.zeros(3),
        ...                             np.array([0.0, 0.0, ref["pelvis_z"]]), np.eye(3), qd, 5, 3, 20.0, ref)
        >>> q.shape, bool(err < 1e-3), bool(np.abs(q - qd).max() < 1e-3)
        ((8, 29), True, True)
    """
    from agentic_humanoids.real.config import PlantCfg
    from agentic_humanoids.real.planted import solve_legs

    ref = ref or _standing_ref(default_q)
    pc = PlantCfg(ik_iters=ik_iters)
    pos, rot = fk_bodies(q_k[None], rp_k[None], rq_k[None])
    fp0, fr0 = pos[0, list(_FEET)], rot[0, list(_FEET)]
    fp1 = fp0.copy()
    fp1[:, 2] = ref["ankle_z"]
    fr1 = np.stack([_rz(_yaw_of(fr0[i])) @ ref["ankle_rot"][i] for i in range(2)])
    R0 = quat_to_mat(rq_k)
    T = n_blend / fps
    qs, rps, rqs, err = [], [], [], 0.0
    for j in range(1, n_blend + 1):
        s = j / n_blend
        w = _min_jerk(s)
        h00, h10, h01 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2
        p = h00 * rp_k + h10 * T * v_root + h01 * end_pos
        R = _slerp(R0, end_rot, w)
        qj = q_k + w * (default_q - q_k)
        fpos = fp0 + w * (fp1 - fp0)
        frot = np.stack([_slerp(fr0[i], fr1[i], w) for i in range(2)])
        rq = mat_to_quat(R)
        qn, e = solve_legs(qj[None], p[None], rq[None], fpos, frot, pc)
        err = max(err, e)
        qs.append(qn[0])
        rps.append(p)
        rqs.append(rq)
    q = np.array(qs)
    q = np.clip(q, JOINT_LOWER, JOINT_UPPER)
    rp, rq = np.array(rps), np.array(rqs)
    if n_hold:
        q = np.concatenate([q, np.repeat(q[-1:], n_hold, 0)])
        rp = np.concatenate([rp, np.repeat(rp[-1:], n_hold, 0)])
        rq = np.concatenate([rq, np.repeat(rq[-1:], n_hold, 0)])
    return q, rp, rq, float(err)


def _rel(p: np.ndarray, yaw: float, rp0: np.ndarray, y0: float) -> tuple[float, float, float]:
    d = p[:2] - rp0[:2]
    c, s = math.cos(-y0), math.sin(-y0)
    dyaw = (yaw - y0 + math.pi) % (2 * math.pi) - math.pi
    return (c * d[0] - s * d[1], s * d[0] + c * d[1], math.degrees(dyaw))


def trim_walk(m: CanonicalMotion, want: tuple[float, float, float, float], cfg: WalkTrimCfg, default_q: Any,
              slow_down_factor: float = 2.0) -> TrimResult:  # fmt: skip
    """Cut ``m`` at the double-support frame whose standing end best matches ``want`` (module docstring).

    ``want``: ``(dx_m, dy_m, dyaw_deg, pelvis_drop_m)`` as :func:`~.request.expected_displacement`.
    ``slow_down_factor``: the export's, so ``blend_s`` / ``hold_s`` are seconds on the robot.

    Example: see the module docstring; and a clip that never has both feet down is not trimmed:
        >>> m = demo_walk(); m.root_pos[:, 2] += 0.2
        >>> trim_walk(m, (0.2, 0.0, 0.0, 0.0), WalkTrimCfg(), m.q[0]).reason
        'no double-support frame'
    """
    from agentic_humanoids.taskloop.motion.generator import clip_displacement

    qd = np.asarray(default_q, float)
    q, rp, rq = (np.asarray(x, np.float64) for x in (m.q, m.root_pos, m.root_quat))
    n = len(q)
    before = clip_displacement(q, rp, rq)
    res = TrimResult(False, None, n_original=n, before=before)
    sp = np.linalg.norm(np.diff(rp[:, :2], axis=0), axis=1) * m.fps
    s0 = 0  # leading frames that jump (API-1 walk clips: frame 0 -> 1 moves the pelvis ~5 cm, ~1 m/s) are dropped
    while s0 < min(cfg.max_start_drop, n - 2) and sp[s0] > cfg.start_jump_m_s:
        s0 += 1
    q, rp, rq = q[s0:], rp[s0:], rq[s0:]
    res.dropped_start = s0
    ds = double_support(q, rp, rq, m.fps, cfg)
    ds[0] = False  # cutting at the first frame is no motion
    if not ds.any():
        res.reason = "no double-support frame"
        return res
    ref = _standing_ref(qd)
    pos, rot = fk_bodies(q, rp, rq)
    y0 = _yaw_of(quat_to_mat(rq[0]))
    want_xy = math.hypot(want[0], want[1])
    cands = []
    for k in np.where(ds)[0]:
        p, R, shape = _end_pose(pos[k, list(_FEET)], rot[k, list(_FEET)], ref)
        if abs(shape["stagger_m"]) > cfg.max_stagger_m or not (cfg.min_width_m <= shape["width_m"] <= cfg.max_width_m):
            continue
        got = _rel(p, shape["yaw"], rp[0], y0)
        e_xy = math.hypot(got[0] - want[0], got[1] - want[1])
        e_yaw = abs(got[2] - want[2])
        cands.append((e_xy + cfg.yaw_weight_m_per_deg * e_yaw, int(k), p, R, got, shape))
    if not cands:
        res.reason = (f"no double-support stance within the stance limits (stagger <= {cfg.max_stagger_m} m, width "
                      f"{cfg.min_width_m}-{cfg.max_width_m} m)")  # fmt: skip
        return res
    cands.sort(key=lambda c: c[0])
    res.candidates = [{"frame": c[1] + s0, "end": [round(x, 3) for x in c[4]], "stagger_m": round(c[5]["stagger_m"], 3),
                       "width_m": round(c[5]["width_m"], 3)} for c in cands[: cfg.max_candidates]]  # fmt: skip
    sdf = max(float(slow_down_factor), 1.0)
    nb = max(2, int(round(cfg.blend_s / sdf * m.fps)))
    nh = int(round(cfg.hold_s / sdf * m.fps))
    why = []
    for _score, k, p, R, pred, _shape in cands[: cfg.max_candidates]:
        v = (rp[k] - rp[k - 1]) * m.fps if k > 0 else np.zeros(3)
        tq, trp, trq, err = stand_tail(q[k], rp[k], rq[k], v, p, R, qd, nb, nh, m.fps, ref, cfg.ik_iters)
        qq, rr, qr = np.concatenate([q[: k + 1], tq]), np.concatenate([rp[: k + 1], trp]), np.concatenate([rq[: k + 1], trq])
        after = clip_displacement(qq, rr, qr)
        e_xy = math.hypot(after[0] - want[0], after[1] - want[1])
        e_yaw = abs(after[2] - want[2])
        prog_ok = want_xy < 1e-6 or math.hypot(after[0], after[1]) >= cfg.min_progress_frac * want_xy
        if err > cfg.leg_ik_tol_m or e_xy > cfg.match_tol_m or e_yaw > cfg.match_tol_deg or not prog_ok:
            why.append(f"frame {k + s0}: ends ({after[0]:+.2f}, {after[1]:+.2f}) m {after[2]:+.0f} deg, feet {err * 100:.1f} cm")
            continue
        prov = {**m.provenance, "walk_trim": {"cut_frame": k + s0, "n_original": n, "dropped_start": s0, "blend_frames": nb,
                                              "hold_frames": nh}}  # fmt: skip
        res.motion = CanonicalMotion(q=qq, root_pos=rr, root_quat=qr, fps=m.fps, target=dict(m.target), provenance=prov,
                                     end_effector=m.end_effector, frame_id=m.frame_id)  # fmt: skip
        res.ok, res.cut_frame, res.n_kept, res.n_total, res.after, res.foot_error_m = True, k + s0, k + 1, len(qq), after, err
        res.reason = (f"cut at frame {k + s0} of {n} (double support), {nb} blend + {nh} hold frames"
                      + (f", first {s0} frame(s) dropped (start jump)" if s0 else ""))  # fmt: skip
        return res
    res.reason = (f"no double-support cut within {cfg.match_tol_m} m / {cfg.match_tol_deg} deg of the request: "
                  + "; ".join(why[:3]))  # fmt: skip
    return res


def demo_walk(step_m: float = 0.15, n_steps: int = 6, fps: float = 20.0, sh: int = 9) -> CanonicalMotion:
    """A synthetic, statically balanced straight walk for tests: stand 5 frames, then steps of ``step_m`` (first a
    half step), each: ``sh`` frames shifting the CoM over the stance foot (double support), 8 frames of swing (foot
    lifted 5 cm), ``sh`` frames shifting it back between the feet (double support); legs solved for the feet, pelvis
    moved until the CoM (with the Inspire hand mass) follows that path.

    Example:
        >>> m = demo_walk(); m.num_frames, m.fps
        (161, 20.0)
    """
    from agentic_humanoids.real.config import PlantCfg, load_real_config
    from agentic_humanoids.real.planted import solve_legs

    rc = load_real_config()
    wb = rc.safety.whole_body
    qd = np.asarray(rc.export.controller_default_q_mj, float)
    ref = _standing_ref(qd)
    rq0 = np.array([1.0, 0.0, 0.0, 0.0])
    pos, rot = fk_bodies(qd[None], np.array([[0.0, 0.0, ref["pelvis_z"]]]), rq0[None])
    feet0, frot = pos[0, list(_FEET)], rot[0, list(_FEET)]
    fx = [0.0, 0.0]  # left, right x
    feet, pel = [feet0.copy()] * 5, [np.zeros(2)] * 5  # pelvis xy relative to the ankle midpoint + standing offset
    swing = 1
    for i in range(n_steps):
        d = step_m if i == 0 else 2 * step_m
        st = 1 - swing
        over = np.array([fx[st], feet0[st, 1]])
        start = fx[swing]
        for j in range(2 * sh + 8):
            f = feet0.copy()
            f[:, 0] += fx
            mid = np.array([f[:, 0].mean(), 0.0])
            if j < sh:  # weight shift onto the stance foot
                w = _min_jerk((j + 1) / sh)
                pel.append(mid + w * (over - mid))
            elif j < sh + 8:  # swing
                s = (j - sh + 1) / 8
                f[swing, 0] = start + d * _min_jerk(s)
                f[swing, 2] += 0.05 * math.sin(math.pi * s)
                pel.append(over.copy())
            else:  # weight back between the feet
                f[swing, 0] = start + d
                mid = np.array([f[:, 0].mean(), 0.0])
                w = _min_jerk((j - sh - 7) / sh)
                pel.append(over + w * (mid - over))
            feet.append(f)
        fx[swing] = start + d
        swing = st
    from agentic_humanoids.real.balance import com_positions

    feet_a = np.array(feet)
    sole = foot_sole_points(qd[None], np.array([[0.0, 0.0, ref["pelvis_z"]]]), rq0[None])["left"][0].mean(axis=0)
    com_des = np.array(pel) + [sole[0] - feet0[0, 0], 0.0]  # CoM over the sole centre(s), not the ankle(s)
    rp = np.concatenate([np.array(pel) + ref["offset_xy"], np.full((len(pel), 1), ref["pelvis_z"] - 0.02)], axis=1)
    rq = np.tile(rq0, (len(rp), 1))
    pc = PlantCfg()
    for _ in range(3):  # move the pelvis until the CoM is where it should be (legs re-solved for the feet)
        q = np.array([solve_legs(qd[None].copy(), rp[t : t + 1], rq[t : t + 1], feet_a[t], frot, pc)[0][0] for t in range(len(rp))])
        rp[:, :2] += com_des - com_positions(q, rp, rq, wb.wrist_extra_mass_kg, wb.wrist_extra_offset_m)[:, :2]
    q = np.array([solve_legs(qd[None].copy(), rp[t : t + 1], rq[t : t + 1], feet_a[t], frot, pc)[0][0] for t in range(len(rp))])
    return CanonicalMotion(q=q, root_pos=rp, root_quat=rq, fps=fps, provenance={"source": "demo_walk"})
