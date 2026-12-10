"""Executed pick / place references built from a generated pick clip (engineering block, like the press stroke).

:func:`build_pick_reference` keeps the API-1 clip (DreamControl pick generation, step 1) up to its contact frame ``c`` and
blends the arm of its reach (``reach`` phase, >= ``min_ramp_frames``) toward the IK pose at the ``hi`` waypoint
(``side_back`` orientation, :mod:`.grasp`). After ``c`` it appends, with the body frozen at frame ``c`` (stand pick:
standing; ground pick: crouched): settle hold (servo window) -> vertical descent to ``pre`` -> straight stroke along the
approach to ``grasp`` -> dwell -> straight lift -> hold. Every block frame is a warm-started arm IK solution (position +
finger direction + palm normal). The clip's own retract (generated lift, 4-8 cm for side grasps in step 1) is replaced.
``provenance["grasp_window"] = {open_frame, release_frame}`` tells the runtime when the attachment window opens (contact
frame = stroke end; ``reference.window_open``) - it then stays open (held) until a place releases. :func:`resolve_block` re-solves the block from a settle frame
for shifted waypoints (pick servo); :func:`place_reference` is the 083 carry-and-release.

Example (pure numpy; a synthetic standing clip):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.grasp import GraspPlan
    >>> from agentic_humanoids.schemas import CanonicalMotion, Phase
    >>> cfg = load_pick_config()
    >>> m = CanonicalMotion.standing(60).copy(contact_frame=40, phases=[Phase("hold", 0, 10), Phase("reach", 10, 40),
    ...                                        Phase("contact", 40, 50), Phase("retract", 50, 60)], end_effector="right_rubber_hand")
    >>> m.q[:, 25] = 0.8; m.root_pos[:, 2] = 0.78
    >>> g = GraspPlan("right", "mug", np.array([0.35, -0.15, 0.91]), np.array([0.35, -0.09, 0.93]), np.array([0.23, -0.09, 0.93]),
    ...               np.array([0.23, -0.09, 1.01]), np.array([0.35, -0.09, 1.08]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.86, 0.02)
    >>> out, info = build_pick_reference(m, g, cfg)
    >>> info["ik_err_max_mm"] < 1.0, out.contact_frame == info["contact_frame"], out.provenance["grasp_window"]["open_frame"] == info["contact_frame"]
    (True, True, True)
    >>> [p.name for p in out.phases]
    ['hold', 'reach', 'approach', 'contact', 'retract']
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.common.errors import AHError, make_error
from agentic_humanoids.frames import Pose
from agentic_humanoids.orchestrator.pick.grasp import GraspPlan, palm_offset, solve_hand_pose, to_pelvis_dir
from agentic_humanoids.schemas import CanonicalMotion, Phase

__all__ = ["build_pick_reference", "resolve_block", "place_reference", "plan_error", "ARM_SLICE", "min_jerk", "palm_pelvis",
           "transit_failure"]

ARM_SLICE = {"right": slice(22, 29), "left": slice(15, 22)}
_WP = ("hi", "pre", "grasp", "lift")


def plan_error(reason: str, msg: str, **detail: Any) -> AHError:
    """``AHError(TARGET_UNREACHABLE)`` with ``detail.reason`` (plan-stage failure of a pick / place).

    Example:
        >>> plan_error("ik_waypoint", "no IK").info.detail["reason"]
        'ik_waypoint'
    """
    return AHError(make_error("TARGET_UNREACHABLE", msg, stage="plan", detail={"reason": reason, **detail}))


def min_jerk(n: int) -> np.ndarray:
    """``n`` samples of ``10u^3 - 15u^4 + 6u^5`` on [0, 1].

    Example:
        >>> min_jerk(3).tolist()
        [0.0, 0.5, 1.0]
    """
    u = np.linspace(0.0, 1.0, max(int(n), 2))
    return 10 * u**3 - 15 * u**4 + 6 * u**5


def _cos_path(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n + 1)[1:])


def palm_pelvis(side: str, q) -> np.ndarray:
    """Palm point(s) in the pelvis frame for joint vector(s) ``q``.

    Example:
        >>> palm_pelvis("right", np.zeros(29)).shape
        (3,)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    q = np.asarray(q, dtype=np.float64)
    p = ArmChain(side, tuple(palm_offset(side))).tip_pos(q.reshape(-1, 29))
    return p[0] if q.ndim == 1 else p


def _solve_end(side: str, q_from: np.ndarray, p: np.ndarray, R: np.ndarray | None, ik: Any, w: tuple[float, float],
               q_nom: np.ndarray | None = None) -> tuple[np.ndarray, dict]:  # fmt: skip
    """Waypoint pose: warm start from ``q_from`` (keeps the arm branch), restarts only when that misses; posture term
    toward ``q_nom`` (``ik.w_posture``)."""
    return solve_hand_pose(side, q_from, p, R, w_finger=w[0], w_palm=w[1], iters=ik.iters, restarts=ik.restarts,
                           margin=ik.joint_margin_rad, max_err_m=ik.max_err_m, q_nom=q_nom, w_reg=ik.w_posture,
                           stop_rel=getattr(ik, "stop_rel", 0.0))  # fmt: skip


def _ik_path(side: str, q0: np.ndarray, p0: np.ndarray, p1: np.ndarray, n: int, Rt: np.ndarray | None, ik: Any,
             w: tuple[float, float], R0: np.ndarray | None = None, rot_frac: float = 1.0,
             q_nom: np.ndarray | None = None) -> tuple[list[np.ndarray], float]:  # fmt: skip
    """Straight palm path ``p0 -> p1`` (pelvis frame, cosine timing) with the hand rotation slerped ``R0 -> Rt`` (or held
    at ``Rt``). The end pose is solved first (multi-start); every frame is then solved warm-started from the joint-space
    interpolation between the two end poses, so the arm stays on one branch; the rotation completes at ``rot_frac`` of
    the path. Returns ``(frames, max position error)``."""
    from agentic_humanoids.frames import mat_to_quat, quat_to_mat

    R_end = Rt
    q1, inf1 = _solve_end(side, q0, p1, R_end, ik, w, q_nom)
    qa = None if R0 is None or Rt is None else (mat_to_quat(R0), mat_to_quat(Rt))
    out, err = [], 0.0
    for s in _cos_path(n):
        R = Rt if qa is None else quat_to_mat(quat_slerp(qa[0], qa[1], min(1.0, s / max(rot_frac, 1e-3))))
        q_init = q0 + s * (q1 - q0)
        sr = getattr(ik, "stop_rel", 0.0)
        q, info = solve_hand_pose(side, q_init, p0 + s * (p1 - p0), R, w_finger=w[0], w_palm=w[1], iters=getattr(ik, "path_iters", 60),
                                  margin=ik.joint_margin_rad, stop_rel=sr)  # fmt: skip
        if info["pos_err_m"] > ik.max_err_m and out:  # warm start from the previous frame instead of the joint interpolation
            q2, i2 = solve_hand_pose(side, out[-1], p0 + s * (p1 - p0), R, w_finger=w[0], w_palm=w[1], iters=150, margin=ik.joint_margin_rad,
                                     stop_rel=sr)  # fmt: skip
            if i2["pos_err_m"] < info["pos_err_m"]:
                q, info = q2, i2
        out.append(q.copy())
        err = max(err, info["pos_err_m"])
    return out, max(err, inf1["pos_err_m"])


def quat_slerp(q0, q1, s: float) -> np.ndarray:
    """Spherical interpolation of two wxyz quaternions.

    Example:
        >>> quat_slerp([1, 0, 0, 0], [0, 0, 0, 1], 0.5).round(4).tolist()
        [0.7071, 0.0, 0.0, 0.7071]
    """
    a, b = np.asarray(q0, dtype=np.float64), np.asarray(q1, dtype=np.float64)
    d = float(a @ b)
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        r = a + s * (b - a)
        return r / np.linalg.norm(r)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * a + np.sin(s * th) * b) / np.sin(th)


def _transit(side: str, q0: np.ndarray, legs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], speed: float, fps: float,
             ik: Any, rot_frac: float = 1.0, q_nom: np.ndarray | None = None, hold_n: int = 0) -> tuple[list[np.ndarray], float]:  # fmt: skip
    """IK path through ``legs`` = ``[(p0, p1, R0, R1)]`` (pelvis frame): straight palm path, hand rotation slerped R0 -> R1
    per leg (see :func:`_ik_path`); ``hold_n`` frames of the first leg's end pose are inserted after it."""
    w = (ik.w_finger, ik.w_palm)
    out, q, err = [], q0.copy(), 0.0
    for i, (p0, p1, R0, R1) in enumerate(legs):
        rows, e = _ik_path(side, q, p0, p1, _n(float(np.linalg.norm(p1 - p0)), speed, fps), R1, ik, w, R0=R0,
                           rot_frac=rot_frac if i == 0 else 1.0, q_nom=q_nom)  # fmt: skip
        out += rows
        if i == 0 and hold_n > 0:
            out += [rows[-1].copy() for _ in range(int(hold_n))]
        q = rows[-1]
        err = max(err, e)
    return out, err


def keepout_violations(frames_q: np.ndarray, root_pos, root_quat, side: str, keepout: dict, decimate: int = 25) -> int:
    """Frames whose hand enters the keep-out box (see :func:`cut_frame`).

    Example:
        >>> ko = {"edge_w": [0.55, 0, 0], "approach": [1, 0, 0], "top_z": 0.86, "margin_x": 0.02, "margin_z": 0.03}
        >>> keepout_violations(np.zeros((3, 29)), np.zeros((3, 3)) + [0, 0, 0.78], np.tile([1.0, 0, 0, 0], (3, 1)), "right", ko)
        0
    """
    from agentic_humanoids.orchestrator.pick.grasp import hand_points

    pts = hand_points(frames_q, root_pos, root_quat, side, decimate)
    a = np.asarray(keepout["approach"], dtype=np.float64)
    a = a / np.linalg.norm(a)
    along = (pts - np.asarray(keepout["edge_w"], dtype=np.float64)) @ a
    bad = ((along > -float(keepout["margin_x"])) & (pts[..., 2] < float(keepout["top_z"]) + float(keepout["margin_z"]))).any(axis=1)
    return int(bad.sum())


def _plan_transit(side: str, q_k: np.ndarray, p_k: np.ndarray, R_k: np.ndarray, pel_k: Pose, plan: GraspPlan, keepout: dict,
                  cfg: Any, fps: float, q_nom: np.ndarray | None = None) -> tuple[list[np.ndarray] | None, float, dict[str, Any]]:  # fmt: skip
    """Search transit variants from the cut pose (first that has IK <= tolerance and no keep-out frame wins):
    ``level_first`` (``reference.transit_level_first``, tried first) = rise to the reach-end height beside ``hi`` (``hi``
    moved back along the approach to the cut pose) while levelling the fingers (done at ``transit_level_rot_frac`` of the
    rise), hold ``transit_level_hold_s``, then straight along the approach to ``hi`` in the final orientation;
    ``rise_first`` = vertical rise holding the cut orientation to the reach-end height, then over the table to ``hi``
    while levelling the fingers; ``pitched_<deg>`` (``grasp.transit_pitches_deg``, + = fingers up, - = down) = to the
    transit point in front of the edge for that pitch (palm ``finger_len cos(pitch) + margin`` before it), then to ``hi``.
    Returns ``(frames | None, ik error, info)``."""
    to_k = lambda w: pel_k.inverse().apply(np.asarray(w, dtype=np.float64))  # noqa: E731
    Rt = np.stack([to_pelvis_dir(pel_k, col) for col in plan.rot_target_w().T], axis=1)
    hi = to_k(plan.hi_w)
    variants = []
    up = p_k.copy()
    up[2] = hi[2]
    if cfg.reference.transit_level_first:
        # level_first (M5 fix of the v4 L2 s2 knock): rise to the reach-end height AND to the side of hi while levelling
        # the fingers, hold, then advance straight along the approach to hi with the hand already in its final
        # orientation. With rise_first the fingers swing from hanging down to level while the hand moves toward the
        # object, and SONIC's lag on that rotation brought the fingertips onto the cube (measured, t_sort_fix_v4 L2 s2).
        a_k = to_pelvis_dir(pel_k, plan.approach_w)
        a_k = a_k / max(float(np.linalg.norm(a_k)), 1e-9)
        up_l = hi - float((hi - p_k) @ a_k) * a_k
        variants.append(("level_first", [(p_k, up_l, R_k, Rt), (up_l, hi, Rt, Rt)]))
    variants.append(("rise_first", [(p_k, up, R_k, R_k), (up, hi, R_k, Rt)]))
    for deg in cfg.grasp.transit_pitches_deg:
        tw = np.asarray(plan.extra["transit_w"], dtype=np.float64)
        pt = float(np.radians(deg))
        # transit point for this pitch: palm finger_len*cos(pitch) + margin in front of the edge
        e = np.asarray(keepout["edge_w"], dtype=np.float64)
        a = plan.approach_w
        over = float((plan.hi_w - e) @ a) + cfg.grasp.finger_len_m * np.cos(pt) + cfg.grasp.transit_margin_m
        tw = plan.hi_w - max(0.0, over) * a
        Rr = np.stack([to_pelvis_dir(pel_k, col) for col in plan.rot_target_w(pitch=pt).T], axis=1)
        variants.append((f"pitched_{deg:.0f}", [(p_k, to_k(tw), R_k, Rr), (to_k(tw), hi, Rr, Rt)]))
    best: tuple[float, int, str, list | None] = (np.inf, 10**9, "", None)
    tried, errs = [], []
    rp, rq = np.asarray(pel_k.pos), np.asarray(pel_k.quat)
    arm = ARM_SLICE[side]
    rc = cfg.reference
    for name, legs in variants:
        lvl = name == "level_first"
        rows, err = _transit(side, q_k, legs, rc.transit_speed_mps, fps, cfg.grasp.ik, rc.transit_level_rot_frac if lvl else rc.transit_rot_frac,
                             q_nom=q_nom, hold_n=int(round(rc.transit_level_hold_s * fps)) if lvl else 0)  # fmt: skip
        Q = np.repeat(q_k[None], len(rows), 0)
        Q[:, arm] = np.asarray(rows)[:, arm]
        viol = keepout_violations(Q, np.repeat(rp[None], len(Q), 0), np.repeat(rq[None], len(Q), 0), side, keepout | {"margin_x": 0.0},
                                  cfg.clearance.decimate)  # fmt: skip
        tried.append({"variant": name, "ik_err_mm": round(1000 * err, 1), "keepout_frames": viol})
        errs.append(float(err))
        if err <= cfg.grasp.ik.max_err_m and viol == 0:
            return rows, err, {"variant": name, "tried": tried}
        if (viol, err) < (best[1], best[0]) and err <= cfg.reference.transit_max_err_m:
            best = (err, viol, name, rows)
    if best[3] is not None and best[1] == 0:  # collision-free but approximate: the block start is blended in afterwards
        return best[3], best[0], {"variant": best[2], "tried": tried, "violations": 0}
    if best[3] is not None and not cfg.clearance.gate:  # report-only: take the least-violating IK-feasible variant
        return best[3], best[0], {"variant": best[2], "tried": tried, "violations": best[1]}
    info = transit_failure(tried, cfg.reference.transit_max_err_m, cfg.clearance.gate, errs_m=errs)
    return None, info["closest_ik_err_mm"] / 1000.0, info


def transit_failure(tried: list[dict[str, Any]], transit_max_err_m: float, gate: bool = True,
                    errs_m: list[float] | None = None) -> dict[str, Any]:
    """Error detail of a failed transit search, ranked exactly as :func:`_plan_transit` ranks its fallback: the variants
    with IK error <= ``transit_max_err_m`` (``errs_m``, the unrounded errors in metres; default ``ik_err_mm`` / 1000),
    then the fewest keep-out frames, then the smallest IK error (first in search order on a tie). If no variant meets
    the IK limit, the variant with the smallest IK error is named and ``closest_met_ik_limit`` is False (the message
    says no variant met it). The named variant's OWN IK error and keep-out frames are reported (the earlier message
    combined the smallest IK error of one variant with the fewest keep-out frames of another); ``tried`` and
    ``violations`` (= the named variant's keep-out frames) are kept.

    Example:
        >>> t = [{"variant": "level_first", "ik_err_mm": 4.2, "keepout_frames": 6}, {"variant": "rise_first", "ik_err_mm": 31.0, "keepout_frames": 0},
        ...      {"variant": "pitched_-40", "ik_err_mm": 12.5, "keepout_frames": 2}]
        >>> d = transit_failure(t, 0.025)
        >>> d["closest_variant"], d["closest_ik_err_mm"], d["closest_keepout_frames"], d["closest_met_ik_limit"], d["violations"]
        ('pitched_-40', 12.5, 2, True, 2)
        >>> print(d["message"])
        no transit over the table edge: closest variant pitched_-40 (fewest keep-out frames within the IK limit), IK 12.5 mm, 2 keep-out frames (accepted: IK <= 25.0 mm and 0 keep-out frames; 3 variants tried)
        >>> print(transit_failure(t, 0.003)["message"])
        no transit over the table edge: no variant met IK <= 3.0 mm; smallest IK error level_first, IK 4.2 mm, 6 keep-out frames (accepted: IK <= 3.0 mm and 0 keep-out frames; 3 variants tried)
    """
    errs = [t["ik_err_mm"] / 1000.0 for t in tried] if errs_m is None else [float(e) for e in errs_m]
    ok = [i for i, e in enumerate(errs) if e <= transit_max_err_m]
    if ok:
        i = min(ok, key=lambda k: (tried[k]["keepout_frames"], errs[k]))
        what = f"closest variant {tried[i]['variant']} (fewest keep-out frames within the IK limit)"
    else:
        i = min(range(len(tried)), key=lambda k: errs[k])
        what = f"no variant met IK <= {1000 * transit_max_err_m:.1f} mm; smallest IK error {tried[i]['variant']}"
    c = tried[i]
    need = f"IK <= {1000 * transit_max_err_m:.1f} mm" + (" and 0 keep-out frames" if gate else "")
    msg = (f"no transit over the table edge: {what}, IK {c['ik_err_mm']:.1f} mm, {c['keepout_frames']} keep-out frames "
           f"(accepted: {need}; {len(tried)} variants tried)")
    return {"tried": tried, "violations": c["keepout_frames"], "closest_variant": c["variant"], "closest_ik_err_mm": c["ik_err_mm"],
            "closest_keepout_frames": c["keepout_frames"], "closest_met_ik_limit": bool(ok),
            "transit_max_err_mm": round(1000 * transit_max_err_m, 1), "n_variants": len(tried), "message": msg}  # fmt: skip


def cut_frame(m: CanonicalMotion, side: str, keepout: dict, start: int, end: int, decimate: int = 25) -> int:
    """Last frame in ``[start, end]`` before any hand vertex enters the keep-out box (``edge_w`` point + ``approach``
    direction: beyond ``edge - margin_x`` along it, below ``top_z + margin_z``); ``start`` if the first one already does.

    Example:
        >>> ko = {"edge_w": [0.55, 0, 0], "approach": [1, 0, 0], "top_z": 0.86, "margin_x": 0.02, "margin_z": 0.03}
        >>> cut_frame(CanonicalMotion.standing(10), "right", ko, 0, 9)
        9
    """
    from agentic_humanoids.orchestrator.pick.grasp import hand_points

    fr = np.arange(int(start), int(end) + 1)
    pts = hand_points(np.asarray(m.q)[fr], np.asarray(m.root_pos)[fr], np.asarray(m.root_quat)[fr], side, decimate)
    a = np.asarray(keepout["approach"], dtype=np.float64)
    a = a / np.linalg.norm(a)
    along = (pts - np.asarray(keepout["edge_w"], dtype=np.float64)) @ a
    bad = ((along > -float(keepout["margin_x"])) & (pts[..., 2] < float(keepout["top_z"]) + float(keepout["margin_z"]))).any(axis=1)
    if not bad.any():
        return int(fr[-1])
    i = int(np.argmax(bad))
    return int(fr[max(0, i - 1)])


def _n(dist: float, speed: float, fps: float) -> int:
    return max(2, int(np.ceil(dist / max(speed, 1e-3) * fps)))


def _solve_block(side: str, q_start: np.ndarray, wps: dict[str, np.ndarray], Rt: np.ndarray, cfg: Any, fps: float,
                 counts: dict[str, int] | None = None, q_nom: np.ndarray | None = None,
                 max_err_m: float | None = None, lift: bool = True, restarts: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:  # fmt: skip
    """Block frames (settle, descent, stroke, dwell[, lift, hold]) for pelvis-frame waypoints; ``counts`` pins the lengths
    (``lift=False`` / ``counts["lift"] == 0``: the block ends after the dwell, the clip's own retract follows)."""
    rc, ik = cfg.reference, cfg.grasp.ik
    w = (ik.w_finger, ik.w_palm)
    tol = ik.max_err_m if max_err_m is None else max_err_m
    q_hi, inf = solve_hand_pose(side, q_start, wps["hi"], Rt, w_finger=w[0], w_palm=w[1], iters=ik.iters,
                                restarts=ik.restarts if restarts is None else restarts,
                                margin=ik.joint_margin_rad, max_err_m=ik.max_err_m, q_nom=q_nom, w_reg=ik.w_posture,
                                stop_rel=getattr(ik, "stop_rel", 0.0))  # fmt: skip
    if inf["pos_err_m"] > tol or inf["finger_err_rad"] + inf["palm_err_rad"] > ik.max_orient_err_rad:
        raise plan_error("ik_waypoint", f"no hand pose at the reach-end waypoint (err {1000 * inf['pos_err_m']:.1f} mm, "
                         f"orientation {inf['finger_err_rad'] + inf['palm_err_rad']:.2f} rad)", waypoint="hi", ik=inf)  # fmt: skip
    c = counts or {
        "settle": max(1, int(round(rc.settle_s * fps))),
        "descent": _n(float(np.linalg.norm(wps["pre"] - wps["hi"])), rc.descend_speed_mps, fps),
        "stroke": _n(float(np.linalg.norm(wps["grasp"] - wps["pre"])), rc.stroke_speed_mps, fps),
        "dwell": max(1, int(round(rc.dwell_s * fps))),
        "lift": _n(float(np.linalg.norm(wps["lift"] - wps["grasp"])), rc.lift_speed_mps, fps) if lift else 0,
        "hold": max(1, int(round(rc.end_hold_s * fps))) if lift else 0,
    }
    desc, e1 = _ik_path(side, q_hi, wps["hi"], wps["pre"], c["descent"], Rt, ik, w, q_nom=q_nom)
    strk, e2 = _ik_path(side, desc[-1], wps["pre"], wps["grasp"], c["stroke"], Rt, ik, w, q_nom=q_nom)
    if c["lift"] > 0:
        lift_rows, e3 = _ik_path(side, strk[-1], wps["grasp"], wps["lift"], c["lift"], Rt, ik, w, q_nom=q_nom)
        tail = lift_rows + [lift_rows[-1]] * c["hold"]
    else:
        tail, e3 = [], 0.0
    rows = [q_hi] * c["settle"] + desc + strk + [strk[-1]] * c["dwell"] + tail
    err = max(inf["pos_err_m"], e1, e2, e3)
    e_grasp = float(np.linalg.norm(palm_pelvis(side, strk[-1]) - wps["grasp"]))
    path_tol = max(tol, ik.path_max_err_m)  # path frames may deviate a little; the grasp pose itself must be exact
    if e_grasp > tol or err > path_tol:
        raise plan_error("ik_path", f"block IK residual {1000 * err:.1f} mm (grasp {1000 * e_grasp:.1f} mm; limits "
                         f"{1000 * path_tol:.0f} / {1000 * tol:.0f} mm)", ik_err_m=err, grasp_err_m=e_grasp)  # fmt: skip
    return np.asarray(rows), {"counts": c, "ik_err_m": err, "ik_grasp_err_m": e_grasp, "ik_hi": inf}


def build_pick_reference(m: CanonicalMotion, plan: GraspPlan, cfg: Any, keepout: dict | None = None,
                         ) -> tuple[CanonicalMotion, dict[str, Any]]:  # fmt: skip
    """Generated clip -> executed pick reference (see module docstring). Raises ``plan_error`` on IK failure.

    The waypoints are taken in the clip's pelvis frame at its contact frame (the clip is placed in the world at the
    measured stance by API-1; the tracker re-anchors it on the robot). Two reach modes:

    * blend (no ``keepout`` or no ``plan.extra["transit_w"]``; ground profile): the clip's reach (>= ``min_ramp_frames``)
      is blended in joint space toward the reach-end pose and ends at the clip's contact frame;
    * cut + transit (table profile): the clip is kept up to :func:`cut_frame` (hand still out of the keep-out box), then
      an IK transit pitches the fingers (rotation done at ``transit_rot_frac`` of the rise), rises in front of the table edge to
      ``transit_w`` and moves over the table to the reach end while levelling the fingers. The body (root, legs, other
      arm) is frozen from the last kept frame.

    Example:
        >>> build_pick_reference.__name__
        'build_pick_reference'
    """
    if m.contact_frame is None:
        raise plan_error("no_contact_frame", "pick clip has no contact frame")
    side, arm, fps = plan.side, ARM_SLICE[plan.side], float(m.fps)
    c = int(m.contact_frame)
    pel = Pose(np.asarray(m.root_pos[c], dtype=np.float64), np.asarray(m.root_quat[c], dtype=np.float64))
    Rt = np.stack([to_pelvis_dir(pel, col) for col in plan.rot_target_w().T], axis=1)
    wps = {k: pel.inverse().apply(getattr(plan, f"{k}_w")) for k in _WP}
    q_c = np.asarray(m.q[c], dtype=np.float64)
    q_nom = q_c  # the generated grasp posture: every IK solution is pulled toward it (ik.w_posture)
    clip_retract = plan.extra.get("after_dwell") == "clip_retract"
    tol = plan.extra.get("ik_tol_m")
    tw = plan.extra.get("transit_w")
    cut_mode = keepout is not None and tw is not None
    if cut_mode and getattr(cfg.reference, "skip_precheck_block", False):
        block = binfo = q_hi = None  # cut + transit: the block is solved after the transit (the pre-check result is discarded)
    else:
        block, binfo = _solve_block(side, q_c, wps, Rt, cfg, fps, q_nom=q_nom, lift=not clip_retract, max_err_m=tol)
        q_hi = block[0]
    reach = next((p for p in m.phases if p.name == "reach"), None)
    r0 = int(reach.start) if reach is not None else max(0, c - cfg.reference.min_ramp_frames)
    r0 = max(0, min(r0, c - cfg.reference.min_ramp_frames))
    mode, r_cut, n_tr, e_tr, tinfo = "blend", None, 0, 0.0, None
    if cut_mode:
        from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

        mode = "cut_transit"
        r_cut = cut_frame(m, side, keepout | {"margin_x": cfg.reference.cut_margin_x_m}, r0, c)
        q_k = np.asarray(m.q[r_cut], dtype=np.float64)
        pel_k = Pose(np.asarray(m.root_pos[r_cut], dtype=np.float64), np.asarray(m.root_quat[r_cut], dtype=np.float64))
        p_k, R_k = ArmChain(side, tuple(palm_offset(side))).tip_pos_rot(q_k[None])
        to_k = lambda w: pel_k.inverse().apply(np.asarray(w, dtype=np.float64))  # noqa: E731
        Rt_k = np.stack([to_pelvis_dir(pel_k, col) for col in plan.rot_target_w().T], axis=1)
        rows, e_tr, tinfo = _plan_transit(side, q_k, p_k[0], R_k[0], pel_k, plan, keepout, cfg, fps, q_nom=q_nom)
        if rows is None:
            raise plan_error("ik_transit", tinfo["message"], **{k: v for k, v in tinfo.items() if k != "message"})
        n_tr = len(rows)
        tr = np.repeat(q_k[None], n_tr, 0)
        tr[:, arm] = np.asarray(rows)[:, arm]
        wps = {kk: to_k(getattr(plan, f"{kk}_w")) for kk in _WP}  # the block runs with the body frozen at the cut frame
        Rt = Rt_k
        block, binfo = _solve_block(side, tr[-1], wps, Rt, cfg, fps, q_nom=q_nom, lift=not clip_retract, max_err_m=tol)  # transit branch
        nb = max(2, int(round(cfg.reference.transit_blend_s * fps)))  # joint blend: transit end -> exact reach-end pose
        bl = np.repeat(tr[-1][None], nb, 0)
        bl[:, arm] = tr[-1][arm] + min_jerk(nb + 1)[1:, None] * (block[0][arm] - tr[-1][arm])
        tr = np.vstack([tr, bl])
        n_tr = len(tr)
        q = np.vstack([np.asarray(m.q[: r_cut + 1], dtype=np.float64), tr])
        body_src = q_k
        k_src = r_cut
    else:
        q = np.asarray(m.q[: c + 1], dtype=np.float64).copy()
        wr = min_jerk(c - r0 + 1)[:, None]
        q[r0 : c + 1, arm] += wr * (q_hi[arm] - q_c[arm])[None]
        body_src, k_src = q_c, c
    c_end = len(q) - 1  # last frame before the block (reach end reached)
    n_b = len(block)
    body = np.repeat(body_src[None], n_b, 0)
    body[:, arm] = block[:, arm]
    q_all = np.vstack([q, body])
    n_pre = len(q) - (k_src + 1)
    rp = np.vstack([np.asarray(m.root_pos[: k_src + 1]), np.repeat(np.asarray(m.root_pos[k_src : k_src + 1]), n_pre + n_b, 0)])
    rq = np.vstack([np.asarray(m.root_quat[: k_src + 1]), np.repeat(np.asarray(m.root_quat[k_src : k_src + 1]), n_pre + n_b, 0)])
    n_ret = 0
    if clip_retract:  # the clip's own retract (generated stand-up lift) after the dwell; arm blended back to the clip's
        kc = int(m.contact_frame)
        nb = max(2, int(round(cfg.reference.retract_blend_s * fps)))
        bl = np.repeat(np.asarray(m.q[kc], dtype=np.float64)[None], nb, 0)
        bl[:, arm] = body[-1][arm] + min_jerk(nb + 1)[1:, None] * (np.asarray(m.q[kc], dtype=np.float64)[arm] - body[-1][arm])
        tail = np.asarray(m.q[kc + 1 :], dtype=np.float64)
        q_all = np.vstack([q_all, bl, tail])
        rp = np.vstack([rp, np.repeat(np.asarray(m.root_pos[kc : kc + 1]), nb, 0), np.asarray(m.root_pos[kc + 1 :])])
        rq = np.vstack([rq, np.repeat(np.asarray(m.root_quat[kc : kc + 1]), nb, 0), np.asarray(m.root_quat[kc + 1 :])])
        n_ret = nb + len(tail)
    k = binfo["counts"]
    c = c_end
    s0 = c + 1 + k["settle"] + k["descent"]  # first stroke frame
    contact = s0 + k["stroke"]
    lift0 = contact + k["dwell"]
    T = len(q_all)
    ph = [Phase(p.name, p.start, min(p.end, r0)) for p in m.phases if p.start < r0 and p.name not in ("reach", "contact", "retract")]
    ph = [p for p in ph if p.end > p.start]
    ph += [Phase("reach", r0, c + 1), Phase("approach", c + 1, contact), Phase("contact", contact, lift0), Phase("retract", lift0, T)]
    win_mode = plan.extra.get("window_open") or cfg.reference.window_open
    win = s0 if win_mode == "stroke_start" else contact
    info = {"side": side, "pre_grasp_frame": c, "ramp_start": r0, "stroke_start": s0, "contact_frame": contact, "lift_start": lift0,
            "frames": T, "block_frames": n_b, "counts": k, "ik_err_max_mm": round(1000 * binfo["ik_err_m"], 3),
            "waypoints_pelvis": {kk: np.round(v, 4).tolist() for kk, v in wps.items()},
            "rot_target_pelvis": np.round(Rt, 5).tolist(), "window_open_frame": win, "dc_contact_frame": int(m.contact_frame),
            "q_nom_arm": np.round(q_nom[arm], 5).tolist(), "reach_mode": mode, "cut_frame": r_cut,
            "after_dwell": "clip_retract" if clip_retract else "ik_lift", "clip_retract_frames": n_ret, "transit_frames": n_tr, "transit_ik_err_mm": round(1000 * e_tr, 3),
            "window_mode": win_mode,
            "transit": tinfo}  # fmt: skip
    prov = dict(m.provenance)
    prov["pick_block"] = info
    prov["grasp_window"] = {"open_frame": int(win), "release_frame": None}
    out = m.copy(q=q_all.astype(np.float32), root_pos=rp.astype(np.float32), root_quat=rq.astype(np.float32), contact_frame=contact,
                 phases=ph, provenance=prov)  # fmt: skip
    return out, info


def resolve_block(m: CanonicalMotion, f: int, offset_pelvis, cfg: Any) -> CanonicalMotion:
    """Re-solve the pick block from frame ``f`` (inside the settle hold) with every waypoint shifted by
    ``offset_pelvis`` (pick servo). Frame count, phases and window are unchanged.

    Example:
        >>> resolve_block.__name__
        'resolve_block'
    """
    info = m.provenance["pick_block"]
    side, arm = info["side"], ARM_SLICE[info["side"]]
    c = int(info["pre_grasp_frame"])
    k = dict(info["counts"])
    settle_end = c + 1 + k["settle"]
    f = int(np.clip(f, c + 1, settle_end - 1))
    off = np.asarray(offset_pelvis, dtype=np.float64)
    wps = {kk: np.asarray(v, dtype=np.float64) + off for kk, v in info["waypoints_pelvis"].items()}
    Rt = np.asarray(info["rot_target_pelvis"], dtype=np.float64)
    k2 = dict(k)
    k2["settle"] = settle_end - f
    q_nom = np.asarray(m.q[f], dtype=np.float64).copy()
    if info.get("q_nom_arm") is not None:
        q_nom[arm] = np.asarray(info["q_nom_arm"], dtype=np.float64)
    block, _ = _solve_block(side, np.asarray(m.q[f], dtype=np.float64), wps, Rt, cfg, float(m.fps), counts=k2, q_nom=None,
                            max_err_m=max(cfg.grasp.ik.max_err_m, cfg.servo.max_ik_err_m), lift=k2.get("lift", 1) > 0,
                            restarts=0)  # warm start only: the servo must stay on the arm's current IK branch  # fmt: skip
    jump = float(np.abs(block[0][arm] - np.asarray(m.q[f], dtype=np.float64)[arm]).max())
    if jump > cfg.servo.max_joint_jump_rad:  # a branch change would swing the arm through the scene (smoke t061_v6: mug knocked 0.3 m)
        raise plan_error("servo_jump", f"servo re-solve moves an arm joint by {jump:.2f} rad", jump_rad=jump)
    q = np.asarray(m.q, dtype=np.float64).copy()
    q[f : f + len(block), arm] = block[:, arm]
    prov = dict(m.provenance)
    prov["pick_servo"] = list(prov.get("pick_servo", [])) + [{"from_frame": f, "offset_pelvis": np.round(off, 4).tolist()}]
    return m.copy(q=q.astype(np.float32), provenance=prov)


def place_reference(q_from, root_pos, root_quat, fps: float, side: str, palm_target_w, approach_w, cfg: Any,
                    max_err_m: float | None = None, stop_rel: float = 0.0, release: bool = True,
                    move_s: float | None = None, tip=None) -> tuple[CanonicalMotion, dict[str, Any]]:  # fmt: skip
    """083 place (engineering, not generated): from the held pose ``q_from`` (body fixed at ``root_pos``/``root_quat``),
    min-jerk arm move to the IK pose that puts the palm on ``palm_target_w`` (weak side_back orientation), hold,
    release (window ``release_frame``), hold for the basket detector. ``max_err_m`` (default ``grasp.ik.max_err_m``) is
    the accepted palm position residual (a relaxed value lets a caller take the reachable pose nearest the target).
    ``release=False``: no release frame (the window stays open: the caller measures, corrects and releases itself with
    ``runtime.release()``), and a short end hold; ``move_s`` overrides ``place.move_s`` (closed-loop corrections).
    ``tip`` (wrist frame, default the palm point) is the point put on ``palm_target_w``: the held object's centre
    (palm point + attach offset) places the object itself, whatever hand rotation the weak orientation terms reach.
    ``cfg.place.ik_joint_limits_deg`` narrows the arm joints to the range SONIC tracks (:func:`.place_correct.arm_limits`).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> q0 = np.zeros(29); q0[25] = 0.8
        >>> p = Pose([0, 0, 0.78]).apply(palm_pelvis("right", q0) + [0.05, -0.05, 0.05])
        >>> m, info = place_reference(q0, [0, 0, 0.78], [1, 0, 0, 0], 20.0, "right", p, [1, 0, 0], load_pick_config())
        >>> info["ik_err_mm"] < 1.0, m.provenance["grasp_window"]["release_frame"] == info["release_frame"]
        (True, True)
    """
    pc, ik = cfg.place, cfg.grasp.ik
    from agentic_humanoids.orchestrator.pick.grasp import hand_axes_world

    pel = Pose(np.asarray(root_pos, dtype=np.float64), np.asarray(root_quat, dtype=np.float64))
    Rt = np.stack([to_pelvis_dir(pel, col) for col in hand_axes_world(approach_w).T], axis=1)
    q0 = np.asarray(q_from, dtype=np.float64).reshape(29)
    tgt = pel.inverse().apply(np.asarray(palm_target_w, dtype=np.float64))
    from agentic_humanoids.orchestrator.pick.place_correct import arm_limits

    lim = arm_limits(side, pc.ik_joint_limits_deg) if pc.ik_joint_limits_deg else None
    q1, inf = solve_hand_pose(side, q0, tgt, Rt, w_finger=pc.w_finger, w_palm=pc.w_palm, iters=ik.iters, restarts=ik.restarts,
                              margin=ik.joint_margin_rad, max_err_m=ik.max_err_m, stop_rel=stop_rel, tip=tip, limits=lim)  # fmt: skip
    q1, inf2 = solve_hand_pose(side, q1, tgt, None, iters=ik.iters, margin=ik.joint_margin_rad, stop_rel=stop_rel, tip=tip,
                               limits=lim)  # exact position  # fmt: skip
    inf = inf | {"pos_err_m": inf2["pos_err_m"]}
    if inf["pos_err_m"] > (ik.max_err_m if max_err_m is None else max_err_m):
        raise plan_error("ik_place", f"no hand pose over the container (err {1000 * inf['pos_err_m']:.1f} mm)", ik=inf)
    arm = ARM_SLICE[side]
    n_mv = max(2, int(round((pc.move_s if move_s is None else move_s) * fps)))
    n_pre = max(1, int(round(pc.pre_release_hold_s * fps)))
    n_post = max(1, int(round(pc.post_release_hold_s * fps))) if release else 1
    q = np.repeat(q0[None], n_mv + n_pre + n_post, 0)
    q[:n_mv, arm] = q0[arm] + min_jerk(n_mv)[:, None] * (q1[arm] - q0[arm])
    q[n_mv:, arm] = q1[arm]
    T = len(q)
    rel = n_mv + n_pre
    m = CanonicalMotion(q=q.astype(np.float32), root_pos=np.repeat(np.asarray(root_pos, dtype=np.float32).reshape(1, 3), T, 0),
                        root_quat=np.repeat(np.asarray(root_quat, dtype=np.float32).reshape(1, 4), T, 0), fps=float(fps),
                        phases=[Phase("reach", 0, n_mv), Phase("contact", n_mv, rel), Phase("retract", rel, T)], contact_frame=rel,
                        end_effector=f"{side}_rubber_hand",
                        provenance={"source": "orchestrator.pick.place (engineering: IK carry + release, not generated)",
                                    "grasp_window": {"open_frame": None, "release_frame": int(rel) if release else None}})  # fmt: skip
    return m, {"ik_err_mm": round(1000 * inf["pos_err_m"], 3), "release_frame": int(rel) if release else None, "frames": T, "ik": inf,
               "target_pelvis": np.round(tgt, 4).tolist()}
