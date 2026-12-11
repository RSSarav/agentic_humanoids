"""Approach correction for the table pick (``approach.mode: corrective``): get the object into the standing pick's band
with bounded corrective steps instead of planning a far reach.

The earlier loop (``approach.mode: walk_loop``, :func:`~.execute._approach`) repeats forward walks toward a standoff
straight ahead until the object is inside ``reach_box``; in t061_v7 its 4th walk used a 0.5 m clip prefix for a
0.09-0.12 m need and overshot (objects ended 0.16-0.24 m ahead of the pelvis: too close for the arm, the robot stepped back
during the stroke), and lateral drift was never corrected (objects ended at |y| 0.09-0.32 m).

``approach.walk_select: calibrated`` (default): every walk is the bank prefix whose MEASURED SONIC displacement
(:func:`load_walk_calibration`, built by ``scripts/orchestrator/pick_walk_calibration.py`` from executed approach logs)
lands the object nearest ``calib_target_x_m`` ahead without risking an overshoot below ``band_x`` (:func:`calibrated_walk`);
no walk is taken when none improves the stance by ``calib_min_gain_m``. SONIC covers 30-100 % of a prefix's commanded
distance depending on the prefix, and barely moves for short prefixes (0.24 m commanded -> 0.01-0.04 m), so choosing by
the reference displacement (``walk_select: reference``) is unreliable: there the walk aims at ``(standoff_x_m,
+-standoff_y_abs_m)`` in a robot_base facing the table, the first walk is a full bank walk and later walks are bounded
corrective steps (:func:`corrective_step`: first steps of a bank walk, or a time-reversed prefix to step back,
``corrective.backward``). Both stop inside the band ``band_x`` x ``band_y_abs`` (+ heading within ``max_yaw_err_rad``) or
after ``max_iterations`` walks.

Example (pure numpy):
    >>> from agentic_humanoids.frames import Pose
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> chk = stance_check(Pose([0.30, 0.10, 0.78]), [0.62, -0.08, 0.91], load_pick_config())
    >>> chk["side"], chk["object_rb"][:2], chk["in_band"]
    ('right', [0.32, -0.18], True)
    >>> stance_check(Pose([0.40, 0.0, 0.78]), [0.62, -0.08, 0.91], load_pick_config())["reason"]
    'too_close'
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, quat_yaw
from agentic_humanoids.orchestrator.geometry import robot_base_pose
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["stance_check", "lateral_band", "reverse_walk", "corrective_step", "step_directions", "directions_summary", "approach_corrective",
           "face_yaw_of", "load_walk_calibration", "walk_calibration_status", "calibrated_walk"]


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def face_yaw_of(approach_w) -> float:
    """Heading (rad) that faces along a horizontal approach direction (table front-face normal into the table).

    Example:
        >>> face_yaw_of([1, 0, 0]), round(face_yaw_of([0, 1, 0]), 4)
        (0.0, 1.5708)
    """
    a = np.asarray(approach_w, dtype=np.float64)
    return float(np.arctan2(a[1], a[0]))


def lateral_band(cfg: Any) -> tuple[float, tuple[float, float]]:
    """``(standoff_y_abs_m, band_y_abs)`` for the configured grasp style (``approach.style_lateral[<style>]`` overrides
    the approach defaults: a ``side_palm`` hand sits OUTBOARD of the object, so the object is aimed nearer the centreline).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> lateral_band(load_pick_config(["grasp.style=side_back"]))
        (0.2, (0.1, 0.3))
    """
    ac = cfg.approach
    o = (getattr(ac, "style_lateral", None) or {}).get(cfg.grasp.style, {})
    band = o.get("band_y_abs", ac.band_y_abs)
    return float(o.get("standoff_y_abs_m", ac.standoff_y_abs_m)), (float(band[0]), float(band[1]))


def stance_check(pelvis: Pose, center_w, cfg: Any, face_yaw: float | None = None, side: str | None = None) -> dict[str, Any]:
    """Where the object is relative to the robot and whether that is inside the standing pick's band.

    Returns ``{object_rb, side, target_rb, yaw_err, in_band, reason}``: ``side`` = the hand the grasp plan will use
    (``side`` when given, else ``grasp.side_split_y_m``), ``target_rb`` = the aimed object position (``standoff_x_m``,
    ``-+standoff_y_abs_m`` of :func:`lateral_band`), ``reason`` = ``ok`` | ``too_far`` | ``too_close`` | ``lateral`` |
    ``heading``. The lateral band is on the hand's side (an object across the centreline is ``lateral``).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> stance_check(Pose([0.0, 0.0, 0.78]), [0.62, 0.05, 0.91], load_pick_config())["reason"]
        'too_far'
    """
    ac = cfg.approach
    rb = robot_base_pose(pelvis)
    b = rb.inverse().apply(np.asarray(center_w, dtype=np.float64))
    side = side or ("right" if b[1] <= cfg.grasp.side_split_y_m else "left")
    sy, band_y = lateral_band(cfg)
    yt = -sy if side == "right" else sy
    yh = -b[1] if side == "right" else b[1]  # object offset toward the hand's side
    yaw_err = 0.0 if face_yaw is None else _wrap(face_yaw - float(quat_yaw(rb.quat)))
    reason = "ok"
    if b[0] > ac.band_x[1]:
        reason = "too_far"
    elif b[0] < ac.band_x[0]:
        reason = "too_close"
    elif not (band_y[0] <= yh <= band_y[1]):
        reason = "lateral"
    elif abs(yaw_err) > ac.max_yaw_err_rad:
        reason = "heading"
    return {"object_rb": np.round(b, 4).tolist(), "side": side, "target_rb": [round(ac.standoff_x_m, 4), round(yt, 4)],
            "yaw_err": round(yaw_err, 4), "in_band": reason == "ok", "reason": reason}  # fmt: skip


def reverse_walk(m: CanonicalMotion, end_hold_s: float = 0.5) -> CanonicalMotion:
    """Time-reversed walking prefix (a backward walk): the prefix ends standing (stand blend) and starts from the walk
    clip's standing frame 0, so the reversed clip starts and ends standing; ``end_hold_s`` of its last frame is appended.

    Example:
        >>> m = CanonicalMotion.standing(10); m.root_pos[:, 0] = np.linspace(0.0, 0.2, 10)
        >>> r = reverse_walk(m, 0.1); r.num_frames, round(float(r.root_pos[-1, 0] - r.root_pos[0, 0]), 3)
        (12, -0.2)
    """
    n = max(0, int(round(end_hold_s * float(m.fps))))
    q = np.asarray(m.q)[::-1]
    rp, rq = np.asarray(m.root_pos)[::-1], np.asarray(m.root_quat)[::-1]
    q = np.vstack([q, np.repeat(q[-1:], n, 0)])
    rp, rq = np.vstack([rp, np.repeat(rp[-1:], n, 0)]), np.vstack([rq, np.repeat(rq[-1:], n, 0)])
    prov = dict(m.provenance) | {"approach_step": "backward (time-reversed walk prefix)"}
    return CanonicalMotion(q=np.ascontiguousarray(q), root_pos=np.ascontiguousarray(rp), root_quat=np.ascontiguousarray(rq), fps=m.fps,
                           joint_names=m.joint_names, provenance=prov)  # fmt: skip


def _arm(bank: Any, ocfg: Any) -> dict[str, Any]:
    ac = ocfg.approach
    kw = {"arm_pose": ac.arm_pose, "arm_rise_m": ac.arm_rise_m, "arm_blend_s": ac.arm_blend_s, "stand_tilt": ac.stand_tilt}
    try:
        import inspect

        ps = inspect.signature(bank.motion).parameters
        if "arm_pose" in ps or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values()):
            return kw
    except (TypeError, ValueError):
        pass
    return {}


def _turn_deg(cc: Any) -> float:
    return float(getattr(cc, "min_turn_deg", 5.0))


def _match(bank: Any, need, cfg: Any, *, turn_is_step: bool = True) -> tuple[dict[str, Any], tuple[str, int, float, bool] | None]:
    """The bank match of a corrective step without building the motion: ``(info, (clip, stop_frame, cost, backward))``
    or ``(info with the refusal reason, None)`` (rules in :func:`corrective_step`).

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> _match(StraightWalkBank(), [0.0, 0.0, np.radians(2.0)], load_pick_config())[0]["reason"]
        'below_min_step'
        >>> _match(StraightWalkBank(), [0.0, 0.0, np.radians(20.0)], load_pick_config())[1]
        ('straight', 0, 0.0, False)
        >>> _match(StraightWalkBank(), [0.0, 0.0, np.radians(20.0)], load_pick_config(), turn_is_step=False)[0]["reason"]
        'below_min_step'
    """
    cc = cfg.approach.corrective
    d = np.asarray(need, dtype=np.float64).copy()
    dist = float(np.linalg.norm(d[:2]))
    turn = abs(float(np.degrees(d[2])))
    info: dict[str, Any] = {"needed": np.round(d, 4).tolist(), "distance_m": round(dist, 4), "turn_deg": round(turn, 2)}
    if dist < cc.min_step_m and (not turn_is_step or turn < _turn_deg(cc)):  # shift_stance: a turn is a step too
        return info | {"walk": False, "reason": "below_min_step"}, None
    if dist > cc.max_step_m:
        d[:2] *= cc.max_step_m / dist
    back = bool(d[0] < 0) and dist >= cc.min_step_m  # a turn with a tiny negative dx is matched as a turn, not a back step
    if back and not cc.backward:
        return info | {"walk": False, "reason": "too_close_no_backward_step"}, None
    cmd = -d if back else d
    try:
        b = bank.best(cmd, min_frac=float(cc.min_frac))
    except TypeError:
        b = bank.best(cmd)
    if b is None:
        return info | {"walk": False, "reason": "empty walk bank"}, None
    f, sf, cost = b
    if cost > cc.max_match_cost_m:
        return info | {"walk": False, "reason": "no_matching_walk", "match_cost_m": round(cost, 4), "max_match_cost_m": cc.max_match_cost_m,
                       "clip": f}, None  # fmt: skip
    return info, (f, int(sf), float(cost), back)


def corrective_step(bank: Any, need, ocfg: Any, cfg: Any, *, turn_is_step: bool = True) -> tuple[CanonicalMotion | None, dict[str, Any]]:
    """One bounded corrective step for the robot_base displacement ``need = (dx, dy, dyaw)``.

    Forward (``dx >= 0``): the bank walk prefix (any double-support stop) best matching ``need`` clipped to
    ``corrective.max_step_m`` (gain 1: never a larger command than the need). Backward (``dx < 0``, ``corrective.backward``):
    the prefix best matching ``-need`` (clipped), time-reversed. ``None`` when the need is below ``corrective.min_step_m``
    AND (``turn_is_step`` False, or its turn below ``corrective.min_turn_deg``), or the best match is worse than
    ``corrective.max_match_cost_m``. ``turn_is_step`` False (the pick approach, :func:`approach_corrective`) keeps the
    rule measured on SONIC before ``min_turn_deg``: only dx, dy count; ``shift_stance`` uses the default True.
    (match cost = xy error + 0.3 m/rad x yaw error of the prefix's REFERENCE move; what SONIC does with it is not checked).

    Example (walk bank test double: every clip matches exactly):
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> pc = load_pick_config(["approach.corrective.backward=true"])
        >>> m, info = corrective_step(StraightWalkBank(), [-0.12, 0.0, 0.0], load_orchestrator_config(), pc)
        >>> info["direction"], info["commanded_xy"]
        ('backward', [-0.12, 0.0])
    """
    cc = cfg.approach.corrective
    info, hit = _match(bank, need, cfg, turn_is_step=turn_is_step)
    if hit is None:
        return None, info
    f, sf, cost, back = hit
    m = bank.motion(f, sf, hold_s=cc.hold_s, **_arm(bank, ocfg))
    if back:
        m = reverse_walk(m, cc.end_hold_s)
    s0 = robot_base_pose(Pose(np.asarray(m.root_pos[0], dtype=float), np.asarray(m.root_quat[0], dtype=float)))
    s1 = robot_base_pose(Pose(np.asarray(m.root_pos[-1], dtype=float), np.asarray(m.root_quat[-1], dtype=float)))
    rel = s0.inverse() @ s1
    return m, info | {"walk": True, "direction": "backward" if back else "forward", "clip": f, "stop_frame": int(sf),
                      "match_cost_m": round(cost, 4), "commanded_xy": np.round(rel.pos[:2], 4).tolist(),
                      "commanded_dyaw_deg": round(float(np.degrees(quat_yaw(rel.quat))), 2)}  # fmt: skip


_DIRECTIONS = {"forward": (1.0, 0.0, 0.0), "backward": (-1.0, 0.0, 0.0), "left": (0.0, 1.0, 0.0), "right": (0.0, -1.0, 0.0),
               "turn_left": (0.0, 0.0, 1.0), "turn_right": (0.0, 0.0, -1.0)}  # fmt: skip


def _prefix_move(bank: Any, clip: str, frame: int, cmd) -> list[float]:
    """Reference ``[dx, dy, dyaw_deg]`` of a bank prefix (walk index row; the mirror of the inner bank's for a mirrored
    bank; the command itself for a bank without an index, e.g. the straight test double).

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
        >>> _prefix_move(StraightWalkBank(), "straight", 0, [0.1, 0.0, 0.0])
        [0.1, 0.0, 0.0]
    """
    inner = getattr(bank, "inner", None)
    if inner is not None:
        dx, dy, yaw = _prefix_move(inner, clip, frame, [cmd[0], -cmd[1], -cmd[2]])
        return [dx, -dy if dy else 0.0, -yaw if yaw else 0.0]
    for c in getattr(bank, "clips", None) or []:
        if c.get("file") == clip:
            for r in c["disp"]:
                if int(r[3]) == int(frame):
                    return [round(float(r[0]), 3), round(float(r[1]), 3), round(float(np.degrees(r[2])), 1)]
    return [round(float(cmd[0]), 3), round(float(cmd[1]), 3), round(float(np.degrees(cmd[2])), 1)]


def step_directions(bank: Any, cfg: Any) -> dict[str, list[dict[str, Any]]]:
    """Which pure steps the bank can serve under the configured limits: per direction (forward, backward, left, right,
    turn_left, turn_right), the probe sizes (``corrective.probe_steps_m`` / ``probe_turns_deg``) that match AND whose
    matched prefix's REFERENCE move ``[dx, dy, dyaw_deg]`` goes at least ``probe_min_progress`` of the size in that direction
    (the match cost mixes axes: on the real bank a 0.10 m left request matches a prefix that moves 4 cm left).

    Example (straight test double: every probe matches exactly, backward disabled in the shipped config):
        >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> d = step_directions(StraightWalkBank(), load_pick_config())
        >>> [p["size"] for p in d["left"]], d["backward"]
        ([0.05, 0.1, 0.15, 0.2, 0.25], [])
    """
    cc = cfg.approach.corrective
    out: dict[str, list[dict[str, Any]]] = {}
    for name, u in _DIRECTIONS.items():
        rows = []
        sizes = list(cc.probe_turns_deg) if u[2] else list(cc.probe_steps_m)
        for s in sizes:
            need = [u[0] * s, u[1] * s, float(np.radians(u[2] * s))]
            _, hit = _match(bank, need, cfg)
            if hit is not None:
                f, sf, cost, back = hit
                mv = _prefix_move(bank, f, sf, need if not back else [-need[0], -need[1], -need[2]])
                if back:
                    mv = [-mv[0], -mv[1], -mv[2]]  # time-reversed prefix (approximately: the forward move undone)
                prog = (mv[2] * u[2] if u[2] else mv[0] * u[0] + mv[1] * u[1]) / s
                if prog >= cc.probe_min_progress:  # the match cost mixes axes: a 2 cm forward prefix "matches" 5 cm right
                    rows.append({"size": s, "prefix_move": mv, "match_cost_m": round(cost, 4), "progress": round(prog, 2)})
        out[name] = rows
    return out


def directions_summary(dirs: dict[str, list[dict[str, Any]]]) -> str:
    """One line for the agent: per direction the largest matched probe and its prefix's reference move, or ``none``.

    Example:
        >>> directions_summary({"left": [{"size": 0.1, "prefix_move": [0.01, 0.04, 2.0]}], "right": []})
        'left up to 0.1 m (recorded step moves dx +0.01 dy +0.04 m, yaw +2 deg); right none'
    """
    parts = []
    for name, rows in dirs.items():
        if not rows:
            parts.append(f"{name} none")
            continue
        r = rows[-1]
        unit = "deg" if name.startswith("turn") else "m"
        mv = r["prefix_move"]
        parts.append(f"{name} up to {r['size']:g} {unit} (recorded step moves dx {mv[0]:+.2f} dy {mv[1]:+.2f} m, yaw {mv[2]:+.0f} deg)")
    return "; ".join(parts)


def load_walk_calibration(path: str | None, cfg: Any) -> list[dict[str, Any]]:
    """Reliable rows of the measured walk table (``n >= calib_min_n``, ``spread_m <= calib_max_spread_m``, forward, not
    listed as ``<clip>@<stop_frame>`` in ``approach.calib_exclude``);
    ``[]`` when the file is missing (repo-relative path).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> load_walk_calibration("runs/does/not/exist.json", load_pick_config())
        []
    """
    import json

    from agentic_humanoids.orchestrator.config import repo_root

    if not path:
        return []
    f = Path(path) if Path(path).is_absolute() else repo_root() / path
    if not f.exists():
        return []
    ac = cfg.approach
    rows = json.loads(f.read_text()).get("prefixes", [])
    skip = set(ac.calib_exclude)
    return [r for r in rows if r["n"] >= ac.calib_min_n and r["spread_m"] <= ac.calib_max_spread_m and r["moved_dx_m"] > 0.0
            and f"{r['clip']}@{int(r['stop_frame'])}" not in skip]


def walk_calibration_status(path: str | None, cfg: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What the approach used for walk selection, recorded in ``extra["walk_calibration"]`` of every table pick.

    ``fallback`` is True when ``walk_select: calibrated`` found no usable rows (file missing, e.g. a fresh worktree whose
    git-ignored ``runs/`` lacks it): the approach then falls back to the reference walk + corrective steps, whose short
    steps SONIC does not execute (wave6: L0 stalled 0.24 m short in both grasp modes, 0.0007-0.026 m per step).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> walk_calibration_status("runs/does/not/exist.json", load_pick_config(), [])
        {'select': 'calibrated', 'path': 'runs/does/not/exist.json', 'found': False, 'rows': 0, 'fallback': True}
    """
    from agentic_humanoids.orchestrator.config import repo_root

    sel = cfg.approach.walk_select
    found = bool(path) and (Path(path) if Path(path).is_absolute() else repo_root() / path).exists()
    return {"select": sel, "path": path, "found": found, "rows": len(rows), "fallback": sel == "calibrated" and not rows}


def calibrated_walk(rows: list[dict[str, Any]], object_rb, side: str, cfg: Any) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The measured prefix that brings the object (robot_base ``object_rb``) nearest ``calib_target_x_m`` ahead (and
    ``|y|`` into ``band_y_abs``, weight ``calib_w_lateral``), skipping prefixes whose landing minus half their spread minus
    ``calib_pad_m`` would be closer than ``band_x[0]`` (overshoot). ``None`` when staying is within ``calib_min_gain_m``
    of the best landing.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> rows = [{"clip": "a", "stop_frame": 9, "n": 5, "moved_dx_m": 0.47, "moved_dy_m": 0.0, "moved_m": 0.47, "spread_m": 0.01},
        ...         {"clip": "b", "stop_frame": 9, "n": 5, "moved_dx_m": 0.80, "moved_dy_m": 0.0, "moved_m": 0.80, "spread_m": 0.02}]
        >>> calibrated_walk(rows, [0.80, -0.2, 0.9], "right", load_pick_config())[0]["clip"]
        'a'
        >>> calibrated_walk(rows, [0.36, -0.2, 0.9], "right", load_pick_config())[0] is None
        True
    """
    ac = cfg.approach
    x, y = float(object_rb[0]), float(object_rb[1])
    lo_y, hi_y = lateral_band(cfg)[1]
    sg = -1.0 if side == "right" else 1.0

    def score(px: float, py: float) -> float:
        lat = max(0.0, lo_y - sg * py, sg * py - hi_y)
        return abs(px - ac.calib_target_x_m) + ac.calib_w_lateral * lat

    stay = score(x, y)
    best, best_s = None, np.inf
    for r in rows:
        px, py = x - r["moved_dx_m"], y - r["moved_dy_m"]
        if px - 0.5 * r["spread_m"] - ac.calib_pad_m < ac.band_x[0]:
            continue
        sc = score(px, py)
        if sc < best_s:
            best, best_s = r, sc
    info: dict[str, Any] = {"stay_score_m": round(stay, 4), "candidates": len(rows)}
    if best is None or best_s > stay - ac.calib_min_gain_m:
        return None, info | {"walk": False, "reason": "no_calibrated_walk_improves" if rows else "no_walk_calibration"}
    pred = [round(x - best["moved_dx_m"], 4), round(y - best["moved_dy_m"], 4)]
    return best, info | {"walk": True, "clip": best["clip"], "stop_frame": int(best["stop_frame"]), "score_m": round(best_s, 4),
                         "predicted_object_rb": pred, "calib_moved_m": best["moved_m"], "calib_n": best["n"], "calib_spread_m": best["spread_m"]}  # fmt: skip


def approach_corrective(rt: Any, center, extra: dict, writer: Any, face_yaw: float | None, side: str | None = None) -> tuple[bool, Any]:
    """Approach loop of ``approach.mode: corrective`` (module docstring). Returns ``(in_band, aborted_segment)``; the log
    goes to ``extra["approach"]`` (and ``approach.json``). ``side`` forces the grasping hand (default: by the object's side).

    Example:
        >>> approach_corrective.__name__
        'approach_corrective'
    """
    from agentic_humanoids.orchestrator.approach import plan_approach, standoff_state

    pc, sim = rt.pcfg, rt.sim
    ac = pc.approach
    c = np.asarray(center, dtype=np.float64)
    calib = load_walk_calibration(ac.walk_calibration, pc) if ac.walk_select == "calibrated" else []
    extra["walk_calibration"] = cal = walk_calibration_status(ac.walk_calibration, pc, calib)
    if cal["fallback"]:  # never silent: without the table the short corrective steps barely move SONIC
        from agentic_humanoids.common.logging import get_logger, log_event

        log_event(get_logger("orchestrator.pick.stance"), "warning", "walk_calibration_missing", **cal)
    log: list[dict[str, Any]] = []
    prev, seg_fail, walks = None, None, 0
    for it in range(ac.max_iterations + 1):
        p_now = sim.pelvis_pose()
        if prev is not None:
            moved = (robot_base_pose(prev[0]).inverse() @ robot_base_pose(p_now)).pos[:2]
            log[-1]["moved_xy"] = np.round(moved, 4).tolist()
            log[-1]["moved_m"] = round(float(np.linalg.norm(moved)), 4)
        chk = stance_check(p_now, c, pc, face_yaw, side=side)
        entry: dict[str, Any] = {"iteration": it, **chk}
        log.append(entry)
        if chk["in_band"] or it >= ac.max_iterations:
            break
        tx, ty = chk["target_rb"]
        oc = rt.ocfg.model_copy(update={"approach": rt.ocfg.approach.model_copy(update={
            "standoff_xy": [tx, ty], "reach_box_x": list(ac.band_x), "reach_box_y": [-1.0, 1.0],
            "max_iterations": ac.max_iterations, "min_walk_m": ac.min_walk_m, "max_match_cost_m": ac.max_match_cost_m,
            "max_yaw_err_rad": ac.max_yaw_err_rad})})  # fmt: skip
        yaw = float(quat_yaw(p_now.quat)) if face_yaw is None else float(face_yaw)
        st = standoff_state(p_now, c, yaw, oc)
        need = np.asarray(st.displacement, dtype=np.float64)
        entry["need"] = np.round(need, 4).tolist()
        if calib:  # choose by what SONIC measurably does with each prefix
            row, info = calibrated_walk(calib, chk["object_rb"], chk["side"], pc)
            m = None if row is None else rt.walk_bank.motion(row["clip"], int(row["stop_frame"]), **_arm(rt.walk_bank, rt.ocfg))
            info["direction"] = "forward (calibrated)" if row is not None else None
        elif walks == 0 and float(np.linalg.norm(need[:2])) >= ac.long_walk_min_m:
            st = st.__class__(st.button_rb, st.displacement, st.yaw_err, False)
            m, info = plan_approach(rt.walk_bank, st, oc, gain=ac.first_walk_gain, iteration=0)
            info["direction"] = "forward (long walk)"
        else:
            m, info = corrective_step(rt.walk_bank, need, oc, pc, turn_is_step=False)  # pick: a yaw-only residual is no step
        entry |= info
        if m is None:
            break
        prev = (p_now,)
        walks += 1
        seg = sim.execute(m, name=f"approach{it}", align=True)
        entry["segment"] = seg.to_dict()
        if writer is not None:
            writer.write_motion(f"motion_approach{it}.npz", m)
        if not seg.terminated:
            seg = sim.hold(ac.settle_s, name=f"settle{it}")
        if seg.terminated:
            seg_fail = seg
            break
    final = stance_check(sim.pelvis_pose(), c, pc, face_yaw, side=side)
    log.append({"iteration": "final", **final})
    extra["approach"] = log
    extra["approach_walks"] = walks
    extra["approach_backward_steps"] = sum(1 for a in log if a.get("direction") == "backward")
    extra["approach_final"] = final
    if writer is not None:
        writer.write_json("approach.json", log)
    return bool(final["in_band"]), seg_fail
