"""Pick with an Inspire hand on the real G1 (``pick_stand``): grasp geometry, the dwell and the hand schedule.

Pure functions; :mod:`agentic_humanoids.real.pick_step` plans one pick step with them. Nothing here drives the robot.

* **Grasp geometry** (:func:`grasp_geometry`): the grasp point is the object's centre, raised until the lowest point of
  the hand envelope is ``gripper.table_clearance_m + pick.table_margin_m`` above the table. The hand target
  (rubber-hand origin, what the bank and the arm IK aim) puts the hand's grasp centre
  (``gripper.grasp_center_offset_m``, wrist frame) on the grasp point **with the wrist orientation the clip has at its
  contact frame** (from FK, :func:`wrist_pose`); nothing assumes which way the palm faces. An object wider than
  ``gripper.max_grasp_width_m`` along the closing axis, or whose top is less than ``pick.top_margin_m`` above the
  lowest safe grasp height, is refused.
* **Lift, then back the way it came** (:func:`with_retreat`): the released clips end with the hand lifted over the
  table, and the export's blend back to the first frame would lower it straight through the table. The motion is cut
  ``pick.hold_lifted_s`` after the lift and continued with the approach played backwards, the lift faded out along it.
* **Dwell** (:func:`with_dwell`): the motion is played through a time warp whose speed goes 1 -> 0 (minimum jerk,
  ``pick.dwell_ease_s``), stays 0 for ``pick.dwell_s`` at the contact frame and goes back to 1. The warp never plays
  faster than the slowed clip, and the bank clip is not edited.
* **Export** (:func:`export_pick`): slow-down and 50 Hz as in ``real.export``, the two steps above,
  ``sonic_arrays`` + ``safety_check``. The table check uses the picking arm with the open and closed hand envelopes
  (:func:`hand_frame`), and the held object's bottom from the end of the lift (:func:`held_object_clearance`).
* **Hand schedule** (:func:`hand_schedule`): the ``hand_schedule.json`` of a pick step.

Example:
    >>> import numpy as np
    >>> pos, start = dwell_positions(100, contact=40, hold=10, ease=20)
    >>> len(pos), start, pos[start:start + 11].tolist() == [40.0] * 11, float(np.diff(pos).max()) <= 1.0
    (130, 50, True, True)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.real.config import RealConfig
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["pick_offered", "hand_frame", "wrist_pose", "grasp_center", "grasp_geometry", "slowed_50hz", "with_retreat",
           "dwell_positions", "with_dwell", "held_object_clearance", "export_pick", "hand_schedule", "SCHEDULE_ACTIONS"]

#: actions a hand schedule may hold (the robot's ``inspire_hand.py track`` knows the same three)
SCHEDULE_ACTIONS = ("open", "grasp", "release")
_MIRROR = np.array([1.0, -1.0, 1.0])


def pick_offered(cfg: RealConfig) -> bool:
    """The agent may choose the pick skill: ``pick.enabled`` and the hands are mounted (``gripper.enabled``).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> on = {"pick": {"enabled": True}}
        >>> pick_offered(load_real_config(overrides={**on, "gripper": {"enabled": False}}))
        False
        >>> pick_offered(load_real_config(overrides={**on, "gripper": {"enabled": True}}))
        True
    """
    return bool(cfg.pick.enabled and cfg.gripper.enabled)


def hand_frame(cfg: RealConfig, side: str = "right") -> dict[str, np.ndarray]:
    """The hand's geometry in the ``<side>_wrist_yaw_link`` frame: ``offset`` (grasp centre), ``axis`` (closing axis,
    unit), ``origin`` (rubber-hand origin, what API-1 aims) and ``points`` (hand envelope: ``pick.hand_points_open``
    with ``gripper.points_open`` and ``points_closed``). The config values are for the right hand; the left hand is
    its mirror image (y negated).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> f = hand_frame(load_real_config(), "left")
        >>> f["offset"].tolist(), f["axis"].tolist(), f["points"].shape, float(f["points"][:, 1].min())
        ([0.216, -0.08, 0.029], [0.0, -1.0, 0.0], (24, 3), -0.125)
    """
    from agentic_humanoids.adapter.fk import RUBBER_HAND_OFFSET

    g = cfg.gripper
    s = _MIRROR if side == "left" else np.ones(3)
    axis = np.asarray(g.grasp_axis_wrist, float)
    return {"offset": np.asarray(g.grasp_center_offset_m, float) * s, "axis": axis / np.linalg.norm(axis) * s,
            "origin": np.asarray(RUBBER_HAND_OFFSET[side], float),
            "points": np.asarray(cfg.pick.hand_points_open + g.points_open + g.points_closed, float) * s}  # fmt: skip


def wrist_pose(q: Any, root_pos: Any, root_quat: Any, side: str = "right") -> tuple[np.ndarray, np.ndarray]:
    """FK pose ``(pos (3,), R (3, 3))`` of ``<side>_wrist_yaw_link`` for one frame (frame of the root pose given).

    Example (all joints at zero: the forearm points forward, the wrist axes are the pelvis axes):
        >>> p, R = wrist_pose(np.zeros(29), [0, 0, 0.793], [1, 0, 0, 0])
        >>> bool(np.allclose(R, np.eye(3), atol=1e-3)), bool(p[1] < 0)
        (True, True)
    """
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies

    pos, rot = fk_bodies(np.asarray(q, float)[None], np.asarray(root_pos, float)[None], np.asarray(root_quat, float)[None])
    j = BODY_NAMES.index(f"{side}_wrist_yaw_link")
    return pos[0, j], rot[0, j]


def grasp_center(q: Any, root_pos: Any, root_quat: Any, cfg: RealConfig, side: str = "right") -> np.ndarray:
    """Where the hand's grasp centre is for one frame: wrist pose (FK) applied to ``gripper.grasp_center_offset_m``.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> c = grasp_center(np.zeros(29), [0, 0, 0.793], [1, 0, 0, 0], cfg)
        >>> w = wrist_pose(np.zeros(29), [0, 0, 0.793], [1, 0, 0, 0])[0]
        >>> bool(np.allclose(c - w, cfg.gripper.grasp_center_offset_m, atol=1e-3))
        True
    """
    p, R = wrist_pose(q, root_pos, root_quat, side)
    return p + R @ hand_frame(cfg, side)["offset"]


def grasp_geometry(center: Any, yaw_rad: float | None, extents: Any, top_z: float, table_z: float | None, R_wrist: Any,
                   cfg: RealConfig, side: str = "right") -> dict[str, Any]:  # fmt: skip
    """Grasp point and hand target for an object, given the wrist orientation ``R_wrist`` at the contact frame.

    Returns ``grasp_point`` (object centre in xy; z = the centre, raised to ``min_grasp_z_m``), ``hand_target``
    (rubber-hand origin such that the grasp centre is on the grasp point), ``width_m`` (object extent along the hand's
    closing axis, from its footprint and yaw), ``min_grasp_z_m`` (lowest grasp height that keeps every hand point
    ``gripper.table_clearance_m + pick.table_margin_m`` above the table; None without a table), ``raised_m``, and
    ``error``: None, or ``{"reason": "object_too_wide" | "object_too_low", "message": ...}``.

    Example (a 6 cm wide, 14 cm tall block on a table at 0.90 m; wrist axes = pelvis axes):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> g = grasp_geometry([0.45, -0.10, 0.97], 0.0, [0.06, 0.06, 0.14], 1.04, 0.90, np.eye(3), cfg)
        >>> np.round(g["grasp_point"], 3).tolist(), np.round(g["hand_target"], 3).tolist(), g["width_m"], g["error"]
        ([0.45, -0.1, 1.004], [0.276, -0.183, 0.975], 0.06, None)
        >>> grasp_geometry([0.45, -0.10, 0.97], 0.0, [0.12, 0.12, 0.14], 1.04, 0.90, np.eye(3), cfg)["error"]["reason"]
        'object_too_wide'
        >>> grasp_geometry([0.45, -0.10, 0.95], 0.0, [0.10, 0.10, 0.10], 1.00, 0.90, np.eye(3), cfg)["error"]["reason"]
        'object_too_low'
    """
    g, R = cfg.gripper, np.asarray(R_wrist, float)
    f = hand_frame(cfg, side)
    c = np.asarray(center, float)
    ex, ey, _ = (float(v) for v in extents)
    yaw = 0.0 if yaw_rad is None else float(yaw_rad)
    n = R @ f["axis"]  # closing axis in the motion frame; the object's footprint along it must fit in the open hand
    bx, by = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    width = float(ex * abs(n[:2] @ bx) + ey * abs(n[:2] @ by))
    z, z_min = float(c[2]), None
    if table_z is not None:
        drop = float((R @ f["offset"])[2] - (f["points"] @ R.T)[:, 2].min())  # lowest hand point below the grasp centre
        z_min = float(table_z) + g.table_clearance_m + cfg.pick.table_margin_m + drop
        z = max(z, z_min)
    gp = np.array([c[0], c[1], z])
    out = {"grasp_point": gp, "hand_target": gp - R @ (f["offset"] - f["origin"]), "width_m": round(width, 4),
           "min_grasp_z_m": None if z_min is None else round(z_min, 4), "raised_m": round(z - float(c[2]), 4),
           "error": None}  # fmt: skip
    if width > g.max_grasp_width_m:
        out["error"] = {"reason": "object_too_wide", "message": f"object is {width:.3f} m wide along the hand's closing "
                        f"axis; the hand takes at most {g.max_grasp_width_m} m (gripper.max_grasp_width_m)"}  # fmt: skip
    elif z > float(top_z) - cfg.pick.top_margin_m:
        out["error"] = {"reason": "object_too_low", "message": f"object top {float(top_z):.3f} m is less than "
                        f"{cfg.pick.top_margin_m} m above the lowest safe grasp height {z:.3f} m (the hand must stay "
                        f"{g.table_clearance_m + cfg.pick.table_margin_m:.3f} m above the table at {float(table_z):.3f} m)"}  # fmt: skip
    return out


def dwell_positions(n: int, contact: int, hold: int, ease: int) -> tuple[np.ndarray, int]:
    """Source-frame positions of a playback of ``n`` frames that stops at frame ``contact`` for ``hold`` frames.

    Playback speed (source frames per output frame) is 1, falls to 0 over ``ease`` output frames (minimum jerk; the
    ease covers ``ease / 2`` source frames, shortened near the clip's ends), is 0 for ``hold`` frames, and rises back.
    Returns ``(positions, start)``: output frames ``start .. start + hold`` all sit exactly on ``contact``.

    Example:
        >>> pos, start = dwell_positions(10, contact=4, hold=3, ease=4)
        >>> np.round(pos, 3).tolist()
        [0.0, 1.0, 2.0, 2.972, 3.688, 3.972, 4.0, 4.0, 4.0, 4.0, 4.028, 4.312, 5.028, 6.0, 7.0, 8.0, 9.0]
        >>> start
        6
    """
    c = int(np.clip(contact, 0, n - 1))
    e_in, e_out = 2 * min(int(ease) // 2, c), 2 * min(int(ease) // 2, n - 1 - c)

    def covered(e: int) -> np.ndarray:  # source frames covered 1..e output frames into a 0 -> 1 speed ramp
        u = np.arange(1, e + 1) / max(e, 1)
        return e * (2.5 * u**4 - 3.0 * u**5 + u**6)

    down = c - e_in / 2.0 + (e_in / 2.0 - covered(e_in)[::-1][1:]) if e_in else np.zeros(0)
    pos = np.concatenate([np.arange(0, c - e_in // 2 + 1, dtype=float), down, [float(c)] * (bool(e_in) + int(hold)),
                          c + covered(e_out), np.arange(c + e_out // 2 + 1, n, dtype=float)])  # fmt: skip
    return pos, c + e_in // 2


def slowed_50hz(motion: CanonicalMotion, slow_down: float) -> CanonicalMotion:
    """``motion`` slowed down by ``slow_down`` and resampled to 50 Hz (as ``real.export.sonic_arrays`` does), with
    ``contact_frame`` moved along.

    Example:
        >>> m = slowed_50hz(CanonicalMotion.standing(40, fps=20.0).copy(contact_frame=20), 2.0)
        >>> m.fps, m.contact_frame, m.num_frames
        (50.0, 100, 196)
    """
    from agentic_humanoids.adapter.resample import resample
    from agentic_humanoids.adapter.timescale import time_scale
    from agentic_humanoids.real.export import FPS

    m = time_scale(motion, float(slow_down), method="cubic") if slow_down > 1.0 else motion
    c = None if m.contact_frame is None else int(round(m.contact_frame / float(m.fps) * FPS))
    out = resample(m, FPS, method="cubic", clamp=True)
    return out.copy(contact_frame=None if c is None else min(c, out.num_frames - 1), phases=[])


def with_retreat(motion: CanonicalMotion, hold_lifted_s: float, settle_m: float, side: str = "right") -> tuple[CanonicalMotion, dict[str, Any]]:
    """Cut ``motion`` ``hold_lifted_s`` after its lift and bring the hand back along the approach, played backwards.

    The lift ends at the first frame after the contact frame from which the ``side`` hand stays within ``settle_m`` of
    its final position (the released clips stay lifted to their end). Retreat frame ``k`` is approach frame
    ``contact - k`` plus the joint offset of the lift, faded out with a minimum-jerk weight, so the hand leaves the
    table on the path it came in on, higher by what is left of the lift, and ends in the clip's first pose. Returns
    the motion (same contact frame) and ``{"lift_end_frame", "retreat_frames": [first, last]}``.

    Example (the shoulder goes 0 -> -1 rad to the contact, then 0.2 rad further for the "lift"):
        >>> m = CanonicalMotion.standing(100, fps=50.0)
        >>> q = m.q.copy(); q[:, 22] = np.r_[np.linspace(0.0, -1.0, 41), np.linspace(-1.0, -1.2, 21)[1:], [-1.2] * 39]
        >>> r, info = with_retreat(m.copy(q=q, contact_frame=40), 0.2, 0.005)
        >>> info, r.num_frames, round(float(r.q[-1, 22]), 3), round(float(r.q[info["retreat_frames"][0], 22]), 3)
        ({'lift_end_frame': 59, 'retreat_frames': [70, 109]}, 110, 0.0, -1.175)
    """
    from agentic_humanoids.adapter.fk import effector_pos
    from agentic_humanoids.adapter.validate import limits_table

    q, rp, rq = motion.q.astype(np.float64), motion.root_pos.astype(np.float64), motion.root_quat.astype(np.float64)
    c, n = int(motion.contact_frame or 0), motion.num_frames
    hand = effector_pos(q, rp, rq, f"{side}_rubber_hand")
    far = np.nonzero(np.linalg.norm(hand[c:] - hand[-1], axis=1) >= settle_m)[0]
    lift_end = min(n - 1, c + (int(far.max()) + 1 if len(far) else 0))
    end = min(n - 1, lift_end + int(round(hold_lifted_s * float(motion.fps))))
    k = np.arange(1, c + 1)
    u = k / max(c, 1)
    w = (1.0 - (10 * u**3 - 15 * u**4 + 6 * u**5))[:, None]
    q_new = np.clip(np.concatenate([q[:end + 1], q[c - k] + w * (q[end] - q[c])]), *limits_table())
    rp_new = np.concatenate([rp[:end + 1], rp[c - k] + w * (rp[end] - rp[c])])
    out = motion.copy(q=q_new, root_pos=rp_new, root_quat=np.concatenate([rq[:end + 1], rq[c - k]]), phases=[])
    return out, {"lift_end_frame": lift_end, "retreat_frames": [end + 1, end + c]}


def with_dwell(motion: CanonicalMotion, dwell_s: float, ease_s: float, marks: dict[str, int] | None = None) -> tuple[CanonicalMotion, dict[str, Any]]:
    """``motion`` with the robot held still for ``dwell_s`` at the contact frame (:func:`dwell_positions`, cubic).

    The returned motion's ``contact_frame`` is the first still frame. The info dict holds ``dwell_frames``
    (``[first, last]`` still frame of the returned motion), ``dwell_s`` and ``marks``: where the frames of ``motion``
    given in ``marks`` are in the returned motion.

    Example:
        >>> m = CanonicalMotion.standing(200, fps=50.0)
        >>> q = m.q.copy(); q[:, 22] = np.linspace(0.0, -1.0, 200)        # right shoulder pitch keeps moving
        >>> d, info = with_dwell(m.copy(q=q, contact_frame=100), 1.0, 0.4, {"later": 150})
        >>> a, b = info["dwell_frames"]
        >>> d.contact_frame == a, b - a, float(np.ptp(d.q[a:b + 1, 22])) == 0.0, info["marks"], d.num_frames
        (True, 50, True, {'later': 220}, 270)
    """
    from agentic_humanoids.adapter.resample import resample_arrays
    from agentic_humanoids.adapter.validate import limits_table

    fps, n = float(motion.fps), motion.num_frames
    if motion.contact_frame is None:
        return motion, {"dwell_frames": None, "dwell_s": 0.0, "marks": dict(marks or {})}
    hold = int(round(dwell_s * fps))
    pos, start = dwell_positions(n, int(motion.contact_frame), hold, int(round(ease_s * fps)))
    q, rp, rq, _ = resample_arrays(motion.q.astype(np.float64), motion.root_pos.astype(np.float64),
                                   motion.root_quat.astype(np.float64), np.arange(n, dtype=float), pos, "cubic")  # fmt: skip
    q = np.clip(q, *limits_table())
    q[start:start + hold + 1], rp[start:start + hold + 1], rq[start:start + hold + 1] = q[start], rp[start], rq[start]
    out = motion.copy(q=q, root_pos=rp, root_quat=rq, contact_frame=start, phases=[])
    where = {k: int(np.searchsorted(pos, v, side="left")) for k, v in (marks or {}).items()}  # first frame at or past v
    return out, {"dwell_frames": [start, start + hold], "dwell_s": round(hold / fps, 3), "marks": where}


def held_object_clearance(arrays: dict[str, np.ndarray], grasp_frame: int, first_frame: int, points: Any,
                          table_z: float, arm: str = "right", min_x: float = 0.20) -> dict[str, Any]:  # fmt: skip
    """Lowest height above the table of the held object from ``first_frame`` on, where it is over the table.

    ``points`` (motion frame; the object's bottom corners when the hand closes) are taken as fixed to ``arm``'s wrist
    from ``grasp_frame``. Same result as ``real.export.hand_table_clearance`` (frame counted from the motion's start).

    Example (the wrist does not move: a point 5 cm above the table stays there):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> from agentic_humanoids.real.export import SONIC_BODIES, sonic_arrays
        >>> a, _ = sonic_arrays(CanonicalMotion.standing(20, fps=20.0), load_real_config().export)
        >>> w = a["body_pos_w"][0, SONIC_BODIES.index("right_wrist_yaw_link")]
        >>> r = held_object_clearance(a, 5, 10, [w + [0.1, 0.0, 0.0]], float(w[2]) - 0.05, min_x=-1.0)
        >>> r["min_clearance_m"], r["frame"] >= 10
        (0.05, True)
    """
    from agentic_humanoids.frames.pose import quat_to_mat
    from agentic_humanoids.real.export import SONIC_BODIES, hand_table_clearance

    j = SONIC_BODIES.index(f"{arm}_wrist_yaw_link")
    p0, R0 = arrays["body_pos_w"][grasp_frame, j].astype(float), quat_to_mat(arrays["body_quat_w"][grasp_frame, j].astype(float))
    local = (np.asarray(points, float).reshape(-1, 3) - p0) @ R0
    tail = {k: arrays[k][first_frame:] for k in ("body_pos_w", "body_quat_w")}
    out = hand_table_clearance(tail, table_z, local, (arm,), min_x)
    if out["frame"] is not None:
        out["frame"] += int(first_frame)
    return out


def export_pick(motion: CanonicalMotion, cfg: RealConfig, table_z: float | None = None, box_face_x: float | None = None,
                arm: str = "right", object_bottom: Any = None) -> tuple[dict, dict, dict]:  # fmt: skip
    """Export a planned pick and check it; ``(arrays, info, safety)`` as ``real.executor.export_checked``.

    :func:`slowed_50hz` -> :func:`with_retreat` -> :func:`with_dwell` -> ``sonic_arrays`` -> ``safety_check``. The
    table check covers ``arm`` only, with its open and closed hand envelopes (:func:`hand_frame`); clearance and table
    edge as for a press (``table_check_args``). With ``object_bottom`` (the object's bottom corners, motion frame) the
    held object must stay ``pick.object_clearance_m`` above the table from the end of the lift
    (:func:`held_object_clearance`). As for a press, a joint-speed-only failure is exported once more with a larger
    slow-down (at most 3).

    ``info`` adds ``grasp_frame`` / ``grasp_time_s`` (first still frame: when the hand closes), ``dwell_frames``,
    ``lift_end_frame`` and ``retreat_frames``; ``press_frame`` / ``press_time_s`` are the MIDDLE of the dwell, the
    frame the sim gate checks the hand around (``real.sim_gate.evaluate_gate``: +-``sim_gate.window_s``, which a
    dwell of twice that length covers).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> a, i, s = export_pick(CanonicalMotion.standing(40, fps=20.0).copy(contact_frame=20), cfg)
        >>> s["passed"], i["dwell_frames"][1] - i["grasp_frame"] == round(cfg.pick.dwell_s * 50), i["press_frame"] > i["grasp_frame"]
        (True, True, True)
    """
    from agentic_humanoids.real.executor import table_check_args
    from agentic_humanoids.real.export import FPS, safety_check, sonic_arrays

    p = cfg.pick
    tk = table_check_args(cfg, table_z, box_face_x, hand_closed=False)
    if cfg.gripper.enabled:
        tk.update(hand_points=hand_frame(cfg, arm)["points"].tolist(), table_check_arms=(arm,))
    ecfg = cfg.export.model_copy(update={"slow_down_factor": 1.0, "motion_name": p.motion_name})

    def run(factor: float) -> tuple[dict, dict, dict]:
        m = slowed_50hz(motion, factor)
        if m.contact_frame is None:
            arrays, info = sonic_arrays(m, ecfg)
            info["slow_down_factor"] = factor
            return arrays, info, safety_check(arrays, info, cfg.safety, **tk)
        m, rt = with_retreat(m, p.hold_lifted_s, p.lift_settle_m, arm)
        m, dw = with_dwell(m, p.dwell_s, p.dwell_ease_s, {"lift_end": rt["lift_end_frame"], "r0": rt["retreat_frames"][0],
                                                          "r1": rt["retreat_frames"][1]})  # fmt: skip
        arrays, info = sonic_arrays(m, ecfg)
        t0 = info["task_frames"][0]
        a, b = (t0 + v for v in dw["dwell_frames"])
        mid, mk = (a + b) // 2, {k: t0 + v for k, v in dw["marks"].items()}
        info.update(slow_down_factor=factor, grasp_frame=a, grasp_time_s=round(a / FPS, 3), dwell_frames=[a, b],
                    dwell_s=dw["dwell_s"], press_frame=mid, press_time_s=round(mid / FPS, 3),
                    lift_end_frame=mk["lift_end"], retreat_frames=[mk["r0"], mk["r1"]])  # fmt: skip
        safety = safety_check(arrays, info, cfg.safety, **tk)
        if object_bottom is not None and table_z is not None:
            oc = held_object_clearance(arrays, a, mk["lift_end"], object_bottom, table_z, arm, tk["table_check_min_x_m"])
            safety["metrics"]["min_object_table_clearance_m"] = oc["min_clearance_m"]
            if oc["min_clearance_m"] is not None and oc["min_clearance_m"] < p.object_clearance_m:
                safety["failures"].append(f"held object {oc['min_clearance_m']:.3f} m above the table at {oc['frame'] / FPS:.2f} s "
                                          f"(point {oc['point']}; needs >= {p.object_clearance_m} m)")  # fmt: skip
                safety["passed"] = False
        return arrays, info, safety

    f0 = float(cfg.export.slow_down_factor)
    arrays, info, safety = run(f0)
    lim, v = cfg.safety.max_joint_speed_rad_s, safety["metrics"]["max_joint_speed_rad_s"]
    if safety["failures"] and all(x.startswith("joint speed") for x in safety["failures"]) and f0 < 3.0:
        f = min(3.0, round(f0 * v / lim * 1.05 + 0.05, 1))
        arrays, info, safety = run(f)
        safety["note"] = f"slow-down raised from {f0} to {f} (peak joint speed {v:.2f} rad/s)"
    return arrays, info, safety


def hand_schedule(info: dict[str, Any], arm: str, cfg: RealConfig, grasp_type: str | None = None) -> dict[str, Any]:
    """``hand_schedule.json`` of a pick step: open ``arm``'s hand before the motion, ``grasp`` at the start of the dwell.

    Times and frames are those of the exported motion (after slow-down, blends and the dwell). With ``pick.release`` a
    ``release`` action is added ``pick.release_before_end_s`` before the motion ends; without it the hand keeps holding.
    ``grasp_type`` (a type of ``configs/real/hand_grasps.yaml``) is written on the grasp action as ``"grasp"``, the key
    ``real.hand_skill_plan.add_to_schedule`` uses.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> info = {"num_frames": 1500, "duration_s": 30.0, "grasp_frame": 615}
        >>> hand_schedule(info, "right", load_real_config())
        {'version': 1, 'motion': 'pick_stand', 'fps': 50, 'frames': 1500, 'duration_s': 30.0, 'arm': 'right', 'before': [{'hand': 'right', 'action': 'open'}], 'actions': [{'t_s': 12.3, 'frame': 615, 'hand': 'right', 'action': 'grasp'}]}
        >>> hand_schedule(info, "right", load_real_config(), "tripod")["actions"]
        [{'t_s': 12.3, 'frame': 615, 'hand': 'right', 'action': 'grasp', 'grasp': 'tripod'}]
    """
    from agentic_humanoids.real.export import FPS

    n, g = int(info["num_frames"]), int(info["grasp_frame"])
    actions = [{"t_s": round(g / FPS, 3), "frame": g, "hand": arm, "action": "grasp", **({"grasp": grasp_type} if grasp_type else {})}]
    if cfg.pick.release:
        r = max(g + 1, n - 1 - int(round(cfg.pick.release_before_end_s * FPS)))
        actions.append({"t_s": round(r / FPS, 3), "frame": r, "hand": arm, "action": "release"})
    return {"version": 1, "motion": cfg.pick.motion_name, "fps": int(FPS), "frames": n,
            "duration_s": float(info["duration_s"]), "arm": arm, "before": [{"hand": arm, "action": "open"}],
            "actions": actions}  # fmt: skip
