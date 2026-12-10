"""Two-hand variant of ``pick_stand`` for a box too wide for one Inspire hand: geometry, motion, export, schedule.

Pure functions; :mod:`agentic_humanoids.real.pick_bimanual_step` plans one step with them. Nothing here drives the robot.

Both hands stay open as paddles (grasp type ``clamp``, ``configs/real/hand_grasps.yaml``), palms facing each other,
fingers forward, thumbs above the box's top edge. The arms hold the box by pressing on its two side faces: the reference
puts each hand's pad plane ``pick_bimanual.squeeze_depth_m`` inside the face it presses on. SONIC tracks joint
positions, so the force is whatever the joint gains make of that depth (:func:`squeeze_estimate`); nothing measures it.

* **Which objects** (:func:`two_hands_wanted`): width between the two side faces (:func:`box_axes`) at least
  ``pick_bimanual.min_width_m``. Narrower objects stay with the one-hand pick, refusals included.
* **Geometry** (:func:`clamp_geometry`): contact points on the two faces, contact height (thumb over the top edge,
  every hand point clear of the table), the pose beside the box before the squeeze, the raised pose beside the body.
  Refusals: too narrow, too wide, too low, turned too far. Too heavy cannot be known.
* **Motion** (:func:`clamp_motion`): no released clip fits (``scripts/real/measure_dc_bimanual.py``), so the arms are
  solved frame by frame (:func:`pose_ik`, position and orientation of the pad point, on ``motiongen.ik.ArmChain``):
  stance -> raised pose -> beside the box -> squeeze -> rest -> lift. Legs, pelvis and waist do not move.
* **Export** (:func:`export_bimanual`): slow-down and 50 Hz, lifted hold, set down and way back
  (:func:`with_set_down`), dwell at the contact (``real.pick.with_dwell``), ``sonic_arrays`` + ``safety_check`` with
  both hands' envelopes over the table, plus the clamp checks (:func:`clamp_checks`).
* **Hand schedule** (:func:`clamp_schedule`): both hands open before the motion, ``grasp`` with ``"grasp": "clamp"``
  on both at the contact, ``release`` on both once the box is back on the table.

The motion ends in the pose it started in, as every exported reference must; a box cannot be held between the hands
there, so this pick sets the box back down and lets go.

Example:
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config(overrides={"pick_bimanual": {"enabled": True}})
    >>> two_hands_wanted([0.15, 0.28, 0.20], 0.0, cfg), two_hands_wanted([0.10, 0.10, 0.10], 0.0, cfg)
    (True, False)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.real.config import RealConfig
from agentic_humanoids.real.pick import hand_frame, held_object_clearance, slowed_50hz, with_dwell
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["SIDES", "box_axes", "two_hands_wanted", "paddle_frame", "clamp_geometry", "pose_ik", "clamp_motion",
           "squeeze_estimate", "with_set_down", "clamp_checks", "export_bimanual", "clamp_schedule"]

SIDES = ("left", "right")
_SIGN = {"left": 1.0, "right": -1.0}  # which side of the box (along its width axis) a hand is on
_G = 9.81


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_between(r0: np.ndarray, r1: np.ndarray, s: float) -> np.ndarray:
    """The rotation a fraction ``s`` of the way from ``r0`` to ``r1`` (shortest turn)."""
    d = r0.T @ r1
    ang = float(np.arccos(np.clip((np.trace(d) - 1) / 2, -1.0, 1.0)))
    if ang < 1e-9:
        return r0.copy()
    k = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]) / (2 * np.sin(ang))
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return r0 @ (np.eye(3) + np.sin(s * ang) * kx + (1 - np.cos(s * ang)) * kx @ kx)


def _smooth_min(a: float, b: float, k: float) -> float:
    """``min(a, b)`` with the corner rounded over ``k``: never above the minimum, equal to it once they differ by k."""
    h = max(k - abs(a - b), 0.0) / k if k > 0 else 0.0
    return min(a, b) - h * h * k / 4


def _min_jerk(n: int) -> np.ndarray:
    u = np.arange(1, n + 1) / n
    return 10 * u**3 - 15 * u**4 + 6 * u**5


def box_axes(extents: Any, yaw_rad: float | None) -> dict[str, Any]:
    """Which way the two hands press on a box: ``width_m`` (between the two faces nearest to the robot's left and
    right), ``depth_m`` (the other footprint extent), ``yaw_rad`` (the box's turn about z, taken in -45..45 deg: a box
    turned by 90 deg is the same box with its footprint extents swapped) and the unit axes ``w_hat`` (towards the
    robot's left) and ``d_hat`` (away from the robot).

    Example:
        >>> a = box_axes([0.15, 0.28, 0.20], 0.0); a["width_m"], a["depth_m"], a["w_hat"].tolist()
        (0.28, 0.15, [0.0, 1.0, 0.0])
        >>> b = box_axes([0.28, 0.15, 0.20], np.radians(100.0)); b["width_m"], round(float(np.degrees(b["yaw_rad"])), 1)
        (0.28, 10.0)
    """
    ex, ey = float(extents[0]), float(extents[1])
    yaw = 0.0 if yaw_rad is None else float(yaw_rad)
    k = int(np.round(yaw / (np.pi / 2)))
    if k % 2:
        ex, ey = ey, ex
    R = _rz(yaw - k * np.pi / 2)
    return {"width_m": ey, "depth_m": ex, "yaw_rad": yaw - k * np.pi / 2, "w_hat": R[:, 1] + 0.0, "d_hat": R[:, 0] + 0.0}


def two_hands_wanted(extents: Any, yaw_rad: float | None, cfg: RealConfig) -> bool:
    """The variant rule: ``pick_bimanual.enabled`` and the box is at least ``pick_bimanual.min_width_m`` wide
    (:func:`box_axes`). Everything else is planned by the one-hand pick, as before.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> on = load_real_config(overrides={"pick_bimanual": {"enabled": True}})
        >>> [two_hands_wanted([0.15, w, 0.2], 0.0, on) for w in (0.10, 0.17, 0.18, 0.50)]
        [False, False, True, True]
        >>> two_hands_wanted([0.15, 0.28, 0.2], 0.0, load_real_config(overrides={"pick_bimanual": {"enabled": False}}))
        False
    """
    pb = cfg.pick_bimanual
    return bool(pb.enabled and box_axes(extents, yaw_rad)["width_m"] >= pb.min_width_m)


def paddle_frame(cfg: RealConfig, side: str = "right") -> dict[str, np.ndarray]:
    """The open hand as a paddle, in the ``<side>_wrist_yaw_link`` frame: ``offset`` (the pad point put on the box
    face, ``pick_bimanual.contact_offset_m``), ``normal`` (palm normal: the wrist's y axis, towards the box), ``origin``
    (rubber-hand origin) and ``points`` (hand envelope, as ``real.pick.hand_frame``). The config values are for the
    right hand; the left hand is its mirror image.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> f = paddle_frame(load_real_config(), "left"); f["offset"].tolist(), f["normal"].tolist(), f["points"].shape
        ([0.22, -0.013, 0.0], [0.0, -1.0, 0.0], (24, 3))
    """
    f = hand_frame(cfg, side)
    s = np.array([1.0, -1.0, 1.0]) if side == "left" else np.ones(3)
    return {"offset": np.asarray(cfg.pick_bimanual.contact_offset_m, float) * s, "normal": np.array([0.0, 1.0, 0.0]) * s,
            "origin": f["origin"], "points": f["points"]}  # fmt: skip


def clamp_geometry(center: Any, yaw_rad: float | None, extents: Any, top_z: float, table_z: float | None,
                   cfg: RealConfig) -> dict[str, Any]:  # fmt: skip
    """Where the two hands go for a box (motion frame; ``center`` / ``yaw_rad`` / ``extents`` / ``top_z`` /
    ``table_z`` as for ``real.pick.grasp_geometry``).

    Returns ``width_m`` / ``depth_m`` / ``yaw_rad`` / ``w_hat`` / ``d_hat`` (:func:`box_axes`); ``rotation`` (wrist
    rotation of both hands at the box: fingers along the box's depth, wrist z up, so the palms face each other) and
    ``raised_rotation`` (the same with the fingers pitched up by ``pre_pitch_deg``); ``contact_z_m`` and
    ``min_contact_z_m``; ``separation_m`` (distance between the two pad points at the contact = width minus twice
    ``squeeze_depth_m``); ``hand_along_depth_m`` (how far the pad points sit from the box's centre towards the robot,
    so the fingertips end ``fingertip_inset_m`` short of the far face); ``grasp_point`` (midway between the pad
    points); ``bottom`` (the box's four bottom corners); ``near_x_m`` (the corner nearest to the robot) and ``edge_x``
    (where "over the table" starts: ``gripper.table_edge_margin_m`` before it; None without a table); and per hand in
    ``hands[side]``: the pad point at the ``contact``, ``open`` beside the box (``approach_clearance_m`` off the
    face) and ``raised`` beside the body, and ``hand_target`` (rubber-hand origin at the contact). ``error``: None, or
    ``{"reason": "object_too_narrow" | "object_too_wide" | "object_turned" | "object_too_low", "message": ...}``.

    Contact height: ``thumb_below_top_m`` under the box's top (the four finger pads on the face, the thumb above the
    top edge), raised until every hand point is ``gripper.table_clearance_m + pick.table_margin_m`` above the table;
    refused when that leaves less than ``top_margin_m`` of face above the pad point.

    Raised pose: the wrist ``pre_half_width_m`` out to the side (further if the box is wider), ``approach_raise_m``
    above the contact height and at most ``pre_wrist_x_m`` forward, pulled back until every hand point is twice
    ``raise_edge_gap_m`` behind ``edge_x``: the hands come up beside the body, in front of the table edge.

    Example (a 0.28 m wide, 0.20 m tall box on a table at 0.90 m, its near face 0.38 m ahead):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> g = clamp_geometry([0.455, 0.0, 1.00], 0.0, [0.15, 0.28, 0.20], 1.10, 0.90, cfg)
        >>> g["error"], g["contact_z_m"], g["separation_m"], g["near_x_m"], g["edge_x"]
        (None, 1.06, 0.2, 0.38, 0.36)
        >>> h = g["hands"]["right"]; [np.round(h[k], 3).tolist() for k in ("contact", "open", "hand_target")]
        [[0.453, -0.1, 1.06], [0.453, -0.19, 1.06], [0.274, -0.116, 1.06]]
        >>> [clamp_geometry([0.455, 0.0, 1.0], 0.0, [0.15, w, h], 0.9 + h, 0.90, cfg)["error"]["reason"]
        ...  for w, h in ((0.12, 0.2), (0.45, 0.2), (0.28, 0.08))]
        ['object_too_narrow', 'object_too_wide', 'object_too_low']
        >>> clamp_geometry([0.455, 0.0, 1.0], np.radians(30), [0.15, 0.28, 0.2], 1.1, 0.9, cfg)["error"]["reason"]
        'object_turned'
    """
    pb, g = cfg.pick_bimanual, cfg.gripper
    ax = box_axes(extents, yaw_rad)
    w, d, what, dhat = ax["width_m"], ax["depth_m"], ax["w_hat"], ax["d_hat"]
    R = _rz(ax["yaw_rad"])
    R_up = R @ _ry(-np.radians(pb.pre_pitch_deg))  # the raised pose: fingers pointing up by pre_pitch_deg
    c = np.asarray(center, float)
    z, z_min = float(top_z) - pb.thumb_below_top_m, None
    if table_z is not None:
        f = paddle_frame(cfg, "right")
        drop = float((R @ f["offset"])[2] - (f["points"] @ R.T)[:, 2].min())  # lowest hand point below the pad point
        z_min = float(table_z) + g.table_clearance_m + cfg.pick.table_margin_m + drop
        z = max(z, z_min)
    back = min(0.0, d / 2 - pb.fingertip_inset_m - pb.fingertip_ahead_m)  # < 0: a shallow box, the hand stays back
    mid = np.array([c[0], c[1], z]) + back * dhat
    half = w / 2 - pb.squeeze_depth_m
    bottom = [np.array([c[0], c[1], float(top_z) - float(extents[2]) if table_z is None else float(table_z)])
              + sx * d / 2 * dhat + sy * w / 2 * what for sx in (-1, 1) for sy in (-1, 1)]  # fmt: skip
    near_x = float(min(b[0] for b in bottom))
    edge_x = None if table_z is None else round(near_x - g.table_edge_margin_m, 4)
    hands: dict[str, Any] = {}
    for side in SIDES:
        f, s = paddle_frame(cfg, side), _SIGN[side]
        contact = mid + s * half * what
        opened = contact + s * (pb.squeeze_depth_m + pb.approach_clearance_m) * what
        beside = opened - R @ f["offset"]  # the wrist beside the box; raised: pulled back, at least as wide, pitched up
        x = pb.pre_wrist_x_m
        if edge_x is not None:  # every hand point behind the table edge until the hand is up
            x = min(x, float(edge_x) - 2 * pb.raise_edge_gap_m - float((f["points"] @ R_up.T)[:, 0].max()))
        raised = np.array([x, s * max(pb.pre_half_width_m, s * beside[1]), z + pb.approach_raise_m])
        hands[side] = {"contact": contact, "open": opened, "raised": raised + R_up @ f["offset"],
                       "hand_target": contact - R @ (f["offset"] - f["origin"])}  # fmt: skip
    out = {"width_m": round(w, 4), "depth_m": round(d, 4), "yaw_rad": round(float(ax["yaw_rad"]), 4), "rotation": R,
           "raised_rotation": R_up, "near_x_m": round(near_x, 4), "edge_x": edge_x,
           "w_hat": what, "d_hat": dhat, "contact_z_m": round(z, 4), "min_contact_z_m": None if z_min is None else round(z_min, 4),
           "separation_m": round(2 * half, 4), "hand_along_depth_m": round(back, 4), "grasp_point": mid, "bottom": bottom,
           "center": c, "hands": hands, "error": None}  # fmt: skip
    if w < pb.min_width_m:
        out["error"] = {"reason": "object_too_narrow", "message": f"object is {w:.3f} m wide; two hands take "
                        f"{pb.min_width_m} m or more (pick_bimanual.min_width_m)"}  # fmt: skip
    elif w > pb.max_width_m:
        out["error"] = {"reason": "object_too_wide", "message": f"object is {w:.3f} m wide; two hands take at most "
                        f"{pb.max_width_m} m (pick_bimanual.max_width_m)"}  # fmt: skip
    elif abs(np.degrees(ax["yaw_rad"])) > pb.max_yaw_deg:
        out["error"] = {"reason": "object_turned", "message": f"object is turned {np.degrees(ax['yaw_rad']):.1f} deg; "
                        f"two hands take at most {pb.max_yaw_deg} deg (pick_bimanual.max_yaw_deg)"}  # fmt: skip
    elif z > float(top_z) - pb.top_margin_m:
        out["error"] = {"reason": "object_too_low", "message": f"object top {float(top_z):.3f} m is less than "
                        f"{pb.top_margin_m} m above the lowest safe contact height {z:.3f} m (the hands must stay "
                        f"{g.table_clearance_m + cfg.pick.table_margin_m:.3f} m above the table)"}  # fmt: skip
    return out


def pose_ik(chain: Any, q: Any, pos: Any, rot: Any, cfg: RealConfig) -> tuple[np.ndarray, float, float]:
    """One frame of arm IK with position and orientation: move ``chain``'s free joints from ``q`` (29,) until its tip
    is at ``pos`` with the wrist rotation ``rot`` (both in the pelvis frame). Damped Gauss-Newton on the residual
    ``[tip - pos, ik_rot_weight_m * (R - rot)]`` with the chain's analytic Jacobians, inside the joint limits less
    ``ik_joint_margin_rad``, at most ``ik_iters`` steps. Returns ``(q, position error in m, rotation error in deg)``.

    Example:
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> from agentic_humanoids.real.config import load_real_config
        >>> ch = ArmChain("right"); q0 = np.zeros(29); q0[[22, 25]] = -0.4, 0.8
        >>> p, R = ch.tip_pos_rot(q0)
        >>> q, e_pos, e_rot = pose_ik(ch, q0, p[0] + [0.03, -0.02, 0.05], R[0] @ _rz(0.2), load_real_config())
        >>> bool(e_pos < 1e-4), bool(e_rot < 0.05), bool(np.abs(q - q0)[:22].max() == 0.0)
        (True, True, True)
    """
    pb = cfg.pick_bimanual
    q = np.array(q, dtype=np.float64).reshape(1, -1)
    p, R = np.asarray(pos, float), np.asarray(rot, float)
    fi, w = chain.free_idx, pb.ik_rot_weight_m
    lo, hi = chain.lower + pb.ik_joint_margin_rad, chain.upper - pb.ik_joint_margin_rad

    def residual(qq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tip, r, jp, jr = chain.tip_pose_jac(qq)
        return np.concatenate([tip[0] - p, w * (r[0] - R).ravel()]), np.vstack([jp[0], w * jr[0]]), tip[0], r[0]

    def errors(tip: np.ndarray, r: np.ndarray) -> tuple[float, float]:
        return float(np.linalg.norm(tip - p)), float(np.degrees(np.arccos(np.clip((np.trace(R.T @ r) - 1) / 2, -1, 1))))

    q[0, fi] = np.clip(q[0, fi], lo, hi)
    res, jac, tip, r = residual(q)
    lam, eye = 0.02, np.eye(len(fi))
    for _ in range(pb.ik_iters):
        e_pos, e_rot = errors(tip, r)
        if e_pos < 0.1 * pb.ik_pos_tol_m and e_rot < 0.1 * pb.ik_rot_tol_deg:
            break
        qn = q.copy()
        qn[0, fi] = np.clip(q[0, fi] - np.linalg.solve(jac.T @ jac + lam**2 * eye, jac.T @ res), lo, hi)
        res_n, jac_n, tip_n, r_n = residual(qn)
        if res_n @ res_n < res @ res:
            q, res, jac, tip, r, lam = qn, res_n, jac_n, tip_n, r_n, max(lam * 0.5, 1e-4)
        else:
            lam = min(lam * 4.0, 10.0)
    return (q[0], *errors(tip, r))


def clamp_motion(geo: dict[str, Any], cfg: RealConfig) -> tuple[CanonicalMotion, dict[str, Any]]:
    """The two-hand pick up to the end of the lift, at ``pick_bimanual.fps``, for the geometry of
    :func:`clamp_geometry`. Both arms, frame by frame with :func:`pose_ik` from the bank's stance:

    1. the stance for ``hold_s``;
    2. ``raise_s``: each wrist on a straight line to the raised pose while the hand turns from hanging to fingers
       up; with a table the wrist is pulled back so that every hand point stays ``raise_edge_gap_m`` behind
       ``geo["edge_x"]`` while the fingers swing through forward;
    3. ``approach_s``: the wrist on a straight line to beside the box, the hand levelling out;
    4. ``squeeze_s``: sideways onto the faces and ``squeeze_depth_m`` past them;
    5. ``rest_s`` at rest; 6. ``lift_s``: straight up by ``lift_m``.

    Every segment is minimum jerk. Legs, pelvis and waist stay in the stance. ``contact_frame`` is the first frame at
    rest. Returns the motion and ``{"marks": {"raised", "open", "contact", "rest_end", "lift_end"}`` (frames),
    ``"ik": {"max_pos_err_m", "max_rot_err_deg", "worst": [side, frame], "passed"}, "pelvis_height_m"}``; ``passed`` is
    False when a frame misses its pose by more than ``ik_pos_tol_m`` / ``ik_rot_tol_deg`` (out of reach).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> m, made = clamp_motion(clamp_geometry([0.455, 0.0, 1.00], 0.0, [0.15, 0.28, 0.20], 1.10, 0.90, cfg), cfg)
        >>> made["marks"], m.contact_frame, m.num_frames, made["ik"]["passed"]
        ({'raised': 39, 'open': 63, 'contact': 78, 'rest_end': 84, 'lift_end': 104}, 78, 107, True)
        >>> float(np.ptp(m.q[:, :15], axis=0).max())                        # legs and waist never move
        0.0
    """
    from agentic_humanoids.adapter.fk import effector_pos
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.real.capture import dc_stance_q29, pelvis_pose_from_state
    from agentic_humanoids.schemas import Phase

    pb = cfg.pick_bimanual
    stance = dc_stance_q29()
    h = float(pelvis_pose_from_state(stance, [1.0, 0.0, 0.0, 0.0])[0].pos[2])
    up, R, R_up = np.array([0.0, 0.0, h]), np.asarray(geo["rotation"], float), np.asarray(geo["raised_rotation"], float)
    edge, pitch = geo.get("edge_x"), np.radians(pb.pre_pitch_deg)
    n_hold, n_raise, n_app, n_sq, n_rest, n_lift = (max(1, int(round(s * pb.fps))) for s in (
        pb.hold_s, pb.raise_s, pb.approach_s, pb.squeeze_s, pb.rest_s, pb.lift_s))  # fmt: skip
    marks = {"raised": n_hold - 1 + n_raise}
    marks["open"] = marks["raised"] + n_app
    marks["contact"] = marks["open"] + n_sq
    marks["rest_end"] = marks["contact"] + n_rest
    marks["lift_end"] = marks["rest_end"] + n_lift
    total = marks["lift_end"] + 3
    q = np.tile(stance, (total, 1))
    worst = {"max_pos_err_m": 0.0, "max_rot_err_deg": 0.0, "worst": None}
    for side in SIDES:
        f, hand = paddle_frame(cfg, side), geo["hands"][side]
        chain = ArmChain(side, tuple(f["offset"]))
        p0, r0 = chain.tip_pos_rot(stance.reshape(1, -1))
        r0 = r0[0]
        w0, w1, w2 = p0[0] - r0 @ f["offset"] + up, hand["raised"] - R_up @ f["offset"], hand["open"] - R @ f["offset"]
        path = []  # (pad point, wrist rotation) of every frame after the hold
        for s in _min_jerk(n_raise):  # the wrist on a straight line, turning; pulled back while the fingers swing past
            rot, wrist = _rot_between(r0, R_up, s), w0 + s * (w1 - w0)
            if edge is not None:
                behind = edge - pb.raise_edge_gap_m - float((f["points"] @ rot.T)[:, 0].max())
                wrist[0] = _smooth_min(wrist[0], behind, pb.raise_edge_gap_m)
            path.append((wrist + rot @ f["offset"], rot))
        for s in _min_jerk(n_app):  # the wrist on a straight line to beside the box, the hand levelling out
            rot = R @ _ry(-pitch * (1 - s))
            path.append((w1 + s * (w2 - w1) + rot @ f["offset"], rot))
        path += [(hand["open"] + s * (hand["contact"] - hand["open"]), R) for s in _min_jerk(n_sq)]
        path += [(hand["contact"], R)] * n_rest
        path += [(hand["contact"] + s * np.array([0.0, 0.0, pb.lift_m]), R) for s in _min_jerk(n_lift)]
        qk, fi = stance.copy(), chain.arm_idx
        for i, (point, rot) in enumerate(path):
            qk, e_pos, e_rot = pose_ik(chain, qk, point - up, rot, cfg)
            q[n_hold + i, fi] = qk[fi]
            if e_pos / pb.ik_pos_tol_m + e_rot / pb.ik_rot_tol_deg > (
                    worst["max_pos_err_m"] / pb.ik_pos_tol_m + worst["max_rot_err_deg"] / pb.ik_rot_tol_deg):
                worst = {"max_pos_err_m": round(e_pos, 5), "max_rot_err_deg": round(e_rot, 3), "worst": [side, n_hold + i]}
        q[marks["lift_end"] + 1:, fi] = qk[fi]
    worst["passed"] = bool(worst["max_pos_err_m"] <= pb.ik_pos_tol_m and worst["max_rot_err_deg"] <= pb.ik_rot_tol_deg)
    c = marks["contact"]
    root = np.tile(up, (total, 1))
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (total, 1))
    tip = effector_pos(q[c:c + 1], root[c:c + 1], quat[c:c + 1], "right_rubber_hand")[0]
    m = CanonicalMotion.standing(total, fps=pb.fps, pelvis_height_m=h).copy(
        q=q.astype(np.float32), contact_frame=c, end_effector="right_rubber_hand",
        phases=[Phase("hold", 0, n_hold), Phase("reach", n_hold, c), Phase("contact", c, marks["rest_end"] + 1),
                Phase("retract", marks["rest_end"] + 1, total)],
        target={"world": tip.tolist(), "robot_base": tip.tolist(), "pelvis": (tip - up).tolist()},
        provenance={"source": "real.pick_bimanual.clamp_motion", "variant": "stand", "hands": "both"})  # fmt: skip
    return m, {"marks": marks, "ik": worst, "pelvis_height_m": round(h, 4)}


def squeeze_estimate(q_contact: Any, geo: dict[str, Any], cfg: RealConfig) -> dict[str, Any]:
    """What the commanded squeeze would press with if each arm joint were a spring of the deploy's position gain
    (``pick_bimanual.arm_kp_nm_per_rad``) about the reference. AN ESTIMATE FROM GAINS, NOT A MEASUREMENT: the policy
    sets the joint targets and may push more or less than the reference; nothing on the robot reads this force.

    With ``J`` the pad point's position Jacobian at the contact pose, an arm's compliance is ``C = J K^-1 J^T``. Along
    the palm normal ``n`` it gives way by ``n.C.n`` per newton if the pad may slide on the face (the soft bound) and
    by ``1 / (n.C^-1.n)`` if it may not (the stiff bound). Two arms pressing on one rigid box share one force:
    ``F = 2 * depth / (c_left + c_right)``. The box stays between the pads while ``2 * friction * F >= mass * g``.

    Returns ``depth_m`` (per hand), ``separation_m``, ``stiffness_n_per_m`` (per hand, ``[soft, stiff]``), ``force_n``
    and ``holds_kg`` (``[soft, stiff]``, at ``assumed_friction``).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> geo = clamp_geometry([0.455, 0.0, 1.00], 0.0, [0.15, 0.28, 0.20], 1.10, 0.90, cfg)
        >>> m, _ = clamp_motion(geo, cfg)
        >>> e = squeeze_estimate(m.q[m.contact_frame], geo, cfg)
        >>> e["depth_m"], 1.5 < e["force_n"][0] < e["force_n"][1] < 5.0, 0.15 < e["holds_kg"][0] < e["holds_kg"][1] < 0.5
        (0.04, True, True)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    pb = cfg.pick_bimanual
    q = np.asarray(q_contact, float).reshape(1, -1)
    soft, stiff, per = 0.0, 0.0, {}
    for side in SIDES:
        f = paddle_frame(cfg, side)
        jac = ArmChain(side, tuple(f["offset"])).tip_pos_jac(q)[1][0]
        comp = jac @ np.diag(1.0 / np.asarray(pb.arm_kp_nm_per_rad, float)) @ jac.T
        n = np.asarray(geo["rotation"], float) @ f["normal"]
        c_soft, c_stiff = float(n @ comp @ n), float(1.0 / (n @ np.linalg.solve(comp, n)))
        soft, stiff = soft + c_soft, stiff + c_stiff
        per[side] = [round(1.0 / c_soft, 1), round(1.0 / c_stiff, 1)]
    force = [2 * pb.squeeze_depth_m / soft, 2 * pb.squeeze_depth_m / stiff]
    return {"depth_m": pb.squeeze_depth_m, "separation_m": geo["separation_m"], "stiffness_n_per_m": per,
            "force_n": [round(v, 2) for v in force], "assumed_friction": pb.assumed_friction,
            "holds_kg": [round(2 * pb.assumed_friction * v / _G, 3) for v in force],
            "basis": "joint position gains about the reference; not measured"}  # fmt: skip


def with_set_down(motion: CanonicalMotion, lift_end: int, hold_frames: int, settle_frames: int) -> tuple[CanonicalMotion, dict[str, Any]]:
    """Continue ``motion`` (which ends lifted) with the lifted hold, the lift played backwards (the box is set down
    where it stood), a rest with the squeeze still on, and the approach played backwards (the hands open sideways,
    then go back the way they came). No frame is new: the way back is the way in. Returns the motion (same contact
    frame, ends in its first pose) and ``{"lift_end_frame", "lower_frames": [first, last], "settle_frames": [first,
    last], "retreat_frames": [first, last]}``.

    Example (the shoulder goes 0 -> -1 rad to the contact at frame 40, then 0.2 rad further for the "lift"):
        >>> m = CanonicalMotion.standing(63, fps=50.0)
        >>> q = m.q.copy(); q[:, 22] = np.r_[np.linspace(0.0, -1.0, 41), np.linspace(-1.0, -1.2, 21)[1:], [-1.2] * 2]
        >>> r, info = with_set_down(m.copy(q=q, contact_frame=40), 60, 10, 5)
        >>> info
        {'lift_end_frame': 60, 'lower_frames': [71, 90], 'settle_frames': [91, 95], 'retreat_frames': [96, 135]}
        >>> r.num_frames, [round(float(r.q[i, 22]), 2) for i in (60, 70, 90, 95, 135)]
        (136, [-1.2, -1.2, -1.0, -1.0, 0.0])
    """
    c, top = int(motion.contact_frame or 0), int(lift_end)
    idx = np.concatenate([np.arange(top + 1), np.full(hold_frames, top), np.arange(top - 1, c - 1, -1),
                          np.full(settle_frames, c), np.arange(c - 1, -1, -1)]).astype(int)  # fmt: skip
    a = top + hold_frames + 1
    b = a + (top - c) - 1
    out = motion.copy(q=motion.q[idx], root_pos=motion.root_pos[idx], root_quat=motion.root_quat[idx], phases=[])
    return out, {"lift_end_frame": top, "lower_frames": [a, b], "settle_frames": [b + 1, b + settle_frames],
                 "retreat_frames": [b + settle_frames + 1, len(idx) - 1]}  # fmt: skip


def clamp_checks(arrays: dict[str, np.ndarray], info: dict[str, Any], geo: dict[str, Any], cfg: RealConfig,
                 table_z: float | None = None) -> dict[str, Any]:  # fmt: skip
    """Checks of an exported two-hand pick that a one-hand pick does not need; ``{"metrics", "failures"}``.

    From the wrist poses of the exported frames (``info`` has ``grasp_frame``, ``squeeze_frames``, ``lift_end_frame``,
    ``lower_frames``):

    * ``contact_err_m``: each pad point against its planned contact point at the grasp frame (``pick.grasp_tol_m``);
    * ``palm_tilt_deg``: each palm normal against the box's width axis there (``max_palm_tilt_deg``);
    * ``separation_change_m``: how far the distance between the pad points strays from the commanded one from the
      grasp frame to the end of the set-down (``max_separation_change_m``): the squeeze must not open or tighten;
    * ``min_side_gap_m``: the smallest gap between a pad plane and its face before the squeeze starts, while the
      fingertips are past the box's near face (``approach_clearance_m`` less ``pick.grasp_tol_m``): the fingers must
      come in beside the box, not into it;
    * ``min_object_table_clearance_m``: the box's bottom, fixed to each wrist from the grasp frame, from the end of the
      lift until it is lowered again (``pick.object_clearance_m``).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> geo = clamp_geometry([0.455, 0.0, 1.00], 0.0, [0.15, 0.28, 0.20], 1.10, 0.90, cfg)
        >>> a, i, s = export_bimanual(*clamp_motion(geo, cfg), geo, cfg, 0.90)
        >>> c = clamp_checks(a, i, geo, cfg, 0.90)
        >>> c["failures"], c["metrics"]["separation_m"], c["metrics"]["min_side_gap_m"] >= 0.045
        ([], 0.2, True)
        >>> c["metrics"]["min_object_table_clearance_m"] > 0.05
        True
    """
    from agentic_humanoids.frames.pose import quat_to_mat
    from agentic_humanoids.real.export import FPS, SONIC_BODIES

    p, pb = cfg.pick, cfg.pick_bimanual
    what, dhat, ctr = np.asarray(geo["w_hat"], float), np.asarray(geo["d_hat"], float), np.asarray(geo["center"], float)
    g, (s0, _), top = int(info["grasp_frame"]), info["squeeze_frames"], int(info["lift_end_frame"])
    low0, low1 = info["lower_frames"]
    pads, met, fails = {}, {"contact_err_m": {}, "palm_tilt_deg": {}}, []
    near = float(ctr @ dhat) - geo["depth_m"] / 2
    gap = np.inf
    for side in SIDES:
        f = paddle_frame(cfg, side)
        j = SONIC_BODIES.index(f"{side}_wrist_yaw_link")
        pos = arrays["body_pos_w"][:, j].astype(float)
        rot = np.stack([quat_to_mat(v) for v in arrays["body_quat_w"][:, j].astype(float)])
        pads[side] = pos + rot @ f["offset"]
        err = float(np.linalg.norm(pads[side][g] - geo["hands"][side]["contact"]))
        tilt = float(np.degrees(np.arccos(np.clip(-_SIGN[side] * (rot[g] @ f["normal"]) @ what, -1, 1))))
        met["contact_err_m"][side], met["palm_tilt_deg"][side] = round(err, 4), round(tilt, 2)
        if err > p.grasp_tol_m:
            fails.append(f"{side} pad point {err:.3f} m from its contact point (> pick.grasp_tol_m {p.grasp_tol_m})")
        if tilt > pb.max_palm_tilt_deg:
            fails.append(f"{side} palm {tilt:.1f} deg off the box face (> pick_bimanual.max_palm_tilt_deg {pb.max_palm_tilt_deg})")
        beside = (pads[side][:s0] + pb.fingertip_ahead_m * rot[:s0, :, 0]) @ dhat > near
        if beside.any():
            gap = min(gap, float((_SIGN[side] * ((pads[side][:s0] - ctr) @ what) - geo["width_m"] / 2)[beside].min()))
    sep = (pads["left"][g:low1 + 1] - pads["right"][g:low1 + 1]) @ what
    change = float(np.abs(sep - geo["separation_m"]).max())
    met.update(separation_m=round(float(sep[0]), 4), separation_change_m=round(change, 4),
               min_side_gap_m=None if not np.isfinite(gap) else round(gap, 4))  # fmt: skip
    if change > pb.max_separation_change_m:
        fails.append(f"the distance between the hands changes by {change:.3f} m while the box is held "
                     f"(> pick_bimanual.max_separation_change_m {pb.max_separation_change_m})")  # fmt: skip
    if np.isfinite(gap) and gap < pb.approach_clearance_m - p.grasp_tol_m:
        fails.append(f"a hand comes in {gap:.3f} m beside the box face (needs >= {pb.approach_clearance_m - p.grasp_tol_m:.3f} m)")
    if table_z is not None:
        held = {k: arrays[k][:low0] for k in ("body_pos_w", "body_quat_w")}
        ocs = [held_object_clearance(held, g, top, geo["bottom"], table_z, side, geo["edge_x"]) for side in SIDES]
        ocs = [o for o in ocs if o["min_clearance_m"] is not None]
        oc = min(ocs, key=lambda o: o["min_clearance_m"]) if ocs else None
        met["min_object_table_clearance_m"] = None if oc is None else oc["min_clearance_m"]
        if oc is not None and oc["min_clearance_m"] < p.object_clearance_m:
            fails.append(f"held object {oc['min_clearance_m']:.3f} m above the table at {oc['frame'] / FPS:.2f} s "
                         f"(point {oc['point']}; needs >= {p.object_clearance_m} m)")  # fmt: skip
    return {"metrics": met, "failures": fails}


def export_bimanual(motion: CanonicalMotion, made: dict[str, Any], geo: dict[str, Any], cfg: RealConfig,
                    table_z: float | None = None) -> tuple[dict, dict, dict]:  # fmt: skip
    """Export a two-hand pick (``motion`` and ``made`` from :func:`clamp_motion`) and check it; ``(arrays, info,
    safety)`` as ``real.pick.export_pick``.

    ``real.pick.slowed_50hz`` -> :func:`with_set_down` (``hold_lifted_s``, ``set_down_settle_s``) ->
    ``real.pick.with_dwell`` (``pick_bimanual.dwell_s`` at the contact frame, ``pick.dwell_ease_s``) ->
    ``sonic_arrays`` -> ``safety_check`` with the envelopes of both hands over the table (which starts ``gripper.table_edge_margin_m``
    before the box's nearest corner) -> :func:`clamp_checks`. As
    for the one-hand pick, a joint-speed-only failure is exported once more with a larger slow-down (at most 3).

    ``info`` adds ``grasp_frame`` / ``grasp_time_s`` (first still frame, the squeeze is on), ``dwell_frames``,
    ``press_frame`` / ``press_time_s`` (middle of the dwell, what the sim gate looks at), ``squeeze_frames`` (the
    sideways move onto the faces), ``lift_end_frame``, ``lower_frames``, ``release_frame`` / ``release_time_s`` (first
    frame with the box back on the table) and ``retreat_frames`` (from the hands opening to the first pose).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> geo = clamp_geometry([0.455, 0.0, 1.00], 0.0, [0.15, 0.28, 0.20], 1.10, 0.90, cfg)
        >>> a, i, s = export_bimanual(*clamp_motion(geo, cfg), geo, cfg, 0.90)
        >>> s["passed"], i["dwell_frames"][1] - i["grasp_frame"] == round(cfg.pick_bimanual.dwell_s * 50)
        (True, True)
        >>> i["squeeze_frames"][1] <= i["grasp_frame"] < i["lift_end_frame"] < i["lower_frames"][0] < i["release_frame"] < i["retreat_frames"][0]
        True
    """
    from agentic_humanoids.real.executor import table_check_args
    from agentic_humanoids.real.export import FPS, safety_check, sonic_arrays

    p, pb, marks = cfg.pick, cfg.pick_bimanual, made["marks"]
    tk = table_check_args(cfg, table_z, geo["near_x_m"], hand_closed=False)
    # safety_check puts one point set on every arm it checks: both hands' envelopes on each wrist (a superset)
    tk.update(hand_points=np.vstack([paddle_frame(cfg, s)["points"] for s in SIDES]).tolist(), table_check_arms=SIDES)
    ecfg = cfg.export.model_copy(update={"slow_down_factor": 1.0, "motion_name": p.motion_name})

    def run(factor: float) -> tuple[dict, dict, dict]:
        m = slowed_50hz(motion, factor)
        at = {k: min(int(round(v / float(motion.fps) * max(factor, 1.0) * FPS)), m.num_frames - 1) for k, v in marks.items()}
        m, sd = with_set_down(m, at["lift_end"], int(round(pb.hold_lifted_s * FPS)), int(round(pb.set_down_settle_s * FPS)))
        m, dw = with_dwell(m, pb.dwell_s, p.dwell_ease_s, {"open": at["open"], "top": sd["lift_end_frame"],
                           "low0": sd["lower_frames"][0], "low1": sd["lower_frames"][1], "rel": sd["settle_frames"][0],
                           "r0": sd["retreat_frames"][0], "r1": sd["retreat_frames"][1]})  # fmt: skip
        arrays, info = sonic_arrays(m, ecfg)
        t0 = info["task_frames"][0]
        a, b = (t0 + v for v in dw["dwell_frames"])
        mid, mk = (a + b) // 2, {k: t0 + v for k, v in dw["marks"].items()}
        info.update(slow_down_factor=factor, grasp_frame=a, grasp_time_s=round(a / FPS, 3), dwell_frames=[a, b],
                    dwell_s=dw["dwell_s"], press_frame=mid, press_time_s=round(mid / FPS, 3),
                    squeeze_frames=[mk["open"], a], lift_end_frame=mk["top"], lower_frames=[mk["low0"], mk["low1"]],
                    release_frame=mk["rel"], release_time_s=round(mk["rel"] / FPS, 3), retreat_frames=[mk["r0"], mk["r1"]])  # fmt: skip
        safety = safety_check(arrays, info, cfg.safety, **tk)
        extra = clamp_checks(arrays, info, geo, cfg, table_z)
        safety["metrics"].update(extra["metrics"])
        safety["failures"].extend(extra["failures"])
        safety["passed"] = not safety["failures"]
        return arrays, info, safety

    f0 = float(cfg.export.slow_down_factor)
    arrays, info, safety = run(f0)
    lim, v = cfg.safety.max_joint_speed_rad_s, safety["metrics"]["max_joint_speed_rad_s"]
    if safety["failures"] and all(x.startswith("joint speed") for x in safety["failures"]) and f0 < 3.0:
        f = min(3.0, round(f0 * v / lim * 1.05 + 0.05, 1))
        arrays, info, safety = run(f)
        safety["note"] = f"slow-down raised from {f0} to {f} (peak joint speed {v:.2f} rad/s)"
    return arrays, info, safety


def clamp_schedule(info: dict[str, Any], cfg: RealConfig) -> dict[str, Any]:
    """``hand_schedule.json`` of a two-hand pick step, in the format of ``real.pick.hand_schedule``: both hands open
    before the motion; at the grasp frame a ``grasp`` on each hand with ``"grasp": "<pick_bimanual.grasp_type>"``
    (``real.hand_skill_plan.add_to_schedule``); with ``pick_bimanual.release`` a ``release`` on each hand at the release
    frame (the box is back on the table; ``inspire_hand.py track`` then reports the lowest force it saw while holding).
    ``pick_bimanual.hand_actions: false`` leaves the timed actions out: the hands stay open paddles throughout.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> info = {"num_frames": 1700, "duration_s": 34.0, "grasp_frame": 620, "release_frame": 1100}
        >>> s = clamp_schedule(info, load_real_config())
        >>> s["arm"], s["before"], [(a["frame"], a["hand"], a["action"], a.get("grasp")) for a in s["actions"]]
        ('both', [{'hand': 'left', 'action': 'open'}, {'hand': 'right', 'action': 'open'}], [(620, 'left', 'grasp', 'clamp'), (620, 'right', 'grasp', 'clamp'), (1100, 'left', 'release', None), (1100, 'right', 'release', None)])
        >>> s["actions"][0]
        {'t_s': 12.4, 'frame': 620, 'hand': 'left', 'action': 'grasp', 'grasp': 'clamp'}
    """
    from agentic_humanoids.real.export import FPS
    from agentic_humanoids.real.hand_skill_plan import add_to_schedule, build_hand_step

    pb = cfg.pick_bimanual
    sched = {"version": 1, "motion": cfg.pick.motion_name, "fps": int(FPS), "frames": int(info["num_frames"]),
             "duration_s": float(info["duration_s"]), "arm": "both",
             "before": [{"hand": s, "action": "open"} for s in SIDES], "actions": []}  # fmt: skip
    if not pb.hand_actions:
        return sched
    close = build_hand_step("close_hand", grasp=pb.grasp_type, when="at_contact")
    sched = add_to_schedule(sched, close, frame=int(info["grasp_frame"]))
    if pb.release:
        sched = add_to_schedule(sched, build_hand_step("open_hand", hand="both", when="at_contact"), frame=int(info["release_frame"]))
    return sched
