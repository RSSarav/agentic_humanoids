"""Planted-feet version of a whole-body clip: keep its crouch and upper body, drop its steps.

DreamControl's ground picks walk in, crouch, grasp and step back out, all in one clip. SONIC tracks the steps but not
where the pelvis ends up (sim gate, 2026-12-09: 0.22-0.37 m sideways drift, 13-15 deg turn over the top-grasp clip's
0.65 m walk-in), so the hand missed the grasp point by about 0.3 m. The robot instead walks with SONIC's planner (leg
odometry stops it, ``g1_task.sh run`` re-plans from the camera) and then plays this planted clip:
stand -> crouch -> grasp (held ``grasp_hold_s``) -> stand, with both feet fixed at the controller's standing stance.

How (:func:`plant_feet`):

1. The crouch window: the frames around the grasp where the clip's pelvis is more than ``crouch_start_dz_m`` below its
   standing height, plus ``margin_s`` on each side.
2. Pelvis: its pose relative to the feet moves from the standing pose (controller default) to the clip's grasp-frame pose
   relative to *its* feet, weighted by how deep the clip is crouched at each frame (the clip's timing, without its steps).
3. Waist and arms: the clip's own joint angles, ramped in from (and out to) the standing pose over ``upper_ramp_s``.
4. Legs: re-solved every frame (damped least squares on the 12 leg joints, batched over frames) so both ankle-roll links
   stay exactly at their standing poses (position and orientation).
5. Balance (``cfg.balance``): the clip itself is not balanced at its grasp (DreamControl's top grasp stands on one foot
   there, CoM 0.11 m ahead of it), so the pelvis pose at the grasp frame is moved (shift back/forward, height, pitch;
   Nelder-Mead) until the CoM sits ``com_target_x_m`` ahead of the ankles, keeping the hand near the clip's grasp height;
   the offset is scaled by the crouch weight over the motion. ``provenance["planted"]["balance"]`` reports it.

``time_scale``: the export's slow-down factor, so ``grasp_hold_s`` is the hold on the robot.

Example (a synthetic "crouch" with steps: the planted result keeps both feet still):
    >>> import numpy as np
    >>> from agentic_humanoids.real.config import load_real_config
    >>> m = _demo_clip()
    >>> p = plant_feet(m, PlantCfg(), load_real_config().export.controller_default_q_mj)
    >>> report = p.provenance["planted"]; report["max_foot_error_m"] < 1e-3, report["min_pelvis_z_m"] < 0.72
    (True, True)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
from agentic_humanoids.frames import mat_to_quat, quat_to_mat
from agentic_humanoids.schemas import CanonicalMotion, Phase
from agentic_humanoids.real.config import PlantCfg
from agentic_humanoids.schemas.g1 import JOINT_LOWER, JOINT_UPPER

__all__ = ["PlantCfg", "plant_feet", "solve_legs", "balance_offset"]

_FEET = [BODY_NAMES.index("left_ankle_roll_link"), BODY_NAMES.index("right_ankle_roll_link")]
_LEGS = list(range(12))


def _vee(m: np.ndarray) -> np.ndarray:
    return np.stack([m[..., 2, 1], m[..., 0, 2], m[..., 1, 0]], axis=-1)


def _rot_err(R_tgt: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Small-angle rotation (world frame) from ``R`` to ``R_tgt``: 0.5 * vee(Rt R^T - R Rt^T)."""
    A = np.einsum("...ij,...kj->...ik", R_tgt, R)
    return 0.5 * _vee(A - np.swapaxes(A, -1, -2))


def _feet(q: np.ndarray, rp: np.ndarray, rq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos, rot = fk_bodies(q, rp, rq)
    return pos[:, _FEET], rot[:, _FEET]


def solve_legs(q: np.ndarray, root_pos: np.ndarray, root_quat: np.ndarray, foot_pos: np.ndarray, foot_rot: np.ndarray,
               cfg: PlantCfg = PlantCfg()) -> tuple[np.ndarray, float]:  # fmt: skip
    """Leg joints (``q[:, :12]``) that put both ankle-roll links at ``foot_pos`` (2, 3) / ``foot_rot`` (2, 3, 3) for the
    given pelvis poses; the other joints are kept. Returns ``(q, max foot position error m)``.

    Example (lower the pelvis 5 cm over a standing pose: the knees bend, the feet stay):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> qd = np.asarray(load_real_config().export.controller_default_q_mj)[None]
        >>> rp, rq = np.array([[0.0, 0.0, 0.75]]), np.array([[1.0, 0.0, 0.0, 0.0]])
        >>> fp, fr = _feet(qd, rp, rq)
        >>> q, err = solve_legs(qd.copy(), rp - [0, 0, 0.05], rq, fp[0], fr[0])
        >>> bool(err < 1e-3), bool(q[0, 3] > qd[0, 3])
        (True, True)
    """
    q = np.array(q, dtype=np.float64)
    T = len(q)
    lo, hi = JOINT_LOWER[_LEGS] + cfg.joint_margin_rad, JOINT_UPPER[_LEGS] - cfg.joint_margin_rad
    h = 1e-5
    err = np.inf
    for _ in range(cfg.ik_iters):
        batch = np.concatenate([q] + [q + h * np.eye(29)[k] for k in _LEGS])
        P, R = _feet(batch, np.tile(root_pos, (13, 1)), np.tile(root_quat, (13, 1)))
        P, R = P.reshape(13, T, 2, 3), R.reshape(13, T, 2, 3, 3)
        e_pos = foot_pos[None] - P[0]
        e = np.concatenate([e_pos, _rot_err(foot_rot[None], R[0])], axis=-1).reshape(T, 12)
        err = float(np.linalg.norm(e_pos, axis=-1).max())
        if err < cfg.ik_tol_m:
            break
        dP = (P[1:] - P[:1]) / h  # (12, T, 2, 3)
        dW = _rot_err(R[1:], R[:1]) / h
        J = np.concatenate([dP, dW], axis=-1).reshape(12, T, 12).transpose(1, 2, 0)  # (T, 12 res, 12 joints)
        JT = np.swapaxes(J, 1, 2)
        dq = np.linalg.solve(JT @ J + cfg.ik_damping * np.eye(12), (JT @ e[..., None]))[..., 0]
        q[:, _LEGS] = np.clip(q[:, _LEGS] + dq, lo, hi)
    P, _ = _feet(q, root_pos, root_quat)
    return q, float(np.linalg.norm(foot_pos[None] - P, axis=-1).max())


def _stance_frame(feet_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Origin (feet midpoint on the floor) and yaw rotation (x forward, perpendicular to right->left) of a stance."""
    o = np.array([feet_pos[:, 0].mean(), feet_pos[:, 1].mean(), 0.0])
    left = feet_pos[0, :2] - feet_pos[1, :2]
    yaw = np.arctan2(left[1], left[0]) - np.pi / 2.0
    c, s = np.cos(yaw), np.sin(yaw)
    return o, np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _slerp_R(Ra: np.ndarray, Rb: np.ndarray, w: float) -> np.ndarray:
    qa, qb = mat_to_quat(Ra), mat_to_quat(Rb)
    qb = qb if float(np.dot(qa, qb)) >= 0 else -qb
    ang = float(np.arccos(np.clip(np.dot(qa, qb), -1.0, 1.0)))
    if ang < 1e-9:
        return Ra.copy()
    q = (np.sin((1 - w) * ang) * qa + np.sin(w * ang) * qb) / np.sin(ang)
    return quat_to_mat(q / np.linalg.norm(q))


def _min_jerk(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10 - 15 * x + 6 * x**2)


def _pitch_about(S: np.ndarray, th: float) -> np.ndarray:
    c, s = np.cos(th), np.sin(th)
    return S @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]) @ S.T


def balance_offset(q: np.ndarray, rp: np.ndarray, R: np.ndarray, o_s: np.ndarray, S_s: np.ndarray, fp: np.ndarray,
                   fr: np.ndarray, ee: str, cfg: PlantCfg, extra_mass: float = 0.0) -> dict[str, Any]:  # fmt: skip
    """Pelvis offset ``(dx, dz, pitch)`` (stance frame; m, m, rad) for one pose so its CoM is ``cfg.com_target_x_m``
    ahead of the stance origin with both feet at ``fp``/``fr``; legs re-solved. Returns the offset and before/after.

    Example (a standing pose is already balanced: the offset stays small):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> qd = np.asarray(load_real_config().export.controller_default_q_mj, float)
        >>> rp, R = np.array([0.0, 0.0, 0.757]), np.eye(3)
        >>> fp, fr = _feet(qd[None], rp[None], np.array([[1.0, 0, 0, 0]]))
        >>> o, S = _stance_frame(fp[0])
        >>> r = balance_offset(qd, rp, R, o, S, fp[0], fr[0], "right_rubber_hand", PlantCfg())
        >>> bool(abs(r["com_x_after_m"] - 0.035) < 0.005), bool(abs(r["dx_m"]) < 0.1)
        (True, True)
    """
    from scipy.optimize import minimize

    from agentic_humanoids.adapter.fk import fk_positions
    from agentic_humanoids.real.balance import com_positions

    q0, _ = solve_legs(q[None].copy(), rp[None], mat_to_quat(R)[None], fp, fr, cfg)  # every try starts from these legs

    def pose(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        p = rp + S_s @ np.array([x[0], 0.0, x[1]])
        Rn = _pitch_about(S_s, float(x[2])) @ R
        qn, err = solve_legs(q0.copy(), p[None], mat_to_quat(Rn)[None], fp, fr, cfg)
        return qn, p, mat_to_quat(Rn), err

    def measure(x: np.ndarray) -> tuple[float, np.ndarray, float, np.ndarray]:
        qn, p, rq, err = pose(x)
        com = S_s.T @ (com_positions(qn, p[None], rq[None], extra_mass)[0] - o_s)
        hand = S_s.T @ (fk_positions(qn, p[None], rq[None], [ee])[0, 0] - o_s)
        return float(com[0]), hand, err, qn

    _, hand0, _, _ = measure(np.zeros(3))
    com0 = measure(np.zeros(3))[0]

    def cost(x: np.ndarray) -> float:
        if abs(x[0]) > cfg.max_shift_m or abs(x[1]) > cfg.max_shift_m or abs(x[2]) > 1.0:
            return 1e9
        if rp[2] + x[1] < cfg.min_pelvis_z_m:  # no deeper squat than this
            return 1e6 * (1.0 + cfg.min_pelvis_z_m - rp[2] - x[1])
        cx, hand, err, _ = measure(x)
        return float(((cx - cfg.com_target_x_m) / 0.005) ** 2 + (max(0.0, hand[2] - hand0[2]) / cfg.hand_z_tol_m) ** 2
                     + ((hand[0] - hand0[0]) / cfg.hand_x_tol_m) ** 2 + (err / 0.002) ** 2 + float(x @ x))  # fmt: skip

    r = minimize(cost, np.zeros(3), method="Nelder-Mead",
                 options={"xatol": 1e-3, "fatol": 1e-2, "maxiter": 300, "initial_simplex": np.array(
                     [[0, 0, 0], [-0.08, 0, 0], [0, -0.05, 0], [0, 0, -0.2]], float)})  # fmt: skip
    cx, hand, err, _ = measure(r.x)
    return {"dx_m": round(float(r.x[0]), 4), "dz_m": round(float(r.x[1]), 4), "pitch_rad": round(float(r.x[2]), 4),
            "com_x_before_m": round(com0, 4), "com_x_after_m": round(cx, 4), "hand_before_m": np.round(hand0, 4).tolist(),
            "hand_after_m": np.round(hand, 4).tolist(), "foot_error_m": round(err, 6), "evals": int(r.nfev)}  # fmt: skip


def plant_feet(m: CanonicalMotion, cfg: PlantCfg, standing_q: Any, time_scale: float = 1.0,
               wrist_extra_mass_kg: float = 0.0, lift_hold_s: float | None = None) -> CanonicalMotion:  # fmt: skip
    """Stand -> crouch -> grasp (held) -> stand with both feet fixed at ``standing_q``'s stance (see the module doc).

    The result starts and ends exactly at ``standing_q`` with the pelvis at xy 0, yaw 0 above the stance (robot_base);
    ``provenance["planted"]`` reports the window, the solve error and the crouch depth.

    ``lift_hold_s``: for a clip that ends holding the object (DreamControl's two-hand pick): play the approach, the
    grasp hold, the clip from the grasp to its end (the lift), hold there ``lift_hold_s``, then the same frames
    backwards (set down, hold, back out); the contact phase covers grasp to set-down.
    """
    fps = float(m.fps)
    T = len(m.q)
    c = int(m.contact_frame)
    qd = np.asarray(standing_q, np.float64)
    z = m.root_pos[:, 2].astype(float)
    z_stand = float(np.median(z[: max(2, int(0.5 * fps))]))
    low = z < z_stand - cfg.crouch_start_dz_m
    a = c
    while a > 0 and low[a - 1]:
        a -= 1
    b = c
    while b < T - 1 and low[b + 1]:
        b += 1
    mg = int(round(cfg.margin_s * fps))
    a, b = max(0, a - mg), min(T - 1, b + mg)
    hold = int(round(cfg.grasp_hold_s * fps / max(time_scale, 1e-6)))  # seconds on the robot (after the slow-down)
    if lift_hold_s is None:
        idx = np.concatenate([np.arange(a, c + 1), np.full(hold, c), np.arange(c + 1, b + 1)])
        contact_end = (c - a) + hold + 1
    else:
        lh = int(round(lift_hold_s * fps / max(time_scale, 1e-6)))
        up, app = np.arange(c + 1, T), np.arange(a, c + 1)
        idx = np.concatenate([app, np.full(hold, c), up, np.full(lh, T - 1), up[::-1], np.full(hold, c), app[::-1]])
        contact_end = (c - a) + hold + len(up) + lh + len(up) + hold + 1
    n = len(idx)
    c_new = c - a  # the first grasp frame (the hand stays there for ``hold`` frames)

    # standing stance: controller default, pelvis at xy 0, yaw 0, soles on the floor
    from agentic_humanoids.real.capture import pelvis_pose_from_state

    h0 = pelvis_pose_from_state(qd, [1.0, 0.0, 0.0, 0.0])[0].pos[2]
    rp0, rq0 = np.array([[0.0, 0.0, h0]]), np.array([[1.0, 0.0, 0.0, 0.0]])
    fp, fr = _feet(qd[None], rp0, rq0)
    fp, fr = fp[0], fr[0]
    o_s, S_s = _stance_frame(fp)
    rel_s_p, rel_s_R = S_s.T @ (rp0[0] - o_s), S_s.T

    # the clip's grasp-frame pelvis pose relative to its own stance
    cp, cr = _feet(m.q[c : c + 1].astype(float), m.root_pos[c : c + 1].astype(float), m.root_quat[c : c + 1].astype(float))
    o_c, S_c = _stance_frame(cp[0])
    Rc = quat_to_mat(m.root_quat[c].astype(float))
    rel_c_p, rel_c_R = S_c.T @ (m.root_pos[c].astype(float) - o_c), S_c.T @ Rc

    w = np.clip((z_stand - z[idx]) / max(z_stand - z[c], 1e-6), 0.0, 1.0)
    w[: c_new + 1] = np.maximum.accumulate(w[: c_new + 1])  # crouch monotonically down to the grasp
    w[c_new : c_new + hold + 1] = 1.0
    rp = np.stack([o_s + S_s @ (rel_s_p + wi * (rel_c_p - rel_s_p)) for wi in w])
    rq = np.stack([mat_to_quat(S_s @ _slerp_R(rel_s_R, rel_c_R, float(wi))) for wi in w])

    nr = max(1, int(round(cfg.upper_ramp_s * fps)))
    t = np.arange(n, dtype=float)
    u = _min_jerk(np.minimum(t / nr, (n - 1 - t) / nr))
    q = np.tile(qd, (n, 1))
    q[:, 12:] = qd[12:] + u[:, None] * (m.q[idx, 12:].astype(float) - qd[12:])
    q[:, _LEGS] = m.q[idx][:, _LEGS] * 0.0 + qd[_LEGS]  # warm start: standing legs
    bal = None
    if cfg.balance:
        bal = balance_offset(q[c_new], rp[c_new], quat_to_mat(rq[c_new]), o_s, S_s, fp, fr, m.end_effector or "right_rubber_hand",
                             cfg, wrist_extra_mass_kg)  # fmt: skip
        for i, wi in enumerate(w):
            rp[i] = rp[i] + wi * (S_s @ np.array([bal["dx_m"], 0.0, bal["dz_m"]]))
            rq[i] = mat_to_quat(_pitch_about(S_s, wi * bal["pitch_rad"]) @ quat_to_mat(rq[i]))
    q, err = solve_legs(q, rp, rq, fp, fr, cfg)
    q[0], q[-1] = qd, qd
    rp[0], rp[-1], rq[0], rq[-1] = rp0[0], rp0[0], rq0[0], rq0[0]

    phases = [Phase("hold", 0, 1), Phase("reach", 1, max(2, c_new)), Phase("contact", c_new, contact_end),
              Phase("retract", contact_end, n)]  # fmt: skip
    prov = {**dict(m.provenance or {}), "planted": {
        "source_window_frames": [int(a), int(b)], "source_grasp_frame": c, "grasp_hold_frames": hold,
        "max_foot_error_m": round(err, 6), "min_pelvis_z_m": round(float(rp[:, 2].min()), 4),
        "clip_min_pelvis_z_m": round(float(z.min()), 4), "standing_pelvis_z_m": round(float(h0), 4),
        "grasp_hold_s": round(hold / fps * time_scale, 3), "balance": bal, "contact_end_frame": int(contact_end),
        "lift_hold_s": lift_hold_s}}  # fmt: skip
    out = CanonicalMotion(q=q.astype(np.float32), root_pos=rp, root_quat=rq, fps=fps, phases=phases, contact_frame=c_new,
                          end_effector=m.end_effector, provenance=prov)  # fmt: skip
    from agentic_humanoids.motiongen.convert import ee_contact_point

    tip = ee_contact_point(out)
    out.target = {"world": tip.tolist(), "pelvis": (tip - rp[c_new]).tolist(), "robot_base": tip.tolist()}
    return out


def _demo_clip() -> CanonicalMotion:
    """A 4 s synthetic clip: the pelvis drops 0.1 m and shifts forward 0.2 m (as if stepping) around a grasp at 2 s."""
    from agentic_humanoids.real.config import load_real_config

    qd = np.asarray(load_real_config().export.controller_default_q_mj, np.float32)
    T, fps = 80, 20.0
    s = np.sin(np.linspace(0, np.pi, T))
    q = np.tile(qd, (T, 1))
    q[:, 3] += 0.6 * s  # knees
    q[:, 9] += 0.6 * s
    rp = np.stack([0.2 * np.linspace(0, 1, T), np.zeros(T), 0.79 - 0.1 * s], axis=1)
    rq = np.tile([1.0, 0.0, 0.0, 0.0], (T, 1))
    return CanonicalMotion(q=q, root_pos=rp, root_quat=rq, fps=fps, contact_frame=40, end_effector="right_rubber_hand",
                           phases=[Phase("reach", 0, 40), Phase("contact", 40, 41), Phase("retract", 41, T)])  # fmt: skip
