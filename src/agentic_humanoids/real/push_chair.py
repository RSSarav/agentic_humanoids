"""Push a wheeled chair onto a floor marker: SONIC's own walk with the arms held on the backrest (no new trajectory).

SONIC's zmq_manager planner message has an optional ``upper_body_position`` (17 joints: waist + both arms; the
official teleop's "planner with frozen upper body" mode): the planner walks the legs, the arms hold the pose sent. So:

1. Perception (one RGB-D frame + rt/lowstate, :func:`perceive`): the chair is the nearest thing standing on the floor in
   front of the robot; its backrest face at hand height and its top come from depth (robot_base frame). The marker is
   the largest bright blob on the floor plane (white tape); when it runs off the image top (or its near part is hidden
   behind the chair), it is taken as a square as wide as it is seen, from the edge that is seen (both: refused).
2. Arm pose (:func:`push_arm_pose`): both hands ``contact_gap_m`` short of the backrest at ``hand_height`` (damped least
   squares on shoulder pitch/roll/yaw + elbow per arm; wrists and waist at the standing pose).
3. Walk (:func:`plan_push`): the robot walks the chair's displacement (backrest -> marker centre minus the chair's
   depth) plus the gap, closed loop on leg odometry (``orchestrator.walk.plan_walk``, ``push_chair.walk_overrides``).

Example (synthetic scene: backrest 0.45 m ahead, marker 2.5 m ahead):
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config()
    >>> p = plan_push({"backrest_x_m": 0.45, "backrest_y_m": [-0.15, 0.25], "backrest_top_m": 0.97,
    ...                "marker_center_m": [2.6, 0.35]}, cfg)
    >>> p["ok"], [round(v, 2) for v in p["walk"]["displacement_m"]]
    (True, [1.93, 0.3])
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
from agentic_humanoids.real.config import RealConfig

__all__ = ["UPPER_BODY_MJ", "perceive", "push_arm_pose", "plan_push", "upper_body17"]

#: MuJoCo joint indices of the 17 ``upper_body_position`` values, in the order the deploy reads them (IsaacLab order;
#: gear_sonic pico_manager_thread_server._get_upper_body_joint_indices)
UPPER_BODY_MJ = [12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
_ARMS = {"left": ([15, 16, 17, 18], BODY_NAMES.index("left_wrist_yaw_link")),
         "right": ([22, 23, 24, 25], BODY_NAMES.index("right_wrist_yaw_link"))}  # fmt: skip


def upper_body17(q29: Any) -> list[float]:
    """The 17 ``upper_body_position`` values of a 29-joint pose (MuJoCo order).

    Example:
        >>> upper_body17(np.arange(29.0))[:6]
        [12.0, 13.0, 14.0, 15.0, 22.0, 16.0]
    """
    return [float(v) for v in np.asarray(q29, float)[UPPER_BODY_MJ]]


def _hand_points(q: np.ndarray, rp: np.ndarray, rq: np.ndarray, off: float) -> dict[str, np.ndarray]:
    pos, rot = fk_bodies(q, rp, rq)
    return {s: pos[:, b] + rot[:, b, :, 0] * off for s, (_, b) in _ARMS.items()}


def push_arm_pose(targets: dict[str, Any], cfg: RealConfig) -> tuple[np.ndarray, dict[str, float]]:
    """Standing pose (q29) with each hand point at ``targets[side]`` (robot_base, m); returns (q, residual per side).

    Example (hands 0.40 m ahead at 0.85 m, 0.30 m apart):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> q, res = push_arm_pose({"left": [0.40, 0.15, 0.85], "right": [0.40, -0.15, 0.85]}, load_real_config())
        >>> max(res.values()) < 0.01, bool(q[15] < 0 and q[22] < 0)   # shoulders pitched forward
        (True, True)
    """
    from agentic_humanoids.real.capture import pelvis_pose_from_state
    from agentic_humanoids.schemas.g1 import JOINT_LOWER, JOINT_UPPER

    pc = cfg.push_chair
    q0 = np.asarray(cfg.export.controller_default_q_mj, float)
    pel, _ = pelvis_pose_from_state(q0, [1.0, 0.0, 0.0, 0.0])
    rp, rq = np.asarray(pel.pos, float)[None], np.asarray(pel.quat, float)[None]
    q = q0.copy()
    h = 1e-5
    res = {}
    for side, (idx, _) in _ARMS.items():
        tgt = np.asarray(targets[side], float)
        for _ in range(pc.ik_iters):
            batch = np.stack([q] + [q + h * np.eye(29)[j] for j in idx])
            P = _hand_points(batch, np.repeat(rp, len(batch), 0), np.repeat(rq, len(batch), 0), pc.hand_point_offset_m)[side]
            e = tgt - P[0]
            if np.linalg.norm(e) < 1e-4:
                break
            J = ((P[1:] - P[0]) / h).T  # (3, 4)
            dq = J.T @ np.linalg.solve(J @ J.T + pc.ik_damping * np.eye(3), e)
            q[idx] = np.clip(q[idx] + dq, JOINT_LOWER[idx] + 0.05, JOINT_UPPER[idx] - 0.05)
        P = _hand_points(q[None], rp, rq, pc.hand_point_offset_m)[side][0]
        res[side] = float(np.linalg.norm(tgt - P))
    return q, res


def perceive(frame: Any, cfg: RealConfig) -> dict[str, Any]:
    """Chair backrest and floor marker from a ``PerceptionFrame`` (``real.capture.frame_from_capture``), robot_base.

    Returns ``backrest_x_m`` (face at hand height), ``backrest_y_m`` [min, max], ``backrest_top_m``,
    ``marker_center_m`` [x, y], ``marker_extent_m`` {x, y: [min, max]}, ``marker_cut_off`` (runs off the image top),
    and ``error`` (None, or what was not found).
    """
    import cv2

    from agentic_humanoids.frames import quat_to_mat

    pc = cfg.push_chair
    o = frame.obs
    d = np.asarray(o.depth, float)
    K = np.asarray(o.K, float)
    T = o.T_robot_base_cam
    R, t = quat_to_mat(np.asarray(T.quat, float)), np.asarray(T.pos, float)
    v, u = np.mgrid[0 : d.shape[0], 0 : d.shape[1]]
    ok = np.isfinite(d) & (d > 0.1) & (d < pc.max_depth_m)
    X = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    with np.errstate(invalid="ignore"):
        P = np.where(ok[..., None], np.nan_to_num(X) @ R.T + t, np.nan)
    out: dict[str, Any] = {"error": None}
    # chair: the nearest points standing above the floor in front of the robot
    up = ok & (P[..., 2] > pc.chair_min_z_m) & (P[..., 2] < 1.4) & (P[..., 0] > 0.15) & (np.abs(P[..., 1]) < pc.search_half_width_m)
    C = P[up]
    if len(C) < pc.min_points:
        out["error"] = f"no chair in front of the robot ({len(C)} points above the floor)"
        return out
    near = C[C[:, 0] < C[:, 0].min() + pc.backrest_depth_m]
    band = near[(near[:, 2] > 0.6) & (near[:, 2] < 0.9)]
    if len(band) < pc.min_points // 4:
        out["error"] = "chair seen, but no backrest at hand height (0.6-0.9 m)"
        return out
    out.update(backrest_x_m=round(float(np.percentile(band[:, 0], 5)), 3),
               backrest_y_m=[round(float(np.percentile(band[:, 1], 2)), 3), round(float(np.percentile(band[:, 1], 98)), 3)],
               backrest_top_m=round(float(np.percentile(near[:, 2], 98)), 3))  # fmt: skip
    # marker: largest bright blob on the floor
    rgb = np.asarray(o.rgb)
    m = (ok & (rgb.min(-1) > pc.marker_min_brightness) & (np.abs(np.nan_to_num(P[..., 2], nan=9.0)) < pc.floor_tol_m)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2 or st[1:, 4].max() < pc.min_points // 4:
        out["error"] = "no bright marker on the floor"
        return out
    i = 1 + int(np.argmax(st[1:, 4]))
    S = P[lab == i]
    x0, x1 = float(np.percentile(S[:, 0], 1)), float(np.percentile(S[:, 0], 99))
    y0, y1 = float(np.percentile(S[:, 1], 1)), float(np.percentile(S[:, 1], 99))
    cut = bool(st[i, 1] <= 1)  # touches the image top: the far part is out of view
    # the floor behind the chair is hidden up to where a ray over the backrest top lands; a near edge there = hidden
    bx, top = out["backrest_x_m"], out["backrest_top_m"]
    x_occ = t[0] + (bx - t[0]) * t[2] / max(t[2] - top, 1e-3)
    hidden = bool(x0 < x_occ + pc.hidden_margin_m)
    out["floor_hidden_to_m"] = round(float(x_occ), 3)
    side = y1 - y0  # taken as a square as wide as it is seen
    if cut and hidden:
        out["error"] = "marker both cut off by the image top and hidden behind the chair: its centre cannot be measured"
        return out
    cx = x0 + side / 2.0 if cut else x1 - side / 2.0 if hidden else (x0 + x1) / 2.0
    out.update(marker_center_m=[round(cx, 3), round((y0 + y1) / 2.0, 3)], marker_cut_off=cut, marker_hidden=hidden,
               marker_extent_m={"x": [round(x0, 3), round(x1, 3)], "y": [round(y0, 3), round(y1, 3)]},
               marker_pixels=int(st[i, 4]))  # fmt: skip
    return out


def plan_push(seen: dict[str, Any], cfg: RealConfig) -> dict[str, Any]:
    """Arm pose + walk for a perceived chair and marker (see the module doc). ``ok`` False with ``error`` if refused."""
    from agentic_humanoids.orchestrator.walk import load_walk_config, plan_walk
    from agentic_humanoids.real.balance import com_positions, support_margin
    from agentic_humanoids.real.capture import pelvis_pose_from_state

    pc = cfg.push_chair
    if seen.get("error"):
        return {"ok": False, "error": seen["error"], "seen": seen}
    bx, (by0, by1), top = seen["backrest_x_m"], seen["backrest_y_m"], seen["backrest_top_m"]
    hz = float(np.clip(top - pc.hand_below_top_m, pc.hand_height_m[0], pc.hand_height_m[1]))
    hx = bx - pc.contact_gap_m
    half = pc.hand_spacing_m / 2.0
    c = (by0 + by1) / 2.0  # centred on the backrest, so the push does not turn the chair
    ys = {"left": float(np.clip(c + half, by0 + 0.03, by1 - 0.03)), "right": float(np.clip(c - half, by0 + 0.03, by1 - 0.03))}
    targets = {s: [hx, ys[s], hz] for s in ("left", "right")}
    q, res = push_arm_pose(targets, cfg)
    # where the backrest has to go: marker centre minus the chair's depth behind its backrest face
    mx, my = seen["marker_center_m"]
    goal_backrest = np.array([mx - pc.chair_depth_m, my])
    now_backrest = np.array([bx, (by0 + by1) / 2.0])
    disp = goal_backrest - now_backrest
    walk_point = [float(goal_backrest[0] + pc.contact_gap_m), float(goal_backrest[1]), 0.0]
    wcfg = load_walk_config(list(cfg.walk.overrides) + list(pc.walk_overrides)
                            + [f"goal_xy_m=[{now_backrest[0]:.4f},{now_backrest[1]:.4f}]"])  # fmt: skip
    walk = plan_walk(walk_point, wcfg)
    pel, _ = pelvis_pose_from_state(q, [1.0, 0.0, 0.0, 0.0])
    rp, rq = np.asarray(pel.pos, float)[None], np.asarray(pel.quat, float)[None]
    margin = float(support_margin(com_positions(q[None], rp, rq, cfg.safety.whole_body.wrist_extra_mass_kg), q[None], rp, rq)[0])
    errors = []
    if max(res.values()) > pc.max_ik_residual_m:
        errors.append(f"arms cannot reach the backrest (residual {max(res.values()):.3f} m > {pc.max_ik_residual_m})")
    if walk.get("error"):
        errors.append(f"walk: {walk['error']}")
    if margin < cfg.safety.whole_body.min_com_support_margin_m:
        errors.append(f"arm pose unbalanced (CoM margin {margin:.3f} m)")
    q0 = np.asarray(cfg.export.controller_default_q_mj, float)
    return {"ok": not errors, "error": "; ".join(errors) or None, "seen": seen, "hand_targets_m": targets,
            "ik_residual_m": {k: round(v, 4) for k, v in res.items()}, "chair_displacement_m": [round(float(v), 3) for v in disp],
            "walk": walk, "com_support_margin_m": round(margin, 3),
            "upper_body": {"start": upper_body17(q0), "push": upper_body17(q), "ramp_s": pc.arm_ramp_s,
                           "hold_s": pc.arm_hold_s}}  # fmt: skip
