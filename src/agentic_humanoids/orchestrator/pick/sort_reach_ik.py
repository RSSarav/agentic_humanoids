"""M0a sort reach map, kinematic part: the held-cube pose after a standing side pick, and one bucket cell through the
083 place planner (:func:`~.place_search.closest_reachable_release`, the ``place.fallback: closest_reachable`` path).

Held state (kinematic, no SONIC): the cube (``cube_size_m``) sits on the table ``stance.object_x_rb_m`` ahead of the
pelvis and ``stance.object_y_abs_m`` to the grasping hand's side; :func:`~.grasp.plan_side_back` gives the grasp and lift
waypoints, :func:`~.grasp.solve_hand_pose` the arm pose at each, and the attach offset is the cube centre in the hand
frame at the grasp (what the attachment grasp welds; **grasp = attachment abstraction**, fixed fingers). The place then
starts from the lift pose. The left hand uses the left arm chain directly (the G1 is symmetric; ``left_hand.py``
mirrors generated press clips, which this probe does not need).

Example:
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.sort_reach import load_sort_bins_config
    >>> hs = held_state("right", load_sort_bins_config(), load_pick_config(["grasp.ik.restarts=4"]))
    >>> hs["grasp_ik_err_mm"] < 10.0, len(hs["relp"]), hs["cube_w"][1]
    (True, 3, -0.2)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, quat_from_yaw
from agentic_humanoids.orchestrator.pick.sort_reach import Cell, SortBinsConfig, blocked_reason, bucket_inner_aabb, table_rb_aabb

__all__ = ["held_state", "evaluate_cell"]

APPROACH_W = np.array([1.0, 0.0, 0.0])   # the stance faces the table (+x)


def _stance(cfg: SortBinsConfig, pcfg: Any, shift_y: float = 0.0) -> tuple[Pose, np.ndarray]:
    """Pelvis pose (world) and the cube centre (world): table and strip from ``configs/orchestrator_pick.yaml``."""
    t = pcfg.scenes.table
    front = t["center_xy"][0] - t["top_size"][0] / 2
    cube_x = front + float(np.mean(pcfg.scenes.strip_x))
    px = cube_x - cfg.stance.object_x_rb_m
    return Pose([px, float(shift_y), cfg.stance.pelvis_z_m], quat_from_yaw(0.0)), np.array([cube_x, 0.0, t["height_m"] + cfg.cube_size_m / 2])


def held_state(side: str, cfg: SortBinsConfig, pcfg: Any) -> dict[str, Any]:
    """Arm pose holding the cube after a standing ``side_back`` pick + IK lift, and the attach offset.

    Returns ``{side, q_from (29,), root_pos, root_quat, relp (hand frame), cube_w, grasp_ik_err_mm, lift_ik_err_mm,
    cube_lifted_w}`` (world = stance at lateral shift 0).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.sort_reach import load_sort_bins_config
        >>> hs = held_state("left", load_sort_bins_config(), load_pick_config(["grasp.ik.restarts=4"])); hs["cube_w"][1]
        0.2
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.pick.grasp import palm_offset, plan_side_back, solve_hand_pose

    pel, cube = _stance(cfg, pcfg)
    cube[1] = -cfg.stance.object_y_abs_m if side == "right" else cfg.stance.object_y_abs_m
    s = cfg.cube_size_m
    obj = {"object_id": "cube", "shape": "box", "size": (s, s, s), "pos": tuple(cube), "yaw": 0.0}
    rb = Pose([pel.pos[0], pel.pos[1], 0.0], pel.quat)
    g = plan_side_back(obj, rb, pcfg.scenes.table["height_m"], pcfg, side, approach_w=APPROACH_W)
    ik = pcfg.grasp.ik
    Rt = g.rot_target_w()  # pelvis yaw 0: world axes = pelvis axes
    q0 = np.zeros(29)
    q0[25 if side == "right" else 18] = 0.8  # elbow bent: away from the straight-arm singularity
    kw = dict(w_finger=ik.w_finger, w_palm=ik.w_palm, iters=ik.iters, restarts=ik.restarts, margin=ik.joint_margin_rad,
              max_err_m=ik.max_err_m, stop_rel=ik.stop_rel)  # fmt: skip
    q_g, inf_g = solve_hand_pose(side, q0, pel.inverse().apply(g.grasp_w), Rt, **kw)
    ch = ArmChain(side, tuple(palm_offset(side)))
    p, R = ch.tip_pos_rot(q_g[None])
    relp = R[0].T @ (pel.inverse().apply(cube) - p[0])
    q_l, inf_l = solve_hand_pose(side, q_g, pel.inverse().apply(g.lift_w), Rt, **kw)
    p2, R2 = ch.tip_pos_rot(q_l[None])
    lifted = pel.apply(p2[0] + R2[0] @ relp)
    return {"side": side, "q_from": q_l, "root_pos": pel.pos.copy(), "root_quat": pel.quat.copy(), "relp": relp, "cube_w": np.round(cube, 4).tolist(),
            "grasp_ik_err_mm": round(1000 * inf_g["pos_err_m"], 2), "lift_ik_err_mm": round(1000 * inf_l["pos_err_m"], 2),
            "cube_lifted_w": np.round(lifted, 4).tolist()}  # fmt: skip


def evaluate_cell(cell: Cell, held: dict[str, Any], cfg: SortBinsConfig, pcfg: Any, shift_y: float = 0.0) -> dict[str, Any]:
    """One bucket cell: keep-out check, then ``closest_reachable_release`` from the held state (stance moved
    ``shift_y`` along the table; the bucket stays where the nominal stance put it).

    Returns a JSON row: ``status`` (``reachable`` / ``unreachable`` / ``blocked``), ``tier`` (margin / detector),
    ``from_centre_mm``, ``pred_rel_mm`` (predicted cube centre minus opening centre, x/y in mm, z above the rim),
    ``ik_err_mm``, ``n_tried``, ``n_ik_fail``, ``wall_s``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.sort_reach import load_sort_bins_config
        >>> c = Cell(radius_m=0.2, angle_deg=0.0, stand_m=0.0, hand="right")
        >>> evaluate_cell(c, {}, load_sort_bins_config(), load_pick_config())["status"]
        'blocked'
    """
    from agentic_humanoids.orchestrator.pick.place_search import closest_reachable_release

    xy = np.asarray(cell.xy_rb, dtype=np.float64)
    row: dict[str, Any] = {"key": cell.key, "radius_m": cell.radius_m, "angle_deg": cell.angle_deg, "stand_m": cell.stand_m, "hand": cell.hand,
                           "xy_rb": xy.round(4).tolist(), "shift_y_m": shift_y}  # fmt: skip
    why = blocked_reason(xy - np.array([0.0, shift_y]), cfg, table_rb_aabb(pcfg, cfg))  # keep-outs move with the stance
    if why is not None:
        return row | {"status": "blocked", "blocked_by": why}
    pel0, _ = _stance(cfg, pcfg)
    lo, hi = bucket_inner_aabb(pel0.pos[:2] + xy, cell.stand_m, cfg)
    root_pos = np.asarray(held["root_pos"], dtype=np.float64) + np.array([0.0, shift_y, 0.0])
    r = cfg.cube_size_m / 2
    t0 = time.time()
    _, info, pred, tried = closest_reachable_release(held["q_from"], root_pos, held["root_quat"], cell.hand, held["relp"], APPROACH_W,
                                                     lo, hi, r, pcfg)  # fmt: skip
    row |= {"wall_s": round(time.time() - t0, 2), "n_tried": len(tried), "n_ik_fail": sum(1 for t in tried if "error" in t),
            "rim_z_m": round(float(hi[2]), 4)}  # fmt: skip
    if info is None:
        near = [t["from_centre_mm"] for t in tried if t.get("predicted_w")]
        return row | {"status": "unreachable", "nearest_from_centre_mm": min(near) if near else None}
    c = np.r_[0.5 * (lo[:2] + hi[:2]), hi[2]]
    rel = np.asarray(pred, dtype=np.float64) - c
    return row | {"status": "reachable", "tier": info["margin_tier"], "from_centre_mm": info["from_centre_mm"], "ik_err_mm": info["ik_err_mm"],
                  "pred_rel_mm": np.round(1000 * rel, 1).tolist()}  # fmt: skip
