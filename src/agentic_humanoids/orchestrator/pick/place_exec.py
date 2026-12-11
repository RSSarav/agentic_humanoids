"""``place`` execution (API-2, profile ``place``): drop the held object into a container, measured and closed-loop.

Called by :func:`~.execute.execute_pick_skill`. Engineering, not generated. Steps:

1. **Release points.** The held object's lowest point ``release_clearances_m`` above the rim (lowest first), at the
   opening centre, half-way to the hand's side and at the near edge (inside the walls by the object's footprint +
   ``opening_margin_m``); the first point with an exact arm IK pose wins (body fixed at the measured pelvis). Without
   one: ``place.fallback: closest_reachable`` (:mod:`.place_search`). The release height is therefore the lowest one the
   standing arm reaches (a floor basket beside the robot needs ~0.4 m; a basket on a stand, a few cm).
   The agent may choose instead (``SkillRequest.options``): ``release_height_m`` (only that height is tried) and/or
   ``release_point`` (``center`` | ``toward_hand`` | ``near_edge``; ``auto`` = all three in that order). An explicit
   choice is never replaced by the fallback search: without an arm pose the place fails ``ik`` and the agent decides.
   **Table check** (``place.path_table_margin_m``, wave6): a candidate whose planned carry (forward kinematics of every
   frame, held object box) dips below the table top + margin inside the table footprint is skipped (``place_tried``
   error ``path_table``); if every IK-feasible candidate does, the lowest one is kept and ``path_table_violation_mm``
   says so; before that, ``place.retreat_margin_m`` tries a two-stage carry for that release: the held object pulled
   straight back behind the table's front edge at carry height (:func:`retreat_point`), then the release move
   (:func:`concat_carry`; ``extra.place_carry``). Measured in the physics grasp: the lowest release swept the held cube into the table corner, which stripped
   it from the fingers (the attachment grasp wrote the welded cube through the table, so this went unnoticed).
   **Rim check** (``place.path_container_margin_m``): the same carry check against every container's walls
   (:func:`container_walls`, :func:`walls_violation`: below rim + margin over a wall footprint; the target's opening is
   allowed); a hitting carry gets a lift-first via point (:func:`lift_point`, after the table retreat when there is one),
   so the held object rises above the highest rim + margin before moving over any bucket (``place_tried`` error
   ``path_rim``; ``extra.place_carry.mode`` ``lift`` / ``retreat+lift``). Measured in the physics sort: the carried cube
   hit the blue bucket's rim under the table-only check.
2. **Move without releasing** (``place_reference(..., release=False)``; the grasp window stays open).
3. **Close the loop** (``max_release_corrections``): re-measure the pelvis and the held object. The tracking error is
   the measured object minus the object predicted by forward kinematics of the commanded arm pose at the MEASURED
   pelvis (pelvis drift is already in that prediction). If the object is outside the opening (footprint +
   ``release_gate_margin_m``) or more than ``release_gate_max_err_m`` from the planned point in xy, run a short
   correction move (``correction_mode``): ``local`` (set in ``configs/orchestrator_pick.yaml``) = a joint step
   computed on the MEASURED arm for ``correction_gain`` x (planned - measured), no IK restarts, the wrist pitch left
   alone (:mod:`.place_correct`); ``resolve`` (the ``PlaceCfg`` model default, used by a config built without the
   YAML) = the earlier re-solve for the planned point minus ``correction_gain`` x the tracking error (it jumped
   arm branches on SONIC: see the README "Place: release correction"). Every place IK stays in
   ``ik_joint_limits_deg`` (the joint range SONIC tracks). With ``release_keep_inside`` a check over the opening is never
   corrected out of it: the loop stops when the error grows past the best over-the-opening check and, if the object
   ended off the opening, moves back to that check's command (``release_reverted_to``). If after the corrections the
   object is still **not over the opening** and ``release_outside_opening`` is false, the object is NOT released: the
   result is ``TASK_FAILED`` / ``TARGET_UNREACHABLE`` (reason ``out_of_reach``, ``failure_mode`` ``out_of_reach``,
   ``metrics.still_holding``) so the caller can re-stance and retry the place.
4. **Release** (``runtime.release()``), recording planned vs measured object and palm positions at that step.
   The gate measures the held object with the **simulator's ground-truth pose** (``sim.objects()``: privileged state,
   not perception); a real robot would need a perceived object pose here.
5. **Detect**: ``sim.detectors.container`` (rest inside the inner volume, any orientation, bounces allowed; the success
   criterion) and the earlier 087 ``BasketDetector`` alongside (``basket_detector_success``, for comparison). The place
   holds until the container detector decides (settled inside, or its timeout).

Example (CPU fake: the held object follows the plan exactly)::

    res = execute_pick_skill(SkillRequest(skill_id="place", object_id="basket"), rt)   # rt holding a cube
    res.metrics["success"], res.metrics["release_err_xy_mm"], res.provenance.extra["container_detector"]["reason"]
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from agentic_humanoids.common.errors import AHError, invalid_request, make_error, robot_fell
from agentic_humanoids.frames import Pose, quat_from_yaw, quat_to_mat, quat_yaw
from agentic_humanoids.orchestrator.geometry import robot_base_pose
from agentic_humanoids.orchestrator.pick.place_correct import arm_limits, arm_move_reference, frozen_mask, local_correction
from agentic_humanoids.schemas import ExecutionStatus

__all__ = ["table_slab", "table_path_violation", "retreat_point", "concat_carry", "run_place", "release_candidates", "footprint_half", "RELEASE_POINTS"]

#: ``place`` option ``release_point`` (agent-chosen); the last three are the order :func:`release_candidates` returns
RELEASE_POINTS = ("auto", "center", "toward_hand", "near_edge")


def footprint_half(obj: dict, quat_w) -> np.ndarray:
    """World axis-aligned half extents (x, y, z) of an object in orientation ``quat_w`` (wxyz).

    Example:
        >>> footprint_half({"shape": "box", "size": (0.06, 0.06, 0.10)}, [1.0, 0, 0, 0]).round(3).tolist()
        [0.03, 0.03, 0.05]
    """
    from agentic_humanoids.sim.grasp import primitive_half_extents

    return np.abs(quat_to_mat(np.asarray(quat_w, dtype=np.float64))) @ primitive_half_extents(obj["shape"], obj["size"])


def release_candidates(lo, hi, half_w, near_xy, clearances, margin: float) -> list[np.ndarray]:
    """Release points (held object centre, world): for each clearance of the object's lowest point above the rim
    (ascending), the opening centre, half-way to ``near_xy`` and ``near_xy`` (clipped inside the walls by the footprint
    ``half_w[:2]`` + ``margin``).

    Example:
        >>> c = release_candidates([0.21, -0.57, 0.012], [0.51, -0.27, 0.162], np.array([0.03, 0.03, 0.05]), [0.6, -0.2], [0.07], 0.03)
        >>> [np.round(p, 3).tolist() for p in c]
        [[0.36, -0.42, 0.282], [0.405, -0.375, 0.282], [0.45, -0.33, 0.282]]
    """
    lo, hi, h = np.asarray(lo, float), np.asarray(hi, float), np.asarray(half_w, float)
    m = h[:2] + margin
    ctr = 0.5 * (lo[:2] + hi[:2])
    near = np.clip(np.asarray(near_xy, float)[:2], lo[:2] + m, hi[:2] - m)
    out = []
    for c in sorted(float(x) for x in clearances):
        for xy in (ctr, 0.5 * (ctr + near), near):
            out.append(np.array([xy[0], xy[1], hi[2] + h[2] + c]))
    return out


def _inside_footprint(p, lo, hi, half_w, margin: float) -> bool:
    p, lo, hi, h = (np.asarray(v, float) for v in (p, lo, hi, half_w))
    return bool(np.all(p[:2] - h[:2] - margin >= lo[:2]) and np.all(p[:2] + h[:2] + margin <= hi[:2]))


def _solve(q_from, body: Pose, side: str, cand, approach, relp, pc, max_err_m=None, move_s=None):
    """Arm pose that puts the held object's centre (IK tip = palm point + attach offset, wrist frame) on ``cand``.
    Returns ``(reference, info, planned palm point (world))``."""
    from agentic_humanoids.orchestrator.pick.grasp import palm_offset
    from agentic_humanoids.orchestrator.pick.reference import place_reference

    tip = palm_offset(side) + np.asarray(relp, float)
    ref, info = place_reference(q_from, body.pos, body.quat, 20.0, side, np.asarray(cand, float), approach, pc, max_err_m=max_err_m,
                                release=False, move_s=move_s, tip=tip)  # fmt: skip
    palm, _ = _predict(ref.q[-1], body, side, relp)
    return ref, info, palm


def _predict(q, body: Pose, side: str, relp) -> tuple[np.ndarray, np.ndarray]:
    """(palm, held object centre) in world for arm pose ``q`` with the body at ``body``."""
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.pick.grasp import palm_offset

    p, R = ArmChain(side, tuple(palm_offset(side))).tip_pos_rot(np.asarray(q, dtype=np.float64)[None])
    Rb = quat_to_mat(body.quat)
    palm = body.apply(p[0])
    return palm, palm + (Rb @ R[0]) @ np.asarray(relp, float)


def table_slab(extras: dict, table_cfg: dict | None) -> tuple[tuple[float, float], tuple[float, float], float] | None:
    """Table top as ``((x0, x1), (y0, y1), top_z)`` world, from the scene's ``table_top_z`` and the configured footprint
    (``scenes.table`` center_xy / top_size); None for a scene without a table.

    Example:
        >>> table_slab({"table_top_z": 0.86}, {"center_xy": [0.85, 0.0], "top_size": [0.60, 1.00]})
        ((0.55, 1.15), (-0.5, 0.5), 0.86)
        >>> table_slab({}, {"center_xy": [0.85, 0.0], "top_size": [0.60, 1.00]}) is None
        True
    """
    if "table_top_z" not in extras or not table_cfg:
        return None
    (cx, cy), (sx, sy) = table_cfg["center_xy"], table_cfg["top_size"]
    r = lambda v: round(float(v), 4)  # noqa: E731
    return (r(cx - sx / 2), r(cx + sx / 2)), (r(cy - sy / 2), r(cy + sy / 2)), r(extras["table_top_z"])


def table_path_violation(q_path, body: Pose, side: str, relp, half_ext, slab, margin: float) -> tuple[float, int]:
    """Deepest intrusion (m) of the held object (axis-aligned box ``half_ext`` around its forward-kinematics centre) below
    ``top + margin`` inside the table footprint over the arm path ``q_path`` (T, 29), and the frame; ``(0.0, -1)`` clear.

    Example (right arm at zero pose, pelvis 0.78 m: the held point is well below a 1.2 m "table" right in front):
        >>> body = Pose([0.0, 0.0, 0.78])
        >>> d, k = table_path_violation(np.zeros((3, 29)), body, "right", [0.1, 0.0, 0.0], [0.03, 0.03, 0.05],
        ...                             ((-1.0, 1.0), (-1.0, 1.0), 1.2), 0.01)
        >>> d > 0.3, k
        (True, 0)
        >>> table_path_violation(np.zeros((3, 29)), body, "right", [0.1, 0.0, 0.0], [0.03, 0.03, 0.05],
        ...                      ((2.0, 3.0), (-1.0, 1.0), 1.2), 0.01)
        (0.0, -1)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.pick.grasp import palm_offset

    p, R = ArmChain(side, tuple(palm_offset(side))).tip_pos_rot(np.asarray(q_path, dtype=np.float64).reshape(-1, 29))
    Rb = quat_to_mat(body.quat)
    c = (Rb @ (p + R @ np.asarray(relp, float)).T).T + body.pos  # held object centres (world)
    h = np.asarray(half_ext, float)
    (x0, x1), (y0, y1), top = slab
    inside = (c[:, 0] + h[0] > x0) & (c[:, 0] - h[0] < x1) & (c[:, 1] + h[1] > y0) & (c[:, 1] - h[1] < y1)
    d = np.where(inside, top + margin - (c[:, 2] - h[2]), 0.0)
    k = int(np.argmax(d))
    return (round(float(d[k]), 4), k) if d[k] > 0 else (0.0, -1)


def container_walls(extras: dict, target_id: str | None) -> list[tuple]:
    """Wall obstacles of every container in ``extras["containers"]`` as ``(outer_lo_xy, outer_hi_xy, rim_z, opening)``
    (world; outer = inner footprint grown by the container's ``wall_m``; ``opening`` = inner ``(lo_xy, hi_xy)`` for the
    place target, which the held object may enter, else None). Empty for a scene without ``containers``.

    Example:
        >>> ex = {"containers": {"bucket_blue": {"inner_aabb": [[0.3, -0.5, 0.4], [0.5, -0.3, 0.6]], "wall_m": 0.01}}}
        >>> container_walls(ex, "bucket_red")
        [((0.29, -0.51), (0.51, -0.29), 0.6, None)]
        >>> container_walls(ex, "bucket_blue")[0][3]
        ((0.3, -0.5), (0.5, -0.3))
    """
    out = []
    r = lambda v: round(float(v), 4)  # noqa: E731
    for cid, c in ((extras or {}).get("containers") or {}).items():
        (lx, ly, _), (hx, hy, hz) = c["inner_aabb"]
        w = float(c.get("wall_m", 0.0))
        opening = ((r(lx), r(ly)), (r(hx), r(hy))) if cid == target_id else None
        out.append(((r(lx - w), r(ly - w)), (r(hx + w), r(hy + w)), r(hz), opening))
    return out


def walls_violation(centres, half_ext, walls, margin: float) -> tuple[float, int]:
    """Deepest intrusion (m) of held-object boxes (``centres`` (T, 3), half extents ``half_ext``) below ``rim + margin``
    where a box overlaps a container's outer footprint (and is not wholly inside the target's opening), and its frame;
    ``(0.0, -1)`` clear. The rim check of the place carry (walls from :func:`container_walls`).

    Example (a box sweeping at 0.55 m over a bucket whose rim is at 0.6 m; then the same box inside the target opening):
        >>> w = [((0.29, -0.51), (0.51, -0.29), 0.6, None)]
        >>> walls_violation([[0.2, -0.4, 0.9], [0.4, -0.4, 0.55]], [0.03, 0.03, 0.03], w, 0.03)
        (0.11, 1)
        >>> walls_violation([[0.4, -0.4, 0.55]], [0.03, 0.03, 0.03], [w[0][:3] + (((0.3, -0.5), (0.5, -0.3)),)], 0.03)
        (0.0, -1)
    """
    c, h = np.asarray(centres, float).reshape(-1, 3), np.asarray(half_ext, float)
    d = np.zeros(len(c))
    for (x0, y0), (x1, y1), rim, opening in walls:
        over = (c[:, 0] + h[0] > x0) & (c[:, 0] - h[0] < x1) & (c[:, 1] + h[1] > y0) & (c[:, 1] - h[1] < y1)
        if opening is not None:
            (ix0, iy0), (ix1, iy1) = opening
            over &= ~((c[:, 0] - h[0] >= ix0) & (c[:, 0] + h[0] <= ix1) & (c[:, 1] - h[1] >= iy0) & (c[:, 1] + h[1] <= iy1))
        d = np.maximum(d, np.where(over, rim + margin - (c[:, 2] - h[2]), 0.0))
    k = int(np.argmax(d)) if len(d) else -1
    dk = round(float(d[k]), 4) if k >= 0 else 0.0
    return (dk, k) if dk > 0 else (0.0, -1)  # judged at 0.1 mm: a box resting exactly at rim + margin is clear


def held_centres(q_path, body: Pose, side: str, relp) -> np.ndarray:
    """Held object centres (world, (T, 3)) by forward kinematics of the arm path ``q_path`` (T, 29).

    Example:
        >>> held_centres(np.zeros((2, 29)), Pose([0.0, 0.0, 0.78]), "right", [0.1, 0.0, 0.0]).shape
        (2, 3)
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.pick.grasp import palm_offset

    p, R = ArmChain(side, tuple(palm_offset(side))).tip_pos_rot(np.asarray(q_path, dtype=np.float64).reshape(-1, 29))
    return (quat_to_mat(body.quat) @ (p + R @ np.asarray(relp, float)).T).T + body.pos


def lift_point(c0, walls, half_ext, margin: float) -> np.ndarray | None:
    """Via point of the lift-first carry: the held object (centre ``c0``) straight up until its bottom is ``margin`` above
    the highest rim in ``walls``; None when it is already there (or there are no walls).

    Example:
        >>> lift_point([0.4, -0.2, 0.55], [((0.29, -0.51), (0.51, -0.29), 0.6, None)], [0.03, 0.03, 0.03], 0.04)
        array([ 0.4 , -0.2 ,  0.67])
        >>> lift_point([0.4, -0.2, 0.9], [((0.29, -0.51), (0.51, -0.29), 0.6, None)], [0.03, 0.03, 0.03], 0.04) is None
        True
    """
    if not walls:
        return None
    c, h = np.asarray(c0, float), np.asarray(half_ext, float)
    z = max(w[2] for w in walls) + h[2] + margin
    return None if c[2] >= z else np.round(np.array([c[0], c[1], z]), 4)


def retreat_point(c0, slab, half_ext, margin: float) -> np.ndarray | None:
    """Via point of the two-stage carry: the held object (centre ``c0``) pulled straight back (world -x) until its box is
    ``margin`` behind the table's front edge, at least ``margin`` above the top; None when it is not over the table.

    Example:
        >>> retreat_point([0.62, -0.10, 1.20], ((0.55, 1.15), (-0.5, 0.5), 0.86), [0.03, 0.03, 0.05], 0.04)
        array([ 0.48, -0.1 ,  1.2 ])
        >>> retreat_point([0.40, -0.10, 1.20], ((0.55, 1.15), (-0.5, 0.5), 0.86), [0.03, 0.03, 0.05], 0.04) is None
        True
    """
    (x0, x1), (y0, y1), top = slab
    c, h = np.asarray(c0, float), np.asarray(half_ext, float)
    if not (c[0] + h[0] > x0 and c[0] - h[0] < x1 and c[1] + h[1] > y0 and c[1] - h[1] < y1):
        return None
    return np.round(np.array([x0 - h[0] - margin, c[1], max(c[2], top + h[2] + margin)]), 4)


def concat_carry(a, n_a: int, b):
    """``a``'s first ``n_a`` frames (its move) then all of ``b`` (which starts at ``a``'s move end): one carry reference,
    phases and contact / release frames of ``b`` shifted by ``n_a``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.place_correct import arm_move_reference
        >>> a = arm_move_reference(np.zeros(29), np.full(29, 0.1), Pose([0, 0, 0.78]), "right", 20.0, 1.0, 0.6, "a")
        >>> b = arm_move_reference(np.full(29, 0.1), np.full(29, 0.2), Pose([0, 0, 0.78]), "right", 20.0, 1.0, 0.6, "b")
        >>> m = concat_carry(a, 20, b); m.num_frames, m.contact_frame, [p.to_json() for p in m.phases]
        (53, 40, [['reach', 0, 40], ['contact', 40, 53]])
    """
    from agentic_humanoids.schemas import CanonicalMotion, Phase

    q = np.concatenate([np.asarray(a.q[:n_a]), np.asarray(b.q)], 0)
    T = len(q)
    ph = [Phase(p.name, 0 if p.name == "reach" else p.start + n_a, p.end + n_a) for p in b.phases]
    gw = dict((b.provenance or {}).get("grasp_window") or {})
    if gw.get("release_frame") is not None:
        gw["release_frame"] = int(gw["release_frame"]) + n_a
    return CanonicalMotion(q=q.astype(np.float32), root_pos=np.repeat(np.asarray(b.root_pos[:1]), T, 0),
                           root_quat=np.repeat(np.asarray(b.root_quat[:1]), T, 0), fps=float(b.fps), phases=ph,
                           contact_frame=None if b.contact_frame is None else int(b.contact_frame) + n_a, end_effector=b.end_effector,
                           provenance=dict(b.provenance or {}) | {"grasp_window": gw, "carry": "retreat behind the table edge, then place"})  # fmt: skip


def _body(pel: Pose, root_z: float | None) -> Pose:
    """Planning body: measured pelvis xy + yaw, upright, at the reference's pelvis height (when known)."""
    pos = pel.pos.copy()
    if root_z is not None:
        pos[2] = float(root_z)
        return Pose(pos, quat_from_yaw(float(quat_yaw(pel.quat))))
    return Pose(pos, pel.quat.copy())


def _check(sim, held, side, relp, root_z, q_cmd, target, box, plc, k: int, prev: list[dict]):
    """One release check: measured pelvis, held object and arm vs the command ``q_cmd``; ``box`` = (opening lo, hi,
    held footprint half extents). Returns ``(record, object, body, tracking error, measured q)``. The record keeps what
    the place diagnosis needed: ``arm_track_err_deg`` (measured minus commanded arm joints) and ``cmd_jump_deg`` (largest
    arm command change since the previous check)."""
    from agentic_humanoids.orchestrator.pick.reference import ARM_SLICE

    lo, hi, half_w = box
    pel_k = sim.pelvis_pose()
    body_k = _body(pel_k, root_z)
    obj_k = np.asarray(sim.objects()[held]["pos"], dtype=np.float64)
    q_meas = np.asarray(sim.robot_state()["q"], dtype=np.float64)
    _, pred_k = _predict(q_cmd, body_k, side, relp)
    e_track = obj_k - pred_k
    err_xy = float(np.linalg.norm(obj_k[:2] - target[:2]))
    inside = _inside_footprint(obj_k, lo, hi, half_w, plc.release_gate_margin_m)
    arm = ARM_SLICE[side]
    rec = {"iteration": k, "object_w": np.round(obj_k, 4).tolist(), "err_xy_mm": round(1000 * err_xy, 1), "inside": inside,
           "tracking_err_mm": np.round(1000 * e_track, 1).tolist(), "pelvis_xy": np.round(pel_k.pos[:2], 4).tolist(),
           "ok": inside and err_xy <= plc.release_gate_max_err_m, "arm_cmd_deg": np.round(np.degrees(q_cmd[arm]), 1).tolist(),
           "arm_track_err_deg": np.round(np.degrees(q_meas[arm] - q_cmd[arm]), 1).tolist()}  # fmt: skip
    if prev:
        rec["cmd_jump_deg"] = round(float(np.abs(np.asarray(rec["arm_cmd_deg"]) - prev[-1]["arm_cmd_deg"]).max()), 1)
    return rec, obj_k, body_k, e_track, q_meas


def _correction(q_cmd, q_meas, body_k: Pose, side: str, target, obj_k, e_track, approach, relp, pc):
    """Correction move after a failed check (``place.correction_mode``). ``local``: joint step from the measured arm
    (:func:`.place_correct.local_correction`) moving the object by ``gain x (planned - measured)``; ``resolve``: the earlier
    IK re-solve for ``planned - gain x tracking error``. With ``correction_lower_z`` false neither commands the object
    below the planned release height. Returns ``(reference, record)``; raises ``AHError`` (resolve without IK)."""
    from agentic_humanoids.orchestrator.pick.grasp import palm_offset

    plc = pc.place
    if plc.correction_mode == "local":
        dx = plc.correction_gain * (np.asarray(target, dtype=np.float64) - obj_k)
        if not plc.correction_lower_z:
            dx[2] = max(float(dx[2]), 0.0)
        q_new, info = local_correction(q_meas, q_cmd, body_k, side, palm_offset(side) + np.asarray(relp, float), dx,
                                       limits=arm_limits(side, plc.ik_joint_limits_deg), frozen=frozen_mask(plc.correction_frozen_joints),
                                       damping=plc.correction_damping_m, max_step_rad=plc.correction_max_step_rad, iters=plc.correction_iters)  # fmt: skip
        ref_c = arm_move_reference(q_cmd, q_new, body_k, side, 20.0, plc.correction_move_s, plc.pre_release_hold_s,
                                   "orchestrator.pick.place_exec (local release correction)")  # fmt: skip
        return ref_c, {"object_cmd_w": np.round(obj_k + dx, 4).tolist(), "mode": "local"} | info
    cand = np.asarray(target, dtype=np.float64) - plc.correction_gain * e_track
    if not plc.correction_lower_z:
        cand[2] = max(float(cand[2]), float(target[2]))
    ref_c, _, _ = _solve(q_cmd, body_k, side, cand, approach, relp, pc, max_err_m=plc.search_max_err_m, move_s=plc.correction_move_s)
    return ref_c, {"object_cmd_w": np.round(cand, 4).tolist(), "mode": "resolve"}


def run_place(req, rt, extra: dict, timings: dict, writer) -> Any:
    """``place`` (module docstring). Returns an ``ExecutionResult``; raises nothing the caller does not catch.

    Example:
        >>> run_place.__name__
        'run_place'
    """
    from agentic_humanoids.orchestrator.pick.execute import _held_radius, _result

    sim, pc = rt.sim, rt.pcfg
    plc = pc.place
    held = sim.attached()
    metrics: dict[str, Any] = {"success": False, "fell": False, "executed": False}
    if held is None:
        extra["failure_mode"] = "not_holding"
        return _result(req, ExecutionStatus.ERROR, metrics=metrics, extra=extra,
                       error=invalid_request("place needs a held object (precondition holding(*))", stage="request",
                                             detail={"reason": "not_holding"}))  # fmt: skip
    from agentic_humanoids.orchestrator.executors.place import container_inner_aabb

    aabb, src, why = container_inner_aabb(req, sim.spec.extras, plc.fallback_container_half_m, plc.fallback_container_floor_z_m)
    if aabb is None:  # multi-container scenes (M5): extras["containers"][object_id]; else the 083 basket; else the target
        extra["failure_mode"] = "request"
        return _result(req, ExecutionStatus.ERROR, metrics=metrics, extra=extra,
                       error=invalid_request(f"place needs a container ({why}: {req.object_id!r})", stage="request", detail={"reason": why}))  # fmt: skip
    extra["container_id"], extra["container_source"] = req.object_id, src
    lo, hi = np.asarray(aabb[0], dtype=np.float64), np.asarray(aabb[1], dtype=np.float64)
    o = sim.objects()[held]
    r = _held_radius(o)
    from agentic_humanoids.sim.grasp import primitive_half_extents

    half_obj = primitive_half_extents(o["shape"], o["size"])
    extra |= {"held_object": held, "container_inner_aabb": [lo.round(4).tolist(), hi.round(4).tolist()]}
    hold = sim.hold(pc.execution.generation_hold_s, name="place_plan_hold")
    if hold.terminated:
        extra["failure_mode"] = "fall"
        return _result(req, ExecutionStatus.ABORTED, metrics=metrics | {"fell": True}, extra=extra, error=robot_fell("fell before place", stage="execute"))
    t1 = time.time()
    pel = sim.pelvis_pose()
    side = sim.side
    extra["hand"] = side  # strings go in extra (ExecutionResult.metrics is numeric)
    last = rt.last_reference
    q_from = np.asarray(last.q[-1], dtype=np.float64) if last is not None else np.asarray(sim.robot_state()["q"], dtype=np.float64)
    rel = sim.attach_rel()
    relp = rel.pos if rel is not None else np.zeros(3)
    yaw = float(quat_yaw(robot_base_pose(pel).quat))
    approach = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    root_z = float(last.root_pos[-1][2]) if last is not None else None
    body = _body(pel, root_z)
    o_now = sim.objects()[held]
    half_w = footprint_half(o, o_now.get("quat", [1.0, 0.0, 0.0, 0.0]))  # held orientation (the snap made it axis-aligned)
    # legacy release_heights_m put the centre h + r above the rim: lowest point h + r - half height
    clearances = list(plc.release_clearances_m) or [float(h) + r - float(half_w[2]) for h in plc.release_heights_m]
    # agent-chosen "how" (SkillRequest.options): one release height, and/or one of the three release points
    opt_h, opt_pt = req.options.get("release_height_m"), str(req.options.get("release_point") or "auto")
    if opt_pt not in RELEASE_POINTS:
        extra["failure_mode"] = "request"
        return _result(req, ExecutionStatus.ERROR, metrics=metrics, extra=extra,
                       error=invalid_request(f"release_point must be one of {RELEASE_POINTS}", stage="request", detail={"reason": "release_point"}))  # fmt: skip
    if opt_h is not None:
        clearances = [float(opt_h)]
    cands = release_candidates(lo, hi, half_w, np.asarray(o_now["pos"], dtype=np.float64)[:2], clearances, plc.opening_margin_m)
    if opt_pt != "auto":  # release_candidates gives (center, toward_hand, near_edge) per height
        k_pt = RELEASE_POINTS.index(opt_pt) - 1
        cands = cands[k_pt::3]
    extra["place_options"] = {"release_height_m": opt_h, "release_point": opt_pt}
    ref = pinfo = None
    tried: list[dict] = []
    target = palm_tgt = None
    slab = table_slab(sim.spec.extras, pc.scenes.table) if plc.path_table_margin_m is not None else None
    walls = container_walls(sim.spec.extras, req.object_id) if plc.path_container_margin_m is not None else []

    def _sweep(q_path) -> tuple[float, int, str]:
        """Deepest carry intrusion into the table top or a container's walls: (m, frame, 'table' | 'rim')."""
        dt, kt = table_path_violation(q_path, body, side, relp, half_w, slab, float(plc.path_table_margin_m)) if slab is not None else (0.0, -1)
        dw, kw = walls_violation(held_centres(q_path, body, side, relp), half_w, walls, float(plc.path_container_margin_m)) if walls else (0.0, -1)
        return (dt, kt, "table") if dt >= dw else (dw, kw, "rim")

    first_ok = None  # lowest IK-feasible release (the earlier choice) in case every one sweeps through the table / a rim
    for cand in cands:
        try:
            ref, pinfo, palm_tgt = _solve(q_from, body, side, cand, approach, relp, pc)
        except AHError as e:
            tried.append({"object_target_w": np.round(cand, 3).tolist(), "error": (e.info.detail or {}).get("reason"),
                          "ik_err_mm": round(1000 * float(((e.info.detail or {}).get("ik") or {}).get("pos_err_m", np.nan)), 1)})  # fmt: skip
            ref = None
            continue
        if slab is not None or walls:  # the carry must not push the held object into the table or a rim (a physics grasp loses it)
            d, k, what = _sweep(ref.q)
            if d > 0:
                tried.append({"object_target_w": np.round(cand, 3).tolist(), "error": f"path_{what}", f"path_{what}_mm": round(1000 * d, 1),
                              "frame": k})  # fmt: skip
                first_ok = first_ok or (ref, pinfo, palm_tgt, cand, d, what)
                ref = None
                _, c0 = _predict(q_from, body, side, relp)
                via, mode = None, None
                if slab is not None and plc.retreat_margin_m is not None:  # back off the table at carry height, then down
                    via = retreat_point(c0, slab, half_w, float(plc.retreat_margin_m))
                    mode = "retreat" if via is not None else None
                lifted = lift_point(c0 if via is None else via, walls, half_w, float(plc.path_container_margin_m or 0.0))
                if lifted is not None:  # rise above the highest rim + margin before moving over any container
                    via, mode = lifted, "lift" if mode is None else "retreat+lift"
                if via is not None:
                    try:
                        via_ref, _, _ = _solve(q_from, body, side, via, approach, relp, pc)
                        refb, pinfob, palmb = _solve(np.asarray(via_ref.q[-1], dtype=np.float64), body, side, cand, approach, relp, pc)
                        n_a = next(ph.end for ph in via_ref.phases if ph.name == "reach")
                        comb = concat_carry(via_ref, n_a, refb)
                        d2, k2, what2 = _sweep(comb.q)
                    except AHError as e:
                        tried.append({"object_target_w": np.round(cand, 3).tolist(), "error": f"ik_{mode}",
                                      "via_w": via.tolist(), "reason": (e.info.detail or {}).get("reason")})  # fmt: skip
                        continue
                    if d2 > 0:
                        tried.append({"object_target_w": np.round(cand, 3).tolist(), "error": f"path_{what2}_{mode}",
                                      f"path_{what2}_mm": round(1000 * d2, 1), "frame": k2, "via_w": via.tolist()})  # fmt: skip
                        continue
                    ref, pinfo, palm_tgt = comb, pinfob | {"via_w": via.tolist()}, palmb
                    extra["place_carry"] = {"mode": mode, "via_w": via.tolist(), f"direct_path_{what}_mm": round(1000 * d, 1)}
                    target = cand
                    break
                continue
        target = cand
        break
    if ref is None and first_ok is not None:  # no clear carry: keep the earlier choice, disclosed
        ref, pinfo, palm_tgt, target, d, what = first_ok
        extra[f"path_{what}_violation_mm"] = round(1000 * d, 1)
    extra["place_tried"] = tried
    release_mode = "ordered" if ref is not None else None
    if ref is None and plc.fallback == "closest_reachable" and opt_h is None and opt_pt == "auto":  # an explicit choice is not overridden
        from agentic_humanoids.orchestrator.pick.place_search import closest_reachable_release

        ref, pinfo, pred, tried2 = closest_reachable_release(q_from, body.pos, body.quat, side, relp, approach, lo, hi, float(max(half_w[:2])),
                                                             pc, release=False)  # fmt: skip
        extra["place_search"] = tried2
        if ref is not None:
            target, release_mode = np.asarray(pred, dtype=np.float64), f"closest_reachable ({pinfo.get('margin_tier')} bound)"
            palm_tgt = body.apply(np.asarray(pinfo["target_pelvis"], dtype=np.float64))
    extra["place_release_mode"] = release_mode
    timings["plan_s"] = time.time() - t1
    if ref is None:
        near = [t for t in extra.get("place_search") or [] if t.get("predicted_w")]
        if near:
            metrics["release_from_centre_mm"] = min(t["from_centre_mm"] for t in near)
        extra["failure_mode"] = "ik"
        return _result(req, ExecutionStatus.ERROR, metrics=metrics, extra=extra, timings=timings,
                       error=make_error("TARGET_UNREACHABLE", "no hand pose over the container opening", stage="plan",
                                        detail={"reason": "ik_place", "tried": len(tried),
                                                "best_ik_err_mm": min((t["ik_err_mm"] for t in tried if t.get("ik_err_mm") == t.get("ik_err_mm")), default=None)}))  # fmt: skip
    ctr = 0.5 * (lo[:2] + hi[:2])
    _, pred0 = _predict(ref.q[-1], body, side, relp)
    extra["object_target_w"] = np.round(target, 4).tolist()
    metrics["release_from_centre_mm"] = round(1000 * float(np.linalg.norm(pred0[:2] - ctr)), 1)  # planned (FK)
    metrics["planned_clearance_above_rim_m"] = round(float(pred0[2] - half_w[2] - hi[2]), 3)
    extra["place_plan"] = {k: v for k, v in pinfo.items() if k != "ik"} | {"palm_target_w": np.round(palm_tgt, 4).tolist()}
    if writer is not None:
        writer.write_motion("motion_place.npz", ref)
        writer.write_json("plan.json", extra["place_plan"])
    sim.start_basket_detector([lo.tolist(), hi.tolist()], held, r)  # 087 rule, for comparison
    sim.start_container_detector([lo.tolist(), hi.tolist()], held, half_obj.tolist())
    t1 = time.time()
    n0 = len(sim.recorder)

    def fell(seg_name: str):
        tel_ = sim.save_telemetry(str(writer.dir / "telemetry.npz")) if writer is not None else None
        extra["failure_mode"] = "fall"
        timings["execution_s"] = time.time() - t1
        return _result(req, ExecutionStatus.ABORTED, metrics=metrics | {"fell": True, "executed": True}, extra=extra, timings=timings,
                       error=robot_fell(f"robot fell during {seg_name}", stage="execute"), telemetry_path=tel_)  # fmt: skip

    seg = sim.execute(ref, name="place", align=True, max_s=pc.execution.max_segment_s, extra_hold_s=0.0)
    if seg.terminated:
        return fell("place")
    # ---- closed loop before the release -------------------------------------------------------------------------
    corr: list[dict] = []
    q_cmd = np.asarray(ref.q[-1], dtype=np.float64)
    best: dict | None = None  # best over-the-opening check so far: {"k", "err", "q_cmd"} (release_keep_inside)
    stop = None
    for k in range(int(plc.max_release_corrections) + 1):
        rec, obj_k, body_k, e_track, q_meas = _check(sim, held, side, relp, root_z, q_cmd, target, (lo, hi, half_w), plc, k, corr)
        corr.append(rec)
        if rec["ok"]:
            stop = "gate_ok"
            break
        if plc.release_keep_inside and best is not None and rec["err_xy_mm"] > best["err"]:
            stop = "error_grew"  # the last correction made it worse than an over-the-opening check: stop correcting
            break
        if rec["inside"] and (best is None or rec["err_xy_mm"] < best["err"]):
            best = {"k": k, "err": rec["err_xy_mm"], "q_cmd": q_cmd.copy()}
        if k >= plc.max_release_corrections:
            stop = "max_corrections"
            break
        try:
            ref_c, rec["correction"] = _correction(q_cmd, q_meas, body_k, side, target, obj_k, e_track, approach, relp, pc)
        except AHError as e:
            rec["correction"] = {"error": (e.info.detail or {}).get("reason")}
            stop = "correction_ik"
            break
        seg = sim.execute(ref_c, name=f"place_corr{k}", align=True, max_s=pc.execution.max_segment_s, extra_hold_s=0.0)
        if seg.terminated:
            extra["release_corrections"] = corr
            return fell("place correction")
        q_cmd = np.asarray(ref_c.q[-1], dtype=np.float64)
    reverted = None
    if plc.release_keep_inside and best is not None and not corr[-1]["inside"]:
        # a correction moved the object off the opening: go back to the best over-the-opening command (SONIC's error
        # repeats with the command: base_v2 L2 s1 went back to its first command and measured 73.7 mm vs 64.5 mm)
        ref_r = arm_move_reference(q_cmd, best["q_cmd"], body_k, side, 20.0, plc.correction_move_s, plc.pre_release_hold_s,
                                   "orchestrator.pick.place_exec (revert to the best over-the-opening command)")  # fmt: skip
        seg = sim.execute(ref_r, name="place_revert", align=True, max_s=pc.execution.max_segment_s, extra_hold_s=0.0)
        if seg.terminated:
            extra["release_corrections"] = corr
            return fell("place revert")
        q_cmd, reverted = best["q_cmd"], best["k"]
        rec = _check(sim, held, side, relp, root_z, q_cmd, target, (lo, hi, half_w), plc, len(corr), corr)[0]
        corr.append(rec | {"revert_to": reverted})
    extra["release_corrections"] = corr
    extra["release_correction_stop"] = stop
    extra["release_reverted_to"] = reverted
    metrics["release_corrections"] = sum(1 for c in corr if "object_cmd_w" in (c.get("correction") or {}))
    metrics["release_reverted"] = reverted is not None
    metrics["release_gate_ok"] = bool(corr and corr[-1]["ok"])
    if corr and not corr[-1]["inside"] and not plc.release_outside_opening:
        # never drop the object outside the container: keep holding it and let the caller re-stance and retry
        obj_k = np.asarray(sim.objects()[held]["pos"], dtype=np.float64)
        metrics |= {"executed": True, "released": False, "still_holding": sim.attached() == held,
                    "release_measured_from_centre_mm": round(1000 * float(np.linalg.norm(obj_k[:2] - ctr)), 1)}  # fmt: skip
        extra["failure_mode"] = "out_of_reach"
        timings["execution_s"] = time.time() - t1
        tel = sim.save_telemetry(str(writer.dir / "telemetry.npz")) if writer is not None else None
        return _result(req, ExecutionStatus.TASK_FAILED, metrics=metrics, extra=extra, timings=timings, telemetry_path=tel,
                       error=make_error("TARGET_UNREACHABLE", "held object not over the container opening; not released", stage="execute",
                                        detail={"reason": "out_of_reach", "err_xy_mm": corr[-1]["err_xy_mm"],
                                                "object_w": corr[-1]["object_w"], "still_holding": metrics["still_holding"]}))  # fmt: skip
    # ---- release + detect -----------------------------------------------------------------------------------------
    obj_rel = np.asarray(sim.objects()[held]["pos"], dtype=np.float64)
    palm_rel = np.asarray(sim.palm_pose(side).pos, dtype=np.float64)
    extra["release"] = {"object_planned_w": np.round(target, 4).tolist(), "object_measured_w": np.round(obj_rel, 4).tolist(),
                        "palm_planned_w": np.round(palm_tgt, 4).tolist(), "palm_measured_w": np.round(palm_rel, 4).tolist()}  # fmt: skip
    metrics["release_err_xy_mm"] = round(1000 * float(np.linalg.norm(obj_rel[:2] - target[:2])), 1)
    metrics["release_palm_err_mm"] = round(1000 * float(np.linalg.norm(palm_rel - palm_tgt)), 1)
    metrics["release_measured_from_centre_mm"] = round(1000 * float(np.linalg.norm(obj_rel[:2] - ctr)), 1)
    metrics["release_clearance_above_rim_m"] = round(float(obj_rel[2] - half_w[2] - hi[2]), 3)  # measured lowest point - rim
    metrics["release_inside_opening"] = _inside_footprint(obj_rel, lo, hi, half_w, 0.0)
    sim.release()
    t_end = float(sim.container_result().get("thresholds", {}).get("timeout_s", plc.settle_fallback_timeout_s)) + plc.settle_extra_s
    t_min = float(sim.basket_result().get("thresholds", {}).get("window_s", plc.basket_window_fallback_s)) + plc.basket_window_margin_s
    waited = 0.0
    while waited < t_end:
        seg = sim.hold(plc.settle_poll_s, name="place_settle")
        waited += plc.settle_poll_s
        if seg.terminated:
            return fell("place settle")
        if sim.container_result().get("done") and waited >= t_min:
            break
    timings["execution_s"] = time.time() - t1
    tel = sim.save_telemetry(str(writer.dir / "telemetry.npz")) if writer is not None else None
    cr, br = sim.container_result(), sim.basket_result()
    extra["container_detector"] = cr
    extra["basket_detector"] = br
    a = sim.recorder.arrays()
    ids = list(sim.objects())
    final = a["obj_pos"][-1][ids.index(held)] if a else None
    metrics |= {"executed": True, "success": bool(cr.get("success", False)), "released": bool(cr.get("released", False)),
                "basket_detector_success": bool(br.get("success", False)), "container_reason": cr.get("reason"),
                "settle_time_s": cr.get("settle_time_s"),
                "final_obj_in_aabb": None if final is None else bool(np.all(final[:2] >= lo[:2]) and np.all(final[:2] <= hi[:2])),
                "place_xy_err_mm": None if final is None else round(1000 * float(np.linalg.norm(final[:2] - target[:2])), 1),
                "duration_s": round((len(sim.recorder) - n0) * sim.step_s, 3)}  # fmt: skip
    extra["failure_mode"] = None if metrics["success"] else (cr.get("reason") if metrics["released"] else "grasp_window")
    st = ExecutionStatus.SUCCEEDED if metrics["success"] else ExecutionStatus.TASK_FAILED
    return _result(req, st, metrics=metrics, extra=extra, timings=timings, telemetry_path=tel)
