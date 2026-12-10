"""Plan one two-hand ``pick_stand`` step for the real G1 (:mod:`agentic_humanoids.real.pick_bimanual`).

``real.pick_step.plan_pick_step`` hands the step over when ``pick_bimanual.two_hands_wanted`` is true for the object.
The step folder has the same files as a one-hand pick (``plan.json``, ``sonic_arrays.npz``,
``reference/<pick.motion_name>/``, ``hand_schedule.json``, ``api1/<request>/motion.npz``) and the plan the same keys,
so ``real.plan``, the sim gate and ``scripts/real/g1_task.sh`` need nothing new. Nothing here drives the robot.

Example (a perceiver after ``perceive()`` is needed)::

    res = plan_bimanual_step(executor, request, 0, time.time(), target, box)
    res.provenance.extra["plan"]["variant"]                                  # 'two_hand'
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from agentic_humanoids.real.config import REPO_ROOT
from agentic_humanoids.real.pick_bimanual import (
    SIDES,
    clamp_geometry,
    clamp_motion,
    clamp_schedule,
    export_bimanual,
    paddle_frame,
    squeeze_estimate,
)
from agentic_humanoids.schemas import ExecutionResult, Provenance, SkillRequest, Timings

__all__ = ["VARIANT", "plan_bimanual_step"]

VARIANT = "two_hand"
_NOTE = ("planned + exported only; neither the fingers nor the box are simulated (the sim gate checks the arms); the "
         "squeeze force is an estimate from joint gains, not a measurement; the box is set back down and released "
         "before the hands come back, so nothing is held when the motion ends")


def plan_bimanual_step(ex: Any, req: SkillRequest, k: int, t0: float, tgt: Any, box: dict[str, Any]) -> ExecutionResult:
    """Plan, export and check one two-hand pick of ``tgt`` (a tabletop target; ``box`` from
    ``real.executor.press_geometry``); ``ex`` is the ``RealPressExecutor``. Writes ``<out_dir>/step<k>/`` and sets
    ``ex.last`` as ``real.pick_step.plan_pick_step`` does.

    Steps: ``clamp_geometry`` (refusals: too narrow, too wide, turned, too low) -> ``clamp_motion`` (refusal: out of
    reach) -> ``export_bimanual`` (dwell, lift, set down, way back; checks) -> ``clamp_schedule``.

    The plan adds to the one-hand keys: ``variant`` (``"two_hand"``), ``grasp.hands`` (per hand: contact, open and
    raised pad points, hand target), ``grasp.separation_m``, ``squeeze`` (``pick_bimanual.squeeze_estimate``) and, in
    ``export``, ``release_frame`` / ``lower_frames`` / ``squeeze_frames``. ``api1.arm`` and ``hand_target`` are the
    right hand's (what the sim gate and the viewer read); ``api1.arms`` lists both.

    Example (a perceiver after ``perceive()`` is needed)::

        res = plan_bimanual_step(executor, SkillRequest(skill_id="pick_stand", object_id="box_1", target=...), 0,
                                 time.time(), target, press_geometry(executor.perceiver, target, cfg))
        res.status.value, [a["hand"] for a in res.provenance.extra["plan"]["hand_schedule"]["actions"][:2]]
        # ('SUCCEEDED', ['left', 'right'])
    """
    from agentic_humanoids.adapter.fk import effector_pos
    from agentic_humanoids.common.errors import make_error
    from agentic_humanoids.real.export import write_reference_folder
    from agentic_humanoids.real.pick import wrist_pose
    from agentic_humanoids.real.pick_step import _error
    from agentic_humanoids.schemas.motion import save_npz

    cfg, p, pb = ex.cfg, ex.cfg.pick, ex.cfg.pick_bimanual
    center, ext = box["center"], box["extents"]
    step_dir = ex.out_dir / f"step{k}"
    plan: dict[str, Any] = {
        "frame": "motion (feet-anchored world, z = 0 at the soles)", "skill_id": req.skill_id, "object_id": tgt.object_id,
        "variant": VARIANT, "box_center": center.round(4).tolist(), "box_yaw_rad": tgt.yaw_rad, "box_extents_m": ext,
        "box_top_z_m": round(float(tgt.top_z), 4), "table_z_m": round(float(tgt.table_z), 4),
        "pelvis_xy_from_feet_m": ex.perceiver.frame.extra.get("robot", {}).get("pelvis_xy_from_feet_m"),
        "after_walk_m": [round(float(v), 4) for v in ex.walked_xy] if ex.walks else None}  # fmt: skip
    geo = clamp_geometry(center, tgt.yaw_rad, ext, float(tgt.top_z), plan["table_z_m"], cfg)
    target = geo["hands"]["right"]["hand_target"]
    plan.update(grasp_point=geo["grasp_point"].round(4).tolist(), hand_target=target.round(4).tolist(),
                grasp={"arm": "both", "type": pb.grasp_type, "contact_offset_wrist_m": list(pb.contact_offset_m),
                       "wrist_rotation_at_contact": np.round(geo["rotation"], 4).tolist(),
                       "width_m": geo["width_m"], "depth_m": geo["depth_m"], "yaw_rad": geo["yaw_rad"],
                       "min_width_m": pb.min_width_m, "max_width_m": pb.max_width_m,
                       "contact_z_m": geo["contact_z_m"], "min_contact_z_m": geo["min_contact_z_m"],
                       "separation_m": geo["separation_m"], "squeeze_depth_m": pb.squeeze_depth_m,
                       "table_edge_x_m": geo["edge_x"],
                       "hands": {s: {k_: np.round(v, 4).tolist() for k_, v in geo["hands"][s].items()} for s in SIDES}})  # fmt: skip
    step_dir.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        (step_dir / "plan.json").write_text(json.dumps(plan, indent=1, default=str))

    if geo["error"] is not None:
        save()
        return _error(ex, req, "INVALID_REQUEST", geo["error"]["message"], t0,
                      {"reason": geo["error"]["reason"], "width_m": geo["width_m"]}, plan=plan)  # fmt: skip
    t1 = time.time()
    motion, made = clamp_motion(geo, cfg)
    gen_s = time.time() - t1
    mdir = step_dir / "api1" / f"{req.request_id}-api1"
    mdir.mkdir(parents=True, exist_ok=True)
    mpath = save_npz(motion, mdir / "motion.npz")
    mpath = str(mpath.relative_to(REPO_ROOT)) if mpath.is_relative_to(REPO_ROOT) else str(mpath)
    plan["api1"] = {"state": "SUCCEEDED" if made["ik"]["passed"] else "FAILED", "motion_path": mpath, "error": None,
                    "bank_entry": None, "bank_distance_m": None, "ik": made["ik"], "arm": "right", "arms": list(SIDES),
                    "source": "real.pick_bimanual.clamp_motion", "marks": made["marks"]}  # fmt: skip
    if not made["ik"]["passed"]:
        ik = made["ik"]
        msg = (f"the {ik['worst'][0]} arm cannot hold the two-hand pose (frame {ik['worst'][1]}: {ik['max_pos_err_m']:.3f} m, "
               f"{ik['max_rot_err_deg']:.1f} deg off; limits {pb.ik_pos_tol_m} m, {pb.ik_rot_tol_deg} deg)")
        plan["api1"]["error"] = msg
        save()
        return _error(ex, req, "TARGET_UNREACHABLE", msg, t0, {"reason": "out_of_reach", **ik}, plan=plan)
    arrays, info, safety = export_bimanual(motion, made, geo, cfg, plan["table_z_m"])
    ref_dir = step_dir / "reference"
    np.savez(step_dir / "sonic_arrays.npz", **arrays)
    folder = write_reference_folder(arrays, ref_dir, p.motion_name, ex.writer) if ex.writer else None
    gf, pf = info["grasp_frame"], info["press_frame"]
    q, rp, rq = info["q_mj"], info["root_pos"], info["root_quat"]
    hand_plan = effector_pos(q, rp, rq, "right_rubber_hand")
    pads = []
    for s in SIDES:
        pos, rot = wrist_pose(q[gf], rp[gf], rq[gf], s)
        pads.append(pos + rot @ paddle_frame(cfg, s)["offset"])
    mid = np.mean(pads, axis=0)  # midway between the pad points while the squeeze is held
    off = float(np.linalg.norm(geo["grasp_point"] - mid))
    plan["export"] = {k_: v for k_, v in info.items() if k_ not in ("q_mj", "root_pos", "root_quat")}
    plan["export"]["hand_at_press"] = np.round(hand_plan[pf], 4).tolist()
    plan["export"]["grasp_center_at_grasp"] = np.round(mid, 4).tolist()
    plan["export"]["reference_dir"] = None if folder is None else str(ref_dir)
    plan["squeeze"] = squeeze_estimate(q[gf], geo, cfg)
    plan["safety"] = safety
    sched = clamp_schedule(info, cfg)
    (step_dir / "hand_schedule.json").write_text(json.dumps(sched, indent=1))
    plan["hand_schedule"] = sched
    plan["hand_schedule_file"] = "hand_schedule.json"
    save()
    ex.last = {"status": "SUCCEEDED" if safety["passed"] else "ABORTED", "step_dir": str(step_dir), **plan}
    extra = {"executed_on_robot": False, "plan": plan, "step_dir": str(step_dir), "note": _NOTE}
    met = {"duration_s": info["duration_s"], "max_joint_speed_rad_s": safety["metrics"]["max_joint_speed_rad_s"],
           "ee_err_plan_mm": float(1000 * np.linalg.norm(hand_plan[pf] - target)), "grasp_center_err_mm": 1000 * off}  # fmt: skip
    tim = Timings(generation_s=gen_s, total_s=time.time() - t0)
    if not safety["passed"]:
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="ABORTED", metrics=met,
                               motion_path=mpath, run_dir=str(step_dir), timings=tim,
                               error=make_error("NO_FEASIBLE_CANDIDATE", "exported motion failed the gantry checks: " + "; ".join(safety["failures"])[:500], stage="real"),
                               provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip
    return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="SUCCEEDED", metrics=met,
                           motion_path=mpath, run_dir=str(step_dir), timings=tim,
                           provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip
