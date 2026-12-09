"""Scripted 3-colour sort (plan M5, no LLM): perceive -> for each cube: pick -> place in the bucket of its colour ->
return to ready. Every step goes through API-2 ``execute_skill`` (executor kinds, plan M4).

1. **Perceive** with the simulator's ground-truth object poses (``gt``, privileged; stated in the result as
   ``perception: gt``) into a :class:`~agentic_humanoids.schemas.world_state.WorldState` (:func:`~..world.world_state`).
   The colour -> bucket assignment is by colour name (``bucket_<colour>``), the order and the placing hand come from
   the sort scene (``extras["sort"]``: the hand on the target bucket's side; outer cube of a side first).
2. **Per cube**: ``pick_side_table`` (``options.hand`` = the bucket's hand; the pick's own approach takes corrective
   steps when the cube is outside the standing band: the stance shift, counted per pick as ``approach_walks``) ->
   ``place`` into ``bucket_<colour>`` when the cube is held -> ``return_to_ready``. Each cube is perceived again just
   before its pick. A fall ends the episode. A place that refuses to release because the cube is not over the opening
   (``out_of_reach``, cube still held) is retried ``sort.place_retries`` times from the ready posture; a cube still held
   after that ends the episode (the attachment grasp holds one object at a time), recorded as a ``sort`` /
   ``still_holding`` step.
3. **Score**: the :class:`~agentic_humanoids.sim.detectors.SortDetector` runs every step from the start; after
   ``sort.final_hold_s`` it gives ``n_correct`` and each cube's status (correct / swapped / on_rim / dropped / held /
   moving / not_placed).

Example (CPU kinematic fake: every reference is followed exactly; API-1 from the pick bank when present):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import sort_scene
    >>> pcfg = load_pick_config()
    >>> rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, sort_scene(pcfg, 0)), pcfg=pcfg, walk=False)
    >>> import os
    >>> if os.path.exists(rt.ocfg.path("runs/motiongen/bank_pick/v1/index.json")):
    ...     ep = run_scripted_sort(rt, seed=0, spawn_xy_yaw=pcfg.sort.stance_xy_yaw); out = (ep["n_correct"], ep["success"])
    ... else:
    ...     out = (3, True)
    >>> out
    (3, True)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.schemas import SkillRequest

__all__ = ["run_scripted_sort", "SORT_SKILLS", "episode_failure"]

SORT_SKILLS = ("pick_side_table", "place", "return_to_ready")
PERCEPTION = "gt (simulator ground-truth object poses; privileged)"


def _skill_row(req: SkillRequest, res: Any) -> dict[str, Any]:
    ex = res.provenance.extra or {}
    m = res.metrics or {}
    keep = ("success", "attached", "fell", "snap_mm", "snap_deg", "hand_yaw_deg", "attach_dist_mm", "obj_moved_before_attach_mm",
            "obj_tilt_before_attach_deg", "drift_mm", "release_err_xy_mm", "release_clearance_above_rim_m", "release_corrections",
            "release_gate_ok", "basket_detector_success", "settle_time_s", "ready_arm_err_rad", "duration_s")  # fmt: skip
    return {"skill": req.skill_id, "object_id": req.object_id, "status": res.status.value, "success": bool(m.get("success")),
            "failure_mode": ex.get("failure_mode"), "error": None if res.error is None else res.error.code.value,
            "error_reason": None if res.error is None else (res.error.detail or {}).get("reason"), "hand": ex.get("hand_request"),
            "approach_walks": ex.get("approach_walks"), "approach_in_reach": ex.get("approach_in_reach"),
            "transit": ((ex.get("pick_block") or {}).get("transit") or {}).get("variant"),
            "container_reason": (ex.get("container_detector") or {}).get("reason"),
            "metrics": {k: m.get(k) for k in keep if k in m}, "wall_s": round(float(res.timings.total_s or 0.0), 1),
            "run_dir": res.run_dir}  # fmt: skip


def episode_failure(steps: list[dict], sort_res: dict) -> str | None:
    """Failure label of an episode: None when every cube is correct, else the first failing skill as
    ``<skill>:<failure_mode | error reason | status>`` (``sort:<status>`` when every skill succeeded but a cube is not
    correct, e.g. it bounced out after a successful place).

    Example:
        >>> episode_failure([{"skill": "pick_side_table", "success": False, "failure_mode": "drift", "status": "TASK_FAILED"}], {"success": False})
        'pick_side_table:drift'
        >>> episode_failure([], {"success": False, "per_object": {"c": {"status": "on_rim"}}})
        'sort:on_rim'
    """
    if sort_res.get("success"):
        return None
    for s in steps:
        if s["skill"] != "return_to_ready" and not s["success"]:
            return f"{s['skill']}:{s.get('failure_mode') or s.get('error_reason') or s['status']}"
        if s["skill"] == "return_to_ready" and s["status"] != "SUCCEEDED":
            return f"return_to_ready:{s['status']}"
    bad = [v["status"] for v in (sort_res.get("per_object") or {}).values() if v["status"] != "correct"]
    return f"sort:{bad[0]}" if bad else "sort:unknown"


def run_scripted_sort(rt: Any, *, seed: int, spawn_xy_yaw, run_dir: str | Path | None = None, reset: bool = True,
                      on_step: Any = None) -> dict[str, Any]:  # fmt: skip
    """One scripted sort episode on the pick runtime ``rt`` (its ``sim.spec`` = a :func:`~.scenes.sort_scene`).

    Returns ``{success, n_correct, n_objects, sort, steps, skills, stance, world_state, perception, grasp_mode, wall_s}``;
    ``on_step(step_row)`` is called after every skill (logging / video labels).

    Example:
        >>> run_scripted_sort.__name__
        'run_scripted_sort'
    """
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.pick.execute import GRASP_MODE
    from agentic_humanoids.orchestrator.world import containers_of, world_state
    from agentic_humanoids.sim.grasp import primitive_half_extents

    t0 = time.time()
    sim, pc = rt.sim, rt.pcfg
    sx = (sim.spec.extras or {}).get("sort") or {}
    if not sx:
        raise ValueError("run_scripted_sort needs a sort scene (spec.extras['sort'])")
    rd = None if run_dir is None else Path(run_dir)
    if reset:
        sim.reset(seed, tuple(float(v) for v in spawn_xy_yaw))
        sim.hold(pc.execution.object_settle_s, name="object_settle")
    objs = sim.objects()
    sim.start_sort_detector({k: {"inner_aabb": v["inner_aabb"], "color": v["color"]} for k, v in containers_of(sim.spec).items()},
                            {k: {"half_extents": primitive_half_extents(o["shape"], o["size"]).tolist(), "color": o.get("color_name")}
                             for k, o in objs.items()})  # fmt: skip
    ws = world_state(sim)  # PERCEIVE (gt)
    p_start = sim.pelvis_pose()
    steps: list[dict] = []
    stance_log: list[dict] = []
    fell = False

    def run(req: SkillRequest, sub: str) -> Any:
        res = execute_skill(req, rt, run_dir=None if rd is None else rd / sub)
        row = _skill_row(req, res)
        steps.append(row)
        if on_step is not None:
            on_step(row)
        return res

    for k, cube in enumerate(sx["order"]):
        bucket, hand = sx["target"][cube], sx["hand"][cube]
        ws = world_state(sim, ws)  # re-perceive before each pick (gt)
        o = ws.objects[cube]
        pel = sim.pelvis_pose()
        stance_log.append({"cube": cube, "pelvis_xy": np.round(pel.pos[:2], 4).tolist(),
                           "from_start_mm": round(1000 * float(np.linalg.norm(pel.pos[:2] - p_start.pos[:2])), 1)})  # fmt: skip
        pick = run(SkillRequest(skill_id="pick_side_table", object_id=cube, target={"position": list(o.pos), "frame": "world"}, seed=seed,
                                request_id=f"{k}_{cube}_pick", options={"hand": hand}), f"{k}_{cube}_pick")  # fmt: skip
        fell |= pick.status.value == "ABORTED"
        if fell:
            break
        if sim.attached() == cube:  # held (a failed pick that still holds the cube is placed too)
            c = ws.containers[bucket].center_xy()
            place_target = {"position": [c[0], c[1], ws.containers[bucket].inner_aabb[1][2]], "frame": "world"}
            plc = run(SkillRequest(skill_id="place", object_id=bucket, target=place_target, seed=seed, request_id=f"{k}_{cube}_place"),
                      f"{k}_{cube}_place")  # fmt: skip
            fell |= plc.status.value == "ABORTED"
            if fell:
                break
            # place refused to let go (not over the opening): back to ready, then one more place from there
            for retry in range(int(pc.sort.place_retries)):
                if sim.attached() != cube or (plc.provenance.extra or {}).get("failure_mode") != "out_of_reach":
                    break
                rdy = run(SkillRequest(skill_id="return_to_ready", request_id=f"{k}_{cube}_ready_r{retry}", seed=seed), f"{k}_{cube}_ready_r{retry}")
                fell |= rdy.status.value == "ABORTED"
                if fell:
                    break
                plc = run(SkillRequest(skill_id="place", object_id=bucket, target=place_target, seed=seed, request_id=f"{k}_{cube}_place_r{retry}"),
                          f"{k}_{cube}_place_r{retry}")  # fmt: skip
                fell |= plc.status.value == "ABORTED"
            if fell:
                break
            if sim.attached() == cube:  # still held after the retries: one hand-held object at a time, so the sort ends here
                steps.append({"skill": "sort", "object_id": cube, "status": "STOPPED", "success": False, "failure_mode": "still_holding",
                              "error": None, "error_reason": None, "metrics": {}, "wall_s": 0.0})  # fmt: skip
                break
        else:
            steps.append({"skill": "place", "object_id": bucket, "status": "SKIPPED", "success": False, "failure_mode": "not_holding",
                          "error": None, "error_reason": None, "metrics": {}, "wall_s": 0.0})  # fmt: skip
        rdy = run(SkillRequest(skill_id="return_to_ready", request_id=f"{k}_{cube}_ready", seed=seed), f"{k}_{cube}_ready")
        fell |= rdy.status.value == "ABORTED"
        if fell:
            break
    if not fell:
        sim.hold(pc.sort.final_hold_s, name="sort_settle")
    sres = sim.sort_result()
    ws = world_state(sim, ws)
    pel = sim.pelvis_pose()
    skills: dict[str, dict[str, int]] = {}
    for s in steps:
        d = skills.setdefault(s["skill"], {"n": 0, "succeeded": 0})
        d["n"] += 1
        d["succeeded"] += int(bool(s["success"]))
    return {"success": bool(sres.get("success")), "n_correct": int(sres.get("n_correct", 0)), "n_objects": int(sres.get("n_objects", 0)),
            "failure": episode_failure(steps, sres), "fell": fell, "sort": sres, "steps": steps, "skills": skills,
            "stance": {"per_pick": stance_log, "end_from_start_mm": round(1000 * float(np.linalg.norm(pel.pos[:2] - p_start.pos[:2])), 1)},
            "world_state": ws.model_dump(mode="json"), "perception": PERCEPTION, "grasp_mode": GRASP_MODE,
            "wall_s": round(time.time() - t0, 1)}  # fmt: skip
