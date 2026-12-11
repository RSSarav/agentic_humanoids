"""Simulator backend of the subtask chain (kept minimal; the real G1 backend is ``real.subtask_runner``).

Runs on a ``PickRuntime`` (``IsaacPickRuntime`` or the CPU ``KinematicPickRuntime``): stance = the pick's corrective
walk-bank approach when the object is outside the band, approach = :func:`.motions.dreamcontrol_reach` (or IK when
``approach`` is configured ``ik``), IK subtasks = :func:`.motions.ik_palm_motion` / :func:`.motions.ik_held_object_motion`,
close = IK stroke with the grasp window open (attachment grasp: the weld; disclosed), release = ``sim.release()``.
:func:`execute_sim_chain` is the API-2 entry ``pick.execute`` routes to when the chain is enabled.

Example:
    >>> SimSubtaskBackend.__name__
    'SimSubtaskBackend'
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from agentic_humanoids.common.errors import AHError, make_error
from agentic_humanoids.frames import quat_yaw

__all__ = ["SimSubtaskBackend", "execute_sim_chain", "use_subtask_chain"]


def use_subtask_chain(req: Any, scfg: Any = None) -> bool:
    """``options["subtask_chain"]`` when given, else the config's ``enabled`` (default false: the one-shot pick).

    Example:
        >>> from agentic_humanoids.schemas import SkillRequest
        >>> use_subtask_chain(SkillRequest(skill_id="place")), use_subtask_chain(SkillRequest(skill_id="place", options={"subtask_chain": True}))
        (False, True)
    """
    v = (req.options or {}).get("subtask_chain")
    if v is not None:
        return bool(v)
    if scfg is None:
        from agentic_humanoids.orchestrator.subtasks.config import load_subtask_config

        scfg = load_subtask_config()
    return bool(scfg.enabled)


class SimSubtaskBackend:
    """See module docstring. ``rt``: ``PickRuntime``; ``scfg``: subtask config.

    Example:
        >>> SimSubtaskBackend(None, None).rt is None
        True
    """

    def __init__(self, rt: Any, scfg: Any) -> None:
        self.rt, self.scfg = rt, scfg

    def prepare(self, skill_id: str, object_id: str, options: dict, sensors: Any) -> dict[str, Any]:
        """Grasp plan (``plan_side_back``) at the current stance for the perceived object; place: held object + container.

        Example:
            >>> SimSubtaskBackend.prepare.__name__
            'prepare'
        """
        from agentic_humanoids.orchestrator.geometry import robot_base_pose
        from agentic_humanoids.orchestrator.pick.grasp import plan_side_back

        sim, pc = self.rt.sim, self.rt.pcfg
        if skill_id == "place":
            held = sim.attached()
            if held is None:
                raise AHError(make_error("INVALID_REQUEST", "place needs a held object", stage="request", detail={"reason": "not_holding"}))
            yaw = float(quat_yaw(sim.pelvis_pose().quat))
            return {"object_id": held, "perceive_id": held, "container_id": object_id, "side": sim.side,
                    "approach_w": [float(np.cos(yaw)), float(np.sin(yaw)), 0.0], "pcfg": pc}  # fmt: skip
        cam = sensors.read("camera", object_id=object_id)
        if cam.get("pos") is None:
            raise AHError(make_error("PERCEPTION_FAILED", f"{object_id} not perceived", stage="perceive", detail={"reason": "not_perceived"}))
        obj = dict(sim.objects()[object_id]) | {"pos": tuple(cam["pos"])}
        support = float((sim.spec.extras or {}).get("support_top_z", 0.0))
        gcp = pc.grasp.for_profile("table")
        hand = options.get("hand") or (None if gcp.hand == "auto" else gcp.hand)
        plan = plan_side_back(obj, robot_base_pose(sim.pelvis_pose()), support, pc, gc=gcp, side=hand)
        off = np.array([float(options.get(k, 0.0)) / 100.0 for k in ("aim_dx_cm", "aim_dy_cm", "aim_dz_cm")])
        c = np.asarray(cam["pos"], float)
        a = np.asarray(plan.approach_w, float)
        g = np.asarray(plan.grasp_w, float) - c + off
        sim.set_grasp_side(plan.side, attach_rule=gcp.attach_rule, snap=gcp.snap)
        sim.start_pick_detector(object_id, support)
        return {"object_id": object_id, "side": plan.side, "approach_w": a.tolist(), "grasp_rel_w": g.tolist(),
                "pre_grasp_rel_w": (g - self.scfg.motion.pre_grasp_standoff_m * a).tolist(),
                "rot_target_w": plan.rot_target_w().tolist(), "pcfg": pc, "support_top_z": support}  # fmt: skip

    def run(self, spec: Any, ctx: dict, options: dict) -> dict[str, Any]:
        """Motion from the current state, executed on the sim (module docstring).

        Example:
            >>> SimSubtaskBackend.run.__name__
            'run'
        """
        from agentic_humanoids.orchestrator.subtasks.motions import dreamcontrol_reach, ik_held_object_motion, ik_palm_motion

        sim, pc, mc = self.rt.sim, self.rt.pcfg, self.scfg.motion
        side, obj = ctx["side"], np.asarray(ctx["object_w"], float)
        R = None if ctx.get("rot_target_w") is None else np.asarray(ctx["rot_target_w"], float)
        name, info = spec.name, {}
        if spec.motion == "walk":
            from agentic_humanoids.orchestrator.pick.stance import approach_corrective, stance_check

            if stance_check(sim.pelvis_pose(), obj, pc, side=side)["in_band"] or self.rt.walk_bank is None:
                return {"walked": False}
            ex: dict[str, Any] = {}
            ok, seg = approach_corrective(self.rt, obj, ex, None, None, side=side)
            if seg is not None:
                raise AHError(make_error("ROBOT_FELL", "robot fell during the stance walk", stage="execute", detail={"reason": "fall"}))
            return {"walked": True, "walks": int(ex.get("approach_walks", 0) or 0)}
        if name == "approach" and spec.motion == "dreamcontrol":
            pre = obj + np.asarray(ctx["pre_grasp_rel_w"], float)
            m, info = dreamcontrol_reach(self.rt, "pick_side_table", side, pre, seed=options.get("seed"), motion_prompt=options.get("motion_prompt"),
                                         hold_s=mc.approach_hold_s, pass_prompt=mc.pass_motion_prompt)  # fmt: skip
        elif name in ("approach", "pre_grasp"):
            m, info = ik_palm_motion(sim, pc, side, obj + np.asarray(ctx["pre_grasp_rel_w"], float), R, move_s=mc.ik_move_s, hold_s=mc.ik_hold_s)
        elif name == "close":
            m, info = ik_palm_motion(sim, pc, side, obj + np.asarray(ctx["grasp_rel_w"], float), R, move_s=mc.close_stroke_s,
                                     hold_s=mc.close_dwell_s, open_window=True)  # fmt: skip
        elif name == "lift":
            m, info = ik_palm_motion(sim, pc, side, sim.palm_pose(side).pos + [0.0, 0.0, mc.lift_m], R, move_s=mc.ik_move_s, hold_s=mc.ik_hold_s)
        elif name in ("transport", "lower"):
            from agentic_humanoids.orchestrator.executors.place import container_inner_aabb
            from agentic_humanoids.schemas import SkillRequest

            box, _, why = container_inner_aabb(SkillRequest(skill_id="place", object_id=ctx["container_id"]), sim.spec.extras,
                                               pc.place.fallback_container_half_m, pc.place.fallback_container_floor_z_m)  # fmt: skip
            if box is None:
                raise AHError(make_error("INVALID_REQUEST", f"no container footprint ({why})", stage="plan", detail={"reason": "no_container"}))
            lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
            h = mc.transport_clearance_m if name == "transport" else mc.lower_clearance_m
            tgt = np.r_[0.5 * (lo[:2] + hi[:2]), hi[2] + h + 0.05]
            m, info = ik_held_object_motion(sim, pc, side, tgt, ctx["approach_w"], move_s=mc.ik_move_s)
        elif name == "release":
            sim.release()
            seg = sim.hold(mc.release_hold_s, name="subtask_release")
            if seg.terminated:
                raise AHError(make_error("ROBOT_FELL", "robot fell", stage="execute", detail={"reason": "fall"}))
            return {"released": True}
        elif name == "retreat":
            a = np.asarray(ctx["approach_w"], float)
            m, info = ik_palm_motion(sim, pc, side, sim.palm_pose(side).pos - mc.retreat_m * a + [0, 0, mc.retreat_m], None,
                                     move_s=mc.ik_move_s, hold_s=mc.ik_hold_s)  # fmt: skip
        else:
            raise AHError(make_error("INVALID_REQUEST", f"no sim motion for subtask {name}", stage="plan", detail={"reason": "subtask"}))
        seg = sim.execute(m, name=f"subtask_{name}", align=True)
        if seg.terminated:
            raise AHError(make_error("ROBOT_FELL", f"robot fell during {name}", stage="execute", detail={"reason": "fall"}))
        self.rt.last_reference = m
        return {k: v for k, v in info.items() if np.isscalar(v)} | {"frames": int(m.num_frames), "steps": int(seg.steps)}


def execute_sim_chain(req: Any, rt: Any, *, scfg: Any = None, emit: Any = None) -> Any:
    """API-2 pick / place through the chain on a ``PickRuntime``; the sim's privileged state grades every check. Never raises.

    Example:
        >>> execute_sim_chain.__name__
        'execute_sim_chain'
    """
    from agentic_humanoids.orchestrator.subtasks.chain import run_chain
    from agentic_humanoids.orchestrator.subtasks.config import load_subtask_config
    from agentic_humanoids.orchestrator.subtasks.guard import RetryGuard
    from agentic_humanoids.orchestrator.subtasks.result import chain_execution_result
    from agentic_humanoids.orchestrator.subtasks.sensors import GroundTruthSensorSource, SimSensorSource

    t0 = time.time()
    scfg = scfg or load_subtask_config()
    guard = rt.extra.setdefault("subtask_guard", RetryGuard(scfg.limits))
    sensors = SimSensorSource(rt.sim, rt.extra.get("perceiver"))
    skill = req.skill_id if req.skill_id in scfg.skills else "pick_side_table"
    out = run_chain(skill, req.object_id or "", SimSubtaskBackend(rt, scfg), sensors, scfg, guard=guard, options=dict(req.options or {}),
                    gt_sensors=GroundTruthSensorSource(rt.sim), emit=emit, request_id=req.request_id)  # fmt: skip
    extra = {"grasp_mode": "attach (attachment abstraction: fixed Dex3 fingers)", "api": "API-2 (orchestrator.subtasks)"}
    pr = getattr(rt.sim, "pick_result", None)
    if req.skill_id.startswith("pick") and callable(pr):
        try:
            extra["pick_detector"] = pr()
        except Exception:  # noqa: BLE001
            pass
    return chain_execution_result(req, out, t0, extra=extra)
