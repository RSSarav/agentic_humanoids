"""``return_to_ready`` (executor kind ``ready``, plan M4/M5): bring the arms back to the ready posture between
pick / place pairs, so the next pick starts from the pose its clip starts from instead of an arm stretched over a bucket.

The reference blends, over ``ready.move_s`` (min-jerk), each arm from its MEASURED joint angles to the ready arm pose,
and holds it for ``ready.hold_s``. Ready arm pose (``ready.pose``): ``reference_start`` = the arm joints of frame 0 of
the last executed PICK reference (``PickRuntime.last_pick_reference``: the generated clip's standing arms), else the
standing zeros; ``standing`` = the zeros of ``CanonicalMotion.standing``. Only a pick sets that reference: place,
shift_stance, rotate_wrist and return_to_ready itself (which update ``last_reference``, the pose a later place starts
from) do not change the ready target. Legs and waist keep the last commanded pose (the last reference's final frame), the
root stays at the measured pelvis xy / yaw (the tracker aligns frame 0 on the robot). Without any reference (nothing
executed yet) the pre-pick posture of the pick runtime stands in for it (``sim.settle_motion()``,
``execution.settle_pose`` of ``configs/orchestrator_pick.yaml``: frame 0 of a pick-bank clip, so legs, waist, root
height and the ``reference_start`` arms are the pick posture's, the pose the runtime's holds already track); a simulator
without ``settle_motion`` uses ``CanonicalMotion.standing``. With ``keep_held_arm`` the arm that
holds an object keeps its measured pose. Engineering, not generated.

Works on any runtime whose simulator has ``robot_state() / pelvis_pose() / execute() / hold()`` (the pick runtimes:
``IsaacPickRuntime``, ``KinematicPickRuntime``). Status: SUCCEEDED (executed, no fall), ABORTED (fell), ERROR (no
simulator). Metrics: ``ready_arm_err_rad`` (max |measured - ready| over the returned arm joints after the hold).

Example (CPU kinematic fake):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
    >>> from agentic_humanoids.schemas import SkillRequest
    >>> pcfg = load_pick_config()
    >>> rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, task_scene(pcfg, "t061")), pcfg=pcfg, walk=False)
    >>> rt.sim.q[22:29] = 0.5                                      # right arm somewhere
    >>> r = execute_return_to_ready(SkillRequest(skill_id="return_to_ready"), rt)   # no reference yet: the pre-pick posture
    >>> settle = rt.sim.settle_motion().q[0]
    >>> r.status.value, r.metrics["ready_arm_err_rad"], float(abs(rt.sim.q - settle).max())
    ('SUCCEEDED', 0.0, 0.0)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from agentic_humanoids.schemas import CanonicalMotion, ExecutionResult, ExecutionStatus, Provenance, SkillRequest, Timings

__all__ = ["execute_return_to_ready", "ready_reference", "ARM_SLICES"]

ARM_SLICES = {"left": slice(15, 22), "right": slice(22, 29)}


def _min_jerk(n: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def ready_reference(q_meas, q_body, ready_arms, root_pos, root_quat, *, move_s: float, hold_s: float, fps: float = 50.0,
                    keep: tuple[str, ...] = ()) -> CanonicalMotion:  # fmt: skip
    """Ready-posture reference: arms ``q_meas -> ready_arms`` (min-jerk over ``move_s``), legs + waist ``q_body``,
    root fixed at ``root_pos`` / ``root_quat``; the arms in ``keep`` stay at ``q_meas``.

    Example:
        >>> m = ready_reference(np.full(29, 0.2), np.zeros(29), np.zeros(29), [0, 0, 0.79], [1, 0, 0, 0], move_s=0.2, hold_s=0.1)
        >>> m.num_frames, round(float(m.q[0, 22]), 4), float(m.q[-1, 22]), float(m.q[-1, 0])
        (16, 0.2, 0.0, 0.0)
    """
    n_move = max(2, int(round(move_s * fps)) + 1)
    n_hold = int(round(hold_s * fps))
    q_meas = np.asarray(q_meas, dtype=np.float64).reshape(29)
    start = np.asarray(q_body, dtype=np.float64).reshape(29).copy()
    goal = start.copy()
    for sd, sl in ARM_SLICES.items():
        start[sl] = q_meas[sl]
        goal[sl] = q_meas[sl] if sd in keep else np.asarray(ready_arms, dtype=np.float64).reshape(29)[sl]
    u = _min_jerk(n_move)[:, None]
    q = np.vstack([start[None] + u * (goal - start)[None], np.repeat(goal[None], n_hold, 0)])
    n = len(q)
    rp = np.repeat(np.asarray(root_pos, dtype=np.float64).reshape(1, 3), n, 0)
    rq = np.repeat(np.asarray(root_quat, dtype=np.float64).reshape(1, 4), n, 0)
    return CanonicalMotion(q=q.astype(np.float32), root_pos=rp.astype(np.float32), root_quat=rq.astype(np.float32), fps=fps,
                           provenance={"source": "orchestrator.executors.ready (engineered)"})  # fmt: skip


def execute_return_to_ready(req: SkillRequest, runtime: Any, *, run_dir=None, cfg: Any = None) -> ExecutionResult:
    """API-2 ``return_to_ready`` (module docstring). Never raises.

    Example:
        >>> execute_return_to_ready(SkillRequest(skill_id="return_to_ready"), object()).error.detail["reason"]
        'no_simulator'
    """
    from agentic_humanoids.common.errors import from_exception, invalid_request, robot_fell
    from agentic_humanoids.frames import Pose, quat_from_yaw, quat_yaw
    from agentic_humanoids.orchestrator.executors import load_executors_config
    from agentic_humanoids.orchestrator.pick.execute import pick_runtime_of

    t0 = time.time()
    extra: dict[str, Any] = {"api": "API-2 (orchestrator.executors.ready)", "engineered": True}

    def res(st: ExecutionStatus, *, error=None, metrics=None) -> ExecutionResult:
        m = {"success": st == ExecutionStatus.SUCCEEDED, "fell": st == ExecutionStatus.ABORTED} | (metrics or {})
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=st, error=error, metrics=m,
                               timings=Timings(total_s=time.time() - t0), provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip

    try:
        prt = pick_runtime_of(runtime)
        sim = getattr(prt, "sim", None) if prt is not None else getattr(runtime, "sim", None)
        if sim is None or not hasattr(sim, "execute"):
            return res(ExecutionStatus.ERROR, error=invalid_request("return_to_ready needs a simulator runtime", stage="request",
                                                                    detail={"reason": "no_simulator"}))  # fmt: skip
        rc = (cfg or load_executors_config()).ready
        last = getattr(prt, "last_reference", None)
        pick_ref = getattr(prt, "last_pick_reference", None)  # not last_reference: that may be a ready / step / wrist motion
        # no reference executed yet: the pick runtime's pre-pick posture (execution.settle_pose) stands in for it
        base = last if last is not None else (sim.settle_motion() if hasattr(sim, "settle_motion") else CanonicalMotion.standing(2))
        q_meas = np.asarray(sim.robot_state()["q"], dtype=np.float64)
        q_body = np.asarray(base.q[-1], dtype=np.float64)
        arm_src = pick_ref if pick_ref is not None else (base if last is None else None)  # ready arms: pick clip frame 0
        if rc.pose == "reference_start" and arm_src is not None:
            ready = np.asarray(arm_src.q[0], dtype=np.float64)
        else:
            ready = np.asarray(CanonicalMotion.standing(2).q[0], dtype=np.float64)
        held = sim.attached() if hasattr(sim, "attached") else None
        keep = (getattr(sim, "side", "right"),) if (held is not None and rc.keep_held_arm) else ()
        pel = sim.pelvis_pose()
        z = float(base.root_pos[-1][2])
        body = Pose([float(pel.pos[0]), float(pel.pos[1]), z], quat_from_yaw(float(quat_yaw(pel.quat))))
        m = ready_reference(q_meas, q_body, ready, body.pos, body.quat, move_s=rc.move_s, hold_s=rc.hold_s, keep=keep)
        if last is None and pick_ref is None:
            ready_pose = f"{rc.pose} of the pre-pick posture (no reference): {(base.provenance or {}).get('source', 'CanonicalMotion.standing')}"
        elif rc.pose == "reference_start" and pick_ref is None:
            ready_pose = "standing (no pick reference)"
        else:
            ready_pose = rc.pose
        extra |= {"ready_pose": ready_pose,
                  "kept_arms": list(keep), "held_object": held, "move_s": rc.move_s, "hold_s": rc.hold_s}  # fmt: skip
        label = getattr(sim, "set_video_label", None)
        if label is not None:
            label("skill", "return_to_ready")
        seg = sim.execute(m, name="ready", align=True, max_s=rc.move_s + rc.hold_s + 2.0, extra_hold_s=0.0)
        if seg.terminated:
            return res(ExecutionStatus.ABORTED, error=robot_fell("robot fell returning to ready", stage="execute"))
        if prt is not None and held is not None:
            prt.last_reference = m  # a later place starts from the commanded ready pose
        q_after = np.asarray(sim.robot_state()["q"], dtype=np.float64)
        errs = [float(np.max(np.abs(q_after[sl] - m.q[-1][sl]))) for sd, sl in ARM_SLICES.items() if sd not in keep]
        metrics = {"ready_arm_err_rad": round(max(errs), 4) if errs else 0.0, "duration_s": round(seg.steps * sim.step_s, 3),
                   "executed": True}  # fmt: skip
        return res(ExecutionStatus.SUCCEEDED, metrics=metrics)
    except Exception as e:  # noqa: BLE001 - API boundary
        return res(ExecutionStatus.ERROR, error=from_exception(e, stage="orchestrator.ready"))
