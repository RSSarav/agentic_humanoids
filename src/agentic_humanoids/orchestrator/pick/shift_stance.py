"""``shift_stance`` (API-2, agent tool): one bounded step that moves the robot's standing position.

The agent asks for a displacement in the robot frame (``options``: ``dx_m`` forward, ``dy_m`` left, ``dyaw_deg``);
the skill does not generate anything: it picks the recorded walk-bank prefix that best matches the request
(:func:`~.stance.corrective_step`, the same step the pick's approach takes; limits in ``configs/orchestrator_pick.yaml``
``approach.corrective``: at most ``max_step_m``, nothing under ``min_step_m``, no backward step unless
``corrective.backward``; a pure turn of at least ``min_turn_deg`` is a step), tracks it with SONIC, holds
``approach.settle_s`` and reports the MEASURED pelvis move. A held object stays held (the attachment driver keeps it on
the palm). A request the bank cannot match is ``TASK_FAILED`` / ``TARGET_UNREACHABLE`` and nothing moves;
``error.detail`` (:func:`failure_detail`) carries the ``reason`` (``below_min_step``, ``too_close_no_backward_step``,
``no_matching_walk``), its explanation, the match cost against its limit and ``available``: which pure steps (forward,
backward, left, right, turn_left, turn_right) the bank can serve and what the matched recorded prefix moves
(:func:`~.stance.step_directions`). The bank is DreamControl walk-up clips (forward walks): coverage and measured SONIC
response in the README section "Stance steps".

Example (kinematic pick fake with the straight walk-bank test double):
    >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
    >>> from agentic_humanoids.schemas import SkillRequest
    >>> pcfg = load_pick_config(); sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe")); _ = sim.reset(0, (0.2, 0.0, 0.0))
    >>> rt = PickRuntime.from_config(sim, pcfg=pcfg, walk=False); rt.walk_bank = StraightWalkBank()
    >>> r = execute_shift_stance(SkillRequest(skill_id="shift_stance", options={"dx_m": 0.10, "dy_m": 0.0, "dyaw_deg": 0.0}), rt)
    >>> r.status.value, r.metrics["shift_measured_dx_m"] > 0.05
    ('SUCCEEDED', True)
    >>> r = execute_shift_stance(SkillRequest(skill_id="shift_stance", options={"dx_m": 0.01, "dy_m": 0.0, "dyaw_deg": 0.0}), rt)
    >>> r.status.value, r.error.detail["reason"], r.error.detail["available_directions"]
    ('TASK_FAILED', 'below_min_step', 'forward, left, right, turn_left, turn_right')
    >>> execute_shift_stance(SkillRequest(skill_id="shift_stance", options={"dx_m": 0.0, "dy_m": 0.0, "dyaw_deg": 25.0}), rt).status.value
    'SUCCEEDED'
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from agentic_humanoids.common.errors import ErrorInfo, from_exception, invalid_request, make_error, robot_fell
from agentic_humanoids.frames import quat_yaw
from agentic_humanoids.orchestrator.geometry import robot_base_pose
from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, SkillRequest

__all__ = ["SHIFT_STANCE_SKILL", "validate_shift_stance", "execute_shift_stance", "failure_detail", "available_steps", "register_shift_stance"]

SHIFT_STANCE_SKILL = "shift_stance"
_ARGS = ("dx_m", "dy_m", "dyaw_deg")


def validate_shift_stance(req: SkillRequest) -> ErrorInfo | None:
    """Request check: ``options`` has numeric ``dx_m``, ``dy_m``, ``dyaw_deg``.

    Example:
        >>> validate_shift_stance(SkillRequest(skill_id="shift_stance", options={"dx_m": 0.1})).detail["reason"]
        'missing_argument'
        >>> validate_shift_stance(SkillRequest(skill_id="shift_stance", options={"dx_m": 0.1, "dy_m": 0, "dyaw_deg": 0})) is None
        True
    """
    o = req.options or {}
    missing = [k for k in _ARGS if not isinstance(o.get(k), (int, float)) or isinstance(o.get(k), bool)]
    if missing:
        return invalid_request(f"shift_stance needs numbers {list(_ARGS)} (missing {missing})", stage="request",
                               detail={"reason": "missing_argument", "missing": missing})  # fmt: skip
    return None


def _result(req: SkillRequest, status: ExecutionStatus, *, metrics=None, extra=None, error=None, t0: float) -> ExecutionResult:
    from agentic_humanoids.orchestrator.pick.execute import _result as pick_result

    return pick_result(req, status, metrics=metrics or {}, extra=(extra or {}) | {"motion_source": "walk bank prefix (recorded, no generation)"},
                       error=error, timings={"total_s": time.time() - t0})  # fmt: skip


_WHY = {"below_min_step": "the request moves less than approach.corrective.min_step_m and turns less than min_turn_deg",
        "too_close_no_backward_step": "backward steps are disabled (approach.corrective.backward: false)",
        "no_matching_walk": "no recorded walk prefix moves like this request (match cost above approach.corrective.max_match_cost_m)",
        "empty walk bank": "the walk bank has no clips"}  # fmt: skip


def _failure_message(info: dict[str, Any], pc: Any) -> str:
    r = str(info.get("reason"))
    c = info.get("match_cost_m")
    cost = f" (best match {c:.3f} m > {pc.approach.corrective.max_match_cost_m:.2f} m)" if isinstance(c, (int, float)) else ""
    return f"no step for this request ({r}): {_WHY.get(r, r)}{cost}; nothing moved. error_detail.available lists the steps the bank can serve."


def failure_detail(info: dict[str, Any], pc: Any, dirs: dict[str, list] | None) -> dict[str, Any]:
    """``error.detail`` of a refused step: scalars only (the agent sees scalar detail values): ``reason``, ``why``,
    ``match_cost_m`` / ``max_match_cost_m``, the requested step, and ``available`` (:func:`~.stance.directions_summary`)
    plus ``available_directions`` (the directions with at least one matching probe).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> d = failure_detail({"reason": "below_min_step", "needed": [0.0, 0.0, 0.01]}, load_pick_config(), {"left": [], "forward": [{"size": 0.1, "prefix_move": [0.1, 0.0, 0.0]}]})
        >>> d["reason"], d["available_directions"], d["available"]
        ('below_min_step', 'forward', 'left none; forward up to 0.1 m (recorded step moves dx +0.10 dy +0.00 m, yaw +0 deg)')
    """
    from agentic_humanoids.orchestrator.pick.stance import directions_summary

    cc = pc.approach.corrective
    r = info.get("reason")
    n = list(info.get("needed") or [None, None, None])
    out: dict[str, Any] = {"reason": r, "why": _WHY.get(str(r), str(r)), "match_cost_m": info.get("match_cost_m"),
                           "max_match_cost_m": cc.max_match_cost_m, "min_step_m": cc.min_step_m, "min_turn_deg": cc.min_turn_deg,
                           "backward_enabled": bool(cc.backward),
                           "requested_dx_m": n[0], "requested_dy_m": n[1],
                           "requested_dyaw_deg": None if n[2] is None else round(math.degrees(float(n[2])), 2)}  # fmt: skip
    if dirs is not None:
        out["available"] = directions_summary(dirs)
        out["available_directions"] = ", ".join(k for k, v in dirs.items() if v) or "none"
    return out


def available_steps(rt: Any) -> dict[str, list] | None:
    """:func:`~.stance.step_directions` of the runtime's walk bank, cached on ``rt.extra`` (per bank and config).

    Example: see the module docstring.
    """
    from agentic_humanoids.orchestrator.pick.stance import step_directions

    try:
        key = (id(rt.walk_bank), rt.pcfg.approach.corrective.model_dump_json())
        cache = rt.extra.setdefault("_step_directions", {}) if isinstance(getattr(rt, "extra", None), dict) else {}
        if key not in cache:
            cache[key] = step_directions(rt.walk_bank, rt.pcfg)
        return cache[key]
    except Exception:  # noqa: BLE001 - the refusal itself must still be returned
        return None


def execute_shift_stance(req: SkillRequest, runtime: Any, *, run_dir: Any = None) -> ExecutionResult:
    """One stance step on a pick runtime (module docstring). Never raises; ``run_dir`` is accepted for the registry
    signature.

    Example: see the module docstring.
    """
    t0 = time.time()
    try:
        err = validate_shift_stance(req)
        if err is not None:
            return _result(req, ExecutionStatus.ERROR, error=err, t0=t0)
        from agentic_humanoids.orchestrator.pick.execute import pick_runtime_of
        from agentic_humanoids.orchestrator.pick.stance import corrective_step

        rt = pick_runtime_of(runtime)
        if rt is None or getattr(rt, "walk_bank", None) is None:
            return _result(req, ExecutionStatus.ERROR, t0=t0, error=invalid_request( "shift_stance needs a pick runtime with a walk bank", stage="request", detail={"reason": "no_walk_bank"}))  # fmt: skip
        sim, pc = rt.sim, rt.pcfg
        o = req.options
        need = [float(o["dx_m"]), float(o["dy_m"]), math.radians(float(o["dyaw_deg"]))]
        base0 = robot_base_pose(sim.pelvis_pose())
        m, info = corrective_step(rt.walk_bank, need, rt.ocfg, pc)
        extra: dict[str, Any] = {"requested": {"dx_m": need[0], "dy_m": need[1], "dyaw_deg": float(o["dyaw_deg"])}, "step": info,
                                 "held_object": sim.attached() if hasattr(sim, "attached") else None}  # fmt: skip
        metrics: dict[str, Any] = {"success": False, "fell": False, "executed": False}
        if m is None:
            extra["failure_mode"] = info.get("reason")
            dirs = available_steps(rt)
            extra["available_steps"] = dirs
            return _result(req, ExecutionStatus.TASK_FAILED, metrics=metrics, extra=extra, t0=t0,
                           error=make_error("TARGET_UNREACHABLE", _failure_message(info, pc), stage="plan",
                                            detail=failure_detail(info, pc, dirs)))  # fmt: skip
        seg = sim.execute(m, name="shift_stance", align=True)
        if not seg.terminated:
            seg = sim.hold(pc.approach.settle_s, name="shift_stance_settle")
        if seg.terminated:
            extra["failure_mode"] = "fall"
            return _result(req, ExecutionStatus.ABORTED, metrics=metrics | {"fell": True, "executed": True}, extra=extra, t0=t0,
                           error=robot_fell("robot fell during shift_stance", stage="execute"))  # fmt: skip
        rt.last_reference = m
        base1 = robot_base_pose(sim.pelvis_pose())
        rel = base0.inverse() @ base1  # measured move in the start robot frame
        metrics |= {"success": True, "executed": True, "shift_measured_dx_m": round(float(rel.pos[0]), 4),
                    "shift_measured_dy_m": round(float(rel.pos[1]), 4),
                    "shift_measured_yaw_deg": round(math.degrees(float(quat_yaw(rel.quat))), 2),
                    "duration_s": round(seg.steps * sim.step_s, 3) if hasattr(seg, "steps") else None}  # fmt: skip
        return _result(req, ExecutionStatus.SUCCEEDED, metrics=metrics, extra=extra, t0=t0)
    except Exception as e:  # noqa: BLE001 - never raise across API-2
        return _result(req, ExecutionStatus.ERROR, error=from_exception(e, stage="execute"), t0=t0)


def register_shift_stance() -> None:
    """Register ``shift_stance`` in the API-2 override layer (``skill_executors``). Not done at import since ticket G1:
    API-2 runs ``shift_stance`` through its catalogue executor kind ``walk_bank_step``, which calls the same validator
    and executor; this is for callers that want the override layer explicitly.

    Example:
        >>> from agentic_humanoids.orchestrator.skill_executors import registered_skills, unregister_skill_executor
        >>> register_shift_stance(); "shift_stance" in registered_skills()
        True
        >>> unregister_skill_executor("shift_stance")
    """
    from agentic_humanoids.orchestrator.skill_executors import register_skill_executor

    register_skill_executor(SHIFT_STANCE_SKILL, lambda req, runtime, *, run_dir=None: execute_shift_stance(req, runtime, run_dir=run_dir),
                            validate=validate_shift_stance)  # fmt: skip
