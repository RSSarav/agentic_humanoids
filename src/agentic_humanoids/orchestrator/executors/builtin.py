"""Built-in executor kinds (plan M4). Each wraps the code path that ran the skill before the registry existed, so the
outputs of the old ids are unchanged; the kind registry only replaces the ``if skill_id in ...`` dispatch.

| kind | runs | validation |
|---|---|---|
| ``generated_reach`` | ``params.grasp``: ``orchestrator.pick.execute_pick_skill``; else the press path of ``execute_skill`` | pick: owned by the pick executor; press: registry + target checks |
| ``engineered_place`` | ``execute_pick_skill`` (profile ``place``) | owned by the pick executor |
| ``walk`` | ``orchestrator.walk.execute_walk_skill`` | a finite target |
| ``named_clip`` | ``orchestrator.play_motion.execute_play_motion`` | ``validate_play_motion`` |
| ``ready`` | :func:`~.ready.execute_return_to_ready` | none |
| ``mechanical`` | ``orchestrator.wrist.execute_rotate_wrist`` (``rotate_wrist``) | ``validate_rotate_wrist`` (also before running) |
| ``walk_bank_step`` | ``orchestrator.pick.shift_stance.execute_shift_stance`` (``shift_stance``) | ``validate_shift_stance`` (also before running) |
| ``free_motion`` | :func:`~.free_motion.execute_free_motion` (M3: API-1 text-only motion, SONIC, ``fall_guard``) | :func:`~.free_motion.validate_free_motion` (text, no target / object) |

``mechanical`` and ``walk_bank_step`` replace the import-time ``register_skill_executor`` registrations of
``rotate_wrist`` / ``shift_stance`` (ticket G1: the catalogue's ``executor.kind`` decides the dispatch). They validate
then run exactly as the override layer did, so the results are the same; only ``why.executor`` of a ``skill_result``
event changes, from ``skill_executors:<id>`` to the kind name.

Example:
    >>> from agentic_humanoids.orchestrator.executors import get_executor_kind
    >>> from agentic_humanoids.schemas import SkillRequest
    >>> get_executor_kind("walk").validate(SkillRequest(skill_id="walk_to"), {}, None)[1].detail["reason"]
    'missing_target'
    >>> get_executor_kind("walk_bank_step").validate(SkillRequest(skill_id="shift_stance"), {}, None)[1].detail["reason"]
    'missing_argument'
    >>> get_executor_kind("free_motion").validate(SkillRequest(skill_id="free_motion"), {}, None)[1].detail["reason"]
    'missing_text'
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.orchestrator.executors import ExecutorKind, register_executor_kind

__all__ = ["BUILTIN_KINDS"]


def _gr_run(req: Any, runtime: Any, params: dict, *, run_dir=None, closed_loop=None, condition=None) -> Any:
    if params.get("grasp"):
        from agentic_humanoids.orchestrator.pick.execute import execute_pick_skill

        return execute_pick_skill(req, runtime, closed_loop=closed_loop, run_dir=run_dir, condition=condition)
    from agentic_humanoids.orchestrator.execute_skill import _execute_press

    return _execute_press(req, runtime, closed_loop=closed_loop, run_dir=run_dir, condition=condition)


def _gr_validate(req: Any, params: dict, registry: Any) -> tuple[str | None, Any]:
    if params.get("grasp"):  # orchestrator.pick (061/062/083) validates its own requests
        return req.skill_id, None
    from agentic_humanoids.orchestrator.execute_skill import _validate_press

    return _validate_press(req, registry)


def _place_run(req: Any, runtime: Any, params: dict, *, run_dir=None, closed_loop=None, condition=None) -> Any:
    from agentic_humanoids.orchestrator.pick.execute import execute_pick_skill

    return execute_pick_skill(req, runtime, closed_loop=closed_loop, run_dir=run_dir, condition=condition)


def _owned(req: Any, params: dict, registry: Any) -> tuple[str | None, Any]:
    return req.skill_id, None


def _walk_run(req: Any, runtime: Any, params: dict, **_: Any) -> Any:
    from agentic_humanoids.orchestrator.walk import execute_walk_skill

    return execute_walk_skill(req, runtime)


def _walk_validate(req: Any, params: dict, registry: Any) -> tuple[str | None, Any]:
    from agentic_humanoids.common.errors import invalid_request

    ok = req.target is not None and bool(np.all(np.isfinite(np.asarray(req.target.position, dtype=float))))
    return (req.skill_id, None) if ok else (None, invalid_request("walk_to needs a finite target", stage="request",
                                                                  detail={"reason": "missing_target"}))  # fmt: skip


def _clip_run(req: Any, runtime: Any, params: dict, **_: Any) -> Any:
    from agentic_humanoids.orchestrator.play_motion import execute_play_motion

    return execute_play_motion(req, runtime)


def _clip_validate(req: Any, params: dict, registry: Any) -> tuple[str | None, Any]:
    from agentic_humanoids.orchestrator.play_motion import validate_play_motion

    e = validate_play_motion(req)
    return (None, e) if e is not None else (req.skill_id, None)


def _ready_run(req: Any, runtime: Any, params: dict, *, run_dir=None, **_: Any) -> Any:
    from agentic_humanoids.orchestrator.executors.ready import execute_return_to_ready

    return execute_return_to_ready(req, runtime, run_dir=run_dir)


def _validated(validate: Any, run: Any) -> Any:
    """Kind ``run`` that checks the request first (as the override layer did): an ``ERROR`` result on a bad request."""

    def _run(req: Any, runtime: Any, params: dict, *, run_dir=None, **_: Any) -> Any:
        from agentic_humanoids.orchestrator.execute_skill import _result
        from agentic_humanoids.schemas import ExecutionStatus

        err = validate(req)
        if err is not None:
            return _result(req, ExecutionStatus.ERROR, error=err)
        return run(req, runtime, run_dir=run_dir)

    return _run


def _as_kind_validate(validate: Any) -> Any:
    def _v(req: Any, params: dict, registry: Any) -> tuple[str | None, Any]:
        e = validate(req)
        return (None, e) if e is not None else (req.skill_id, None)

    return _v


def _wrist_validate(req: Any) -> Any:
    from agentic_humanoids.orchestrator.wrist import validate_rotate_wrist

    return validate_rotate_wrist(req)


def _wrist_run(req: Any, runtime: Any, *, run_dir=None) -> Any:
    from agentic_humanoids.orchestrator.wrist import execute_rotate_wrist

    return execute_rotate_wrist(req, runtime, run_dir=run_dir)


def _step_validate(req: Any) -> Any:
    from agentic_humanoids.orchestrator.pick.shift_stance import validate_shift_stance

    return validate_shift_stance(req)


def _step_run(req: Any, runtime: Any, *, run_dir=None) -> Any:
    from agentic_humanoids.orchestrator.pick.shift_stance import execute_shift_stance

    return execute_shift_stance(req, runtime, run_dir=run_dir)
def _free_run(req: Any, runtime: Any, params: dict, *, run_dir=None, **_: Any) -> Any:
    from agentic_humanoids.orchestrator.executors.free_motion import execute_free_motion

    return execute_free_motion(req, runtime, run_dir=run_dir)


def _free_validate(req: Any, params: dict, registry: Any) -> tuple[str | None, Any]:
    from agentic_humanoids.orchestrator.executors.free_motion import validate_free_motion

    e = validate_free_motion(req)
    return (None, e) if e is not None else (req.skill_id, None)


BUILTIN_KINDS = [
    ExecutorKind("generated_reach", needs_target=True, run=_gr_run, validate=_gr_validate,
                 doc="API-1 clip re-planned in the measured pelvis frame (press, or the attachment-grasp pick)"),
    ExecutorKind("engineered_place", needs_target=False, run=_place_run, validate=_owned, doc="closed-loop place into a container"),
    ExecutorKind("walk", needs_target=True, run=_walk_run, validate=_walk_validate, doc="SONIC planner walk"),
    ExecutorKind("named_clip", needs_target=False, run=_clip_run, validate=_clip_validate, doc="named SONIC example clip"),
    ExecutorKind("ready", needs_target=False, run=_ready_run, validate=_owned, doc="return to the ready posture"),
    ExecutorKind("mechanical", needs_target=False, run=_validated(_wrist_validate, _wrist_run),
                 validate=_as_kind_validate(_wrist_validate), doc="joint-space wrist rotation from the current pose"),
    ExecutorKind("walk_bank_step", needs_target=False, run=_validated(_step_validate, _step_run),
                 validate=_as_kind_validate(_step_validate), doc="one step from the measured walk-clip bank"),
    ExecutorKind("free_motion", needs_target=False, run=_free_run, validate=_free_validate,
                 doc="text-only API-1 motion tracked by SONIC (M3)"),
]  # fmt: skip

for _k in BUILTIN_KINDS:
    register_executor_kind(_k, override=True)  # re-import (reload) keeps the same kinds
