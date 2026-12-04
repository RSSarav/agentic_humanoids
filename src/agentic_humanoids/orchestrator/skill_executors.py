"""Skill-executor registry: a new skill plugs into API-2 (and so API-3) without editing ``execute_skill``.

A registered executor is ``executor(req: SkillRequest, runtime, *, run_dir) -> ExecutionResult``; an optional
``validator(req) -> ErrorInfo | None`` replaces API-2's target checks for that skill. ``execute_skill`` and
``validate_request`` consult this registry before the built-in skills, so registering under a built-in id overrides it.
For the agent to choose the skill, it also needs an entry in ``configs/skills.yaml`` (+ ``configs/skill_semantics.yaml``).

Example (a stand-in ``wave`` skill on the kinematic fake):
    >>> from agentic_humanoids.orchestrator.execute_skill import execute_skill
    >>> from agentic_humanoids.orchestrator.fakes import make_fake_runtime
    >>> from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, SkillRequest
    >>> def wave(req, runtime, *, run_dir=None):
    ...     runtime.sim.hold(1.0, name="wave")
    ...     return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=ExecutionStatus.SUCCEEDED)
    >>> register_skill_executor("wave", wave)
    >>> execute_skill(SkillRequest(skill_id="wave"), make_fake_runtime()).status.value
    'SUCCEEDED'
    >>> unregister_skill_executor("wave")
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = ["register_skill_executor", "unregister_skill_executor", "get_skill_executor", "registered_skills", "SkillExecutor"]


@dataclass(frozen=True)
class SkillExecutor:
    """A registered skill: ``run(req, runtime, *, run_dir)`` and an optional request ``validate(req)``.

    Example:
        >>> SkillExecutor(run=lambda req, rt, *, run_dir=None: None).validate is None
        True
    """

    run: Callable[..., Any]
    validate: Callable[[Any], Any] | None = None


_EXECUTORS: dict[str, SkillExecutor] = {}


def register_skill_executor(skill_id: str, run: Callable[..., Any], validate: Callable[[Any], Any] | None = None) -> None:
    """Register (or replace) the executor of ``skill_id``.

    Example:
        >>> register_skill_executor("noop", lambda req, rt, *, run_dir=None: None); "noop" in registered_skills()
        True
        >>> unregister_skill_executor("noop")
    """
    _EXECUTORS[skill_id] = SkillExecutor(run=run, validate=validate)


def unregister_skill_executor(skill_id: str) -> None:
    """Remove a registered executor (no error if absent).

    Example:
        >>> unregister_skill_executor("never_registered")
    """
    _EXECUTORS.pop(skill_id, None)


def get_skill_executor(skill_id: str) -> SkillExecutor | None:
    """The registered executor of ``skill_id``, or None.

    Example:
        >>> get_skill_executor("never_registered") is None
        True
    """
    return _EXECUTORS.get(skill_id)


def registered_skills() -> list[str]:
    """Ids of the registered skills.

    Example:
        >>> isinstance(registered_skills(), list)
        True
    """
    return sorted(_EXECUTORS)
