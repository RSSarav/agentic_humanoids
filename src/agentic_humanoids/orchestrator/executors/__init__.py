"""Executor-kind registry of API-2 (plan M4): a skill id maps to an executor KIND (``configs/orchestrator_executors.yaml``),
and the kind runs it. ``execute_skill`` looks up, in this order: the per-skill override layer
(``orchestrator.skill_executors.register_skill_executor``), then the kind of the skill id, then the press path (ids
not in the map: registry aliases and the UNKNOWN_SKILL / "not executable" errors are unchanged).

Built-in kinds (:mod:`.builtin`): ``generated_reach`` (press path, or with ``params.grasp`` the attachment-grasp pick),
``engineered_place``, ``walk``, ``named_clip``, ``ready`` (:mod:`.ready`), ``free_motion`` (:mod:`.free_motion`, M3:
text-only DreamControl motion tracked by SONIC). A new kind is registered with
:func:`register_executor_kind` and named in the yaml; registering an existing name needs ``override=True``.

Example:
    >>> from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, SkillRequest
    >>> k = ExecutorKind("noop_kind", needs_target=False,
    ...                  run=lambda req, rt, params, **kw: ExecutionResult(request_id=req.request_id, skill_id=req.skill_id,
    ...                                                                   status=ExecutionStatus.SUCCEEDED))
    >>> register_executor_kind(k); get_executor_kind("noop_kind").needs_target
    False
    >>> register_executor_kind(k)
    Traceback (most recent call last):
    ...
    ValueError: executor kind 'noop_kind' is already registered (override=True replaces it)
    >>> unregister_executor_kind("noop_kind"); kind_for_skill("place")[0].name, kind_for_skill("make_sandwich")
    ('engineered_place', None)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from pydantic import BaseModel, Field

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["ExecutorKind", "ExecutorsConfig", "register_executor_kind", "unregister_executor_kind", "get_executor_kind",
           "executor_kinds", "kind_for_skill", "load_executors_config", "mapped_skills"]  # fmt: skip


@dataclass(frozen=True)
class ExecutorKind:
    """One executor kind.

    Attributes:
        name: kind name used in ``configs/orchestrator_executors.yaml``.
        needs_target: the request must carry a target (checked by ``validate`` when it is set).
        run: ``run(req, runtime, params, *, run_dir=None, closed_loop=None, condition=None) -> ExecutionResult``; never raises
            across the API (``execute_skill`` also catches).
        validate: ``validate(req, params, registry) -> (skill_id | None, ErrorInfo | None)``; None = accept the request.

    Example:
        >>> ExecutorKind("x", False, run=lambda *a, **k: None).validate is None
        True
    """

    name: str
    needs_target: bool
    run: Callable[..., Any]
    validate: Callable[..., Any] | None = None
    doc: str = field(default="", compare=False)


class SkillKindRef(BaseModel):
    """``{kind, params}`` of one skill id.

    Example:
        >>> SkillKindRef(kind="walk").params
        {}
    """

    kind: str
    params: dict[str, Any] = Field(default_factory=dict)


class ReadyCfg(BaseModel):
    """``ready:`` block (return_to_ready; see the yaml comments).

    Example:
        >>> ReadyCfg().move_s
        1.5
    """

    move_s: float = Field(default=1.5, gt=0.0)
    hold_s: float = Field(default=0.5, ge=0.0)
    pose: str = "standing"
    keep_held_arm: bool = True


class ExecutorsConfig(ConfigModel):
    """``configs/orchestrator_executors.yaml``.

    Example:
        >>> load_executors_config().skills["pick_side_table"].params
        {'grasp': True}
    """

    skills: dict[str, SkillKindRef] = Field(default_factory=dict)
    ready: ReadyCfg = Field(default_factory=ReadyCfg)


_KINDS: dict[str, ExecutorKind] = {}


def load_executors_config(overrides: list[str] | None = None) -> ExecutorsConfig:
    """Load ``configs/orchestrator_executors.yaml`` (``key=value`` overrides).

    Example:
        >>> load_executors_config(["ready.move_s=2.0"]).ready.move_s
        2.0
    """
    return load_config("orchestrator_executors", overrides, model=ExecutorsConfig)  # type: ignore[return-value]


@lru_cache(maxsize=1)
def _default_config() -> ExecutorsConfig:
    return load_executors_config()


def _ensure_builtins() -> None:
    from agentic_humanoids.orchestrator.executors import builtin  # noqa: F401 - registers the built-in kinds on import


def register_executor_kind(kind: ExecutorKind, *, override: bool = False) -> None:
    """Register an executor kind (``override=True`` replaces an existing one of the same name).

    Example:
        >>> register_executor_kind(ExecutorKind("tmp_kind", False, run=lambda *a, **k: None)); "tmp_kind" in executor_kinds()
        True
        >>> unregister_executor_kind("tmp_kind")
    """
    if kind.name in _KINDS and not override:
        raise ValueError(f"executor kind {kind.name!r} is already registered (override=True replaces it)")
    _KINDS[kind.name] = kind


def unregister_executor_kind(name: str) -> None:
    """Remove a kind (no error if absent).

    Example:
        >>> unregister_executor_kind("never_registered")
    """
    _KINDS.pop(name, None)


def get_executor_kind(name: str) -> ExecutorKind | None:
    """The registered kind ``name`` (built-ins are registered on first use).

    Example:
        >>> get_executor_kind("walk").name, get_executor_kind("nope") is None
        ('walk', True)
    """
    _ensure_builtins()
    return _KINDS.get(name)


def executor_kinds() -> list[str]:
    """Names of the registered kinds.

    Example:
        >>> {"generated_reach", "engineered_place", "walk", "named_clip", "ready", "free_motion"} <= set(executor_kinds())
        True
    """
    _ensure_builtins()
    return sorted(_KINDS)


def mapped_skills(cfg: ExecutorsConfig | None = None) -> list[str]:
    """Skill ids that have an executor kind in the config.

    Example:
        >>> "return_to_ready" in mapped_skills(), "reach" in mapped_skills()
        (True, False)
    """
    return sorted((cfg or _default_config()).skills)


def kind_for_skill(skill_id: str, cfg: ExecutorsConfig | None = None) -> tuple[ExecutorKind, dict[str, Any]] | None:
    """``(kind, params)`` of ``skill_id``, or None (not mapped: the press path decides). A mapped skill whose kind is
    not registered raises ``KeyError`` (a config error, not a request error).

    Example:
        >>> kind_for_skill("pick_ground")[0].name, kind_for_skill("pick_ground")[1]
        ('generated_reach', {'grasp': True})
    """
    ref = (cfg or _default_config()).skills.get(skill_id)
    if ref is None:
        return None
    k = get_executor_kind(ref.kind)
    if k is None:
        raise KeyError(f"skill {skill_id!r}: executor kind {ref.kind!r} is not registered (known: {executor_kinds()})")
    return k, dict(ref.params)
