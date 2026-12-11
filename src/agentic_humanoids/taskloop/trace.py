"""What the task loop tells the UI's Plan panel (``ui.plan_view``): the declared graph and every stage of every
attempt of every node, as ``plan_graph`` / ``plan_stage`` events (:mod:`agentic_humanoids.schemas.ui_events`).

Both helpers take the run's :class:`~agentic_humanoids.common.events.EventEmitter` (or None: nothing is written) and
never raise (an invalid event is counted in ``em.errors``, like every emit). Call them from inside the tool call's
``em.call_scope(call_id)`` so the stage also carries the call's ``call_id``.

Where the loop calls them (the Plan panel shows all of it; what it cannot see it derives from ``gate_verdicts.jsonl``
and the tool results):

* after ``static_check`` of a ``plan_graph`` call: ``emit_plan(em, graph)`` (refused: ``accepted=False, issues=...``;
  a replan: ``emit_plan(em, revised, reason=...)``);
* around each stage of a node's attempt: ``emit_stage(em, node, n, "locate", "running")`` then the same with its end
  status and ``numbers``. Stage names: ``locate``, ``explore``, ``feasibility``, ``generate``, ``ik``, ``export``,
  ``approval`` (pass ``approval_id``, status ``pending``; the panel closes it from ``approval_result``), ``stream``,
  ``hand``, ``monitor``, ``verify``, ``ask``;
* the first stage of a retry carries ``why`` (the failure code that caused it) and ``changed`` (what this attempt
  changes: ``"IK correction 6.1 cm"``, ``"regenerate DreamControl, goal shifted 1.6x"``, ``"explore: step back 0.15 m"``);
  without them the panel derives both from the previous attempt and this attempt's stages.

Numbers the panel words (all optional): ``verify`` ``norm_m``, ``decision``, ``tol_m``, ``error_rb``, ``shift_gain``;
``generate`` ``source`` (``live`` / ``cache`` / ``bank``), ``candidates``, ``gen_s``, ``goal_shift_rb``; ``ik``
``shift_m`` / ``shift_rb``, ``residual_m``; ``export`` ``joint_limit_violations``, ``peak_joint_speed_rad_s``,
``max_joint_speed_rad_s``; ``monitor`` ``monitor``, ``value``, ``threshold``, ``t_s``; ``locate`` ``phrase``,
``confidence``, ``point_rb``; ``explore`` ``kind``, ``magnitude``, ``found``; ``stream`` ``duration_s``, ``stop``.

Example:
    >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
    >>> from agentic_humanoids.taskloop.graph import SubtaskNode, TaskGraph
    >>> em = EventEmitter(MemorySink(), "r1", clock=lambda: 5.0, strict=True)
    >>> g = TaskGraph(task="touch the cup", nodes=[SubtaskNode(id="find", tool="locate", inputs={"object": "cup"})])
    >>> emit_plan(em, g).version
    1
    >>> with em.call_scope("c2_0"):
    ...     ev = emit_stage(em, "find", 1, "locate", "ok", numbers={"phrase": "cup", "confidence": 0.91})
    >>> ev.kind, ev.call_id, ev.numbers["confidence"]
    ('plan_stage', 'c2_0', 0.91)
    >>> emit_stage(None, "find", 1, "locate", "ok") is None
    True
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.common.events import EventEmitter, emit
from agentic_humanoids.taskloop.graph import TaskGraph

__all__ = ["emit_plan", "emit_stage"]


def emit_plan(em: EventEmitter | None, graph: TaskGraph | dict[str, Any], reason: str = "", accepted: bool = True,
              issues: list[Any] | None = None) -> Any:  # fmt: skip
    """One ``plan_graph`` event: the graph (version 1, or a revision with its ``reason``); ``accepted=False`` with the
    static-check ``issues`` when it was refused. Returns the event (None without an emitter or when invalid).

    Example (see also the module docstring): a graph that is not a mapping, or a version that is not a number, is
    counted in ``em.errors`` and gives None:
        >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
        >>> em = EventEmitter(MemorySink(), "r1", clock=lambda: 5.0)
        >>> emit_plan(em, "not a graph"), emit_plan(em, {"task": "t", "nodes": [], "version": "x"}), len(em.errors)
        (None, None, 2)
    """
    try:
        g = graph.model_dump(mode="json") if isinstance(graph, TaskGraph) else dict(graph)
        version = int(g.get("version") or 1)
    except Exception as e:  # noqa: BLE001 - never raise into the task loop (a strict emitter, in tests, does)
        if em is not None and getattr(em, "strict", False):
            raise
        errs = getattr(em, "errors", None)
        if isinstance(errs, list) and len(errs) < em.cfg.max_errors_kept:  # type: ignore[union-attr]
            errs.append(f"plan_graph: {type(e).__name__}: {str(e)[:300]}")
        return None
    return emit(em, "plan_graph", graph=g, version=version, reason=reason, accepted=accepted,
                issues=[str(i) for i in issues or []])  # fmt: skip


def emit_stage(em: EventEmitter | None, node_id: str, attempt: int, stage: str, status: str, *, sub: str = "",
               label: str = "", numbers: dict[str, Any] | None = None, uses: list[dict[str, str]] | None = None,
               why: str | None = None, changed: str | None = None, approval_id: str | None = None,
               tool: str | None = None) -> Any:  # fmt: skip
    """One ``plan_stage`` event (status ``running`` / ``pending`` / ``ok`` / ``warn`` / ``fail`` / ``skip``).
    Returns the event (None without an emitter or when invalid).

    Example: see the module docstring.
    """
    return emit(em, "plan_stage", node_id=node_id, attempt=attempt, stage=stage, status=status, sub=sub, label=label,
                numbers=dict(numbers or {}), uses=list(uses or []), why=why, changed=changed, approval_id=approval_id,
                tool=tool)  # fmt: skip
