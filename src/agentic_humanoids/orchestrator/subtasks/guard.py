"""Code-enforced retry limits of the subtask chain (``limits`` of ``configs/orchestrator/subtask_checks.yaml``).

* **No identical retry**: after a failed chain run for an object, the next run must change the target (fresh
  perception moved it, or a new aim offset), the stance (pelvis moved / turned) or the grasp (hand, grasp yaw);
  otherwise it is refused (``INVALID_REQUEST``, ``reason: identical_retry``) before anything moves.
* **Replan budget**: at most ``max_replans_per_object`` runs after the object's first failure; then refused
  (``TARGET_UNREACHABLE``, ``reason: replan_budget_exhausted``, ``escalate: true``).
* **Repeated failure**: the same (subtask, check) failing ``max_identical_failures`` times sets ``escalate: true``
  on the result (report to the agent / human, do not loop).

A success clears the object's record.

Example:
    >>> from agentic_humanoids.orchestrator.subtasks.config import LimitsCfg
    >>> g = RetryGuard(LimitsCfg())
    >>> a = Attempt("cube", "pick_side_table", "approach", [0.5, 0, 0.9], [0, 0], 0.0, "right", [0, 0, 0], None)
    >>> g.admit(a) is None
    True
    >>> g.record(a, ok=False, failed=("pre_grasp", "pre_grasp"))["escalate"]
    False
    >>> g.admit(a)["reason"]
    'identical_retry'
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

__all__ = ["Attempt", "RetryGuard"]


@dataclass
class Attempt:
    """The inputs of one chain run that a retry must change (one of them).

    Example:
        >>> Attempt("c", "pick_side_table", None, [0, 0, 0], [0, 0], 0.0, "right", [0, 0, 0], None).object_id
        'c'
    """

    object_id: str
    skill_id: str
    start_subtask: str | None
    target_w: list[float]
    stance_xy: list[float]
    stance_yaw_rad: float
    hand: str | None
    aim_offset_m: list[float]
    grasp_yaw_rad: float | None


@dataclass
class _Record:
    attempts: list[dict[str, Any]] = field(default_factory=list)
    last_failed: Attempt | None = None
    failures: dict[str, int] = field(default_factory=dict)
    replans: int = 0


class RetryGuard:
    """Per-object attempt history (kept on the runtime across tool calls).

    Example: see the module docstring.
    """

    def __init__(self, limits: Any) -> None:
        self.limits = limits
        self.records: dict[tuple[str, str], _Record] = {}

    def _rec(self, a: Attempt) -> _Record:
        return self.records.setdefault((a.skill_id, a.object_id), _Record())

    def changes(self, prev: Attempt, a: Attempt) -> list[str]:
        """What differs between a failed attempt and a new one (empty = identical).

        Example:
            >>> from agentic_humanoids.orchestrator.subtasks.config import LimitsCfg
            >>> p = Attempt("c", "s", None, [0.5, 0, 0.9], [0, 0], 0.0, "right", [0, 0, 0], None)
            >>> RetryGuard(LimitsCfg()).changes(p, Attempt("c", "s", None, [0.5, 0, 0.9], [0, 0], 0.0, "left", [0, 0, 0], None))
            ['hand']
        """
        L, out = self.limits, []
        tgt = np.asarray(a.target_w, float) + np.asarray(a.aim_offset_m, float)
        tgt0 = np.asarray(prev.target_w, float) + np.asarray(prev.aim_offset_m, float)
        if np.linalg.norm(tgt - tgt0) >= L.min_target_change_m:
            out.append("target")
        dyaw = abs((a.stance_yaw_rad - prev.stance_yaw_rad + np.pi) % (2 * np.pi) - np.pi)
        if np.linalg.norm(np.subtract(a.stance_xy, prev.stance_xy)) >= L.min_stance_change_m or np.degrees(dyaw) >= L.min_stance_change_deg:
            out.append("stance")
        if a.hand != prev.hand:
            out.append("hand")
        if (a.grasp_yaw_rad is None) != (prev.grasp_yaw_rad is None) or (
                a.grasp_yaw_rad is not None and abs(a.grasp_yaw_rad - prev.grasp_yaw_rad) > np.radians(L.min_stance_change_deg)):  # fmt: skip
            out.append("grasp_yaw")
        if a.start_subtask != prev.start_subtask:
            out.append("subtask")
        return out

    def admit(self, a: Attempt) -> dict[str, Any] | None:
        """None = the run may start; else the refusal ``{"code", "reason", "message", ...}``.

        Example: see the module docstring.
        """
        r, L = self._rec(a), self.limits
        if r.last_failed is None:
            return None
        if r.replans >= L.max_replans_per_object:
            return {"code": "TARGET_UNREACHABLE", "reason": "replan_budget_exhausted", "escalate": True, "replans": r.replans,
                    "message": f"{a.object_id}: {r.replans} replans used (limit {L.max_replans_per_object}); escalate: report to the user"}  # fmt: skip
        ch = self.changes(r.last_failed, a)
        if not ch:
            return {"code": "INVALID_REQUEST", "reason": "identical_retry", "escalate": False,
                    "message": (f"{a.object_id}: identical retry refused: change the target (re-perceive / aim offset), the stance "
                                "(shift_stance) or the grasp (hand, grasp yaw)"),
                    "last_failed": asdict(r.last_failed)}  # fmt: skip
        return None

    def record(self, a: Attempt, *, ok: bool, failed: tuple[str, str] | None = None) -> dict[str, Any]:
        """Record a run's outcome; returns ``{"replans", "same_failure_count", "escalate"}``.

        Example: see the module docstring.
        """
        r, L = self._rec(a), self.limits
        if r.last_failed is not None:
            r.replans += 1
        r.attempts.append(asdict(a) | {"ok": ok, "failed": None if failed is None else list(failed)})
        if ok:
            self.records.pop((a.skill_id, a.object_id), None)
            return {"replans": 0, "same_failure_count": 0, "escalate": False}
        key = "/".join(failed) if failed else "unknown"
        r.failures[key] = r.failures.get(key, 0) + 1
        r.last_failed = a
        n = r.failures[key]
        return {"replans": r.replans, "same_failure_count": n, "escalate": n >= L.max_identical_failures or r.replans >= L.max_replans_per_object}
