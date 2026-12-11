"""Chain result -> API-2 ``ExecutionResult`` (what the agent's tool call returns).

``SUCCEEDED`` when every check passed; ``TASK_FAILED`` on a failed check (``ERROR`` when the chain stopped before any
motion: refused retry, no plan); ``error.detail`` is flat and scalar: ``failed_subtask``, ``failed_check``, the measured
numbers (``m_<key>``), thresholds (``t_<key>``), ``escalate``, ``replans``. ``provenance.extra.subtask_chain`` holds the
full chain result and ``subtasks`` its compact view (``chain.chain_summary``).

Example:
    >>> from agentic_humanoids.schemas import SkillRequest
    >>> out = {"ok": False, "subtasks": [{"name": "pre_grasp", "ok": False, "checks": []}], "guard": {"replans": 1, "escalate": False},
    ...        "failed": {"subtask": "pre_grasp", "check": "pre_grasp", "message": "palm 4.1 cm left", "error_code": "TRACKING_FAULT",
    ...                   "measured": {"error_cm": 4.7}, "thresholds": {"max_error_cm": 3.0}, "escalate": False},
    ...        "check_accuracy": {"graded": 0, "agree": 0}}
    >>> r = chain_execution_result(SkillRequest(skill_id="pick_side_table", object_id="c"), out, 0.0)
    >>> r.status.value, r.error.code.value, r.error.detail["failed_check"], r.error.detail["m_error_cm"], r.error.detail["t_max_error_cm"]
    ('TASK_FAILED', 'TRACKING_FAULT', 'pre_grasp', 4.7, 3.0)
    >>> r.error.message
    'pick_side_table(c) stopped at pre_grasp: pre_grasp failed: palm 4.1 cm left'
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from agentic_humanoids.common.errors import make_error
from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, Provenance, Timings

__all__ = ["chain_execution_result"]


def chain_execution_result(req: Any, out: dict[str, Any], t0: float, *, extra: dict[str, Any] | None = None) -> ExecutionResult:
    """See module docstring.

    Example: see the module docstring.
    """
    from agentic_humanoids.orchestrator.subtasks.chain import chain_summary

    ex = dict(extra or {}) | {"subtask_chain": out, "subtasks": chain_summary(out), "executor": "subtask_chain"}
    acc = out.get("check_accuracy") or {}
    metrics: dict[str, Any] = {"success": bool(out["ok"]), "subtasks_run": len(out.get("subtasks", [])),
                               "checks_passed": sum(1 for s in out.get("subtasks", []) for c in s["checks"] if c.get("passed")),
                               "checks_failed": sum(1 for s in out.get("subtasks", []) for c in s["checks"] if not c.get("passed")),
                               "checks_graded": acc.get("graded", 0), "checks_agree_gt": acc.get("agree", 0)}  # fmt: skip
    err, status = None, ExecutionStatus.SUCCEEDED
    f = out.get("failed")
    if f is not None:
        moved = any(s["name"] == f["subtask"] for s in out.get("subtasks", []))
        status = ExecutionStatus.TASK_FAILED if moved else ExecutionStatus.ERROR
        g = out.get("guard") or {}
        detail: dict[str, Any] = {"failed_subtask": f["subtask"], "failed_check": f.get("check"), "escalate": bool(f.get("escalate", False)),
                                  "replans": g.get("replans"), "reason": f.get("reason") or (f"check_{f['check']}" if f.get("check") else "motion")}  # fmt: skip
        detail |= {f"m_{k}": v for k, v in (f.get("measured") or {}).items() if np.isscalar(v) or v is None}
        detail |= {f"t_{k}": v for k, v in (f.get("thresholds") or {}).items() if np.isscalar(v)}
        what = f"{f['check']} failed: " if f.get("check") else ""
        msg = f"{req.skill_id}({req.object_id}) stopped at {f['subtask']}: {what}{f['message']}"
        if detail["escalate"]:
            msg += " [escalate: retry limit reached]"
        err = make_error(f.get("error_code") or "TRACKING_FAULT", msg, stage=f"subtask:{f['subtask']}", detail=detail)
    return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=status, metrics=metrics, error=err,
                           timings=Timings(total_s=max(0.0, time.time() - t0) if t0 else 0.0),
                           provenance=Provenance(skill_id=req.skill_id, seed=getattr(req, "seed", None), extra=ex))  # fmt: skip
