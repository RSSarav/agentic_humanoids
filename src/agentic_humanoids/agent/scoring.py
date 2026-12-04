"""Minimal golden-set scorer (the full per-category scorer with McNemar/bootstrap is eval's ``agent_eval.py``).

``matches(expected, result)`` compares what the agent *proposed* with what a correct agent returns:
tool kind, then ``(skill_id, object_id, motion)`` per step for plans (``motion`` is None except for ``play_motion``), candidate set for clarifications, ``reason_code``
for infeasible reports.

Example:
    >>> from agentic_humanoids.agent.models import AgentResult, Plan, Subgoal
    >>> r = AgentResult(status="PLAN", raw_tool="plan_sequence", plan=Plan(steps=[Subgoal(step_id="s1", skill_id="press_button", object_id="button_1")]))
    >>> matches({"tool": "plan_sequence", "steps": [{"skill_id": "press_button", "object_id": "button_1"}]}, r)
    True
    >>> matches({"tool": "plan_sequence", "steps": [{"skill_id": "press_button", "object_id": "button_2"}]}, r)
    False
    >>> r2 = AgentResult(status="PLAN", raw_tool="plan_sequence", plan=Plan(steps=[Subgoal(step_id="s1", skill_id="play_motion", motion="squat_001__A359")]))
    >>> matches({"tool": "plan_sequence", "steps": [{"skill_id": "play_motion", "object_id": None, "motion": "squat_001__A359"}]}, r2)
    True
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.agent.models import AgentResult

__all__ = ["matches", "proposed_tool"]


def proposed_tool(result: AgentResult) -> str | None:
    """Canonical tool kind the model chose (``select_skill`` counts as ``plan_sequence``).

    Example:
        >>> proposed_tool(AgentResult(status="PLAN", raw_tool="select_skill"))
        'plan_sequence'
    """
    return "plan_sequence" if result.raw_tool == "select_skill" else result.raw_tool


def matches(expected: dict[str, Any], result: AgentResult) -> bool:
    """True iff the proposal equals the expected (correct) output.

    Example:
        >>> matches({"tool": "report_infeasible", "reason_code": "no_matching_skill"}, AgentResult(status="ERROR"))
        False
    """
    if proposed_tool(result) != expected["tool"]:
        return False
    if expected["tool"] == "plan_sequence":
        got = [
            (s.skill_id, s.object_id, s.motion) for s in (result.plan.steps if result.plan else [])
        ]
        want = [(s["skill_id"], s.get("object_id"), s.get("motion")) for s in expected["steps"]]
        return got == want
    if expected["tool"] == "ask_clarification":
        want_c = expected.get("candidate_object_ids")
        got_c = result.clarification.candidate_object_ids if result.clarification else []
        return want_c is None or set(want_c) == set(got_c)
    if expected["tool"] == "report_infeasible":
        want_r = expected.get("reason_code")
        return want_r is None or (
            result.infeasible is not None and result.infeasible.reason_code == want_r
        )
    return False
