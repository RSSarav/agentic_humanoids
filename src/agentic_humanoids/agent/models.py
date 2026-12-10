"""Agent-module models: plan_sequence/Subgoal, extended tool calls, normalised plan, typed result.

Foundation's ``SelectSkillCall`` / ``AskClarificationCall`` / ``ReportInfeasibleCall`` / ``AgentDecision`` are reused;
the *extensions* (``reason``, ``reason_code``, ``step_id``/``depends_on``, ``assumptions``) are defined here and
listed as Requests in ``foundation.md``.

Example:
    >>> p = PlanSequenceCall(steps=[Subgoal(step_id="s1", skill_id="press_button", object_id="button_1")])
    >>> normalise_call(p).steps[0].skill_id
    'press_button'
    >>> normalise_call(SelectSkillCall(skill_id="sit", object_id="chair_1")).steps[0].step_id
    's1'
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import Field, model_validator

from agentic_humanoids.common.errors import ErrorCode, ErrorInfo
from agentic_humanoids.schemas import (
    AgentDecision,
    AskClarificationCall,
    ReportInfeasibleCall,
    SelectSkillCall,
    TaskResult,
    TaskStatus,
)
from agentic_humanoids.schemas.api import Provenance
from agentic_humanoids.schemas.base import AHModel, Finite, Vec3

__all__ = [
    "TOOL_PLAN_SEQUENCE",
    "Subgoal",
    "PlanSequenceCall",
    "AskClarification",
    "ReportInfeasible",
    "SelectSkillXyzCall",
    "Plan",
    "Clarification",
    "Infeasible",
    "RobotState",
    "FailureRecord",
    "AgentStatus",
    "AgentResult",
    "normalise_call",
    "CLARIFY_REASONS",
    "INFEASIBLE_CODES",
    "INFEASIBLE_TO_ERROR",
]

TOOL_PLAN_SEQUENCE = "plan_sequence"
CLARIFY_REASONS = ("multiple_matches", "missing_referent", "underspecified_skill")
INFEASIBLE_CODES = (
    "no_matching_skill",
    "no_matching_object",
    "out_of_workspace",
    "skill_not_enabled",
    "unsafe_request",
)
#: report_infeasible.reason_code -> ErrorCode (R4 section 5.5)
INFEASIBLE_TO_ERROR = {
    "no_matching_skill": ErrorCode.UNKNOWN_SKILL,
    "skill_not_enabled": ErrorCode.UNKNOWN_SKILL,
    "no_matching_object": ErrorCode.PERCEPTION_FAILED,
    "out_of_workspace": ErrorCode.TARGET_UNREACHABLE,
    "unsafe_request": ErrorCode.INVALID_REQUEST,
}


class Subgoal(AHModel):
    """One ordered step of a plan: a registry skill on a scene object (never coordinates).

    ``motion`` names a shipped clip and is used only by ``named_clip`` skills (``play_motion``, which takes no object);
    the validator rejects it on every other skill and rejects a missing/unknown clip on ``play_motion``.
    ``motion_prompt`` is the agent's own text for the motion generator (HOW to move; the target position still comes
    from the scene object): only on skills in ``AgentConfig.motion_prompt_skills``, rejected elsewhere.

    Example:
        >>> Subgoal(step_id="s2", skill_id="place", object_id="basket_1", depends_on=["s1"]).slow_down_factor
        1.0
        >>> Subgoal(step_id="s1", skill_id="play_motion", motion="squat_001__A359").object_id is None
        True
        >>> Subgoal(step_id="s1", skill_id="press_button_stand", object_id="box_1",
        ...         motion_prompt="a person stands in place, touches a small object").motion is None
        True
    """

    step_id: str = Field(pattern=r"^s[1-9][0-9]?$")
    skill_id: str = Field(min_length=1)
    object_id: str | None = None
    motion: str | None = None
    motion_prompt: str | None = None
    slow_down_factor: Finite = Field(default=1.0, ge=1.0, le=3.0)
    depends_on: list[str] = Field(default_factory=list)
    rationale: str = Field(default="", max_length=200)


class PlanSequenceCall(AHModel):
    """Tool call ``plan_sequence``: 1..N ordered subgoals plus logged assumptions.

    Example:
        >>> c = PlanSequenceCall(steps=[Subgoal(step_id="s1", skill_id="sit", object_id="chair_1")], assumptions=["one chair"])
        >>> c.tool_name, len(c.steps)
        ('plan_sequence', 1)
    """

    tool_name: Literal["plan_sequence"] = "plan_sequence"
    steps: list[Subgoal] = Field(min_length=1, max_length=20)
    assumptions: list[str] = Field(default_factory=list)
    rationale: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _ids(self) -> PlanSequenceCall:
        seen: list[str] = []
        for s in self.steps:
            if s.step_id in seen:
                raise ValueError(f"duplicate step_id {s.step_id!r}")
            bad = [d for d in s.depends_on if d not in seen]
            if bad:
                raise ValueError(f"{s.step_id}.depends_on {bad} must reference earlier steps")
            seen.append(s.step_id)
        return self


class AskClarification(AskClarificationCall):
    """``ask_clarification`` with the R4 ``reason`` field (subclass of the foundation model).

    Example:
        >>> AskClarification(question="Which button?", candidate_object_ids=["b1", "b2"]).reason
        'multiple_matches'
    """

    reason: Literal["multiple_matches", "missing_referent", "underspecified_skill"] = (
        "multiple_matches"
    )


class ReportInfeasible(ReportInfeasibleCall):
    """``report_infeasible`` with a closed ``reason_code`` and optional ``nearest_skill_id``.

    Example:
        >>> ReportInfeasible(reason="no sandwich skill", reason_code="no_matching_skill").nearest_skill_id is None
        True
    """

    reason_code: Literal[
        "no_matching_skill",
        "no_matching_object",
        "out_of_workspace",
        "skill_not_enabled",
        "unsafe_request",
    ] = "no_matching_skill"
    nearest_skill_id: str | None = None


class SelectSkillXyzCall(AHModel):
    """H5 ablation tool variant: the model emits ``target_xyz`` instead of ``object_id`` (never the default).

    Example:
        >>> SelectSkillXyzCall(skill_id="press_button", target_xyz=[1.6, 0.1, 1.2]).tool_name
        'select_skill'
    """

    tool_name: Literal["select_skill"] = "select_skill"
    skill_id: str = Field(min_length=1)
    target_xyz: Vec3
    slow_down_factor: Finite = Field(default=1.0, ge=1.0, le=3.0)
    rationale: str = ""


class RobotState(AHModel):
    """Symbolic robot state the orchestrator tracks (posture, held object).

    Example:
        >>> RobotState(holding="ball_1").posture
        'standing'
    """

    posture: Literal["standing", "seated"] = "standing"
    holding: str | None = None


class FailureRecord(AHModel):
    """Structured record of a failed step, handed to the agent for the (single) replan.

    Example:
        >>> FailureRecord(step_id="s2", skill_id="place", object_id="basket_1", error_code="NO_FEASIBLE_CANDIDATE").status
        'FAILED'
    """

    step_id: str
    skill_id: str
    object_id: str | None = None
    status: str = "FAILED"
    error_code: ErrorCode | None = None
    retryable: bool | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class Plan(AHModel):
    """Normalised model output: always a list of subgoals (``select_skill`` = 1-step plan).

    Example:
        >>> Plan(steps=[Subgoal(step_id="s1", skill_id="sit", object_id="chair_1")]).to_agent_decisions()[0].skill_id
        'sit'
    """

    steps: list[Subgoal]
    assumptions: list[str] = Field(default_factory=list)
    rationale: str = ""
    source_tool: Literal["plan_sequence", "select_skill"] = "plan_sequence"
    raw_response_id: str | None = None
    llm_xyz: dict[str, Vec3] = Field(
        default_factory=dict
    )  # H5 ablation only: step_id -> model-emitted xyz

    def to_agent_decisions(self) -> list[AgentDecision]:
        """Foundation ``AgentDecision`` view (loses ``step_id``/``depends_on``; see Requests in foundation.md).

        Example:
            >>> p = Plan(steps=[Subgoal(step_id="s1", skill_id="sit", object_id="chair_1", slow_down_factor=2.0)])
            >>> p.to_agent_decisions()[0].slow_down_factor
            2.0
        """
        return [
            AgentDecision(
                skill_id=s.skill_id,
                object_id=s.object_id,
                motion=s.motion,
                slow_down_factor=s.slow_down_factor,
                rationale=s.rationale,
                raw_response_id=self.raw_response_id,
            )
            for s in self.steps
        ]


class Clarification(AHModel):
    """Normalised ``ask_clarification``.

    Example:
        >>> Clarification(question="Which one?", candidate_object_ids=["a", "b"]).reason
        'multiple_matches'
    """

    question: str
    reason: str = "multiple_matches"
    candidate_object_ids: list[str] = Field(default_factory=list)


class Infeasible(AHModel):
    """Normalised ``report_infeasible``.

    Example:
        >>> Infeasible(reason="x", reason_code="no_matching_skill").nearest_skill_id is None
        True
    """

    reason: str
    reason_code: str = "no_matching_skill"
    nearest_skill_id: str | None = None


def normalise_call(call: Any) -> Plan | Clarification | Infeasible:
    """Normalise any validated tool-call model to Plan | Clarification | Infeasible.

    Example:
        >>> normalise_call(AskClarification(question="Which?")).question
        'Which?'
    """
    if isinstance(call, PlanSequenceCall):
        return Plan(steps=call.steps, assumptions=call.assumptions, rationale=call.rationale)
    if isinstance(call, SelectSkillXyzCall):
        step = Subgoal(
            step_id="s1", skill_id=call.skill_id, object_id=None,
            slow_down_factor=call.slow_down_factor, rationale=call.rationale[:200],
        )  # fmt: skip
        return Plan(steps=[step], source_tool="select_skill", llm_xyz={"s1": call.target_xyz})
    if isinstance(call, SelectSkillCall):
        step = Subgoal(
            step_id="s1", skill_id=call.skill_id, object_id=call.object_id,
            slow_down_factor=call.slow_down_factor, rationale=call.rationale[:200],
        )  # fmt: skip
        return Plan(steps=[step], source_tool="select_skill")
    if isinstance(call, AskClarificationCall):
        return Clarification(
            question=call.question,
            reason=getattr(call, "reason", "multiple_matches"),
            candidate_object_ids=call.candidate_object_ids,
        )
    if isinstance(call, ReportInfeasibleCall):
        return Infeasible(
            reason=call.reason,
            reason_code=getattr(call, "reason_code", "no_matching_skill"),
            nearest_skill_id=getattr(call, "nearest_skill_id", None),
        )
    raise TypeError(f"cannot normalise {type(call).__name__}")


class AgentStatus(str, Enum):
    """Outcome class of :meth:`AgentDriver.run`.

    Example:
        >>> AgentStatus("PLAN").value
        'PLAN'
    """

    PLAN = "PLAN"
    CLARIFICATION = "CLARIFICATION"
    INFEASIBLE = "INFEASIBLE"
    ERROR = "ERROR"


class AgentResult(AHModel):
    """Structured decision list or typed error(s) returned by the agent driver.

    ``plan`` is the final (validated, policy-resolved) plan when ``status == PLAN``; on a validation ERROR it holds
    the *proposed* plan so scorers can see what the model said. Errors never escape as exceptions.

    Example:
        >>> r = AgentResult(status="PLAN", plan=Plan(steps=[Subgoal(step_id="s1", skill_id="sit", object_id="chair_1")]))
        >>> (r.ok, r.error_code, [d.skill_id for d in r.decisions])
        (True, None, ['sit'])
    """

    status: AgentStatus
    raw_tool: str | None = None
    plan: Plan | None = None
    clarification: Clarification | None = None
    infeasible: Infeasible | None = None
    errors: list[ErrorInfo] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    prompt_version: str | None = None
    provider: str | None = None
    model: str | None = None
    turn: int = 0
    replans_used: int = 0
    llm_calls: int = 0
    repaired: bool = False
    validation: dict[str, Any] | None = None
    usage: dict[str, int] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True iff a validated plan is ready to execute.

        Example:
            >>> AgentResult(status="ERROR").ok
            False
        """
        return self.status is AgentStatus.PLAN and not self.errors

    @property
    def error_code(self) -> str | None:
        """First error code value or None.

        Example:
            >>> AgentResult(status="ERROR").error_code is None
            True
        """
        return self.errors[0].code.value if self.errors else None

    @property
    def decisions(self) -> list[AgentDecision]:
        """Foundation ``AgentDecision`` list for an accepted plan (else empty).

        Example:
            >>> AgentResult(status="INFEASIBLE").decisions
            []
        """
        return self.plan.to_agent_decisions() if self.ok and self.plan else []

    def to_task_result(self, instruction: str, status: TaskStatus | str, **kw: Any) -> TaskResult:
        """Embed into the foundation ``TaskResult`` (assumptions go to ``provenance.extra``).

        Example:
            >>> r = AgentResult(status="CLARIFICATION", clarification=Clarification(question="Which?"), assumptions=["a"])
            >>> t = r.to_task_result("press the button", "NEEDS_CLARIFICATION", clarification="Which?")
            >>> (t.status.value, t.provenance.extra["assumptions"])
            ('NEEDS_CLARIFICATION', ['a'])
        """
        extra = {
            "agent_source": "replay (pre-built outputs)",
            "assumptions": list(self.assumptions),
            "replans_used": self.replans_used,
            "agent_status": self.status.value,
        }
        extra.update(kw.pop("extra", {}))
        return TaskResult(
            instruction=instruction,
            status=TaskStatus(status),
            decisions=self.decisions,
            errors=list(self.errors),
            provenance=Provenance(
                prompt_version=self.prompt_version,
                provider=self.provider,
                model=self.model,
                extra=extra,
            ),
            **kw,
        )
