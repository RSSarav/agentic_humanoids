"""Agent / API-3 schemas: tool-call models, decisions, ``TaskRequest`` / ``TaskResult`` (issue 007, 074).

The LLM only *chooses* (skill + object); coordinates are computed deterministically from the scene graph
(ADR-09). The agent is a replay provider in this project, returning pre-built tool calls that validate against
these models.

Example:
    >>> from agentic_humanoids.schemas.agent import SelectSkillCall, TaskResult
    >>> c = SelectSkillCall(skill_id="press_button", object_id="button_1", slow_down_factor=1.5, rationale="the red button")
    >>> c.tool_name
    'select_skill'
    >>> TaskResult(instruction="press the button", status="NEEDS_CLARIFICATION", clarification="which one?").status.value
    'NEEDS_CLARIFICATION'
"""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from agentic_humanoids.common.errors import ErrorInfo
from agentic_humanoids.schemas.api import (
    ExecutionResult,
    Provenance,
    TargetSpec,
    Timings,
    new_request_id,
)
from agentic_humanoids.schemas.base import AHModel, Finite, SchemaVersion

__all__ = [
    "TOOL_SELECT_SKILL",
    "TOOL_ASK_CLARIFICATION",
    "TOOL_REPORT_INFEASIBLE",
    "SelectSkillCall",
    "AskClarificationCall",
    "ReportInfeasibleCall",
    "AgentDecision",
    "GroundedTarget",
    "TaskStatus",
    "TaskRequest",
    "TaskResult",
]

TOOL_SELECT_SKILL = "select_skill"
TOOL_ASK_CLARIFICATION = "ask_clarification"
TOOL_REPORT_INFEASIBLE = "report_infeasible"


class SelectSkillCall(AHModel):
    """Tool call: pick a registry skill and a scene object (``object_id`` may be None for target-free skills).

    Example:
        >>> SelectSkillCall(skill_id="kick_ball", object_id="ball_1").slow_down_factor
        1.0
    """

    tool_name: str = TOOL_SELECT_SKILL
    skill_id: str = Field(min_length=1)
    object_id: str | None = None
    slow_down_factor: Finite = Field(default=1.0, ge=1.0, le=3.0)
    rationale: str = ""


class AskClarificationCall(AHModel):
    """Tool call: the instruction is ambiguous; ask a question (optionally listing candidate objects).

    Example:
        >>> AskClarificationCall(question="Which button?", candidate_object_ids=["button_1", "button_2"]).tool_name
        'ask_clarification'
    """

    tool_name: str = TOOL_ASK_CLARIFICATION
    question: str = Field(min_length=1)
    candidate_object_ids: list[str] = Field(default_factory=list)


class ReportInfeasibleCall(AHModel):
    """Tool call: no available skill/object can satisfy the instruction.

    Example:
        >>> ReportInfeasibleCall(reason="no button in view").tool_name
        'report_infeasible'
    """

    tool_name: str = TOOL_REPORT_INFEASIBLE
    reason: str = Field(min_length=1)


class AgentDecision(AHModel):
    """Validated single-step decision (``SelectSkillCall`` + provenance of the raw response).

    Example:
        >>> AgentDecision(skill_id="press_button", object_id="button_1").raw_response_id is None
        True
    """

    skill_id: str
    object_id: str | None = None
    motion: str | None = None  # named clip for target-less skills (play_motion), else None
    slow_down_factor: Finite = Field(default=1.0, ge=1.0, le=3.0)
    rationale: str = ""
    raw_response_id: str | None = None


class GroundedTarget(AHModel):
    """A decision grounded to coordinates from the scene graph (``target.frame == 'robot_base'`` by default).

    Example:
        >>> GroundedTarget(object_id="button_1", target={"position": [0.5, 0, 1.0]}).object_id
        'button_1'
    """

    object_id: str | None = None
    target: TargetSpec


class TaskStatus(str, Enum):
    """API-3 outcome.

    Example:
        >>> TaskStatus("ABORTED").value
        'ABORTED'
    """

    SUCCEEDED = "SUCCEEDED"
    TASK_FAILED = "TASK_FAILED"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    ABORTED = "ABORTED"
    ERROR = "ERROR"


class TaskRequest(AHModel):
    """API-3 request (the in-process call takes the instruction directly; this is the loggable form).

    Example:
        >>> TaskRequest(instruction="press the red button").instruction
        'press the red button'
    """

    schema_version: SchemaVersion = "1"
    request_id: str = Field(default_factory=new_request_id)
    instruction: str = Field(min_length=1)
    seed: int | None = None
    timeout_s: Finite | None = Field(default=None, gt=0)


class TaskResult(AHModel):
    """API-3 result.

    Example:
        >>> TaskResult(instruction="x", status="SUCCEEDED").decisions
        []
    """

    schema_version: SchemaVersion = "1"
    request_id: str = Field(default_factory=new_request_id)
    instruction: str
    decisions: list[AgentDecision] = Field(default_factory=list)
    grounded_targets: list[GroundedTarget] = Field(default_factory=list)
    step_results: list[ExecutionResult] = Field(default_factory=list)
    status: TaskStatus
    clarification: str | None = None
    timings: Timings = Field(default_factory=Timings)
    errors: list[ErrorInfo] = Field(default_factory=list)
    provenance: Provenance = Field(default_factory=Provenance)

    @model_validator(mode="after")
    def _consistent(self) -> TaskResult:
        if self.status is TaskStatus.NEEDS_CLARIFICATION and not self.clarification:
            raise ValueError("NEEDS_CLARIFICATION requires a clarification question")
        if self.status is TaskStatus.ERROR and not self.errors:
            raise ValueError("ERROR requires at least one error")
        return self
