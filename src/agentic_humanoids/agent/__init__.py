"""Language agent: provider interface, tool definitions, schema-enforced calls, grounding, validation, fixtures.

Public entry points: :class:`AgentDriver` (``run(instruction, scene_graph) -> AgentResult``), :func:`build_tools`,
:class:`ReplayProvider`, :func:`validate_plan`, :func:`ground`, :class:`GoldenSet`. Offline replay requires no provider credentials.
"""

from agentic_humanoids.agent.config import AgentConfig, load_agent_config
from agentic_humanoids.agent.driver import AgentDriver
from agentic_humanoids.agent.fixtures import GoldenCase, GoldenSet
from agentic_humanoids.agent.grounding import GroundResult, ground, robot_base_pose_world
from agentic_humanoids.agent.llm import MockProvider, ReplayMiss, ReplayProvider
from agentic_humanoids.agent.models import (
    AgentResult,
    AgentStatus,
    FailureRecord,
    Plan,
    PlanSequenceCall,
    RobotState,
    Subgoal,
)
from agentic_humanoids.agent.semantics import AgentRegistry, load_agent_registry
from agentic_humanoids.agent.tools import ToolSpec, build_tools
from agentic_humanoids.agent.validation import ValidationReport, validate_plan

__all__ = [
    "AgentConfig", "load_agent_config", "AgentDriver", "GoldenCase", "GoldenSet", "GroundResult", "ground",
    "robot_base_pose_world", "MockProvider", "ReplayMiss", "ReplayProvider", "AgentResult", "AgentStatus",
    "FailureRecord", "Plan", "PlanSequenceCall", "RobotState", "Subgoal", "AgentRegistry",
    "load_agent_registry", "ToolSpec", "build_tools", "ValidationReport", "validate_plan",
]  # fmt: skip
