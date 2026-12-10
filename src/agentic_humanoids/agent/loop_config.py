"""Configuration of the closed agent tool loop (``configs/agent/loop.yaml``, ticket M0f).

Example:
    >>> cfg = load_loop_config()
    >>> (cfg.budget.max_tool_calls, cfg.budget.max_consecutive_failures, cfg.budget.wall_s)
    (30, 3, 1800.0)
    >>> cfg.tools.skills
    ['pick_side_table', 'place']
    >>> load_loop_config(["budget.max_tool_calls=5"]).budget.max_tool_calls
    5
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.agent.config import repo_root
from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["LoopBudget", "LoopToolsConfig", "ClaudeCliConfig", "FakeSortConfig", "LoopConfig", "load_loop_config"]


class _Block(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoopBudget(_Block):
    """Stop conditions of one loop run.

    Example:
        >>> LoopBudget(max_tool_calls=4).max_consecutive_failures
        3
    """

    max_tool_calls: int = Field(30, ge=1)
    max_consecutive_failures: int = Field(3, ge=1)
    wall_s: float = Field(1800.0, gt=0)


class LoopToolsConfig(_Block):
    """Which skills become tools, plus the sort-scene class stopgap and disclosure notes.

    ``motion_prompt`` (wave6): the generated-motion skill tools (``pick_side_table``, ``pick_ground``, the press skills)
    also take their optional ``motion_prompt`` argument (configs/skills.yaml ``semantics.arguments``): the agent's text
    for DreamControl. Off by default (the recorded cassettes keep their tool list); the Isaac sort turns it on when the
    pick clip is generated live (``sort.agent.motion_prompt: auto``). It is independent of ``skill_options``.

    Example:
        >>> LoopToolsConfig().skills, LoopToolsConfig().motion_prompt
        (['pick_side_table', 'place'], False)
    """

    skills: list[str] = ["pick_side_table", "place"]
    extra_accepts: dict[str, list[str]] = {}
    notes: dict[str, str] = {}
    skill_options: bool = False  # True: object-skill tools also take their optional "how" arguments (configs/skills.yaml semantics
    #                              `arguments` of pick_side_table / place: hand, release_height_m, release_point)
    motion_prompt: bool = False  # True: ... and their `motion_prompt` argument (text DreamControl generates the motion from)
    perception_tools: list[str] = []  # P1: "locate" / "inspect" (offered only when the environment supports them)
    sensor_tools: list[str] = []  # robot sensors (configs/sensors.yaml names) offered as read_<name> tools (only those the env serves)


class ClaudeCliConfig(_Block):
    """Settings of the local ``claude -p`` provider.

    Example:
        >>> ClaudeCliConfig().command
        'claude'
    """

    command: str = "claude"
    model: str | None = None
    timeout_s: float = 180.0
    use_json_schema: bool = True
    max_budget_usd: float | None = None


class FakeSortConfig(_Block):
    """Default world of :class:`~agentic_humanoids.agent.fake_sort.FakeSortExecutor` (robot_base, metres).

    Example:
        >>> FakeSortConfig().colors
        ['red', 'green', 'blue']
    """

    colors: list[str] = ["red", "green", "blue"]
    cube_size_m: float = 0.06
    cube_x_m: float = 0.45
    cube_y_m: list[float] = [0.23, 0.0, -0.23]
    cube_z_m: float = 0.80
    hand_xyz_m: list[float] = [0.30, -0.20, 1.00]
    bucket_size_m: list[float] = [0.25, 0.25, 0.20]
    bucket_x_m: float = 0.35
    bucket_y_m: list[float] = [0.55, 0.30, -0.45]
    bucket_z_m: float = 0.50
    bucket_order: list[str] = ["green", "blue", "red"]


class LoopConfig(ConfigModel):
    """All tunables of :class:`~agentic_humanoids.agent.loop.AgentLoop`.

    Example:
        >>> LoopConfig(config_version=1).calls_per_turn
        1
    """

    prompt_path: str = "configs/agent/prompts/loop_v1.md"
    request_model: str = "loop-v1"
    temperature: float = 0.0
    budget: LoopBudget = LoopBudget()
    calls_per_turn: int = Field(1, ge=1)
    tools: LoopToolsConfig = LoopToolsConfig()
    claude_cli: ClaudeCliConfig = ClaudeCliConfig()
    fake_sort: FakeSortConfig = FakeSortConfig()

    def system_prompt(self) -> str:
        """The loop system prompt text (``prompt_path`` relative to the repo root).

        Example:
            >>> LoopConfig(config_version=1).system_prompt().startswith("You control a humanoid")
            True
        """
        return (repo_root() / self.prompt_path).read_text()


def load_loop_config(overrides: Sequence[str] | None = None) -> LoopConfig:
    """Load ``configs/agent/loop.yaml`` (optionally with ``a.b=value`` overrides).

    Example:
        >>> load_loop_config().request_model
        'loop-v1'
    """
    return load_config(repo_root() / "configs" / "agent" / "loop.yaml", overrides, model=LoopConfig)
