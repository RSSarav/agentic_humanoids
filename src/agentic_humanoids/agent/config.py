"""Agent module configuration (``configs/agent/agent.yaml``).

Example:
    >>> from agentic_humanoids.agent.config import load_agent_config
    >>> cfg = load_agent_config()
    >>> cfg.ambiguity_policy, cfg.max_replans, cfg.registry_profile
    ('ask', 1, 'p0')
    >>> load_agent_config(["ambiguity_policy=pick_nearest"]).ambiguity_policy
    'pick_nearest'
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["AgentConfig", "load_agent_config", "repo_root"]


def repo_root() -> Path:
    """Repository root (three levels above this package).

    Example:
        >>> (repo_root() / "configs" / "agent" / "agent.yaml").exists()
        True
    """
    return Path(__file__).resolve().parents[3]


class AgentConfig(ConfigModel):
    """All tunables of the agent module (nothing numeric is hard-coded in the code).

    Example:
        >>> AgentConfig(config_version=1).max_steps
        6
    """

    name: str = "agent_replay"
    registry_profile: Literal["p0", "all_skills"] = "p0"
    ambiguity_policy: Literal["ask", "pick_nearest"] = "ask"
    coordinate_source: Literal["perception", "llm"] = "perception"
    expose_select_skill: bool = True
    max_steps: int = 6
    max_replans: int = 1
    repair_rounds: int = 1
    temperature: float = 0.0
    model: str = "replay-v1"
    prompt_version: str = "v1"
    prompt_path: str = "configs/agent/prompts/v1.md"
    min_visible_fraction: float = 0.2
    spatial_tolerance_m: float = 0.05
    unknown_reachability: Literal["allow", "reject"] = "allow"
    auto_approach: bool = True
    motion_prompt_skills: list[str] = []  # skills whose plan steps may carry ``motion_prompt`` ([] = field not offered)
    motion_prompt_max_chars: int = 200
    executable_skills: list[str] = []  # planned catalogue skills this deployment runs (orchestrator executor kind); text unchanged
    extra_accepts: dict[str, list[str]] = {}  # skill -> scene classes this deployment adds to the catalogue accepts_classes
    blocked_classes: list[str] = ["person", "human", "child", "animal", "dog", "cat"]
    class_synonyms: dict[str, list[str]] = {}
    plural_suffixes: list[str] = ["s", "es"]  # a class word + suffix in the instruction = a collective reference ("the cubes")
    colors: list[str] = []
    spatial_words: dict[str, list[str]] = {}
    ignore_phrases: list[str] = []
    clause_separators: list[str] = [" and then ", ", then ", " then ", ";"]
    paths: dict[str, str] = {}


def load_agent_config(overrides: Sequence[str] | None = None) -> AgentConfig:
    """Load ``configs/agent/agent.yaml`` (optionally with ``a.b=value`` overrides).

    Example:
        >>> load_agent_config().spatial_tolerance_m
        0.05
    """
    return load_config(
        repo_root() / "configs" / "agent" / "agent.yaml", overrides, model=AgentConfig
    )
