"""The real agent writes the text DreamControl generates the press from (``agent.motion_prompt`` in
``configs/real/g1_real.yaml``; needs ``executor.generation_mode: live``).

:func:`with_motion_prompt` wraps any of the real driver factories: the agent config gets
``motion_prompt_skills=[<press skill>]`` (so a ``plan_sequence`` step may carry ``motion_prompt`` and validation accepts
it) and the Claude Code provider's system prompt gets :data:`AGENT_PROMPT`. The keyword (mock) provider never writes a
prompt, so the press then uses the skill's own text. ``real.executor`` forwards the prompt to API-1 ``options.prompt``.

Example:
    >>> from agentic_humanoids.real.config import load_real_config
    >>> from agentic_humanoids.real.runtime import driver_factory
    >>> cfg = load_real_config(overrides={"agent": {"provider": "mock", "motion_prompt": True}, "walk": {"enabled": False}})
    >>> with_motion_prompt(driver_factory(cfg), cfg)(None).cfg.motion_prompt_skills
    ['press_button_stand']
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.real.config import RealConfig

__all__ = ["AGENT_PROMPT", "with_motion_prompt"]

AGENT_PROMPT = (
    'A {skill} step may also carry "motion_prompt": one short caption for the motion generator that says HOW to do the '
    "reach, adapted to the instruction (gently, slowly, firmly, with a fingertip, ...). The robot stands still while it "
    "reaches, so always begin with 'a person stands in place' and never mention walking, stepping, turning or bending, "
    "e.g. 'a person stands in place, gently touches a small object with the right hand'. The object's position comes "
    "from perception: never write coordinates, object ids or distances. Omit the field for the default motion."
)


def with_motion_prompt(driver_factory: Any, cfg: RealConfig) -> Any:
    """``driver_factory`` whose drivers let the agent write ``motion_prompt`` for ``cfg.agent.skill_id``.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> from agentic_humanoids.real.runtime import driver_factory
        >>> cfg = load_real_config(overrides={"agent": {"provider": "mock", "motion_prompt": True}, "walk": {"enabled": False}})
        >>> df = with_motion_prompt(driver_factory(cfg), cfg)
        >>> df.provider.name, df(None).cfg.motion_prompt_skills
        ('mock', ['press_button_stand'])
    """
    from agentic_humanoids.agent.config import load_agent_config

    skill = cfg.agent.skill_id
    agent_cfg = load_agent_config([f"motion_prompt_skills=[{skill}]"])
    provider = getattr(driver_factory, "provider", None)
    skills = getattr(provider, "enabled_skills", None)
    if isinstance(skills, list):  # ClaudeCodeProvider joins this list into its system prompt
        provider.enabled_skills = [", ".join(skills) + "\n" + AGENT_PROMPT.format(skill=skill)]

    def make(agent_call_cfg: Any) -> Any:
        driver = driver_factory(agent_call_cfg)
        driver.cfg = agent_cfg
        return driver

    make.provider = provider  # type: ignore[attr-defined]
    return make
