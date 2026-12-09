"""Provider registry: pick the agent's LLM provider by name, so a new one plugs in without touching API-3.

Built in: ``replay`` (pre-built outputs: golden store, or a by-hash cassette), ``mock`` (rule-based test double),
``claude`` (live model over the Anthropic Messages API, :mod:`.claude`), ``claude_cli`` (live model through the local
``claude -p`` CLI, no API key, :mod:`.claude_cli`; defaults from ``configs/agent/loop.yaml`` ``claude_cli``) and
``mock_loop`` (loop-mode colour-sort test double, :mod:`.mock_loop`).
A new provider is either registered under a name (:func:`register_provider`) or named by its import path
``"package.module:factory"``; the factory takes keyword arguments and returns an :class:`~.base.LLMClient`.
API-3 builds its provider with :func:`make_provider` from ``AgentCallConfig.provider`` / ``provider_kwargs``.

Example:
    >>> make_provider("mock", keywords={"press_button": ["press"]}).name
    'mock'
    >>> sorted(available_providers())
    ['claude', 'claude_cli', 'mock', 'mock_loop', 'replay']
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from agentic_humanoids.agent.llm.base import LLMClient

__all__ = ["register_provider", "make_provider", "available_providers"]

_PROVIDERS: dict[str, Callable[..., LLMClient]] = {}


def register_provider(name: str, factory: Callable[..., LLMClient]) -> None:
    """Register ``factory(**kwargs) -> LLMClient`` under ``name`` (replaces an earlier registration of that name).

    Example:
        >>> from agentic_humanoids.agent.llm.mock import MockProvider
        >>> register_provider("my_mock", lambda **kw: MockProvider({}))
        >>> make_provider("my_mock").name
        'mock'
        >>> _ = _PROVIDERS.pop("my_mock")
    """
    _PROVIDERS[name] = factory


def available_providers() -> list[str]:
    """Registered provider names (import paths are accepted too, see :func:`make_provider`).

    Example:
        >>> "replay" in available_providers()
        True
    """
    return list(_PROVIDERS)


def make_provider(spec: str, **kwargs: Any) -> LLMClient:
    """Build a provider from a registered name or an ``"package.module:factory"`` import path.

    Raises ``ValueError`` for an unknown name, and ``TypeError`` when the factory's result does not implement
    :class:`~.base.LLMClient` (``name`` + ``complete``).

    Example:
        >>> make_provider("agentic_humanoids.agent.llm.mock:MockProvider", keywords={}).name
        'mock'
        >>> make_provider("nope")
        Traceback (most recent call last):
        ...
        ValueError: unknown agent provider 'nope' (registered: claude, claude_cli, mock, mock_loop, replay; or give 'package.module:factory')
    """
    if spec in _PROVIDERS:
        factory = _PROVIDERS[spec]
    elif ":" in spec:
        mod, _, attr = spec.partition(":")
        factory = getattr(importlib.import_module(mod), attr)
    else:
        raise ValueError(f"unknown agent provider {spec!r} (registered: {', '.join(sorted(_PROVIDERS))}; "
                         "or give 'package.module:factory')")  # fmt: skip
    prov = factory(**kwargs)
    if not isinstance(prov, LLMClient):
        raise TypeError(f"agent provider {spec!r} returned {type(prov).__name__}, which does not implement LLMClient")
    return prov


def _replay(cassette: str | None = None, golden_dir: str | None = None) -> LLMClient:
    from agentic_humanoids.agent.fixtures import GoldenSet
    from agentic_humanoids.agent.llm.replay import ReplayProvider

    if cassette:
        return ReplayProvider(cassette=cassette, mode="by_hash")
    return ReplayProvider(store=GoldenSet.load(golden_dir))


def _mock(keywords: dict[str, list[str]] | None = None, profile: str | None = None) -> LLMClient:
    from agentic_humanoids.agent.config import load_agent_config
    from agentic_humanoids.agent.llm.mock import MockProvider
    from agentic_humanoids.agent.semantics import load_agent_registry

    if keywords is not None:
        return MockProvider(keywords)
    return MockProvider.from_registry(load_agent_registry(profile or load_agent_config().registry_profile))


def _claude(**kwargs: Any) -> LLMClient:
    from agentic_humanoids.agent.llm.claude import ClaudeProvider

    return ClaudeProvider(**kwargs)


def _claude_cli(**kwargs: Any) -> LLMClient:
    from agentic_humanoids.agent.llm.claude_cli import ClaudeCliProvider
    from agentic_humanoids.agent.loop_config import load_loop_config

    return ClaudeCliProvider(**{**load_loop_config().claude_cli.model_dump(), **kwargs})


def _mock_loop(**kwargs: Any) -> LLMClient:
    from agentic_humanoids.agent.llm.mock_loop import SortPolicyProvider

    return SortPolicyProvider(**kwargs)


register_provider("replay", _replay)
register_provider("claude_cli", _claude_cli)
register_provider("mock_loop", _mock_loop)
register_provider("mock", _mock)
register_provider("claude", _claude)
