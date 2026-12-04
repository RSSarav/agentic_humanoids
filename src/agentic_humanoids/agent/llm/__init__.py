"""LLM provider layer: interface, replay (by case / by hash cassette), a rule-based mock and the provider registry."""

from agentic_humanoids.agent.llm.base import (
    LLMClient,
    LLMResponse,
    ReplayMiss,
    ToolCall,
    Usage,
    request_key,
    response_from_raw,
)
from agentic_humanoids.agent.llm.mock import MockProvider
from agentic_humanoids.agent.llm.registry import (
    available_providers,
    make_provider,
    register_provider,
)
from agentic_humanoids.agent.llm.replay import ReplayProvider, write_cassette

__all__ = [
    "LLMClient", "LLMResponse", "ReplayMiss", "ToolCall", "Usage", "request_key",
    "response_from_raw", "MockProvider", "ReplayProvider", "write_cassette", "available_providers", "make_provider",
    "register_provider",
]  # fmt: skip
