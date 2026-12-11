"""Provider-agnostic LLM client interface and data types (issue 073). No SDK import, no network.

``LLMClient.complete(messages, tools, images=None, temperature=0.0, seed=None) -> LLMResponse``.
Provider failures are typed: timeout -> ``TIMEOUT``, unreachable -> ``SERVICE_UNAVAILABLE`` (raised as ``AHError``
and converted to ``ErrorInfo`` by the driver); a cassette miss -> :class:`ReplayMiss` (``INTERNAL``).

Example:
    >>> k1 = request_key([{"role": "user", "content": "hi"}], [], [], 0.0, "m")
    >>> k2 = request_key([{"content": "hi", "role": "user"}], [], [], 0.0, "m")   # key order is irrelevant
    >>> (k1 == k2, len(k1))
    (True, 64)
    >>> r = response_from_raw({"tool_name": "ask_clarification", "question": "Which?"}, "m")
    >>> (r.tool_calls[0].name, r.tool_calls[0].arguments)
    ('ask_clarification', {'question': 'Which?'})
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol, runtime_checkable

from pydantic import Field

from agentic_humanoids.common.errors import (
    AHError,
    internal_error,
    service_unavailable,
    timeout_error,
)
from agentic_humanoids.schemas.base import AHModel

__all__ = [
    "ToolCall",
    "Usage",
    "LLMResponse",
    "LLMClient",
    "ReplayMiss",
    "request_key",
    "response_from_raw",
    "FAULTS",
]

FAULTS = ("timeout", "unavailable")


class ToolCall(AHModel):
    """One tool call returned by a model.

    Example:
        >>> ToolCall(name="plan_sequence", arguments={"steps": []}).name
        'plan_sequence'
    """

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Usage(AHModel):
    """Token usage and provider-reported cost (replay serves zeros).

    ``input_tokens`` is the total input, cache reads and cache writes included; ``cache_read_input_tokens`` and
    ``cache_creation_input_tokens`` are its breakdown (0 when the provider does not report one). ``cost_usd`` is the
    cost the provider itself reports (``claude -p``'s ``total_cost_usd``); None when it reports none (never estimated).

    Example:
        >>> Usage().input_tokens, Usage().cost_usd
        (0, None)
        >>> Usage(input_tokens=10, output_tokens=2, cost_usd=0.01).plus(Usage(input_tokens=5, cost_usd=0.02)).model_dump()
        {'input_tokens': 15, 'output_tokens': 2, 'cache_read_input_tokens': 0, 'cache_creation_input_tokens': 0, 'cost_usd': 0.03}
        >>> Usage(input_tokens=1).plus(Usage(input_tokens=1)).cost_usd is None    # no cost reported by either
        True
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cost_usd: float | None = None

    def plus(self, other: Usage) -> Usage:
        """Sum of two usages; ``cost_usd`` sums the reported costs (None only when neither reports one).

        Example: see the class docstring.
        """
        cost = None
        if self.cost_usd is not None or other.cost_usd is not None:
            cost = round((self.cost_usd or 0.0) + (other.cost_usd or 0.0), 8)
        return Usage(input_tokens=self.input_tokens + other.input_tokens, output_tokens=self.output_tokens + other.output_tokens,
                     cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
                     cache_creation_input_tokens=self.cache_creation_input_tokens + other.cache_creation_input_tokens,
                     cost_usd=cost)  # fmt: skip


class LLMResponse(AHModel):
    """What a provider returns: tool calls and/or plain text, usage, latency, raw payload.

    Example:
        >>> LLMResponse(text="hello").tool_calls
        []
    """

    tool_calls: list[ToolCall] = Field(default_factory=list)
    text: str | None = None
    usage: Usage = Field(default_factory=Usage)
    latency_s: float = 0.0
    model: str = ""
    raw: Any = None
    cassette_hit: bool | None = None


@runtime_checkable
class LLMClient(Protocol):
    """Interface every provider implements (replay and mock here; a live provider plugs in through ``llm.registry``).

    Example:
        >>> from agentic_humanoids.agent.llm.mock import MockProvider
        >>> isinstance(MockProvider({}), LLMClient)
        True
    """

    name: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        images: list[bytes] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
        *,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Return the model's response for one request."""
        ...


class ReplayMiss(AHError):
    """A cassette/fixture lookup found no pre-built response (maps to ``INTERNAL``).

    Example:
        >>> ReplayMiss("no cassette entry").code.value
        'INTERNAL'
    """

    def __init__(self, message: str, detail: dict[str, Any] | None = None):
        super().__init__(
            internal_error(
                message, stage="agent.llm", detail={"cause": "replay_miss", **(detail or {})}
            )
        )


def request_key(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    image_sha256: list[str],
    temperature: float,
    model: str,
) -> str:
    """sha256 of the canonical JSON of ``{messages, tools, image hashes, temperature, model}`` (issue 073).

    Example:
        >>> request_key([], [], [], 0.0, "m") == request_key([], [], [], 0.0, "m")
        True
    """
    blob = json.dumps(
        {"messages": messages, "tools": tools, "images": image_sha256, "temperature": temperature, "model": model},
        sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    )  # fmt: skip
    return hashlib.sha256(blob.encode()).hexdigest()


def response_from_raw(raw: Any, model: str = "") -> LLMResponse:
    """Turn a stored response into an :class:`LLMResponse`.

    Accepted forms: ``{"tool_name": ..., **args}`` (one call), a list of those (several calls), a plain string
    (text, no tool call), ``{"tool_calls": [{"tool_name": ..., **args}, ...], "text": str | None}`` (calls plus the
    model's text; the loop-mode cassette form, M0f; an optional ``"model"`` key there is the model that wrote the
    reply and replaces ``model``) and ``{"__fault__": "timeout" | "unavailable"}`` (raises the typed provider error).

    Example:
        >>> response_from_raw("I think you should press the button").text[:6]
        'I thin'
        >>> len(response_from_raw([{"tool_name": "a"}, {"tool_name": "b"}]).tool_calls)
        2
        >>> r = response_from_raw({"tool_calls": [{"tool_name": "done", "summary": "ok"}], "text": "all sorted"})
        >>> (r.text, r.tool_calls[0].arguments)
        ('all sorted', {'summary': 'ok'})
        >>> response_from_raw({"tool_calls": [{"tool_name": "done"}], "text": None, "model": "claude-x"}, "loop-v1").model
        'claude-x'
        >>> response_from_raw({"__fault__": "timeout"})
        Traceback (most recent call last):
        ...
        agentic_humanoids.common.errors.AHError: TIMEOUT: provider timeout (injected)
    """
    if isinstance(raw, dict) and "__fault__" in raw:
        if raw["__fault__"] == "timeout":
            raise AHError(timeout_error("provider timeout (injected)", stage="agent.llm"))
        if raw["__fault__"] == "unavailable":
            raise AHError(service_unavailable("provider unreachable (injected)", stage="agent.llm"))
        raise ValueError(f"unknown fault {raw['__fault__']!r}; use one of {FAULTS}")
    if isinstance(raw, str):
        return LLMResponse(text=raw, model=model, raw=raw)
    text = None
    if isinstance(raw, dict) and "tool_calls" in raw and "tool_name" not in raw:
        items, text = list(raw["tool_calls"]), raw.get("text")
        model = raw.get("model") or model
    else:
        items = raw if isinstance(raw, list) else [raw]
    calls = []
    for it in items:
        if not isinstance(it, dict) or "tool_name" not in it:
            raise ValueError("stored tool call must be an object with 'tool_name'")
        calls.append(
            ToolCall(
                name=it["tool_name"], arguments={k: v for k, v in it.items() if k != "tool_name"}
            )
        )
    return LLMResponse(tool_calls=calls, text=text, model=model, raw=raw)
