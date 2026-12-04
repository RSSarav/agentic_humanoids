"""Live Claude provider (Anthropic Messages API): the agent's tool call comes from a real model instead of a replay.

One request per :meth:`ClaudeProvider.complete`: the driver's system + user messages, its tools converted to the
Anthropic shape, ``tool_choice`` auto (the prompt asks for exactly one tool call; newer models reject forced tool
choice). The provider owns the model: the driver's ``model`` / ``temperature`` (replay placeholders) are ignored, since
current Claude models reject sampling parameters. Refusals come back as text, which the driver's parser reports as
``AGENT_INVALID_OUTPUT``; API failures map to ``SERVICE_UNAVAILABLE`` / ``TIMEOUT``.

Credentials: ``ANTHROPIC_API_KEY`` (or another credential the SDK resolves), or ``api_key_file`` (a file holding only the
key; its contents are never logged). Needs the ``anthropic`` package (``pip install -e '.[llm]'``).

Select it with ``AgentCallConfig(provider="claude", provider_kwargs={"model": "claude-fable-5-2"})`` or
``configs/pipeline.yaml`` ``agent.provider: claude``.

Example (no network: a stub client stands in for ``anthropic.Anthropic``):
    >>> from types import SimpleNamespace as NS
    >>> msg = NS(content=[NS(type="tool_use", name="plan_sequence", input={"steps": []})], stop_reason="tool_use",
    ...          stop_details=None, model="claude-fable-5-2", usage=NS(input_tokens=900, output_tokens=40),
    ...          to_dict=lambda: {}, _request_id="req_1")
    >>> client = NS(beta=NS(messages=NS(create=lambda **kw: msg)))
    >>> p = ClaudeProvider(client=client)
    >>> r = p.complete([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
    ...                [{"name": "plan_sequence", "description": "d", "parameters": {"type": "object"}}])
    >>> (r.tool_calls[0].name, r.usage.input_tokens, r.model, p.calls[0]["model"])
    ('plan_sequence', 900, 'claude-fable-5-2', 'claude-fable-5-2')
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall, Usage
from agentic_humanoids.common.errors import AHError, service_unavailable, timeout_error

__all__ = ["ClaudeProvider", "FALLBACK_BETA"]

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeProvider:
    """``LLMClient`` over the Anthropic Messages API.

    Args:
        model: Claude model id. effort: ``output_config.effort`` (low | medium | high | xhigh | max).
        max_tokens: response cap. fallbacks: server-side refusal fallback (``"default"``, a model list, or None).
        api_key_file: read the API key from this file instead of the environment. timeout_s: per-request timeout.
        client: an ``anthropic.Anthropic``-like client (tests).

    Example:
        >>> ClaudeProvider(client=object()).name, ClaudeProvider(client=object()).model
        ('claude', 'claude-fable-5-2')
    """

    name = "claude"

    def __init__(self, model: str = "claude-fable-5-2", effort: str = "high", max_tokens: int = 16000,
                 fallbacks: Any = "default", api_key_file: str | None = None, timeout_s: float = 600.0,
                 client: Any = None) -> None:  # fmt: skip
        self.model, self.effort, self.max_tokens, self.fallbacks = model, effort, max_tokens, fallbacks
        self.calls: list[dict[str, Any]] = []
        if client is None:
            import anthropic

            key = Path(api_key_file).expanduser().read_text().strip() if api_key_file else None
            if api_key_file and not key:
                raise ValueError(f"api_key_file {api_key_file} is empty")
            client =anthropic.Anthropic(api_key=key, timeout=timeout_s) if key else anthropic.Anthropic(timeout=timeout_s)
        self.client = client

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], images: list[bytes] | None = None,
                 temperature: float = 0.0, seed: int | None = None, *, model: str | None = None,
                 metadata: dict[str, Any] | None = None) -> LLMResponse:  # fmt: skip
        """One Messages API call -> :class:`LLMResponse` (see module docstring; ``images`` are not sent).

        Example: see the module docstring.
        """
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        atools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        req: dict[str, Any] = {"model": self.model, "max_tokens": self.max_tokens, "messages": msgs, "tools": atools,
                               "tool_choice": {"type": "auto"}, "output_config": {"effort": self.effort}}  # fmt: skip
        if system:
            req["system"] = system
        t0 = time.time()
        try:
            if self.fallbacks:
                resp = self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks=self.fallbacks, **req)
            else:
                resp = self.client.messages.create(**req)
        except Exception as e:  # noqa: BLE001 - every SDK error becomes a typed provider error
            raise AHError(_map_error(e)) from e
        latency = time.time() - t0
        calls = [ToolCall(name=b.name, arguments=dict(b.input)) for b in resp.content if b.type == "tool_use"]
        text = "\n".join(b.text for b in resp.content if b.type == "text") or None
        if resp.stop_reason == "refusal":
            cat = getattr(resp.stop_details, "category", None) if resp.stop_details else None
            text, calls = f"[refused by the model: {cat or 'no category'}]", []
        self.calls.append({"provider": self.name, "model": resp.model, "request_id": getattr(resp, "_request_id", None),
                           "stop_reason": resp.stop_reason, "latency_s": round(latency, 2),
                           "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens,
                           "tool_calls": [c.model_dump() for c in calls], "text": text, **(metadata or {})})  # fmt: skip
        return LLMResponse(tool_calls=calls, text=text, latency_s=latency, model=resp.model,
                           usage=Usage(input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens),
                           raw=resp.to_dict())  # fmt: skip


def _map_error(e: Exception) -> Any:
    """SDK exception -> ``ErrorInfo`` (timeouts -> TIMEOUT, everything else -> SERVICE_UNAVAILABLE).

    Example:
        >>> _map_error(RuntimeError("x")).code.value
        'SERVICE_UNAVAILABLE'
    """
    try:
        import anthropic
    except ImportError:  # pragma: no cover - only when the SDK is absent and a stub client raised
        anthropic = None
    if anthropic is not None and isinstance(e, anthropic.APITimeoutError):
        return timeout_error(f"Anthropic API timeout: {e}", stage="agent.llm")
    status = getattr(e, "status_code", None)
    return service_unavailable(f"Anthropic API error ({type(e).__name__}{f' {status}' if status else ''}): {e}",
                               stage="agent.llm")  # fmt: skip
