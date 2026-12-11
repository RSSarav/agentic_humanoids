"""Live provider over the local Claude Code CLI (``claude -p``): no API key, uses the machine's Claude Code login.

One ``complete`` = one headless ``claude -p`` process = **one tool call**. The CLI has no native tool calls in this
mode, so the provider

* renders the neutral transcript (user text, earlier tool calls, tool results) into one prompt;
* puts the system prompt plus the tool list (name, description, argument JSON schema) into ``--system-prompt``;
* asks for structured output with ``--json-schema`` (``{"tool": <enum of tool names>, "arguments": {...},
  "reasoning": "..."}``) and reads the CLI's ``structured_output`` (or, with ``use_json_schema: false`` / an old CLI,
  the first JSON object in the text reply);
* switches off every built-in tool, MCP server, setting source and session persistence, like the teammate's
  ``real/claude_agent.py``.

The arguments are *not* trusted: the loop validates them against the tool's schema, so an invented id is rejected.
``raw`` is the loop cassette form ``{"tool_calls": [{"tool_name", **arguments}], "text": reasoning}``, so a live run
wrapped in ``RecordingProvider`` becomes a by-hash cassette (``scripts/agent/run_loop_fake.py --record``).
Failures are typed: no binary / non-zero exit / ``is_error`` -> ``SERVICE_UNAVAILABLE``, timeout -> ``TIMEOUT``; a
reply without a parseable tool call comes back as text with no tool call (the loop counts it as a failed turn).
Usage per call (:func:`usage_from_cli`): tokens with the cache breakdown and the CLI's own ``total_cost_usd`` in
``LLMResponse.usage.cost_usd``; the loop keeps it per turn (``LoopResult.turn_usage``, in ``loop.json``).
Model per call (:func:`models_from_cli`): the model the CLI actually ran, read from its ``modelUsage`` (the largest
reported cost first), goes to ``LLMResponse.model`` and so to ``TurnUsage.model`` in ``loop.json``; every model of the
call is in ``calls[i]["models"]``. ``provider.model`` stays the *configured* ``--model`` (None = the CLI default), and
it is never reported as the model that answered: a reply without ``modelUsage`` gives ``LLMResponse.model`` = the
configured model, or "" when none was configured.
Settings: ``configs/agent/loop.yaml`` ``claude_cli``.

Example (a stub runner stands in for the ``claude`` binary):
    >>> import json
    >>> from types import SimpleNamespace as NS
    >>> out = {"is_error": False, "result": "", "structured_output": {"tool": "perceive", "arguments": {},
    ...        "reasoning": "look first"}, "usage": {"input_tokens": 5, "output_tokens": 7},
    ...        "modelUsage": {"claude-x": {}}, "total_cost_usd": 0.001}
    >>> p = ClaudeCliProvider(runner=lambda cmd, **kw: NS(returncode=0, stdout=json.dumps(out), stderr=""))
    >>> r = p.complete([{"role": "system", "content": "s"}, {"role": "user", "content": "sort"}],
    ...                [{"name": "perceive", "description": "look", "parameters": {"type": "object"}}])
    >>> (r.tool_calls[0].name, r.text, r.usage.output_tokens, r.usage.cost_usd, r.model)
    ('perceive', 'look first', 7, 0.001, 'claude-x')
    >>> r.raw
    {'tool_calls': [{'tool_name': 'perceive'}], 'text': 'look first'}
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable
from typing import Any

from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall, Usage
from agentic_humanoids.common.errors import AHError, service_unavailable, timeout_error

__all__ = ["ClaudeCliProvider", "render_transcript", "first_json_object", "reply_schema", "INSPECT_SCHEMA", "usage_from_cli",
           "models_from_cli"]

#: structured answer of :meth:`ClaudeCliProvider.ask_image` (P1 ``inspect``)
INSPECT_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "no", "unsure"]},
                                                   "reason": {"type": "string"}}, "required": ["answer", "reason"]}

TOOL_PROTOCOL = """
Reply protocol: you cannot call tools natively here. Reply with ONE JSON object
{"tool": "<tool name>", "arguments": {<arguments matching that tool's schema>}, "reasoning": "<one sentence>"}.
Available tools (name: description; arguments JSON schema):
"""


def first_json_object(text: str) -> dict[str, Any]:
    """The outermost ``{...}`` in ``text`` parsed as JSON (``ValueError`` if there is none).

    Example:
        >>> first_json_object('ok: {"tool": "done", "arguments": {"summary": "x"}} bye')["tool"]
        'done'
    """
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        raise ValueError(f"no JSON object in the reply: {text[:200]!r}")
    return json.loads(text[a : b + 1])


def reply_schema(tools: list[dict[str, Any]]) -> dict[str, Any]:
    """JSON schema of one reply: tool name (enum), its arguments, a short reasoning.

    Example:
        >>> reply_schema([{"name": "done"}])["properties"]["tool"]
        {'type': 'string', 'enum': ['done']}
    """
    return {"type": "object", "properties": {
        "tool": {"type": "string", "enum": [t["name"] for t in tools]},
        "arguments": {"type": "object"}, "reasoning": {"type": "string"}},
        "required": ["tool", "arguments"]}  # fmt: skip


def usage_from_cli(meta: dict[str, Any]) -> Usage:
    """:class:`Usage` of one ``claude -p --output-format json`` reply: ``usage`` (input = uncached + cache reads + cache
    writes, with the breakdown kept) and the CLI's own ``total_cost_usd`` (the cost of that one headless session; None
    when the CLI printed none: the cost is never estimated here).

    Example:
        >>> u = usage_from_cli({"usage": {"input_tokens": 3, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 200,
        ...                     "output_tokens": 40}, "total_cost_usd": 0.0123})
        >>> u.model_dump()
        {'input_tokens': 1203, 'output_tokens': 40, 'cache_read_input_tokens': 1000, 'cache_creation_input_tokens': 200, 'cost_usd': 0.0123}
        >>> usage_from_cli({}).cost_usd is None
        True
    """
    u = meta.get("usage") or {}
    cr, cc = int(u.get("cache_read_input_tokens") or 0), int(u.get("cache_creation_input_tokens") or 0)
    cost = meta.get("total_cost_usd")
    return Usage(input_tokens=int(u.get("input_tokens") or 0) + cr + cc, output_tokens=int(u.get("output_tokens") or 0),
                 cache_read_input_tokens=cr, cache_creation_input_tokens=cc,
                 cost_usd=None if cost is None else float(cost))  # fmt: skip


def models_from_cli(meta: dict[str, Any]) -> list[str]:
    """Models one ``claude -p --output-format json`` reply ran, from its ``modelUsage`` (model -> ``costUSD``,
    ``outputTokens``, ...): the largest reported cost first (then most output tokens, then name), so ``[0]`` is the
    model that answered when the CLI also called a helper model. ``[]`` when the CLI printed no ``modelUsage``.

    Example (``modelUsage`` as Claude Code 2.1 prints it, abridged):
        >>> models_from_cli({"modelUsage": {"claude-haiku-5-5": {"outputTokens": 330, "costUSD": 0.00057}}})
        ['claude-haiku-5-5']
        >>> models_from_cli({"modelUsage": {"helper": {"outputTokens": 9, "costUSD": 0.0001},
        ...                                 "main": {"outputTokens": 300, "costUSD": 0.02}}})
        ['main', 'helper']
        >>> models_from_cli({})
        []
    """
    mu = meta.get("modelUsage")
    if not isinstance(mu, dict):
        return []

    def key(m: str) -> tuple[float, float, str]:
        v = mu[m] if isinstance(mu[m], dict) else {}
        return (-float(v.get("costUSD") or 0.0), -float(v.get("outputTokens") or 0), m)

    return sorted((str(m) for m in mu), key=key)


def render_transcript(messages: list[dict[str, Any]]) -> str:
    """Neutral loop messages (without the system message) as one plain-text prompt.

    Example:
        >>> print(render_transcript([{"role": "user", "content": "sort"},
        ...     {"role": "assistant", "content": None, "tool_calls": [{"id": "c1_0", "name": "perceive", "arguments": {}}]},
        ...     {"role": "tool", "tool_call_id": "c1_0", "name": "perceive", "content": '{"ok": true}'}]))
        [user]
        sort
        [assistant tool call c1_0] perceive {}
        [tool result c1_0 perceive] {"ok": true}
        <BLANKLINE>
        Reply with your next tool call as one JSON object.
    """
    out = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "user":
            out.append(f"[user]\n{m['content']}")
        elif m["role"] == "assistant":
            if m.get("content"):
                out.append(f"[assistant] {m['content']}")
            for c in m.get("tool_calls", []):
                out.append(f"[assistant tool call {c['id']}] {c['name']} {json.dumps(c['arguments'], sort_keys=True)}")
        elif m["role"] == "tool":
            out.append(f"[tool result {m['tool_call_id']} {m['name']}] {m['content']}")
    return "\n".join(out) + "\n\nReply with your next tool call as one JSON object."


class ClaudeCliProvider:
    """``LLMClient`` over ``claude -p`` (see module doc). ``calls`` logs model, cost, duration and tokens per call.

    Args:
        command: CLI command (``claude``; ``~/.local/bin/claude`` is tried when it is not on PATH).
        model: ``--model`` (None = the CLI default). timeout_s: per-call timeout.
        use_json_schema: pass ``--json-schema`` (needs a Claude Code CLI that supports it).
        max_budget_usd: ``--max-budget-usd`` per call (None = not passed).
        runner: ``subprocess.run``-like callable (tests).

    Example:
        >>> ClaudeCliProvider().name, ClaudeCliProvider().use_json_schema
        ('claude_cli', True)
    """

    name = "claude_cli"

    def __init__(self, command: str = "claude", model: str | None = None, timeout_s: float = 180.0,
                 use_json_schema: bool = True, max_budget_usd: float | None = None,
                 runner: Callable[..., Any] = subprocess.run) -> None:  # fmt: skip
        self.command, self.model, self.timeout_s = command, model, timeout_s
        self.use_json_schema, self.max_budget_usd, self.runner = use_json_schema, max_budget_usd, runner
        self.calls: list[dict[str, Any]] = []

    def _argv(self, prompt: str, system: str, schema: dict[str, Any]) -> list[str]:
        exe, *rest = shlex.split(self.command)
        local = os.path.expanduser("~/.local/bin/" + exe)
        exe = shutil.which(exe) or (local if os.path.isfile(local) else exe)
        cmd = [exe, *rest, "-p", prompt, "--output-format", "json", "--tools", "", "--strict-mcp-config",
               "--setting-sources", "", "--no-session-persistence", "--system-prompt", system]  # fmt: skip
        if self.use_json_schema:
            cmd += ["--json-schema", json.dumps(schema)]
        if self.model:
            cmd += ["--model", self.model]
        if self.max_budget_usd is not None:
            cmd += ["--max-budget-usd", str(self.max_budget_usd)]
        return cmd

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], images: list[bytes] | None = None,
                 temperature: float = 0.0, seed: int | None = None, *, model: str | None = None,
                 metadata: dict[str, Any] | None = None) -> LLMResponse:  # fmt: skip
        """One ``claude -p`` call -> at most one tool call (``model``/``temperature`` are ignored: the CLI owns them).

        Example: see the module docstring.
        """
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system") + TOOL_PROTOCOL + "\n".join(
            f"- {t['name']}: {t['description']} {json.dumps(t['parameters'], sort_keys=True)}" for t in tools)
        cmd = self._argv(render_transcript(messages), system, reply_schema(tools))
        t0 = time.time()
        try:
            out = self.runner(cmd, capture_output=True, text=True, timeout=self.timeout_s, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as e:
            raise AHError(timeout_error(f"claude -p timed out after {self.timeout_s} s", stage="agent.llm")) from e
        except OSError as e:
            raise AHError(service_unavailable(f"cannot run {self.command!r}: {e}", stage="agent.llm")) from e
        latency = time.time() - t0
        if out.returncode != 0:
            raise AHError(service_unavailable(f"claude exited {out.returncode}: {(out.stderr or out.stdout)[-300:]}",
                                              stage="agent.llm"))  # fmt: skip
        try:
            meta = json.loads(out.stdout)
        except json.JSONDecodeError as e:
            raise AHError(service_unavailable(f"claude printed no JSON: {out.stdout[:200]!r}", stage="agent.llm")) from e
        if meta.get("is_error"):
            raise AHError(service_unavailable(f"claude error: {str(meta.get('result'))[:300]}", stage="agent.llm"))
        usage = usage_from_cli(meta)
        models = models_from_cli(meta)
        used_model = models[0] if models else (self.model or "")  # never the provider name: "" = not reported
        try:
            reply = meta.get("structured_output") or first_json_object(str(meta.get("result", "")))
            name, args = str(reply["tool"]), dict(reply.get("arguments") or {})
            text = str(reply.get("reasoning") or "") or None
            calls = [ToolCall(name=name, arguments=args)]
            raw: Any = {"tool_calls": [{"tool_name": name, **args}], "text": text}
        except (ValueError, KeyError, TypeError) as e:
            text, calls = f"[unparseable reply: {type(e).__name__}] {str(meta.get('result', ''))[:300]}", []
            raw = text
        self.calls.append({"provider": self.name, "model": used_model, "models": models, "latency_s": round(latency, 2),
                           "cost_usd": usage.cost_usd, "input_tokens": usage.input_tokens,
                           "output_tokens": usage.output_tokens, "tool_calls": [c.model_dump() for c in calls],
                           "text": text, **(metadata or {})})  # fmt: skip
        return LLMResponse(tool_calls=calls, text=text, usage=usage, latency_s=latency, model=used_model, raw=raw)

    def ask_image(self, png: bytes, question: str, system: str | None = None, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        """P1 ``inspect``: one ``claude -p`` call with the PNG as a base64 image content block (``--input-format
        stream-json``) and a yes / no / unsure answer (``INSPECT_SCHEMA``). Returns ``{"answer", "reason", "model",
        "cost_usd", "latency_s"}``; failures are typed like :meth:`complete`. With ``schema`` (any JSON schema; the live
        UI's perception questions, ``real.ask``) the reply follows it and is returned as is, plus ``model``,
        ``cost_usd`` and ``latency_s``.

        Example (a stub runner stands in for the ``claude`` binary):
            >>> import json
            >>> from types import SimpleNamespace as NS
            >>> line = {"type": "result", "is_error": False, "structured_output": {"answer": "yes", "reason": "red cube in bucket"},
            ...         "modelUsage": {"claude-x": {}}, "total_cost_usd": 0.001}
            >>> p = ClaudeCliProvider(runner=lambda cmd, **kw: NS(returncode=0, stdout=json.dumps(line), stderr=""))
            >>> r = p.ask_image(b"\\x89PNG", "is it inside?"); r["answer"], r["model"]
            ('yes', 'claude-x')
            >>> line["structured_output"] = {"intent": "question", "phrases": ["cup"]}
            >>> p.ask_image(b"\\x89PNG", "a cup?", schema={"type": "object"})["phrases"]
            ['cup']
        """
        import base64

        exe, *rest = shlex.split(self.command)
        local = os.path.expanduser("~/.local/bin/" + exe)
        exe = shutil.which(exe) or (local if os.path.isfile(local) else exe)
        sysmsg = system or ("You inspect one image from a humanoid robot's head camera. Answer the question about what is "
                            "visible with yes, no or unsure and one short reason. Never give coordinates.")
        cmd = [exe, *rest, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--tools", "",
               "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence", "--system-prompt", sysmsg,
               "--json-schema", json.dumps(schema or INSPECT_SCHEMA)]  # fmt: skip
        if self.model:
            cmd += ["--model", self.model]
        msg = {"type": "user", "message": {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png).decode()}},
            {"type": "text", "text": question}]}}  # fmt: skip
        t0 = time.time()
        try:
            out = self.runner(cmd, input=json.dumps(msg) + "\n", capture_output=True, text=True, timeout=self.timeout_s)
        except subprocess.TimeoutExpired as e:
            raise AHError(timeout_error(f"claude -p (image) timed out after {self.timeout_s} s", stage="agent.llm")) from e
        except OSError as e:
            raise AHError(service_unavailable(f"cannot run {self.command!r}: {e}", stage="agent.llm")) from e
        if out.returncode != 0:
            raise AHError(service_unavailable(f"claude exited {out.returncode}: {(out.stderr or out.stdout)[-300:]}", stage="agent.llm"))
        res = None
        for ln in (out.stdout or "").splitlines():
            try:
                d = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if d.get("type") == "result":
                res = d
        if res is None or res.get("is_error"):
            raise AHError(service_unavailable(f"claude image call failed: {str((res or {}).get('result', out.stdout))[:300]}",
                                              stage="agent.llm"))  # fmt: skip
        try:
            ans = res.get("structured_output") or first_json_object(str(res.get("result", "")))
        except ValueError:
            ans = {"answer": "unsure", "reason": str(res.get("result", ""))[:300]}
        model = next(iter(res.get("modelUsage") or {}), None) or self.model or "claude_cli"
        self.calls.append({"provider": self.name, "model": model, "kind": "inspect", "latency_s": round(time.time() - t0, 2),
                           "cost_usd": res.get("total_cost_usd"), "question": question[:200], "answer": ans})  # fmt: skip
        if schema is not None:
            return dict(ans) | {"model": model, "cost_usd": res.get("total_cost_usd"), "latency_s": round(time.time() - t0, 2)}
        return {"answer": str(ans.get("answer", "unsure")), "reason": str(ans.get("reason", "")), "model": model,
                "cost_usd": res.get("total_cost_usd"), "latency_s": round(time.time() - t0, 2)}
