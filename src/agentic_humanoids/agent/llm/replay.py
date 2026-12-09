"""Replay provider (issue 073): serves pre-built agent outputs, no live LLM, no API key, no network.

Two lookup layers (R4 section 5.7):

* ``by_case`` (default): the golden-case store returns the stored ``replay_response`` for the call's ``case_id``
  (or ``(scene_id, instruction, registry_profile, ambiguity_policy)``) and conversation turn. Prompt wording and
  registry growth do not affect it.
* ``by_hash``: a JSONL cassette keyed by ``sha256`` of the canonical request (messages, tools, image hashes,
  temperature, model). Used by the provider-contract test; a miss raises :class:`ReplayMiss` (``INTERNAL``).

Example:
    >>> import tempfile, os
    >>> from agentic_humanoids.agent.llm.replay import ReplayProvider, write_cassette
    >>> d = tempfile.mkdtemp(); p = os.path.join(d, "c.jsonl")
    >>> msgs, tools = [{"role": "user", "content": "x"}], []
    >>> from agentic_humanoids.agent.llm.base import request_key
    >>> write_cassette(p, [(request_key(msgs, tools, [], 0.0, "m"), {"tool_name": "ask_clarification", "question": "?"})])
    >>> rp = ReplayProvider(cassette=p, mode="by_hash")
    >>> rp.complete(msgs, tools, model="m").tool_calls[0].name
    'ask_clarification'
    >>> rp.complete([{"role": "user", "content": "y"}], tools, model="m")
    Traceback (most recent call last):
    ...
    agentic_humanoids.agent.llm.base.ReplayMiss: INTERNAL: no cassette entry for request key ...
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Protocol

from agentic_humanoids.agent.llm.base import LLMResponse, ReplayMiss, request_key, response_from_raw

__all__ = ["ReplayProvider", "CaseStore", "write_cassette", "read_cassette", "RecordingProvider"]


class CaseStore(Protocol):
    """Anything that can serve a stored response for a call (the golden set implements it)."""

    def lookup_response(self, metadata: dict[str, Any]) -> Any:
        """Return the stored raw response for ``metadata`` or raise :class:`ReplayMiss`."""
        ...


def write_cassette(path: str | Path, records: list[tuple[str, Any]]) -> None:
    """Write ``(key, response)`` records as JSONL (sorted keys, one record per line).

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "c.jsonl"); write_cassette(p, [("k", {"tool_name": "t"})])
        >>> read_cassette(p)["k"]
        {'tool_name': 't'}
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for k, r in records:
            f.write(json.dumps({"key": k, "response": r}, sort_keys=True) + "\n")


def read_cassette(path: str | Path) -> dict[str, Any]:
    """Read a JSONL cassette into ``{key: response}``.

    Example:
        >>> read_cassette("/nonexistent.jsonl")
        {}
    """
    p = Path(path)
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["key"]] = rec["response"]
    return out


class ReplayProvider:
    """Deterministic provider returning pre-built outputs.

    Example:
        >>> from agentic_humanoids.agent.fixtures import GoldenSet
        >>> gs = GoldenSet.load()
        >>> rp = ReplayProvider(store=gs)
        >>> r = rp.complete([], [], metadata={"case_id": "direct_001"})
        >>> r.tool_calls[0].name
        'plan_sequence'
    """

    name = "replay"

    def __init__(
        self,
        store: CaseStore | None = None,
        cassette: str | Path | None = None,
        mode: str = "by_case",
        model: str = "replay-v1",
        record: bool = False,
    ):
        if mode not in ("by_case", "by_hash"):
            raise ValueError("mode must be 'by_case' or 'by_hash'")
        self.store, self.mode, self.model = store, mode, model
        self.cassette = read_cassette(cassette) if cassette else {}
        self.calls: list[dict[str, Any]] = []
        self.record = record
        self.recorded: list[
            tuple[str, Any]
        ] = []  # (request_key, raw response) when record=True (cassette authoring)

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
        """Serve the pre-built response (see module docstring for the two modes).

        Example:
            >>> ReplayProvider(mode="by_hash").complete([], [])
            Traceback (most recent call last):
            ...
            agentic_humanoids.agent.llm.base.ReplayMiss: INTERNAL: no cassette entry for request key ...
        """
        t0 = time.perf_counter()
        model = model or self.model
        md = dict(metadata or {})
        key = request_key(
            messages,
            tools,
            [hashlib.sha256(i).hexdigest() for i in images or []],
            temperature,
            model,
        )
        self.calls.append({"key": key, **md})
        if self.mode == "by_hash":
            if key not in self.cassette:
                raise ReplayMiss(f"no cassette entry for request key {key[:12]}...", {"key": key})
            raw = self.cassette[key]
        else:
            if self.store is None:
                raise ReplayMiss("by_case replay needs a case store", {})
            raw = self.store.lookup_response(md)
        if self.record:
            self.recorded.append((key, raw))
        resp = response_from_raw(raw, model)
        resp.cassette_hit = True
        resp.latency_s = time.perf_counter() - t0
        return resp


class RecordingProvider:
    """Wrap a provider and record ``(request_key, raw response)`` of every call (used to author cassettes). A reply in
    the loop cassette form (``{"tool_calls", "text"}``) also records ``"model"`` when the provider reported a model of
    its own (not just the request's placeholder), so a replay can say which model decided.

    Example:
        >>> from agentic_humanoids.agent.llm.mock import MockProvider
        >>> rec = RecordingProvider(MockProvider({}))
        >>> _ = rec.complete([{"role": "user", "content": "hi"}], [])
        >>> len(rec.records)
        1
    """

    def __init__(self, inner: Any):
        self.inner, self.records = inner, []
        self.name = f"recording({getattr(inner, 'name', '?')})"

    def complete(
        self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None
    ):
        """Delegate and record (the stored response is the inner provider's raw payload)."""
        resp = self.inner.complete(
            messages, tools, images, temperature, seed, model=model, metadata=metadata
        )
        m = model or getattr(self.inner, "model", "replay-v1")
        key = request_key(
            messages, tools, [hashlib.sha256(i).hexdigest() for i in images or []], temperature, m
        )
        raw = resp.raw
        if isinstance(raw, dict) and "tool_calls" in raw and resp.model and resp.model != m:
            raw = {**raw, "model": resp.model}
        self.records.append((key, raw))
        return resp
