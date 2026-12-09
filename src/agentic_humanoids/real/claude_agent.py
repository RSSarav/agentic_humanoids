"""LLM agent for the real G1 through Claude Code (headless ``claude -p``, the machine's existing Claude Code login).

:class:`ClaudeCodeProvider` is an ``LLMClient`` for ``agent.AgentDriver``: it sends the driver's prompt (instruction +
scene graph) to ``claude -p --output-format json`` with every built-in tool, MCP server and setting source switched
off and a short system prompt asking for exactly one JSON tool call; the reply goes through
``agent.llm.base.response_from_raw`` and the driver validates it as for any provider. Any failure (no ``claude``,
timeout, no JSON, unknown tool) falls back to the keyword ``MockProvider`` and says so in :attr:`last_info`.

Example:
    >>> p = ClaudeCodeProvider(command="false-no-such-claude", fallback=None)
    >>> extract_json('Sure: {"tool_name": "report_infeasible", "reason": "x"} done')["tool_name"]
    'report_infeasible'
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import time
from typing import Any

__all__ = ["ClaudeCodeProvider", "extract_json", "SYSTEM_PROMPT"]

SYSTEM_PROMPT = """You are the task agent of a Unitree G1 humanoid standing in a gantry in front of a table.
You get an instruction and the perceived scene graph (objects with object_id, class, colour, centroid in metres:
x forward, y left, z up; distance; reachable). The robot can only do the enabled skills listed below. If walk_to is
enabled and the object's reachable is false, put a walk_to step on that object before the skill (it walks until the
object is in reach); never walk when reachable is true or null.
Reply with ONLY one JSON object, no prose around it, in one of these forms:
{"tool_name": "plan_sequence", "steps": [{"step_id": "s1", "skill_id": "<enabled skill>", "object_id": "<id from the
 scene graph>", "slow_down_factor": 1.0, "depends_on": []}], "assumptions": [], "reasoning": "<one sentence>"}
{"tool_name": "report_infeasible", "reason": "<why>", "reason_code": "no_matching_skill" | "no_matching_object",
 "reasoning": "<one sentence>"}
{"tool_name": "ask_clarification", "question": "<question>", "reason": "multiple_matches",
 "candidate_object_ids": ["<id>", ...], "reasoning": "<one sentence>"}
Pick the object the instruction means even if its wording differs from the class name (e.g. "object", "thing",
"level"); colours are approximate (red-orange and orange both match a red object). Never invent object ids."""


def extract_json(text: str) -> dict[str, Any]:
    """The first ``{...}`` JSON object in ``text`` (raises ``ValueError`` if none parses).

    Example:
        >>> extract_json('```json\\n{"a": 1}\\n```')
        {'a': 1}
    """
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        raise ValueError(f"no JSON object in the reply: {text[:200]!r}")
    return json.loads(text[a : b + 1])


class ClaudeCodeProvider:
    """``claude -p`` as the agent's LLM, keyword ``MockProvider`` as the fallback (see module doc).

    ``last_info`` after each call: ``provider`` ("claude_code" or "mock (fallback)"), ``reasoning``, ``fallback_reason``,
    ``duration_s``, ``cost_usd``, ``model``.

    Example (no ``claude`` binary: falls back)::

        p = ClaudeCodeProvider(command="no-such-claude", fallback=MockProvider.from_registry(reg))
        p.complete([{"role": "user", "content": "<instruction>touch the box</instruction>..."}], tools)
        p.last_info["provider"]          # 'mock (fallback)'
    """

    name = "claude_code"

    def __init__(self, command: str = "claude", model: str | None = None, timeout_s: float = 120.0,
                 enabled_skills: list[str] | None = None, fallback: Any = None) -> None:  # fmt: skip
        self.command, self.model, self.timeout_s = command, model, timeout_s
        self.enabled_skills = list(enabled_skills or [])
        self.fallback = fallback
        self.last_info: dict[str, Any] = {}

    def _ask(self, prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        sysp = SYSTEM_PROMPT + "\nEnabled skills: " + (", ".join(self.enabled_skills) or "none")
        exe, *rest = shlex.split(self.command)
        local = os.path.expanduser("~/.local/bin/" + exe)  # Claude Code's default install, often not on a non-login PATH
        exe = shutil.which(exe) or (local if os.path.isfile(local) else exe)
        cmd = [exe, *rest, "-p", prompt, "--output-format", "json", "--tools", "", "--strict-mcp-config",
               "--setting-sources", "", "--no-session-persistence", "--system-prompt", sysp]  # fmt: skip
        if self.model:
            cmd += ["--model", self.model]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s, stdin=subprocess.DEVNULL)
        if out.returncode != 0:
            raise RuntimeError(f"claude exited {out.returncode}: {(out.stderr or out.stdout)[-300:]}")
        meta = json.loads(out.stdout)
        if meta.get("is_error"):
            raise RuntimeError(f"claude error: {str(meta.get('result'))[:300]}")
        return extract_json(str(meta.get("result", ""))), meta

    def complete(self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None):
        """One agent decision (``LLMResponse`` with one tool call); see the class doc for the fallback.

        Example: see the class doc.
        """
        from agentic_humanoids.agent.llm.base import response_from_raw

        t0 = time.time()
        prompt = "\n\n".join(str(m.get("content", "")) for m in messages)
        try:
            raw, meta = self._ask(prompt)
            if raw.get("tool_name") not in ("plan_sequence", "report_infeasible", "ask_clarification"):
                raise ValueError(f"unknown tool {raw.get('tool_name')!r}")
            reasoning = str(raw.pop("reasoning", "") or "")
            for st in raw.get("steps") or []:
                st.setdefault("rationale", reasoning)
            self.last_info = {"provider": "claude_code", "reasoning": reasoning, "fallback_reason": None,
                              "duration_s": round(time.time() - t0, 2), "cost_usd": meta.get("total_cost_usd"),
                              "model": self.model or "claude default", "raw": raw}  # fmt: skip
            return response_from_raw(raw, self.model or "claude_code")
        except Exception as e:  # noqa: BLE001 - any failure: keyword fallback, recorded
            reason = f"{type(e).__name__}: {e}"[:300]
            self.last_info = {"provider": "mock (fallback)", "reasoning": None, "fallback_reason": reason,
                              "duration_s": round(time.time() - t0, 2), "cost_usd": None, "model": None}  # fmt: skip
            if self.fallback is None:
                raise
            return self.fallback.complete(messages, tools, images, temperature, seed, model=model, metadata=metadata)
