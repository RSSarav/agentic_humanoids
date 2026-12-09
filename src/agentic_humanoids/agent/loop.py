"""Closed agent tool loop (ticket M0f): the model calls one tool, sees its result, calls the next one.

``AgentLoop(provider).run(instruction, env) -> LoopResult``. Each turn the loop

1. checks the budget (``max_tool_calls``, ``max_consecutive_failures``, ``wall_s`` from ``configs/agent/loop.yaml``);
2. derives the tools from the registry and the latest scene (:func:`~agentic_humanoids.agent.tools.derive_tools`);
3. asks the provider for the next reply (``LLMClient.complete``);
4. validates each tool call against its JSON schema (an id that is not in the enum is *rejected*, never corrected);
5. dispatches it: ``perceive`` / ``get_state`` / a skill go to the :class:`ToolEnv`; ``done`` / ``report_infeasible``
   end the run;
6. appends the tool result to the transcript.

Messages are provider-neutral dicts: ``{"role": "system" | "user", "content"}``,
``{"role": "assistant", "content": text | None, "tool_calls": [{"id", "name", "arguments"}]}`` and
``{"role": "tool", "tool_call_id", "name", "content": <ToolResult JSON>}``. They contain no timestamps, so a recorded
run replays bit-for-bit through a by-hash cassette (``ReplayProvider(cassette=..., mode="by_hash")``).

Example:
    >>> from agentic_humanoids.agent.fake_sort import FakeSortExecutor
    >>> from agentic_humanoids.agent.llm.mock_loop import SortPolicyProvider
    >>> env = FakeSortExecutor()
    >>> res = AgentLoop(SortPolicyProvider()).run("sort the cubes into the buckets by colour", env)
    >>> (res.status, res.n_tool_calls, env.verdict()["n_sorted"])
    ('done', 7, 3)
    >>> [s.name for s in res.steps][:3]
    ['pick_side_table', 'place', 'pick_side_table']
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field

from agentic_humanoids.agent.llm.base import LLMClient, Usage
from agentic_humanoids.agent.loop_config import LoopBudget, LoopConfig, load_loop_config
from agentic_humanoids.agent.semantics import AgentRegistry, load_agent_registry
from agentic_humanoids.common.errors import AHError, ErrorCode, ErrorInfo
from agentic_humanoids.schemas import SceneGraph
from agentic_humanoids.schemas.base import AHModel

__all__ = ["ToolResult", "ToolEnv", "LoopStep", "LoopResult", "AgentLoop", "scene_view"]

Observer = Callable[[str, dict[str, Any]], None]


class ToolResult(AHModel):
    """What one tool call returns to the model.

    Example:
        >>> ToolResult(ok=False, error_code="TRACKING_FAULT", message="missed").model_dump()["ok"]
        False
    """

    ok: bool
    error_code: str | None = None
    message: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class ToolEnv(Protocol):
    """The world behind the tools (``FakeSortExecutor`` on CPU; the orchestrator's executors later, M4/M6).

    Example:
        >>> from agentic_humanoids.agent.fake_sort import FakeSortExecutor
        >>> isinstance(FakeSortExecutor(), ToolEnv)
        True
    """

    def perceive(self) -> SceneGraph:
        """Current scene graph (perception backend chosen by configuration, never by the agent)."""
        ...

    def get_state(self) -> dict[str, Any]:
        """JSON-able robot/task state (what is held, what was placed where)."""
        ...

    def run_skill(self, skill_id: str, object_id: str | None, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Run one catalogue skill on the given object id, exactly as the model named it. An object-less skill with
        semantic arguments (``rotate_wrist``) is called as ``run_skill(skill_id, None, arguments)``."""
        ...


class LoopStep(AHModel):
    """One executed (or rejected) tool call.

    Example:
        >>> LoopStep(turn=1, call_id="c1_0", name="perceive", result=ToolResult(ok=True)).arguments
        {}
    """

    turn: int
    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: ToolResult


class LoopResult(AHModel):
    """Outcome of :meth:`AgentLoop.run`.

    ``status``: ``done`` (model called done), ``infeasible`` (report_infeasible), ``budget_exhausted``
    (``stop_reason`` names the limit), ``provider_error`` (``error`` holds the typed provider failure).

    Example:
        >>> LoopResult(status="done", stop_reason="done").n_tool_calls
        0
    """

    status: Literal["done", "infeasible", "budget_exhausted", "provider_error"]
    stop_reason: str
    summary: str | None = None
    steps: list[LoopStep] = Field(default_factory=list)
    turns: int = 0
    n_tool_calls: int = 0
    n_failures: int = 0
    usage: Usage = Field(default_factory=Usage)
    wall_s: float = 0.0
    error: ErrorInfo | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)


def scene_view(scene: SceneGraph) -> dict[str, Any]:
    """Compact JSON the model sees for a scene graph (id, class, colour, centroid, extents, reachable).

    Example:
        >>> from agentic_humanoids.agent.fake_sort import FakeSortExecutor
        >>> scene_view(FakeSortExecutor().perceive())["objects"][0]
        {'object_id': 'cube_red', 'class': 'cube', 'color': 'red', 'centroid': [0.45, 0.23, 0.8], 'extents': [0.06, 0.06, 0.06], 'reachable': True}
    """
    return {"frame": scene.frame, "objects": [
        {"object_id": o.object_id, "class": o.class_name, "color": o.color_name, "centroid": list(o.centroid),
         "extents": list(o.extents), "reachable": o.reachable} for o in scene.objects]}  # fmt: skip


def _err(code: ErrorCode, message: str) -> ToolResult:
    return ToolResult(ok=False, error_code=code.value, message=message)


class AgentLoop:
    """Closed tool loop over an :class:`~agentic_humanoids.agent.llm.base.LLMClient` and a :class:`ToolEnv`.

    Args:
        provider: any ``LLMClient`` (``SortPolicyProvider`` mock, ``ReplayProvider`` by-hash cassette,
            ``ClaudeCliProvider``, ``ClaudeProvider`` once M6 maps tool messages).
        registry: agent registry the skill tools are derived from (default: ``all_skills`` profile; the loop's
            ``tools.skills`` list picks which skills are exposed).
        cfg: :class:`LoopConfig` (default ``configs/agent/loop.yaml``).
        clock: monotonic clock in seconds (tests inject a fake one for the ``wall_s`` limit).
        observer: optional ``observer(kind, payload)`` hook (``agent_text``, ``tool_call_start``,
            ``tool_call_result``); M7 replaces it with an ``EventSink``.

    Example:
        >>> AgentLoop(provider=None).cfg.budget.max_tool_calls
        30
    """

    def __init__(self, provider: LLMClient | None, registry: AgentRegistry | None = None,
                 cfg: LoopConfig | None = None, *, clock: Callable[[], float] = time.monotonic,
                 observer: Observer | None = None) -> None:  # fmt: skip
        self.provider = provider
        self.registry = registry or load_agent_registry("all_skills")
        self.cfg = cfg or load_loop_config()
        self.clock = clock
        self.observer = observer

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self.observer is not None:
            self.observer(kind, payload)

    def run(self, instruction: str, env: ToolEnv, budget: LoopBudget | None = None) -> LoopResult:
        """Run the loop until ``done`` / ``report_infeasible`` / a budget limit / a provider error. Never raises
        for model or environment failures (they become tool results or ``LoopResult.error``).

        Example: see the module docstring.
        """
        from agentic_humanoids.agent.tools import derive_tools

        b = budget or self.cfg.budget
        t0 = self.clock()
        scene = env.perceive()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.cfg.system_prompt()},
            {"role": "user", "content": f"<instruction>\n{instruction}\n</instruction>\n<scene_graph>\n"
                                        f"{json.dumps(scene_view(scene), sort_keys=True)}\n</scene_graph>"},
        ]  # fmt: skip
        steps: list[LoopStep] = []
        usage = Usage()
        n_calls = n_fail = consecutive = turn = 0

        def finish(status: str, reason: str, summary: str | None = None, error: ErrorInfo | None = None) -> LoopResult:
            return LoopResult(status=status, stop_reason=reason, summary=summary, steps=steps, turns=turn,
                              n_tool_calls=n_calls, n_failures=n_fail, usage=usage,
                              wall_s=round(self.clock() - t0, 3), error=error, messages=messages)  # fmt: skip

        while True:
            if n_calls >= b.max_tool_calls:
                return finish("budget_exhausted", "max_tool_calls")
            if consecutive >= b.max_consecutive_failures:
                return finish("budget_exhausted", "max_consecutive_failures")
            if self.clock() - t0 >= b.wall_s:
                return finish("budget_exhausted", "wall_s")
            turn += 1
            specs = {t.name: t for t in derive_tools(self.registry, scene, self.cfg.tools)}
            try:
                resp = self.provider.complete(
                    messages, [t.to_neutral() for t in specs.values()], None, self.cfg.temperature,
                    model=self.cfg.request_model, metadata={"turn": turn},
                )  # fmt: skip
            except AHError as e:
                return finish("provider_error", "provider_error", error=e.info)
            usage = Usage(input_tokens=usage.input_tokens + resp.usage.input_tokens,
                          output_tokens=usage.output_tokens + resp.usage.output_tokens)  # fmt: skip
            calls = [{"id": f"c{turn}_{i}", "name": c.name, "arguments": dict(c.arguments)}
                     for i, c in enumerate(resp.tool_calls)]  # fmt: skip
            messages.append({"role": "assistant", "content": resp.text, "tool_calls": calls})
            if resp.text:
                self._emit("agent_text", {"turn": turn, "text": resp.text})
            if not calls:
                n_fail, consecutive = n_fail + 1, consecutive + 1
                messages.append({"role": "user", "content": "Your reply had no tool call. Reply with exactly one "
                                 "tool call from the tool list."})  # fmt: skip
                continue
            for i, call in enumerate(calls):
                if n_calls >= b.max_tool_calls:
                    res = _err(ErrorCode.AGENT_INVALID_OUTPUT, "not executed: tool-call budget exhausted")
                elif i >= self.cfg.calls_per_turn:
                    res = _err(ErrorCode.AGENT_INVALID_OUTPUT,
                               f"not executed: at most {self.cfg.calls_per_turn} tool call(s) per turn")
                else:
                    self._emit("tool_call_start", {"turn": turn, **call})
                    res, scene = self._dispatch(call, specs, env, scene)
                n_calls += 1
                n_fail, consecutive = (n_fail, 0) if res.ok else (n_fail + 1, consecutive + 1)
                steps.append(LoopStep(turn=turn, call_id=call["id"], name=call["name"],
                                      arguments=call["arguments"], result=res))  # fmt: skip
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"],
                                 "content": json.dumps(res.model_dump(mode="json"), sort_keys=True)})  # fmt: skip
                self._emit("tool_call_result", {"turn": turn, "call_id": call["id"], **res.model_dump(mode="json")})
                if res.ok and i < self.cfg.calls_per_turn and call["name"] == "done":
                    return finish("done", "done", summary=call["arguments"].get("summary"))
                if res.ok and i < self.cfg.calls_per_turn and call["name"] == "report_infeasible":
                    return finish("infeasible", "report_infeasible", summary=call["arguments"].get("reason"))

    def _dispatch(self, call: dict[str, Any], specs: dict[str, Any], env: ToolEnv,
                  scene: SceneGraph) -> tuple[ToolResult, SceneGraph]:  # fmt: skip
        """Validate one call against its tool schema and run it (returns the result and the possibly new scene)."""
        import jsonschema

        name, args = call["name"], call["arguments"]
        spec = specs.get(name)
        if spec is None:
            return _err(ErrorCode.UNKNOWN_SKILL, f"unknown tool {name!r}; available: {', '.join(specs)}"), scene
        errors = sorted(jsonschema.Draft202012Validator(spec.parameters).iter_errors(args), key=str)
        if errors:
            return _err(ErrorCode.AGENT_INVALID_OUTPUT, f"invalid arguments for {name}: {errors[0].message}"), scene
        try:
            if name == "perceive":
                scene = env.perceive()
                return ToolResult(ok=True, message="scene perceived", data={"scene_graph": scene_view(scene)}), scene
            if name == "get_state":
                return ToolResult(ok=True, message="state", data=env.get_state()), scene
            if name in ("done", "report_infeasible"):
                return ToolResult(ok=True, message=name), scene
            if "object_id" in spec.parameters.get("properties", {}):
                return env.run_skill(name, args["object_id"]), scene
            return env.run_skill(name, None, dict(args)), scene  # object-less skill: semantic arguments (rotate_wrist)
        except AHError as e:
            return ToolResult(ok=False, error_code=e.info.code.value, message=e.info.message), scene
        except Exception as e:  # noqa: BLE001 - an environment bug must not crash the loop; it is reported
            return _err(ErrorCode.INTERNAL, f"{type(e).__name__}: {e}"[:300]), scene
