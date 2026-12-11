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

UI events (M7): with an :class:`~agentic_humanoids.common.events.EventEmitter` (``AgentLoop(events=...)``, ``run(...,
events=...)`` or the environment's own ``env.events``) the loop emits ``session_state`` and ``user_message`` at the
start, ``agent_prompt`` before every model request (what the loop sends: the messages added since the previous request
and, when it changed, the tool list; :func:`prompt_event_fields`), ``agent_text`` per turn, ``tool_call_start`` (``attempt`` counts calls with the same tool and arguments; ``retry_of`` names the previous one
when it failed) and
``tool_call_result`` per call (events the environment emits inside a call carry its ``call_id``), ``error`` for a
reply without a tool call or a provider failure, and ``session_state`` + ``task_complete`` (always last) at the end.
A ``tool_call_start``'s ``model`` is the model that wrote the reply (``LLMResponse.model``; a replayed cassette
reports the model it was recorded with), None when the provider only echoed the loop's ``request_model`` placeholder
(mocks, test doubles). A ``tool_call_result``'s ``why`` names the path (``tool_kind`` = ``executor_kind``, ``catalogue_ref``, ``handler``);
for a skill, the API-2 detail (executor path, profiles, files) is on the nested ``skill_result`` with the same
``call_id``. A perception result's ``backend`` comes from ``env.perception_info()`` (``unknown`` without one):

    >>> from agentic_humanoids.common.events import EventEmitter, MemorySink, check_invariants
    >>> em = EventEmitter(MemorySink(), "r1")
    >>> res = AgentLoop(SortPolicyProvider(), events=em).run("sort the cubes", FakeSortExecutor())
    >>> evs = em.sink.events; [e.kind for e in evs[:4]], evs[-1].kind, evs[-1].success, check_invariants(evs)
    (['session_state', 'user_message', 'perception_result', 'agent_prompt'], 'task_complete', True, [])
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
from agentic_humanoids.common.events import EventEmitter, emitter_of
from agentic_humanoids.schemas import SceneGraph
from agentic_humanoids.schemas.base import AHModel

__all__ = ["ToolResult", "ToolEnv", "LoopStep", "TurnUsage", "LoopResult", "AgentLoop", "scene_view", "tool_kind",
           "BUILTIN_TOOLS", "prompt_event_fields"]

Observer = Callable[[str, dict[str, Any]], None]

#: loop-level tools (not catalogue skills) -> ``tool_kind`` of their UI events
BUILTIN_TOOLS = {"perceive": "perception", "get_state": "state", "locate": "perception", "inspect": "perception",
                 "verify_placed": "perception",
                 "done": "terminal", "report_infeasible": "terminal"}


def tool_kind(name: str, known: bool = True) -> str:
    """UI ``tool_kind`` of a tool name: ``perception`` / ``state`` / ``terminal`` for the loop's own tools, ``skill``
    for a catalogue skill, ``unknown`` for a name that is not in the tool list.

    Example:
        >>> tool_kind("perceive"), tool_kind("place"), tool_kind("fly", known=False)
        ('perception', 'skill', 'unknown')
    """
    if name in BUILTIN_TOOLS:
        return BUILTIN_TOOLS[name]
    from agentic_humanoids.agent.tools import sensor_of_tool

    if known and sensor_of_tool(name) is not None:   # robot sensor tools (read_imu, ...): a perception card
        return "perception"
    return "skill" if known else "unknown"


def _cut_text(v: Any, cap: int) -> tuple[Any, int, bool]:
    if not isinstance(v, str):
        return v, 0, False
    return (v if len(v) <= cap else v[: max(cap - 3, 0)] + "..."), len(v), len(v) > cap


def prompt_event_fields(messages: list[dict[str, Any]], start: int, tools: list[dict[str, Any]],
                        prev_tool_names: list[str] | None, cap: int) -> dict[str, Any]:  # fmt: skip
    """Fields of an ``agent_prompt`` UI event: the messages from ``messages[start:]`` (the ones added since the last
    request), each content cut to ``cap`` characters; the tool specs when their names differ from ``prev_tool_names``
    (None = first request); ``chars`` = characters of the whole request (every message content + tools as JSON).

    Example:
        >>> msgs = [{"role": "system", "content": "s" * 10}, {"role": "user", "content": "<instruction>sort</instruction>"}]
        >>> tools = [{"name": "perceive", "description": "look", "parameters": {"type": "object"}}]
        >>> f = prompt_event_fields(msgs, 0, tools, None, cap=8)
        >>> [m["content"] for m in f["messages"]], f["messages"][1]["chars"], f["messages"][1]["truncated"]
        (['sssss...', '<inst...'], 31, True)
        >>> f["n_messages"], f["tool_names"], f["tools"][0]["name"], f["chars"] > 41
        (2, ['perceive'], 'perceive', True)
        >>> prompt_event_fields(msgs, 2, tools, ["perceive"], cap=8)["tools"] is None   # unchanged tool list
        True
    """
    out = []
    for m in messages[start:]:
        content, n, cut = _cut_text(m.get("content"), cap)
        pm: dict[str, Any] = {"role": m["role"], "content": content, "chars": n, "truncated": cut}
        for k in ("name", "tool_call_id"):
            if m.get(k) is not None:
                pm[k] = m[k]
        if m.get("tool_calls"):
            pm["tool_calls"] = [{"id": c.get("id"), "name": c.get("name"), "arguments": c.get("arguments")}
                                for c in m["tool_calls"]]  # fmt: skip
        out.append(pm)
    names = [t.get("name") for t in tools]
    full = None
    if prev_tool_names is None or names != prev_tool_names:
        full = [{"name": t.get("name"), "description": _cut_text(t.get("description"), cap)[0],
                 "parameters": t.get("parameters")} for t in tools]  # fmt: skip
    chars = sum(len(m["content"]) for m in messages if isinstance(m.get("content"), str))
    chars += len(json.dumps(tools, sort_keys=True, default=str))
    return {"messages": out, "n_messages": len(messages), "tool_names": names, "tools": full, "chars": chars}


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


class TurnUsage(AHModel):
    """What one provider reply cost: its turn, the model that answered, latency, tool calls in the reply and the
    provider's :class:`~agentic_humanoids.agent.llm.base.Usage` (tokens; ``cost_usd`` as the provider reported it,
    e.g. ``claude -p``'s ``total_cost_usd``, None when it reports none).

    Example:
        >>> TurnUsage(turn=1, model="m", latency_s=2.5, n_tool_calls=1, usage=Usage(input_tokens=900, cost_usd=0.01)).usage.cost_usd
        0.01
    """

    turn: int
    model: str = ""
    latency_s: float = 0.0
    n_tool_calls: int = 0
    usage: Usage = Field(default_factory=Usage)


class LoopResult(AHModel):
    """Outcome of :meth:`AgentLoop.run`.

    ``status``: ``done`` (model called done), ``infeasible`` (report_infeasible), ``budget_exhausted``
    (``stop_reason`` names the limit), ``provider_error`` (``error`` holds the typed provider failure).
    ``usage`` is the sum over the replies; ``turn_usage`` has one :class:`TurnUsage` per reply (a turn whose provider
    call raised has none).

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
    turn_usage: list[TurnUsage] = Field(default_factory=list)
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
            ``tool_call_result``; kept for console printers).
        events: optional UI :class:`~agentic_humanoids.common.events.EventEmitter` (see module docstring).

    Example:
        >>> AgentLoop(provider=None).cfg.budget.max_tool_calls
        30
    """

    def __init__(self, provider: LLMClient | None, registry: AgentRegistry | None = None,
                 cfg: LoopConfig | None = None, *, clock: Callable[[], float] = time.monotonic,
                 observer: Observer | None = None, events: EventEmitter | None = None) -> None:  # fmt: skip
        self.provider = provider
        self.registry = registry or load_agent_registry("all_skills")
        self.cfg = cfg or load_loop_config()
        self.clock = clock
        self.observer = observer
        self.events = events
        self._em: EventEmitter | None = None

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self.observer is not None:
            self.observer(kind, payload)

    def _ui(self, kind: str, **fields: Any) -> None:
        if self._em is not None:
            self._em.emit(kind, **fields)

    def _perceive(self, env: ToolEnv, source: str) -> SceneGraph:
        """``env.perceive()`` plus a ``perception_result`` event unless the environment emits its own. The backend
        comes from ``env.perception_info()``; an environment without one is reported as backend ``unknown`` (its class
        goes in ``perceiver`` only, never in ``backend``)."""
        t0 = time.monotonic()
        scene = env.perceive()
        if self._em is not None and not getattr(env, "emits_perception", False):
            info_fn = getattr(env, "perception_info", None)
            info = {"backend": "unknown", "algorithm": None, "perceiver": type(env).__name__}
            if callable(info_fn):
                try:
                    info = dict(info_fn())
                except Exception as e:  # noqa: BLE001 - a broken info hook must not stop the loop
                    self._em.errors.append(f"perception_info: {type(e).__name__}: {e}")
            objs = [{"id": o.object_id, "class": o.class_name, "color": o.color_name, "xyz": list(o.centroid),
                     "reachable": o.reachable} for o in scene.objects]  # fmt: skip
            self._ui("perception_result", **info, source=source, frame=scene.frame, objects=objs, n_objects=len(objs),
                     duration_s=round(time.monotonic() - t0, 4))  # fmt: skip
        return scene

    def run(self, instruction: str, env: ToolEnv, budget: LoopBudget | None = None,
            events: EventEmitter | None = None) -> LoopResult:  # fmt: skip
        """Run the loop until ``done`` / ``report_infeasible`` / a budget limit / a provider error. Never raises
        for model or environment failures (they become tool results or ``LoopResult.error``).

        Example: see the module docstring.
        """
        from agentic_humanoids.agent.tools import derive_tools

        self._em = events or self.events or emitter_of(env)
        b = budget or self.cfg.budget
        t0 = self.clock()
        self._ui("session_state", state="running", detail=f"provider={getattr(self.provider, 'name', None)}")
        self._ui("user_message", text=instruction)
        scene = self._perceive(env, "loop_start")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.cfg.system_prompt()},
            {"role": "user", "content": f"<instruction>\n{instruction}\n</instruction>\n<scene_graph>\n"
                                        f"{json.dumps(scene_view(scene), sort_keys=True)}\n</scene_graph>"},
        ]  # fmt: skip
        steps: list[LoopStep] = []
        usage = Usage()
        turn_usage: list[TurnUsage] = []
        n_calls = n_fail = consecutive = turn = 0

        history: dict[str, list[tuple[str, bool]]] = {}  # (tool, args) -> [(call id, ok)]: attempt / retry_of
        sent_upto, sent_tools = 0, None  # agent_prompt: messages / tool names already shown in an earlier request

        def finish(status: str, reason: str, summary: str | None = None, error: ErrorInfo | None = None) -> LoopResult:
            res = LoopResult(status=status, stop_reason=reason, summary=summary, steps=steps, turns=turn,
                             n_tool_calls=n_calls, n_failures=n_fail, usage=usage, turn_usage=turn_usage,
                             wall_s=round(self.clock() - t0, 3), error=error, messages=messages)  # fmt: skip
            if self._em is not None:
                self._task_complete(res, env)
            return res

        while True:
            if n_calls >= b.max_tool_calls:
                return finish("budget_exhausted", "max_tool_calls")
            if consecutive >= b.max_consecutive_failures:
                return finish("budget_exhausted", "max_consecutive_failures")
            if self.clock() - t0 >= b.wall_s:
                return finish("budget_exhausted", "wall_s")
            turn += 1
            specs = {t.name: t for t in derive_tools(self.registry, scene, self._tools_cfg(env))}
            neutral = [t.to_neutral() for t in specs.values()]
            if self._em is not None:
                pf = prompt_event_fields(messages, sent_upto, neutral, sent_tools, self._em.cfg.max_prompt_chars)
                self._ui("agent_prompt", turn=turn, **pf, model=self.cfg.request_model,
                         provider=getattr(self.provider, "name", None))  # fmt: skip
                sent_upto, sent_tools = len(messages), pf["tool_names"]
            try:
                resp = self.provider.complete(
                    messages, neutral, None, self.cfg.temperature,
                    model=self.cfg.request_model, metadata={"turn": turn},
                )  # fmt: skip
            except AHError as e:
                self._ui("error", code=e.info.code.value, message=e.info.message, recoverable=False)
                return finish("provider_error", "provider_error", error=e.info)
            usage = usage.plus(resp.usage)
            turn_usage.append(TurnUsage(turn=turn, model=resp.model, latency_s=round(resp.latency_s, 3),
                                        n_tool_calls=len(resp.tool_calls), usage=resp.usage))  # fmt: skip
            decided_by = resp.model if resp.model and resp.model != self.cfg.request_model else None
            calls = [{"id": f"c{turn}_{i}", "name": c.name, "arguments": dict(c.arguments)}
                     for i, c in enumerate(resp.tool_calls)]  # fmt: skip
            messages.append({"role": "assistant", "content": resp.text, "tool_calls": calls})
            if resp.text:
                self._emit("agent_text", {"turn": turn, "text": resp.text})
                self._ui("agent_text", turn=turn, text=resp.text)
            if not calls:
                n_fail, consecutive = n_fail + 1, consecutive + 1
                self._ui("error", code=ErrorCode.AGENT_INVALID_OUTPUT.value, message="reply had no tool call",
                         recoverable=True)  # fmt: skip
                messages.append({"role": "user", "content": "Your reply had no tool call. Reply with exactly one "
                                 "tool call from the tool list."})  # fmt: skip
                continue
            for i, call in enumerate(calls):
                key = f"{call['name']}:{json.dumps(call['arguments'], sort_keys=True, default=str)}"
                prev = history.setdefault(key, [])
                tk = tool_kind(call["name"], call["name"] in specs)
                ref = None if tk == "unknown" else (f"builtin:{call['name']}" if call["name"] in BUILTIN_TOOLS
                                                    else f"skill:{call['name']}")  # fmt: skip
                self._ui("tool_call_start", call_id=call["id"], turn=turn, skill=call["name"], args=call["arguments"],
                         tool_kind=tk, attempt=len(prev) + 1, retry_of=prev[-1][0] if prev and not prev[-1][1] else None,
                         catalogue_ref=ref, model=decided_by)  # fmt: skip
                tc0 = time.monotonic()
                executed = False
                if n_calls >= b.max_tool_calls:
                    res = _err(ErrorCode.AGENT_INVALID_OUTPUT, "not executed: tool-call budget exhausted")
                elif i >= self.cfg.calls_per_turn:
                    res = _err(ErrorCode.AGENT_INVALID_OUTPUT,
                               f"not executed: at most {self.cfg.calls_per_turn} tool call(s) per turn")
                else:
                    executed = True
                    self._emit("tool_call_start", {"turn": turn, **call})
                    if self._em is not None:
                        with self._em.call_scope(call["id"]):
                            res, scene = self._dispatch(call, specs, env, scene)
                    else:
                        res, scene = self._dispatch(call, specs, env, scene)
                self._ui("tool_call_result", call_id=call["id"], turn=turn, skill=call["name"],
                         status="ok" if res.ok else ("failed" if executed else "rejected"), error_code=res.error_code,
                         summary=res.message, duration_s=round(time.monotonic() - tc0, 4), data=res.data,
                         why={"tool_kind": tk, "executor_kind": tk, "catalogue_ref": ref,
                              "handler": "ToolEnv.run_skill" if tk == "skill" else ("ToolEnv." + call["name"]
                                         if tk in ("perception", "state") else "AgentLoop")})  # fmt: skip
                prev.append((call["id"], res.ok))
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

    def _tools_cfg(self, env: ToolEnv) -> Any:
        """``cfg.tools`` with the perception tools the environment does not implement removed (P1: ``locate`` /
        ``inspect`` need ``env.locate`` / ``env.inspect`` and ``env.perception_tool_names()`` listing them)."""
        tc = self.cfg.tools
        if tc.sensor_tools:  # robot sensors: only those the env serves (env.sensor_tool_names + env.read_sensor)
            fn = getattr(env, "sensor_tool_names", None)
            have = set(fn()) if callable(fn) and callable(getattr(env, "read_sensor", None)) else set()
            keep = [n for n in tc.sensor_tools if n in have]
            if keep != list(tc.sensor_tools):
                tc = tc.model_copy(update={"sensor_tools": keep})
        if not tc.perception_tools:
            return tc
        fn = getattr(env, "perception_tool_names", None)
        have = set(fn()) if callable(fn) else set()
        keep = [n for n in tc.perception_tools if n in have and callable(getattr(env, n, None))]
        return tc if keep == list(tc.perception_tools) else tc.model_copy(update={"perception_tools": keep})

    def _task_complete(self, res: LoopResult, env: ToolEnv) -> None:
        """Emit the closing ``session_state`` and ``task_complete`` (the task verdict when ``env.verdict()`` exists)."""
        verdict: dict[str, Any] | None = None
        vfn = getattr(env, "verdict", None)
        if callable(vfn):
            try:
                verdict = dict(vfn())
            except Exception:  # noqa: BLE001 - a broken verdict must not hide the loop outcome
                verdict = None
        metrics: dict[str, Any] = {"n_tool_calls": res.n_tool_calls, "n_failures": res.n_failures, "turns": res.turns,
                                   "wall_s": res.wall_s, "input_tokens": res.usage.input_tokens,
                                   "output_tokens": res.usage.output_tokens}  # fmt: skip
        if res.usage.cost_usd is not None:
            metrics["cost_usd"] = res.usage.cost_usd
        if verdict is not None:
            metrics |= {k: v for k, v in verdict.items() if isinstance(v, (int, float, bool, str)) and k != "success"}
        state = "finished" if res.status in ("done", "infeasible") else "failed"
        self._ui("session_state", state=state, detail=res.stop_reason)
        self._ui("task_complete", status=res.status, stop_reason=res.stop_reason, summary=res.summary,
                 success=None if verdict is None else verdict.get("success"),
                 per_object=(verdict or {}).get("per_object") or (verdict or {}).get("per_cube") or {},
                 metrics=metrics, grasp_mode=getattr(env, "grasp_mode", None))  # fmt: skip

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
                scene = self._perceive(env, "perceive")
                data: dict[str, Any] = {"scene_graph": scene_view(scene)}
                info = getattr(env, "perception_info", None)
                if callable(info):  # wave6: every perception result names the backend that produced it
                    data["perception"] = {k: v for k, v in info().items() if k in ("backend", "algorithm")}
                return ToolResult(ok=True, message="scene perceived", data=data), scene
            if name == "get_state":
                return ToolResult(ok=True, message="state", data=env.get_state()), scene
            if name == "locate":  # P1: the env returns the found object; it joins the scene graph (and the skills' enums)
                res = env.locate(args["phrase"])  # type: ignore[attr-defined]
                obj = (res.data or {}).get("scene_object") if res.ok else None
                if obj is not None:
                    from agentic_humanoids.schemas.scene import SceneObject

                    so = SceneObject.model_validate(obj)
                    scene = scene.model_copy(update={"objects": [o for o in scene.objects if o.object_id != so.object_id] + [so]})
                return res, scene
            if name == "inspect":
                return env.inspect(args["object_id"], args["question"]), scene  # type: ignore[attr-defined]
            if name == "verify_placed":  # wave6 camera completion check
                return env.verify_placed(args["object_id"], args["container_id"]), scene  # type: ignore[attr-defined]
            if name in ("done", "report_infeasible"):
                return ToolResult(ok=True, message=name), scene
            from agentic_humanoids.agent.tools import sensor_of_tool

            sensor = sensor_of_tool(name)
            if sensor is not None and callable(getattr(env, "read_sensor", None)):   # robot sensor (perception.sensors)
                return env.read_sensor(sensor, dict(args)), scene  # type: ignore[attr-defined]
            if "object_id" in spec.parameters.get("properties", {}):
                opts = {k: v for k, v in args.items() if k != "object_id"}  # optional "how" choices (tools.skill_options)
                return (env.run_skill(name, args["object_id"], opts) if opts else env.run_skill(name, args["object_id"])), scene
            return env.run_skill(name, None, dict(args)), scene  # object-less skill: semantic arguments (rotate_wrist)
        except AHError as e:
            return ToolResult(ok=False, error_code=e.info.code.value, message=e.info.message), scene
        except Exception as e:  # noqa: BLE001 - an environment bug must not crash the loop; it is reported
            return _err(ErrorCode.INTERNAL, f"{type(e).__name__}: {e}"[:300]), scene
