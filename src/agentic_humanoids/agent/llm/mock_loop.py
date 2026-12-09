"""``SortPolicyProvider``: a deterministic loop-mode test double that sorts objects by colour (ticket M0f).

It is a *test double*, not an agent baseline. It reads only what a real model would read: the transcript (scene graph
in the first user message and in ``perceive`` results, ``data.state`` in tool results) and the tool list (graspable
ids = the ``pick_tool`` enum, container ids = the ``place_tool`` enum). Policy, one tool call per turn:

* holding an object -> (with ``wrist`` set and a ``rotate_wrist`` tool offered: first ``rotate_wrist(**wrist)`` once
  per held object) ``place`` it into the container of the same colour (``any_container``: the first container when
  none has that colour, e.g. the single orange basket of ``t_sort_probe``);
* hand free after a place that followed a turn (``wrist_return``, default on) -> ``rotate_wrist`` with the negated
  angle (an absolute ``target_deg`` turn goes back to ``target_deg: 0``), so the next turn starts from the original
  angle instead of running into the joint limit;
* else the next graspable not yet placed (``objects``: only these ids, in this order) -> ``pick`` it;
* nothing left -> ``done``;
* the previous skill call failed -> ``perceive`` first, then retry; after ``max_attempts`` failures of the same call
  -> ``report_infeasible``.

Example:
    >>> from agentic_humanoids.agent.loop import AgentLoop
    >>> from agentic_humanoids.agent.fake_sort import FakeSortExecutor
    >>> res = AgentLoop(SortPolicyProvider()).run("sort by colour", FakeSortExecutor())
    >>> [(s.name, s.arguments.get("object_id")) for s in res.steps][:2]
    [('pick_side_table', 'cube_red'), ('place', 'bucket_red')]
"""

from __future__ import annotations

import json
import re
from typing import Any

from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall

__all__ = ["SortPolicyProvider"]


def _enum(tools: list[dict[str, Any]], name: str) -> list[str]:
    for t in tools:
        if t["name"] == name:
            return list(t["parameters"]["properties"]["object_id"]["enum"])
    return []


class SortPolicyProvider:
    """Deterministic colour-sort policy over the loop transcript (see module doc).

    Example:
        >>> SortPolicyProvider().name, SortPolicyProvider().max_attempts
        ('mock_loop', 2)
    """

    name = "mock_loop"
    model = "mock-loop-v1"

    def __init__(self, pick_tool: str = "pick_side_table", place_tool: str = "place", max_attempts: int = 2,
                 wrist: dict[str, Any] | None = None, wrist_tool: str = "rotate_wrist", wrist_return: bool = True,
                 objects: list[str] | None = None, any_container: bool = False) -> None:  # fmt: skip
        self.pick_tool, self.place_tool, self.max_attempts = pick_tool, place_tool, max_attempts
        self.wrist, self.wrist_tool, self.wrist_return = (dict(wrist) if wrist else None), wrist_tool, wrist_return
        self.objects, self.any_container = (list(objects) if objects is not None else None), any_container

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], images: list[bytes] | None = None,
                 temperature: float = 0.0, seed: int | None = None, *, model: str | None = None,
                 metadata: dict[str, Any] | None = None) -> LLMResponse:  # fmt: skip
        """Next tool call for the transcript ``messages`` (one call, ``raw`` in the cassette form).

        Example:
            >>> from agentic_humanoids.agent.tools import derive_tools
            >>> from agentic_humanoids.agent.semantics import load_agent_registry
            >>> from agentic_humanoids.agent.fake_sort import FakeSortExecutor
            >>> from agentic_humanoids.agent.loop import scene_view
            >>> g = FakeSortExecutor().perceive()
            >>> tools = [t.to_neutral() for t in derive_tools(load_agent_registry("all_skills"), g)]
            >>> msg = {"role": "user", "content": "<scene_graph>" + json.dumps(scene_view(g)) + "</scene_graph>"}
            >>> SortPolicyProvider().complete([msg], tools).raw
            {'tool_calls': [{'tool_name': 'pick_side_table', 'object_id': 'cube_red'}], 'text': None}
        """
        name, args = self._decide(messages, tools)
        raw = {"tool_calls": [{"tool_name": name, **args}], "text": None}
        return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)], model=model or self.model, raw=raw)

    def _wrist_back(self, history: list[tuple[str, dict[str, Any], bool]]) -> tuple[str, dict[str, Any]] | None:
        """``rotate_wrist`` with the negated angle when the last successful place followed a turn that was not undone yet.

        Example:
            >>> p = SortPolicyProvider(wrist={"side": "right", "axis": "roll", "angle_deg": 90})
            >>> h = [("pick_side_table", {}, True), ("rotate_wrist", p.wrist, True), ("place", {}, True)]
            >>> p._wrist_back(h)
            ('rotate_wrist', {'side': 'right', 'axis': 'roll', 'angle_deg': -90})
            >>> p._wrist_back(h + [("rotate_wrist", {"side": "right", "axis": "roll", "angle_deg": -90}, True)]) is None
            True
            >>> a = SortPolicyProvider(wrist={"side": "right", "axis": "roll", "target_deg": 60})
            >>> a._wrist_back([("pick_side_table", {}, True), ("rotate_wrist", a.wrist, True), ("place", {}, True)])
            ('rotate_wrist', {'side': 'right', 'axis': 'roll', 'target_deg': 0.0})
        """
        assert self.wrist is not None
        if "target_deg" in self.wrist:  # absolute turn: back to the joint's zero pose
            back = {**self.wrist, "target_deg": 0.0}
        else:
            back = {**self.wrist, "angle_deg": -self.wrist["angle_deg"]}
        placed = [i for i, (t, _, ok) in enumerate(history) if t == self.place_tool and ok]
        if not placed:
            return None
        p = placed[-1]
        picks = [i for i, (t, _, ok) in enumerate(history[:p]) if t == self.pick_tool and ok]
        start = picks[-1] if picks else -1
        turned = any(t == self.wrist_tool and a == self.wrist and ok for t, a, ok in history[start + 1:p])
        undone = any(t == self.wrist_tool and a == back and ok for t, a, ok in history[p + 1:])
        return (self.wrist_tool, back) if turned and not undone else None

    def _decide(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        colors: dict[str, str | None] = {}
        state: dict[str, Any] = {"holding": None, "placed": {}}
        calls: dict[str, tuple[str, dict[str, Any]]] = {}
        history: list[tuple[str, dict[str, Any], bool]] = []  # (tool, args, ok) in order
        for m in messages:
            if m["role"] == "user":
                hit = re.search(r"<scene_graph>\s*(.*?)\s*</scene_graph>", m["content"], re.S)
                if hit:
                    colors.update({o["object_id"]: o.get("color") for o in json.loads(hit.group(1))["objects"]})
            elif m["role"] == "assistant":
                calls.update({c["id"]: (c["name"], c["arguments"]) for c in m.get("tool_calls", [])})
            elif m["role"] == "tool":
                res = json.loads(m["content"])
                data = res.get("data", {})
                if "scene_graph" in data:
                    colors.update({o["object_id"]: o.get("color") for o in data["scene_graph"]["objects"]})
                if "state" in data:
                    state = data["state"]
                elif "holding" in data:
                    state = data
                tool, args = calls.get(m["tool_call_id"], (m["name"], {}))
                history.append((tool, args, bool(res.get("ok"))))
        graspables, containers = _enum(tools, self.pick_tool), _enum(tools, self.place_tool)
        if self.objects is not None:
            graspables = [g for g in self.objects if g in graspables]
        wrist_offered = self.wrist is not None and any(t["name"] == self.wrist_tool for t in tools)
        if state.get("holding"):
            color = colors.get(state["holding"])
            match = [c for c in containers if colors.get(c) == color] or (containers[:1] if self.any_container else [])
            if not match:
                return "report_infeasible", {"reason": f"no container for colour {color}",
                                             "reason_code": "no_matching_object"}  # fmt: skip
            want: tuple[str, dict[str, Any]] = (self.place_tool, {"object_id": match[0]})
            last_pick = max((i for i, (t, _, ok) in enumerate(history) if t == self.pick_tool and ok), default=-1)
            turned = any(t == self.wrist_tool and a == self.wrist and ok for t, a, ok in history[last_pick + 1:])
            if wrist_offered and not turned:
                want = (self.wrist_tool, dict(self.wrist))
        else:
            todo = [g for g in graspables if g not in state.get("placed", {})]
            back = self._wrist_back(history) if wrist_offered and self.wrist_return else None
            if back is not None:
                want = back
            elif not todo:
                return "done", {"summary": f"sorted {len(state.get('placed', {}))} objects by colour"}
            else:
                want = (self.pick_tool, {"object_id": todo[0]})
        n_failed = sum(1 for t, a, ok in history if (t, a) == want and not ok)
        if n_failed >= self.max_attempts:
            what = want[1].get("object_id", ", ".join(f"{k}={v}" for k, v in want[1].items()))
            return "report_infeasible", {"reason": f"{want[0]}({what}) failed {n_failed} times"}
        if history and not history[-1][2] and history[-1][0] not in ("perceive", "get_state"):
            return "perceive", {}
        return want
