"""The generic task loop: ONE flow for any typed task. Claude declares a plan graph, code checks it, Claude advances
it node by node through the fixed tool catalogue, code runs each tool with its limits, gates, retries and approvals.

Cycle of a targeted motion (e.g. "reach the bottle"): perceive (+ explore when not found) -> stance / reachable?
(R5, R7: else walk) -> DreamControl generation -> approval card + SONIC stream (R8 monitors) -> verify (R4 HERO: FK
palm vs re-perceived target) -> correct (own IK below ``hero.ik_max_m``, else regenerate with the shifted goal) until
within tolerance or the gate budget is spent.

Research patterns (``internal/reports`` harness report) and where they live in this loop:

* **R1 GaP typed plan graph**: no motion before an accepted ``plan_graph`` (:func:`static_check`); a replan is a
  revised graph, re-checked, counted against ``retries.max_replans``.
* **R2 BT / GaP authored local recovery**: deterministic retries inside a step run without Claude (:mod:`.steps`);
  a failed node follows its recovery edges (``on`` gate / failure code / ``any``, ``max_times``) and nodes with
  complete inputs are replayed without Claude; Claude is consulted when the edges / gate budget are spent.
* **R3 Inner Monologue**: after every step Claude gets the step's success / failure and the scene as short text.
* **R6 REFLECT**: failures reach Claude as ``FAIL <gate> [code]: measured vs threshold; tried; likely; next``.
* **R9 KnowNo**: an ambiguous / low-confidence detection forces ``ask_user`` (or ``report_infeasible``): no guessing.
* **R10 CaP-X context hygiene**: fixed catalogue (anything else is refused), text visual diffs instead of images,
  history folded by ``summarize_history`` within ``context.max_history_chars``.
* **R12 retry must change something**: :class:`RetryGuard` (identical request refused, per-gate cap, 3 identical
  failure codes -> the user, wall-clock budget); invalid replies capped (``turns.max_invalid_replies``).
* **R13**: every gate verdict in ``<run>/gate_verdicts.jsonl``.
* Every robot motion goes through the Executor / HandActuator, which always ask an approval card
  (``moves_robot=True``); a rejection ends the task.

Example (scripted Claude + fakes, no robot / GPU / LLM): plan, locate, reach (one IK correction), done.
    >>> import asyncio, tempfile
    >>> from agentic_humanoids.taskloop import fakes
    >>> from agentic_humanoids.taskloop.brain import ScriptedBrain
    >>> from agentic_humanoids.taskloop.interfaces import TargetObs, RobotStateObs
    >>> t = TargetObs(phrase="bottle", point_rb=(0.42, -0.1, 0.8), extents_m=(0.07, 0.07, 0.2), confidence=0.9, frame_id="f", stamp=0)
    >>> ex = fakes.FakeExecutor()
    >>> class S:
    ...     async def read(self):
    ...         return RobotStateObs(stamp=0, q=[0.0] * 29, palm_rb={"right": (0.305 if len(ex.calls) < 2 else 0.352, -0.1, 0.8)})
    >>> plan = {"task": "reach the bottle", "nodes": [
    ...     {"id": "find", "tool": "locate", "inputs": {"object": "bottle"}, "gate": "C0_target_fresh"},
    ...     {"id": "reach", "tool": "dc_motion", "inputs": {"text": "reach the bottle with the right hand", "kind": "reach",
    ...      "object": "bottle", "hand": "right"}, "preconditions": ["target_fresh"], "gate": "C2_pregrasp"},
    ...     {"id": "end", "tool": "done", "inputs": {"summary": "palm at the bottle"}}]}
    >>> brain = ScriptedBrain([{"tool": "plan_graph", "args": plan}, {"tool": "locate", "args": {}},
    ...                        {"tool": "dc_motion", "args": {}}, {"tool": "done", "args": {}}])
    >>> deps = LoopDeps(fakes.FakePerceiver({"bottle": [t]}), S(), fakes.FakeMotionGenerator(), ex, fakes.FakeHandActuator(),
    ...                 fakes.FakeUserAsker(), brain)
    >>> out = asyncio.run(TaskLoop(deps, tempfile.mkdtemp()).run("reach the bottle"))
    >>> out.status, out.success, out.motions, len(ex.calls)
    ('done', True, 2, 2)
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from agentic_humanoids.schemas.base import AHModel
from agentic_humanoids.taskloop.brain import Brain, BrainError, BrainPrompt, ToolCall, system_prompt
from agentic_humanoids.taskloop.config import TaskloopConfig, load_taskloop_config
from agentic_humanoids.taskloop.graph import same_check
from agentic_humanoids.taskloop.catalogue import MOTION_TOOLS
from agentic_humanoids.taskloop.interfaces import (TOOLS, GateLog, RetryGuard, StepFeedback, SubtaskNode, TaskGraph, stance_check,
                                                   static_check, summarize_history, validate_tool_call)  # fmt: skip
from agentic_humanoids.taskloop.loop_config import LoopConfig, load_loop_config
from agentic_humanoids.taskloop.loop_events import LoopEvents
from agentic_humanoids.taskloop.steps import Steps, StepResult

__all__ = ["TaskLoop", "LoopDeps", "LoopOutcome", "run_task"]

Status = Literal["done", "infeasible", "rejected", "escalated", "budget", "failed", "error"]
#: node states counted as finished for ``done``
_FINISHED = ("passed", "skipped", "recovered")
#: tools Claude may call whatever the current node
_ALWAYS = ("plan_graph", "ask_user", "report_infeasible")
_ESCALATE = ("ask_user", "report_infeasible")


@dataclass
class LoopDeps:
    """The Protocol implementations of one task + Claude (:class:`~agentic_humanoids.taskloop.brain.Brain`).

    Example: see the module docstring.
    """

    perceiver: Any
    state: Any
    generator: Any
    executor: Any
    hands: Any
    asker: Any
    brain: Brain
    monitor: Any = None
    lidar: Any = None  # taskloop.lidar.LidarCorridor: the read-only ``lidar`` tool + walk displacement (None: not offered)
    grasp_planner: Any = None  # target -> GraspPlan (tests: a fake); None = steps.default_grasp_planner() (taskloop.grasp_plan)


class LoopOutcome(AHModel):
    """How the task ended.

    Example:
        >>> LoopOutcome(status="rejected", success=False, summary="user rejected the reach").success
        False
    """

    status: Status
    success: bool
    summary: str
    turns: int = 0
    motions: int = 0
    graph_version: int = 0
    replans: int = 0
    questions: int = 0
    steps: list[str] = Field(default_factory=list)
    gate_log: str | None = None


class TaskLoop:
    """One task (see the module docstring). ``run_dir`` gets the gate log; ``clock`` drives the wall-clock budget,
    ``wall`` the target freshness (``TargetObs.stamp``).

    Example: see the module docstring.
    """

    def __init__(self, deps: LoopDeps, run_dir: str | Path, cfg: TaskloopConfig | None = None, lcfg: LoopConfig | None = None,
                 events: LoopEvents | None = None, clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time) -> None:  # fmt: skip
        self.d = deps
        self.cfg = cfg or TaskloopConfig()
        self.lcfg = lcfg or LoopConfig()
        self.ev = events or LoopEvents()
        self.run_dir = Path(run_dir)
        self.gate_log = GateLog(self.run_dir / self.cfg.logging.gate_log)
        self.guard = RetryGuard(self.cfg, clock=clock)
        self.steps = Steps(deps.perceiver, deps.state, deps.generator, deps.executor, deps.hands, deps.monitor, cfg=self.cfg,
                           lcfg=self.lcfg, events=self.ev, gate_log=self.gate_log, guard=self.guard, wall=wall, lidar=deps.lidar,
                           grasp_planner=deps.grasp_planner)  # fmt: skip
        self.graph: TaskGraph | None = None
        self.status: dict[str, str] = {}
        self.history: list[StepFeedback] = []
        self.forced: tuple[tuple[str, ...], str] | None = None
        self.replay_until: str | None = None
        self.recovery_used: dict[tuple[str, str], int] = {}
        self.invalid = self.plan_rejections = self.questions = self.turn = 0
        self.task = ""
        self._sent_system = False

    # ------------------------------------------------------------------ public
    async def run(self, task: str) -> LoopOutcome:
        """Run the task to an end (done / infeasible / rejected / escalated / budget / failed / error).

        Example: see the module docstring.
        """
        self.task = self.steps.task = task
        self.ev.state("running", "task loop: Claude plans the task graph")
        try:
            while True:
                if self.guard.elapsed_s() > self.cfg.retries.wall_clock_s:
                    return self._finish("budget", f"wall-clock budget {self.cfg.retries.wall_clock_s:g} s spent")
                node = self._current()
                if node is not None and self._auto(node):
                    out = await self._dispatch(ToolCall(tool=node.tool, args={}, reasoning="authored step (no Claude turn)"), node, "loop")
                else:
                    if self.turn >= self.lcfg.turns.max_turns:
                        return self._finish("budget", f"{self.lcfg.turns.max_turns} Claude turns used")
                    call = await self._ask(node)
                    if isinstance(call, LoopOutcome):
                        return call
                    out = None if call is None else await self._dispatch(call, node, "claude")
                if out is not None:
                    return out
        except NotImplementedError as e:  # a stub track: fail loudly, never silently
            return self._finish("error", f"component not implemented yet: {e}")

    # ------------------------------------------------------------------ graph state
    def _order(self) -> list[str]:
        return self.graph.order() if self.graph else []

    def _current(self) -> SubtaskNode | None:
        if self.graph is None:
            return None
        tool = {n.id: n.tool for n in self.graph.nodes}
        on_demand = {e.goto for n in self.graph.nodes for e in n.recovery if tool.get(e.goto) == "ask_user"}
        for i in self._order():
            if self.status.get(i) not in _FINISHED:
                if i in on_demand:  # an ask_user recovery target runs only through its edge (escalation), never in order
                    self.status[i] = "skipped"
                    continue
                return self.graph.node(i)
        return None

    def _auto(self, node: SubtaskNode) -> bool:
        """Run the node without a Claude turn: authored recovery replay, or ``auto_advance`` (GaP runtime mode)."""
        if self.forced is not None or node.tool in ("done",) or self.status.get(node.id) == "failed" and self.replay_until is None:
            return False
        if validate_tool_call(node.tool, node.inputs):
            return False  # inputs incomplete (e.g. explore hypotheses): Claude fills them
        return self.replay_until is not None or self.lcfg.turns.auto_advance

    def _allowed(self, node: SubtaskNode | None) -> list[str]:
        if self.forced is not None:
            return list(self.forced[0])
        sense = ["lidar"] if self.d.lidar is not None else []  # read-only sensing, any time (not during an escalation)
        if self.graph is None:
            return list(_ALWAYS) + sense
        out = ([node.tool] if node is not None else ["done"]) + [t for t in _ALWAYS if node is None or t != node.tool] + sense
        return list(dict.fromkeys(out))  # a lidar node: offered once

    # ------------------------------------------------------------------ Claude
    def _graph_text(self) -> str:
        if self.graph is None:
            return "Plan: none yet. Declare it with plan_graph before anything else (no motion before an accepted graph)."
        cur = self._current()
        lines = [f"Plan v{self.graph.version}" + (f" (last revision: {self.graph.revisions[-1]})" if self.graph.revisions else "") + ":"]
        for i in self._order():
            n = self.graph.node(i)
            st = "CURRENT" if cur is not None and n.id == cur.id else self.status.get(i, "pending")
            rec = "; ".join(f"{e.on}->{e.goto} x{e.max_times}" for e in n.recovery)
            lines.append(f"  [{st}] {n.id}: {n.tool} {json.dumps(n.inputs, separators=(',', ':'))}" + (f" gate {n.gate}" if n.gate else "")
                         + (f" recovery {rec}" if rec else ""))  # fmt: skip
        return "\n".join(lines)

    def _prompt(self, node: SubtaskNode | None) -> BrainPrompt:
        allowed = self._allowed(node)
        parts = [f"Task: {self.task}", self._graph_text()]
        if self.forced is not None:
            parts.append(f"ESCALATION: {self.forced[1]}. Allowed now: {', '.join(self.forced[0])}.")
        elif node is not None:
            parts.append(f"Current node: {node.id} -> call {node.tool} (its inputs are used; add or adjust arguments, but "
                         "change the object only with a replan).")  # fmt: skip
        elif self.graph is not None:
            parts.append("Every node finished: call done (or plan_graph to extend the plan).")
        scene = self.steps.scene()
        parts.append("Scene: " + ("; ".join(f"{k}: {v}" for k, v in scene.items()) if scene else "nothing located yet"))
        if self.history:
            parts.append("Steps so far (newest last):\n" + summarize_history(self.history, self.cfg))
        parts.append(f"Allowed tools now: {', '.join(allowed)}")
        parts.append(f"Budget: turn {self.turn + 1}/{self.lcfg.turns.max_turns}, replans {self.guard.replans}/{self.cfg.retries.max_replans}, "
                     f"{self.guard.elapsed_s():.0f}/{self.cfg.retries.wall_clock_s:g} s, user questions {self.questions}/{self.lcfg.turns.max_user_questions}")
        parts.append('Reply with one JSON object: {"tool": ..., "args": {...}, "reasoning": ...}')
        return BrainPrompt(task=self.task, turn=self.turn, user="\n".join(parts), allowed=allowed, node_id=node.id if node else None)

    async def _ask(self, node: SubtaskNode | None) -> ToolCall | LoopOutcome | None:
        p = self._prompt(node)
        b = self.d.brain
        self.ev.prompt(self.turn, p.user, None if self._sent_system else system_prompt(), p.allowed, getattr(b, "name", None),
                       getattr(b, "model", None))  # fmt: skip
        self._sent_system = True
        self.ev.state("running", f"Claude turn {self.turn + 1}" + (f" (node {node.id})" if node else ""))
        try:
            call = await b.decide(p)
        except BrainError as e:
            return self._finish("error", str(e))
        except (ValueError, ValidationError) as e:
            self.turn += 1
            return self._invalid(f"reply not understood ({e}); reply with one JSON tool call")
        self.turn += 1
        self.ev.said(self.turn, f"{call.tool} {json.dumps(call.args, separators=(',', ':'), default=str)[:1500]}", call.reasoning or None)
        return call

    def _feedback(self, node_id: str, tool: str, ok: bool, text: str, failure: Any = None) -> None:
        self.history.append(StepFeedback(node_id=node_id, tool=tool, ok=ok, text=text[:600], scene=self.steps.scene(), failure=failure))

    def _invalid(self, msg: str) -> LoopOutcome | None:
        self.invalid += 1
        self._feedback("-", "refused", False, msg)
        self.ev.note(self.turn, f"refused: {msg}")
        if self.invalid >= self.lcfg.turns.max_invalid_replies:
            return self._finish("failed", f"{self.invalid} refused replies in a row; last: {msg}")
        return None

    # ------------------------------------------------------------------ dispatch
    async def _dispatch(self, call: ToolCall, node: SubtaskNode | None, by: str) -> LoopOutcome | None:
        name = call.tool
        if name not in TOOLS:
            return self._invalid(f"unknown tool {name!r}: the catalogue is {', '.join(TOOLS)} (no other tools, no code)")
        if self.forced is not None and name not in self.forced[0]:
            return self._invalid(f"{name} refused: {self.forced[1]}; allowed now: {', '.join(self.forced[0])}")
        if name == "plan_graph":
            return await self._plan(call)
        if name == "lidar":  # read-only, any time; also completes the current node when that node is a lidar read
            return await self._lidar(call, node if node is not None and node.tool == "lidar" else None)
        if name in ("ask_user", "report_infeasible"):
            issues = validate_tool_call(name, call.args)
            if issues:
                return self._invalid("; ".join(issues))
            if name == "report_infeasible":
                cid = self.ev.tool_start(self.turn, name, call.args)
                self.ev.tool_result(cid, self.turn, name, True, call.args["reason"])
                return self._finish("infeasible", call.args["reason"])
            return await self._ask_user(call)
        if self.graph is None:
            return self._invalid(f"{name} refused: declare the plan first with plan_graph (R1: no motion before an accepted graph)")
        if node is None:
            if name == "done":
                return self._done(call.args)
            return self._invalid("every node finished: call done, or plan_graph to extend the plan")
        if name != node.tool:
            return self._invalid(f"{name} refused: the current node {node.id} is a {node.tool} call; revise the plan (plan_graph) to do something else")
        if node.obj and isinstance(call.args.get("object"), str) and call.args["object"].strip().lower() != node.obj.lower():
            return self._invalid(f"object {call.args['object']!r} differs from node {node.id}'s {node.obj!r}: replan to change it")
        args = {**node.inputs, **call.args}
        issues = validate_tool_call(name, args)
        if issues:
            return self._invalid("; ".join(issues))
        self.invalid = 0
        if name == "done":
            return self._done(args, node)
        return await self._run_node(node, args, by)

    async def _plan(self, call: ToolCall) -> LoopOutcome | None:
        args = call.args
        cid = self.ev.tool_start(self.turn, "plan_graph", {"task": args.get("task"), "nodes": len(args.get("nodes") or [])})
        issues = [str(i) for i in validate_tool_call("plan_graph", args)]
        graph = None
        if not issues:
            try:
                nodes = [SubtaskNode.model_validate(n) for n in args["nodes"]]
            except ValidationError as e:
                issues = [f"BAD_NODE: {x['loc']}: {x['msg']}" for x in e.errors()][:8]
            else:
                if self.graph is None:
                    graph = TaskGraph(task=self.task, nodes=nodes)
                else:
                    graph = self.graph.revised(nodes, str(args.get("reason") or "replan"))
                issues = [str(i) for i in static_check(graph, known_objects=set(self.steps.targets), cfg=self.cfg)]
        if issues:
            self.plan_rejections += 1
            txt = f"plan REFUSED by the static check ({len(issues)} issue(s)): " + "; ".join(issues)
            self.ev.stage(cid, "plan_graph", "plan", "failed", txt, "static check (R1)")
            self.ev.tool_result(cid, self.turn, "plan_graph", False, txt, "PLAN_REFUSED")
            self._feedback("plan", "plan_graph", False, txt)
            if self.plan_rejections >= self.lcfg.turns.max_plan_attempts:
                return self._finish("failed", f"no acceptable plan after {self.plan_rejections} refused plan(s): {'; '.join(issues)[:300]}")
            return None
        assert graph is not None
        if self.graph is not None and not self.guard.replan():
            txt = f"replan refused: {self.cfg.retries.max_replans} replans spent"
            self.ev.tool_result(cid, self.turn, "plan_graph", False, txt, "REPLANS_SPENT")
            self._feedback("plan", "plan_graph", False, txt)
            self.forced = (_ESCALATE, txt)
            return None
        old = {n.id: n for n in self.graph.nodes} if self.graph else {}
        keep = {n.id: self.status[n.id] for n in graph.nodes
                if n.id in old and self.status.get(n.id) in _FINISHED and old[n.id].tool == n.tool and old[n.id].inputs == n.inputs}
        self.graph, self.status, self.replay_until = graph, keep, None
        self.steps.graph_version = graph.version
        txt = f"plan v{graph.version} accepted: " + " -> ".join(f"{n.id}:{n.tool}" for n in graph.nodes)
        self.ev.stage(cid, "plan_graph", "plan", "ok", txt, "static check (R1)", {"nodes": len(graph.nodes), "version": graph.version})
        self.ev.tool_result(cid, self.turn, "plan_graph", True, txt, data={"graph": graph.model_dump(mode="json")})
        self._feedback("plan", "plan_graph", True, txt)
        self.invalid = 0
        return None

    async def _lidar(self, call: ToolCall, node: SubtaskNode | None = None) -> LoopOutcome | None:
        """The read-only ``lidar`` tool. As a plan node (``node``) it never blocks the plan: a read passes the node,
        no LiDAR in the run or a failed read skips it with the reason (the robot did not move either way)."""
        issues = validate_tool_call("lidar", call.args)
        if issues:
            return self._invalid("; ".join(issues))
        if self.d.lidar is None and node is None:
            return self._invalid("lidar refused: no LiDAR in this run (dry run, or robot_io.lidar false)")
        self.invalid = 0
        cid = self.ev.tool_start(self.turn, "lidar", call.args)
        if self.d.lidar is None:
            r = {"ok": False, "text": "no LiDAR in this run (dry run, sim, or robot_io.lidar false)", "error_code": "SENSOR_UNAVAILABLE"}
        else:
            r = await self.d.lidar.read()
        ok = bool(r["ok"])
        self.ev.tool_result(cid, self.turn, "lidar", ok, r["text"], r.get("error_code"))
        if node is not None:
            self.status[node.id] = "passed" if ok else "skipped"
            self._feedback(node.id, "lidar", True, ("LiDAR: " if ok else "LiDAR node skipped (read-only, the plan goes on): ") + r["text"])
        else:
            self._feedback("lidar", "lidar", ok, "LiDAR: " + r["text"])
        return None

    async def _ask_user(self, call: ToolCall) -> LoopOutcome | None:
        if self.questions >= self.lcfg.turns.max_user_questions:
            return self._finish("escalated", f"{self.questions} questions asked; still unresolved: {call.args['question']}")
        self.questions += 1
        a = call.args
        cid = self.ev.tool_start(self.turn, "ask_user", a)
        ev = {"evidence": a["evidence"]} if a.get("evidence") else None
        ans = await self.d.asker.ask(a["question"], a.get("options"), ev)
        self.invalid = 0
        if ans is None or not str(ans).strip():
            self.ev.tool_result(cid, self.turn, "ask_user", False, "no answer", "NO_ANSWER")
            self._feedback("ask", "ask_user", False, f"no answer to: {a['question']}")
            if self.forced is not None:
                return self._finish("escalated", f"the user did not answer: {a['question']}")
            return None
        self.ev.tool_result(cid, self.turn, "ask_user", True, f"user: {ans}")
        self._feedback("ask", "ask_user", True, f"user answered {ans!r} to: {a['question']}")
        self.forced = None
        return None

    def _done(self, args: dict[str, Any], node: SubtaskNode | None = None) -> LoopOutcome | None:
        assert self.graph is not None
        open_ = [n.id for n in self.graph.nodes if not TOOLS[n.tool].terminal and self.status.get(n.id) not in _FINISHED]
        if open_:
            return self._invalid(f"done refused: node(s) {', '.join(open_)} have not passed their gates")
        order = self._order()
        by_id = {n.id: n for n in self.graph.nodes}
        unproven = [i for k, i in enumerate(order) if self.status.get(i) == "recovered" and (by_id[i].tool in MOTION_TOOLS or by_id[i].gate)
                    and not any(self.status.get(j) == "passed" and same_check(by_id[i], by_id[j]) for j in order[k + 1:])]  # fmt: skip
        if unproven:
            return self._invalid(f"done refused: recovered node(s) {', '.join(unproven)} have no later node that passed the same gate")
        cid = self.ev.tool_start(self.turn, "done", args)
        if node is not None:
            self.status[node.id] = "passed"
        self.ev.tool_result(cid, self.turn, "done", True, str(args.get("summary", "")))
        return self._finish("done", str(args.get("summary") or "done"), success=True)

    def _precondition(self, node: SubtaskNode) -> str | None:
        """Run-time check of the node's preconditions (``target_fresh`` / ``reachable`` are checked in the step)."""
        hand = node.inputs.get("hand")
        for p in node.preconditions:
            if p == "holding" and hand and not self.steps.holding.get(hand):
                return f"precondition holding: the {hand} hand holds nothing"
            if p == "hand_empty" and hand and self.steps.holding.get(hand):
                return f"precondition hand_empty: the {hand} hand is holding"
            if p == "grasp_planned" and node.obj and node.obj.lower() not in self.steps.grasp:
                return f"precondition grasp_planned: no feasible grasp plan of {node.obj!r}"
            if p == "stance_ok" and node.obj and node.obj.lower() in self.steps.targets:
                issues = stance_check(self.steps.targets[node.obj.lower()].point_rb, self.cfg)
                if issues:
                    return "precondition stance_ok: " + "; ".join(issues)
        return None

    async def _run_node(self, node: SubtaskNode, args: dict[str, Any], by: str) -> LoopOutcome | None:
        cid = self.ev.tool_start(self.turn, node.tool, args, attempt=len(self.steps.tried.get(node.id, [])) + 1, by=by)
        bad = self._precondition(node)
        if bad is not None:
            g = self.steps._verdict(cid, node.gate or "motion_done", node.id, False, code="PRECONDITION_UNMET", note=bad, source="task_loop_state")
            res = self.steps._fail(g, bad, bad, "replan: add the node that makes it true")
        else:
            res = await getattr(self.steps, node.tool)(cid, node, args)
        code = res.failure.failure_code if res.failure else None
        self.ev.tool_result(cid, self.turn, node.tool, res.ok, res.text, code, rejected=res.stop == "rejected",
                            data={"gate": res.gate.gate_id if res.gate else None, "skipped": res.skipped} if res.gate else None)  # fmt: skip
        self._feedback(node.id, node.tool, res.ok, res.text, res.failure)
        if res.stop == "rejected":
            return self._finish("rejected", f"stopped: {res.text}")
        if res.ok:
            self.status[node.id] = "skipped" if res.skipped else "passed"
            if self.replay_until == node.id:
                self.replay_until = None
            return None
        self.status[node.id] = "failed"
        if res.escalate_user:
            self.forced = (_ESCALATE, f"{node.id}: {res.failure.to_text(200) if res.failure else res.text} -> ask the user (never guess)")
            self.replay_until = None
            return None
        if not self._recover(node, res):
            self.replay_until = None  # Claude decides: retry with a change, replan, ask, or report
        return None

    def _recover(self, node: SubtaskNode, res: StepResult) -> bool:
        """R2: follow the first matching authored recovery edge with budget left."""
        assert self.graph is not None
        keys = {"any", node.gate or ""}
        if res.gate is not None:
            keys |= {res.gate.gate_id, res.gate.failure_code or ""}
        order = self._order()
        for e in node.recovery:
            k = (node.id, e.goto)
            if e.on not in keys or self.recovery_used.get(k, 0) >= e.max_times:
                continue
            self.recovery_used[k] = self.recovery_used.get(k, 0) + 1
            gi, ni = order.index(e.goto), order.index(node.id)
            by_id = {n.id: n for n in self.graph.nodes}
            if by_id[e.goto].tool == "ask_user":  # escalation edge: ask, then the failed node again; nothing is skipped
                fail = res.failure.to_text(200) if res.failure else res.text
                self.forced = (_ESCALATE, f"{node.id}: {fail} -> ask the user (recovery edge to {e.goto}), then retry {node.id}")
                self.replay_until = None
            elif gi > ni:  # forward: the failed node counts as handled only if the goto node checks the same fact on the
                # same object (find -> search); the nodes between (ungated, no motion: static_check) are skipped
                if same_check(node, by_id[e.goto]):
                    self.status[node.id] = "recovered"
                for i in order[ni + 1: gi]:
                    self.status[i] = "skipped"
                self.replay_until = None
            else:  # backward: replay goto .. failed node without Claude where the inputs are complete
                for i in order[gi:]:
                    self.status.pop(i, None)
                self.replay_until = node.id
            txt = f"recovery edge {node.id} --{e.on}--> {e.goto} ({self.recovery_used[k]}/{e.max_times})"
            self.ev.note(self.turn, txt)
            self._feedback(node.id, "recovery", True, txt)
            return True
        return False

    def _finish(self, status: Status, summary: str, success: bool = False) -> LoopOutcome:
        out = LoopOutcome(status=status, success=success, summary=summary[:500], turns=self.turn, motions=self.steps.n_motions,
                          graph_version=self.graph.version if self.graph else 0, replans=self.guard.replans, questions=self.questions,
                          steps=[h.to_text(self.cfg.context.step_text_max_chars) for h in self.history], gate_log=str(self.gate_log.path))  # fmt: skip
        self.ev.finish(status, success, summary, {"turns": out.turns, "motions": out.motions, "graph_version": out.graph_version,
                                                  "replans": out.replans, "questions": out.questions,
                                                  "gate_verdicts": len(self.gate_log.read())})  # fmt: skip
        return out


async def run_task(task: str, deps: LoopDeps, run_dir: str | Path, events: LoopEvents | None = None) -> LoopOutcome:
    """Run one task with the config files (``configs/taskloop.yaml`` + ``configs/taskloop_loop.yaml``).

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.taskloop import fakes
        >>> from agentic_humanoids.taskloop.brain import ScriptedBrain
        >>> deps = LoopDeps(fakes.FakePerceiver(), fakes.FakeStateReader(), fakes.FakeMotionGenerator(), fakes.FakeExecutor(),
        ...                 fakes.FakeHandActuator(), fakes.FakeUserAsker(),
        ...                 ScriptedBrain([{"tool": "report_infeasible", "args": {"reason": "no such object here"}}]))
        >>> asyncio.run(run_task("fly", deps, tempfile.mkdtemp())).status
        'infeasible'
    """
    return await TaskLoop(deps, run_dir, load_taskloop_config(), load_loop_config(), events).run(task)
