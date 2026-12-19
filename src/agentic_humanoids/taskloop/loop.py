"""The generic task loop: ONE flow for any typed task. Claude declares a plan graph, code checks it, Claude advances
it node by node through the fixed tool catalogue, code runs each tool with its limits, gates, retries and approvals.
The agent plans and recovers ON ITS OWN: it never asks the user and it never stops on a task failure.

Cycle of a targeted motion (e.g. "reach the bottle"): perceive (+ explore when not found) -> stance / reachable?
(R5, R7: else walk) -> DreamControl generation -> approval card + SONIC stream (R8 monitors) -> verify (R4 HERO: FK
palm vs re-perceived target) -> correct (own IK below ``hero.ik_max_m``, else regenerate with the shifted goal) until
within tolerance or the gate budget is spent.

How a run ends: ``done`` (success: every main-path gate passed), ``rejected`` (the user rejected a motion card; the
UI's Stop button cancels the run from outside), ``safety_stop`` (a state the robot cannot continue from: a fall, a
soft stop that was the controller's exit, a controller fault) or ``error`` (a component is a stub; the planner LLM is
unreachable after ``autonomy.brain_retries``). NOTHING ELSE ends it: there is no "infeasible", "budget" or
"escalated" outcome (``strategy_cap`` exists only with the opt-in ``autonomy.max_strategies``).

Failure handling, innermost first:

1. authored retries inside a step (:mod:`.steps`: locate retries, self-disambiguation, the C2 correct loop, the back
   off after a missed grasp);
2. the plan's recovery edges (R2), run by code without a Claude turn where the inputs are complete: a self edge
   retries the node; an edge to a RECOVERY BRANCH runs that node, then retries the failed node (or counts it as
   recovered when the branch proves the same fact); an edge to an earlier main node replays the main path from it;
3. Claude: the failed node again with a change, or a replan (``plan_graph``; it must change what is executed). When a
   step's local retries are spent (identical failures, a gate budget) the loop REQUIRES a replan;
4. **strategy reset** when a per-strategy budget is spent (wall clock, Claude turns, replans, refused plans, refused
   replies) or Claude calls ``reflect``: the loop writes a REFLECT summary of everything tried, stands the robot up
   if it is crouched, forgets everything perceived and planned, takes a fresh look, restarts every counter and
   requires a plan whose execution fingerprint differs from every earlier plan (R12 at the plan level). The Plan
   panel shows it as the next plan version with the reason ``strategy N: ...``.

Research patterns (``internal/reports`` harness report) and where they live in this loop:

* **R1 GaP typed plan graph**: no motion before an accepted ``plan_graph`` (:func:`static_check`, every issue with
  how to fix it); the accepted-plan result shows Claude the EXECUTION ORDER (main path + recovery branches); a replan
  is a revised graph, re-checked; only accepted, changed replans count against ``retries.max_replans``.
* **R2 BT / GaP authored local recovery**: see 1 and 2 above.
* **R3 Inner Monologue**: after every step Claude gets the step's success / failure, its GATE VERDICT (measured value
  vs threshold, score scale) and the scene as short text.
* **R6 REFLECT**: failures reach Claude as ``FAIL <gate> [code]: measured vs threshold; tried; likely; next``; a
  strategy reset adds the summary of the whole strategy.
* **R9 self-verification** (KnowNo's doubt, resolved by sensing): an ambiguous / low-confidence detection is settled
  by code (merge of duplicate detections, a second look, Claude vision) or by an explore move; never by a question.
* **R10 CaP-X context hygiene**: fixed catalogue (anything else is refused), text visual diffs instead of images,
  history folded by ``summarize_history`` within ``context.max_history_chars``.
* **R12 retry must change something**: :class:`RetryGuard` (identical request refused, per-gate cap, identical
  failure codes -> a required replan); an unchanged replan and a repeated strategy are refused by fingerprint.
* **R13**: every gate verdict in ``<run>/gate_verdicts.jsonl`` (with the strategy number).
* Every robot motion goes through the Executor / HandActuator, which always ask an approval card
  (``moves_robot=True``); a rejection is the user's stop.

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
    >>> out.status, out.success, out.motions, len(ex.calls), out.strategies
    ('done', True, 2, 2, 1)
    >>> print(brain.prompts[1].user.split("Steps so far (newest last):")[1].split("Allowed")[0].strip())
    plan plan_graph OK: plan v1 accepted (strategy 1). EXECUTION ORDER: MAIN PATH (runs in this order): find:locate -> reach:dc_motion -> end:done
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from agentic_humanoids.schemas.base import AHModel
from agentic_humanoids.taskloop.brain import Brain, BrainError, BrainPrompt, ToolCall, system_prompt
from agentic_humanoids.taskloop.catalogue import ALIASES, MOTION_TOOLS, clip_strings, tool_names
from agentic_humanoids.taskloop.config import TaskloopConfig, load_taskloop_config
from agentic_humanoids.taskloop.gates import gate_line
from agentic_humanoids.taskloop.graph import same_check
from agentic_humanoids.taskloop.interfaces import (TOOLS, GateLog, RetryGuard, StepFeedback, SubtaskNode, TaskGraph, stance_check,
                                                   static_check, summarize_history, validate_tool_call)  # fmt: skip
from agentic_humanoids.taskloop.loop_config import LoopConfig, load_loop_config
from agentic_humanoids.taskloop.loop_events import LoopEvents
from agentic_humanoids.taskloop.steps import Steps, StepResult

__all__ = ["TaskLoop", "LoopDeps", "LoopOutcome", "run_task"]

log = logging.getLogger(__name__)

Status = Literal["done", "rejected", "safety_stop", "strategy_cap", "error"]
#: node states counted as finished for ``done``
_FINISHED = ("passed", "skipped", "recovered")
#: tools whose finished node may stay finished across a replan only while the robot is still in the state they left
_PHYSICAL = ("dc_motion", "ik_correct", "ground_reach", "rise", "hand")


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
    """How the run ended (``status``: see the module docstring), with the strategies tried and their REFLECT notes.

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
    strategies: int = 1
    reflections: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)
    gate_log: str | None = None


class TaskLoop:
    """One task (see the module docstring). ``run_dir`` gets the gate log; ``clock`` drives the per-strategy wall
    clock, ``wall`` the target freshness (``TargetObs.stamp``).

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
        self.clock = clock
        self.gate_log = GateLog(self.run_dir / self.cfg.logging.gate_log)
        self.guard = RetryGuard(self.cfg, clock=clock)
        self.steps = Steps(deps.perceiver, deps.state, deps.generator, deps.executor, deps.hands, deps.monitor, cfg=self.cfg,
                           lcfg=self.lcfg, events=self.ev, gate_log=self.gate_log, guard=self.guard, wall=wall, lidar=deps.lidar,
                           grasp_planner=deps.grasp_planner)  # fmt: skip
        self.graph: TaskGraph | None = None
        self.status: dict[str, str] = {}
        self.history: list[StepFeedback] = []
        self.must_replan: str | None = None  # why Claude must send a changed plan now (a step's local retries are spent)
        self.plan_pending = False  # after a strategy reset: the old plan is over, a different one is required
        self.replay_until: str | None = None
        self.branch: list[tuple[str, str]] = []  # recovery branches being run: (branch node, the node whose failure led to it)
        self.recovery_used: dict[tuple[str, str], int] = {}
        self.invalid = self.plan_rejections = self.questions = self.turn = self.s_turns = self.replans = 0
        self.step_errors = 0  # steps in a row that RAISED (safety.max_step_errors: a broken component, not a task failure)
        self.strategy = 1
        self.reflections: list[str] = []
        self.prints: set[str] = set()  # execution fingerprints of this strategy's accepted plans
        self.old_prints: set[str] = set()  # ... of every earlier strategy's (a new plan must differ from all of them)
        self.last_refusal = ""
        self._hist0 = 0  # history index where this strategy began
        self.task = ""
        self._sent_system = False

    # ------------------------------------------------------------------ public
    async def run(self, task: str) -> LoopOutcome:
        """Run the task to an end: ``done``, ``rejected``, ``safety_stop`` or ``error`` (``strategy_cap`` only with
        ``autonomy.max_strategies``); a task failure never ends it (module docstring).

        Example: see the module docstring.
        """
        self.task = self.steps.task = task
        self.ev.state("running", "task loop: Claude plans the task graph")
        try:
            while True:
                out = await self._budget()
                if out is not None:
                    return out
                node = self._current()
                if node is not None and self._auto(node):
                    out = await self._dispatch(ToolCall(tool=node.tool, args={}, reasoning="authored step (no Claude turn)"), node, "loop")
                else:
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
        """The node to run next: the innermost open recovery branch, else the first unfinished main-path node. A
        recovery branch never runs in order (only through :meth:`_recover`)."""
        if self.graph is None or self.plan_pending:
            return None
        if self.branch:
            return self.graph.node(self.branch[-1][0])
        for i in self.graph.main_order():
            if self.status.get(i) not in _FINISHED:
                return self.graph.node(i)
        return None

    def _auto(self, node: SubtaskNode) -> bool:
        """Run the node without a Claude turn: authored recovery (a branch, a replay) or ``auto_advance`` (GaP runtime
        mode). Never a failed node (Claude decides what changes), never with incomplete inputs (Claude fills them)."""
        if self.must_replan is not None or node.tool == "done" or self.status.get(node.id) == "failed":
            return False
        if validate_tool_call(node.tool, node.inputs):
            return False  # inputs incomplete (e.g. explore hypotheses): Claude fills them
        in_branch = bool(self.branch) and self.branch[-1][0] == node.id
        return self.replay_until is not None or in_branch or self.lcfg.turns.auto_advance

    def _allowed(self, node: SubtaskNode | None) -> list[str]:
        sense = ["lidar"] if self.d.lidar is not None else []  # read-only sensing, any time a plan may be made or run
        if self.graph is None or self.plan_pending:
            return ["plan_graph"] + sense
        if self.must_replan is not None:
            return ["plan_graph", "reflect"]
        always = ["plan_graph", "reflect"] + (["ask_user"] if self.cfg.autonomy.ask_user else [])
        out = ([node.tool] if node is not None else ["done"]) + always + sense
        return list(dict.fromkeys(out))  # a lidar node: offered once

    # ------------------------------------------------------------------ Claude
    def _graph_text(self) -> str:
        if self.graph is None:
            return "Plan: none yet. Declare it with plan_graph before anything else (no motion before an accepted graph)."
        if self.plan_pending:
            return f"Plan: none for strategy {self.strategy} yet (the plans of the earlier strategies are over)."
        cur = self._current()
        rec = self.graph.recovery_only()

        def line(i: str) -> str:
            n = self.graph.node(i)  # type: ignore[union-attr]
            st = "CURRENT" if cur is not None and n.id == cur.id else self.status.get(i, "pending" if i not in rec else "idle")
            return f"  [{st}] {n.id}: {n.tool} {json.dumps(n.inputs, separators=(',', ':'))}" + (f" gate {n.gate}" if n.gate else "")

        head = f"Plan v{self.graph.version}, strategy {self.strategy}" + (f" (last revision: {self.graph.revisions[-1]})" if self.graph.revisions else "")
        lines = [head + ". MAIN PATH (runs in this order):"] + [line(i) for i in self.graph.main_order()]
        if rec:
            lines += ["RECOVERY BRANCHES (never run in order; only when a recovery edge to them fires):"] + [line(n.id) for n in self.graph.nodes if n.id in rec]
        edges = self.graph.edge_lines(self.recovery_used)
        if edges:
            lines += ["RECOVERY EDGES (what code does when a node fails, without asking you, while tries are left):"] + edges
        return "\n".join(lines)

    def _reflections_text(self) -> str:
        keep: list[str] = []
        left = self.cfg.autonomy.max_reflections_chars
        for r in reversed(self.reflections):  # newest first within the budget
            if len(r) + 1 > left and keep:
                break
            keep.append(r[:left])
            left -= len(r) + 1
        dropped = len(self.reflections) - len(keep)
        return ("" if not dropped else f"[{dropped} older strategy summaries dropped]\n") + "\n".join(reversed(keep))

    def _prompt(self, node: SubtaskNode | None) -> BrainPrompt:
        allowed = self._allowed(node)
        parts = [f"Task: {self.task}"]
        if self.reflections:
            parts.append("REFLECT (earlier strategies: everything tried and why it ended; do not repeat them):\n" + self._reflections_text())
        parts.append(self._graph_text())
        if self.plan_pending:
            parts.append(f"NEW STRATEGY REQUIRED (strategy {self.strategy}): send plan_graph with a strategy that DIFFERS from every earlier "
                         "plan in what it executes (another viewpoint, stance, hand, grasp type, reach kind, order). Everything "
                         "perceived before was dropped; the fresh look is in the steps below.")  # fmt: skip
        elif self.must_replan is not None:
            parts.append(f"REPLAN REQUIRED: {self.must_replan}. Send plan_graph that does the failed part DIFFERENTLY (it is compared "
                         "with the current plan; an unchanged plan is refused), or reflect to start a new strategy from a fresh look.")  # fmt: skip
        elif node is not None:
            where = f" (recovery branch after {self.branch[-1][1]} failed)" if self.branch and self.branch[-1][0] == node.id else ""
            failed = (" It FAILED on the last try: call it again WITH A CHANGE (see its FAIL line), or replan." if self.status.get(node.id) == "failed"
                      else "")  # fmt: skip
            parts.append(f"Current node: {node.id}{where} -> call {node.tool} (its inputs are used; add or adjust arguments, but "
                         f"change the object only with a replan).{failed}")  # fmt: skip
        else:
            parts.append("Every main-path node finished: call done (or plan_graph to extend the plan).")
        scene = self.steps.scene()
        parts.append("Scene: " + ("; ".join(f"{k}: {v}" for k, v in scene.items()) if scene else "nothing located yet"))
        if self.history:
            parts.append("Steps so far (newest last):\n" + summarize_history(self.history, self.cfg))
        parts.append(f"Allowed tools now: {', '.join(allowed)}")
        parts.append(f"Budget of strategy {self.strategy}: turn {self.s_turns + 1}/{self.lcfg.turns.max_turns}, replans {self.guard.replans}/"
                     f"{self.cfg.retries.max_replans}, {self.guard.elapsed_s():.0f}/{self.cfg.retries.wall_clock_s:g} s. A spent budget starts a "
                     "new strategy from a fresh look; the run never ends on a failure.")  # fmt: skip
        parts.append('Reply with one JSON object: {"tool": ..., "args": {...}, "reasoning": ...}')
        return BrainPrompt(task=self.task, turn=self.turn, user="\n".join(parts), allowed=allowed, node_id=node.id if node else None)

    async def _ask(self, node: SubtaskNode | None) -> ToolCall | LoopOutcome | None:
        p = self._prompt(node)
        b = self.d.brain
        system = None if self._sent_system else (getattr(b, "system", None) or system_prompt(self.cfg))
        self.ev.prompt(self.turn, p.user, system, p.allowed, getattr(b, "name", None), getattr(b, "model", None))
        self._sent_system = True
        self.ev.state("running", f"Claude turn {self.turn + 1}, strategy {self.strategy}" + (f" (node {node.id})" if node else ""))
        a = self.cfg.autonomy
        call = None
        for k in range(a.brain_retries + 1):
            try:
                call = await b.decide(p)
                break
            except BrainError as e:  # the planner itself is unreachable: retry, then the run ends as an error
                if not getattr(e, "retryable", True) or k >= a.brain_retries:
                    return self._finish("error", f"the planner (LLM) is unavailable: {e}")
                self.ev.note(self.turn, f"planner call failed ({e}); retry {k + 1}/{a.brain_retries} in {a.brain_retry_wait_s:g} s")
                await asyncio.sleep(a.brain_retry_wait_s)
            except (ValueError, ValidationError) as e:
                self.turn += 1
                self.s_turns += 1
                self._invalid(f"reply not understood ({e}); reply with one JSON tool call")
                return None
        assert call is not None
        self.turn += 1
        self.s_turns += 1
        self.ev.said(self.turn, f"{call.tool} {json.dumps(call.args, separators=(',', ':'), default=str)[:1500]}", call.reasoning or None)
        return call

    def _feedback(self, node_id: str, tool: str, ok: bool, text: str, failure: Any = None, gate: Any = None) -> None:
        self.history.append(StepFeedback(node_id=node_id, tool=tool, ok=ok, text=text[:900], scene=self.steps.scene(), failure=failure,
                                         gate=gate_line(gate) if gate is not None else None))  # fmt: skip

    def _invalid(self, msg: str) -> None:
        """A refused reply: Claude reads why; ``turns.max_invalid_replies`` in a row start a new strategy
        (:meth:`_budget`), they never end the run."""
        self.invalid += 1
        self.last_refusal = msg[:300]
        self._feedback("-", "refused", False, msg)
        self.ev.note(self.turn, f"refused: {msg}")

    # ------------------------------------------------------------------ strategies
    async def _budget(self) -> LoopOutcome | None:
        """D5: a spent per-strategy budget starts a new strategy (never an end)."""
        r, t = self.cfg.retries, self.lcfg.turns
        if self.guard.elapsed_s() > r.wall_clock_s:
            why = f"the strategy's wall clock {r.wall_clock_s:g} s is spent"
        elif self.s_turns >= t.max_turns:
            why = f"{t.max_turns} Claude turns used in this strategy"
        elif self.invalid >= t.max_invalid_replies:
            why = f"{self.invalid} refused replies in a row; last: {self.last_refusal}"
        elif self.plan_rejections >= t.max_plan_attempts:
            why = f"no acceptable plan after {self.plan_rejections} refused plans; last: {self.last_refusal}"
        else:
            return None
        return await self._new_strategy(why)

    def _reflect_text(self, why: str, note: str) -> str:
        """R6 REFLECT of one whole strategy: why it ended, its plan with the node states, the distinct failures."""
        lines = [f"Strategy {self.strategy} ended: {why}."]
        if note:
            lines.append(f"  Claude's reflection: {note}")
        if self.graph is not None and not self.plan_pending:
            lines.append("  plan: " + " -> ".join(f"{i}:{self.graph.node(i).tool}[{self.status.get(i, 'not run')}]" for i in self.graph.main_order()))
            rec = [n for n in self.graph.nodes if n.id in self.graph.recovery_only() and self.status.get(n.id)]
            if rec:
                lines.append("  recovery branches run: " + ", ".join(f"{n.id}:{n.tool}[{self.status[n.id]}]" for n in rec))
        fails: list[str] = []
        for h in self.history[self._hist0:]:
            if h.failure is not None:
                ln = f"{h.node_id} {h.tool}: {h.failure.to_text(260)}"
                if ln not in fails:
                    fails.append(ln)
        if fails:
            lines.append("  failures: " + " || ".join(fails[-6:]))
        return "\n".join(lines)[:1400]

    async def _new_strategy(self, why: str, note: str = "", cid: str | None = None) -> LoopOutcome | None:
        """STRATEGY RESET (module docstring, 4): REFLECT summary, stand up if crouched, forget what was perceived and
        planned, new budgets, a fresh look at the task's objects; the next plan must differ from every earlier one."""
        summary = self._reflect_text(why, note)
        self.reflections.append(summary)
        self.old_prints |= self.prints
        self.prints = set()
        cap = self.cfg.autonomy.max_strategies
        if cid is None:
            cid = self.ev.tool_start(self.turn, "reflect", {"strategy": self.strategy, "why": why[:300]}, by="loop")
        if cap and self.strategy >= cap:
            self.ev.tool_result(cid, self.turn, "reflect", False, summary, "STRATEGY_CAP")
            return self._finish("strategy_cap", f"{cap} strategies tried (autonomy.max_strategies); last: {why}")
        nxt = self.strategy + 1
        self.ev.state("running", f"strategy {nxt}: reset ({why[:120]}): stand up, fresh look, a different plan")
        _, stop = await self.steps.reset_posture(cid)
        if stop is not None:
            self.ev.tool_result(cid, self.turn, "reflect", False, stop.text, rejected=stop.stop == "rejected")
            return self._finish("rejected" if stop.stop == "rejected" else "safety_stop", f"stopped: {stop.text}")
        objects = list(dict.fromkeys(n.obj for n in (self.graph.nodes if self.graph else []) if n.obj))
        self.strategy = nxt
        self.guard = RetryGuard(self.cfg, clock=self.clock)
        self.steps.new_strategy(self.guard, nxt)
        self.status, self.branch, self.replay_until, self.recovery_used = {}, [], None, {}
        self.must_replan = None
        self.invalid = self.plan_rejections = self.s_turns = 0
        self.plan_pending = self.graph is not None
        self._hist0 = len(self.history)
        self.ev.tool_result(cid, self.turn, "reflect", True, summary)
        self.ev.note(self.turn, f"strategy {nxt} starts: {why}")
        self._feedback("strategy", "reset", True, f"STRATEGY {nxt - 1} ENDED ({why}). Strategy {nxt} starts: everything perceived and "
                       "planned was dropped, the budgets restart, a fresh look follows; a DIFFERENT plan is required.")  # fmt: skip
        for phrase in objects:  # the fresh look: a locate of each object of the old plan, with its C0 verdict
            node = SubtaskNode(id="fresh_look", tool="locate", inputs={"object": phrase}, gate="C0_target_fresh")
            c2 = self.ev.tool_start(self.turn, "locate", {"object": phrase, "why": f"fresh look of strategy {nxt}"}, by="loop")
            try:
                res = await self.steps.locate(c2, node, {"object": phrase})
            except NotImplementedError:
                raise
            except Exception as e:  # noqa: BLE001 - a failed look is a line for Claude, never the end of the run
                self.ev.tool_result(c2, self.turn, "locate", False, f"fresh look failed: {type(e).__name__}: {e}"[:300], "PERCEPTION_ERROR")
                self._feedback("fresh_look", "locate", False, f"fresh look of '{phrase}' failed: {type(e).__name__}: {e}"[:300])
                continue
            self.ev.tool_result(c2, self.turn, "locate", res.ok, res.text, res.failure.failure_code if res.failure else None)
            self._feedback("fresh_look", "locate", res.ok, res.text, res.failure, res.gate if res.ok else None)
        return None

    # ------------------------------------------------------------------ dispatch
    async def _dispatch(self, call: ToolCall, node: SubtaskNode | None, by: str) -> LoopOutcome | None:
        name = ALIASES.get(call.tool, call.tool)
        ask_ok = self.cfg.autonomy.ask_user
        if name == "ask_user" and not ask_ok:
            self._invalid("ask_user is not available: there is nobody to ask. Settle it by sensing (locate, an explore move to another "
                          "viewpoint) or change the plan (plan_graph)")  # fmt: skip
            return None
        if name not in TOOLS:
            self._invalid(f"unknown tool {call.tool!r}: the catalogue is {', '.join(tool_names(ask_ok))} (no other tools, no code)")
            return None
        args, clipped = clip_strings(name, call.args)
        if clipped:  # an over-long text is shortened, never a refusal
            self.ev.note(self.turn, "; ".join(clipped))
        allowed = self._allowed(node)
        if name not in allowed and (self.graph is None or self.plan_pending or self.must_replan is not None):
            why = ("declare the plan first with plan_graph (R1: no motion before an accepted graph)" if self.graph is None else
                   f"strategy {self.strategy} has no plan yet: send plan_graph (a different strategy)" if self.plan_pending else
                   f"a changed plan is required ({self.must_replan})")  # fmt: skip
            self._invalid(f"{name} refused: {why}; allowed now: {', '.join(allowed)}")
            return None
        if name == "plan_graph":
            return await self._plan(args)
        if name == "lidar":  # read-only, any time; also completes the current node when that node is a lidar read
            return await self._lidar(args, node if node is not None and node.tool == "lidar" else None)
        if name in ("ask_user", "reflect"):
            issues = validate_tool_call(name, args)
            if issues:
                self._invalid("; ".join(issues))
                return None
            if name == "ask_user":
                return await self._ask_user(args)
            self.invalid = 0
            cid = self.ev.tool_start(self.turn, "reflect", args)
            note = args["reason"] + (f"; next: {args['next']}" if args.get("next") else "")
            return await self._new_strategy(f"Claude's reflect on {args.get('gate') or 'the approach'}", note, cid)
        if node is None:
            if name == "done":
                return self._done(args)
            self._invalid("every main-path node finished: call done, or plan_graph to extend the plan")
            return None
        if name != node.tool:
            self._invalid(f"{name} refused: the current node {node.id} is a {node.tool} call; revise the plan (plan_graph) to do something else")
            return None
        if node.obj and isinstance(args.get("object"), str) and args["object"].strip().lower() != node.obj.lower():
            self._invalid(f"object {args['object']!r} differs from node {node.id}'s {node.obj!r}: replan to change it")
            return None
        args = {**node.inputs, **args}
        issues = validate_tool_call(name, args)
        if issues:
            self._invalid("; ".join(issues))
            return None
        self.invalid = 0
        if name == "done":
            return self._done(args, node)
        return await self._run_node(node, args, by)

    def _still_true(self, n: SubtaskNode) -> bool:
        """May a finished node stay finished across a replan? Only while the robot is still in the state it left
        (a grasp that still holds, a crouch that is still a crouch); sensing / planning nodes always (stale targets
        are re-located automatically)."""
        st = self.steps
        hand = n.inputs.get("hand")
        if n.tool == "hand":
            grasp = n.inputs.get("action") in ("grasp", "close")
            return bool(st.holding.get(hand)) == grasp if hand else False
        if n.tool == "ground_reach":
            return any(st.crouched.values())
        if n.tool == "rise":
            return any(st.holding.values()) and not any(st.crouched.values())
        if n.tool in _PHYSICAL:  # a reach / correction: only as part of a grasp that still holds
            return any(st.holding.values())
        return True

    def _graph_dump(self, graph: TaskGraph) -> dict[str, Any]:
        """The accepted graph for the Plan panel: every node with its resolved ``role`` and ``after`` (a recovery
        branch depends on nothing: it runs through its edge), plus the execution order as text."""
        d = graph.model_dump(mode="json")
        rec = graph.recovery_only()
        for n in d["nodes"]:
            n["role"] = "recovery" if n["id"] in rec else "main"
            n["after"] = graph.deps(n["id"])
        d["execution"] = graph.execution_text()
        return d

    async def _plan(self, args: dict[str, Any]) -> LoopOutcome | None:
        cid = self.ev.tool_start(self.turn, "plan_graph", {"task": args.get("task"), "nodes": len(args.get("nodes") or [])})
        issues = [str(i) for i in validate_tool_call("plan_graph", args)]
        graph = None
        first = self.graph is None
        if not issues:
            try:
                nodes = [SubtaskNode.model_validate(n) for n in args["nodes"]]
            except ValidationError as e:
                issues = [f"BAD_NODE: {x['loc']}: {x['msg']}" for x in e.errors()][:8]
            else:
                reason = str(args.get("reason") or "replan")
                if self.graph is None:
                    graph = TaskGraph(task=self.task, nodes=nodes, strategy=self.strategy)
                elif self.plan_pending:
                    graph = self.graph.revised(nodes, f"strategy {self.strategy}: {reason}", strategy=self.strategy)
                else:
                    graph = self.graph.revised(nodes, reason)
                held = {h for h, v in self.steps.holding.items() if v}
                issues = [str(i) for i in static_check(graph, known_objects=set(self.steps.targets), cfg=self.cfg, holding=held)]
                if not issues:
                    fp = graph.fingerprint()
                    if fp in self.old_prints:
                        issues = ["IDENTICAL_STRATEGY: this plan executes exactly like a plan of an earlier strategy that ended without "
                                  "success (see REFLECT). Change WHAT is done: another viewpoint or stance before the reach, the other "
                                  "hand, another grasp type or reach kind, a different order or recovery"]  # fmt: skip
                    elif not first and not self.plan_pending and fp == self.graph.fingerprint():  # type: ignore[union-attr]
                        issues = [f"REPLAN_NO_CHANGE: this plan executes exactly like the current plan v{self.graph.version} (same tools, "  # type: ignore[union-attr]
                                  "inputs, gates and recovery edges; ids and wording do not count). To go on, call the current node's "
                                  "tool; to recover, change what is executed"]  # fmt: skip
        if issues:
            self.plan_rejections += 1
            self.last_refusal = "; ".join(issues)[:300]
            txt = (f"plan REFUSED by the static check ({len(issues)} issue(s); a refused plan costs no replan, fix exactly these and "
                   "resend): " + "; ".join(issues))  # fmt: skip
            self.ev.stage(cid, "plan_graph", "plan", "failed", txt, "static check (R1)")
            self.ev.tool_result(cid, self.turn, "plan_graph", False, txt, "PLAN_REFUSED")
            self._feedback("plan", "plan_graph", False, txt)
            return None
        assert graph is not None
        replan = not first and not self.plan_pending
        if replan and not self.guard.replan():  # D3: only accepted, changed replans are counted; spent = a new strategy
            txt = f"{self.cfg.retries.max_replans} replans spent in strategy {self.strategy}: a new strategy starts from a fresh look"
            self.ev.tool_result(cid, self.turn, "plan_graph", False, txt, "REPLANS_SPENT")
            self._feedback("plan", "plan_graph", False, txt)
            return await self._new_strategy(f"{self.cfg.retries.max_replans} replans spent")
        keep: dict[str, str] = {}
        if replan:
            self.replans += 1
            self.guard.new_plan()
            old = {n.id: n for n in self.graph.nodes}  # type: ignore[union-attr]
            by_id = {n.id: n for n in graph.nodes}
            for i in graph.main_order():  # the unchanged, finished, still-true PREFIX of the main path stays finished
                n = by_id[i]
                if not (i in old and self.status.get(i) in _FINISHED and old[i].tool == n.tool and old[i].inputs == n.inputs
                        and self._still_true(n)):  # fmt: skip
                    break
                keep[i] = self.status[i]
        self.graph, self.status = graph, keep
        self.replay_until, self.branch, self.must_replan, self.plan_pending, self.recovery_used = None, [], None, False, {}
        self.prints.add(graph.fingerprint())
        self.plan_rejections = self.invalid = 0
        self.steps.graph_version = graph.version
        order = graph.execution_text()
        txt = f"plan v{graph.version} accepted (strategy {self.strategy}). EXECUTION ORDER:\n{order}"
        self.ev.stage(cid, "plan_graph", "plan", "ok", txt, "static check (R1)",
                      {"nodes": len(graph.nodes), "version": graph.version, "strategy": self.strategy})  # fmt: skip
        self.ev.tool_result(cid, self.turn, "plan_graph", True, txt, data={"graph": self._graph_dump(graph)})
        rec, n_edges = graph.recovery_only(), sum(len(n.recovery) for n in graph.nodes)
        self._feedback("plan", "plan_graph", True, f"plan v{graph.version} accepted (strategy {self.strategy}). EXECUTION ORDER: "
                       + order.splitlines()[0] + (f"; {len(rec)} recovery branch(es) ({', '.join(sorted(rec))}) run only when their edge "
                                                  "fires" if rec else "")
                       + (f"; {n_edges} recovery edge(s): the plan above says what each does" if n_edges else ""))  # fmt: skip
        return None

    async def _lidar(self, args: dict[str, Any], node: SubtaskNode | None = None) -> LoopOutcome | None:
        """The read-only ``lidar`` tool. As a plan node (``node``) it never blocks the plan: a read passes the node,
        no LiDAR in the run or a failed read skips it with the reason (the robot did not move either way)."""
        issues = validate_tool_call("lidar", args)
        if issues:
            self._invalid("; ".join(issues))
            return None
        if self.d.lidar is None and node is None:
            self._invalid("lidar refused: no LiDAR in this run (dry run, or robot_io.lidar false)")
            return None
        self.invalid = 0
        cid = self.ev.tool_start(self.turn, "lidar", args)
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

    async def _ask_user(self, a: dict[str, Any]) -> LoopOutcome | None:
        """``ask_user`` (only with ``autonomy.ask_user``): a question card; the answer is a line for Claude. No answer
        or a spent question budget never ends the task: Claude goes on by sensing."""
        if self.questions >= self.lcfg.turns.max_user_questions:
            self._invalid(f"ask_user refused: {self.questions} questions already asked; settle it by sensing or change the plan")
            return None
        self.questions += 1
        cid = self.ev.tool_start(self.turn, "ask_user", a)
        ev = {"evidence": a["evidence"]} if a.get("evidence") else None
        ans = await self.d.asker.ask(a["question"], a.get("options"), ev)
        self.invalid = 0
        if ans is None or not str(ans).strip():
            self.ev.tool_result(cid, self.turn, "ask_user", False, "no answer", "NO_ANSWER")
            self._feedback("ask", "ask_user", False, f"no answer to: {a['question']} (go on by sensing; do not ask again)")
            return None
        self.ev.tool_result(cid, self.turn, "ask_user", True, f"user: {ans}")
        self._feedback("ask", "ask_user", True, f"user answered {ans!r} to: {a['question']}")
        return None

    def _done(self, args: dict[str, Any], node: SubtaskNode | None = None) -> LoopOutcome | None:
        assert self.graph is not None
        by_id = {n.id: n for n in self.graph.nodes}
        open_ = [i for i in self.graph.main_order() if not TOOLS[by_id[i].tool].terminal and self.status.get(i) not in _FINISHED]
        if open_:
            self._invalid(f"done refused: main-path node(s) {', '.join(open_)} have not passed their gates")
            return None
        order = self._order()
        unproven = [i for k, i in enumerate(order) if self.status.get(i) == "recovered" and (by_id[i].tool in MOTION_TOOLS or by_id[i].gate)
                    and not any(self.status.get(j) == "passed" and same_check(by_id[i], by_id[j]) for j in order[k + 1:])]  # fmt: skip
        if unproven:
            self._invalid(f"done refused: recovered node(s) {', '.join(unproven)} have no later node that passed the same gate")
            return None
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
            res = self.steps._fail(g, bad, bad, "run (or re-run, through a recovery edge) the node that makes it true, then this one")
        else:
            try:
                res = await getattr(self.steps, node.tool)(cid, node, args)
                self.step_errors = 0
            except NotImplementedError:
                raise
            except Exception as e:  # noqa: BLE001 - a step that crashed is a failed step for Claude, not the end of the task
                log.exception("step %s (%s) raised", node.id, node.tool)
                self.step_errors += 1
                why = f"{type(e).__name__}: {e}"[:300]
                g = self.steps._verdict(cid, node.gate or "motion_done", node.id, False, code="STEP_ERROR", note=why, source="task_loop")
                res = self.steps._fail(g, f"{node.tool} raised {why}", "an internal error in this step (traceback in the run log)",
                                       "call it again (a fresh look / new numbers), or reach the same goal another way")  # fmt: skip
                if self.step_errors >= self.lcfg.safety.max_step_errors:
                    self.ev.tool_result(cid, self.turn, node.tool, False, res.text, "STEP_ERROR")
                    return self._finish("error", f"{self.step_errors} steps in a row raised (safety.max_step_errors): a component is "
                                        f"broken; last: {node.tool} {why}")  # fmt: skip
        code = res.failure.failure_code if res.failure else None
        self.ev.tool_result(cid, self.turn, node.tool, res.ok, res.text, code, rejected=res.stop == "rejected",
                            data={"gate": res.gate.gate_id if res.gate else None, "skipped": res.skipped} if res.gate else None)  # fmt: skip
        self._feedback(node.id, node.tool, res.ok, res.text, res.failure, res.gate if res.ok else None)
        if res.stop == "rejected":
            return self._finish("rejected", f"stopped: {res.text}")
        if res.stop == "safety":
            return self._finish("safety_stop", res.text)
        if res.ok:
            self.status[node.id] = "skipped" if res.skipped else "passed"
            if self.branch and self.branch[-1][0] == node.id:  # a recovery branch finished: back to the node it serves
                _, src = self.branch.pop()
                if same_check(self.graph.node(src), node):  # type: ignore[union-attr]
                    self.status[src] = "recovered"  # the branch proved the same fact (an explore found what a locate missed)
                    self.replay_until = self.replay_until if self.branch else None
                else:
                    self.status.pop(src, None)  # retried without a Claude turn where its inputs are complete
                    self.replay_until = src
            elif self.replay_until == node.id:
                self.replay_until = None
            return None
        self.status[node.id] = "failed"
        if res.replan:  # the step's local retries are spent (R12): no authored edge may repeat it; Claude changes the plan
            self.must_replan = f"{node.id}: {res.failure.to_text(220) if res.failure else res.text}"
            self.replay_until = None
            self.ev.note(self.turn, f"replan required: {self.must_replan}")
            return None
        if not self._recover(node, res):
            self.replay_until = None  # Claude decides: the node again with a change, or a replan
        return None

    def _recover(self, node: SubtaskNode, res: StepResult) -> bool:
        """R2: follow the first matching authored recovery edge with budget left (``on`` matches the node's gate, the
        failed gate, the failure code or ``any``, whatever the letter case)."""
        assert self.graph is not None
        keys = {"any", (node.gate or "").lower()}
        if res.gate is not None:
            keys |= {res.gate.gate_id.lower(), (res.gate.failure_code or "").lower()}
        main = self.graph.main_order()
        by_id = {n.id: n for n in self.graph.nodes}
        for e in node.recovery:
            k = (node.id, e.goto)
            if e.on.lower() not in keys or self.recovery_used.get(k, 0) >= e.max_times or e.goto not in by_id:
                continue
            kind = self.graph.edge_kind(node.id, e.goto)
            if kind == "forward" and not same_check(node, by_id[e.goto]):
                continue  # a later main node that proves something else cannot stand in for this one (static check)
            self.recovery_used[k] = self.recovery_used.get(k, 0) + 1
            if kind == "retry":
                self.status.pop(node.id, None)
                self.replay_until = node.id
                what = f"retry {node.id}"
            elif kind == "branch":  # run the branch node; when it passes, _run_node retries / recovers this node
                self.status.pop(e.goto, None)
                self.branch.append((e.goto, node.id))
                what = f"run the recovery branch {e.goto}, then " + (f"{node.id} counts as recovered if it proves the same fact"
                                                                       if same_check(node, by_id[e.goto]) else f"retry {node.id}")  # fmt: skip
            elif kind == "replay":  # replay goto .. the failed main node without Claude where the inputs are complete
                gi = main.index(e.goto)
                root = self.branch[0][1] if self.branch else node.id  # the main node whose failure started this
                for i in main[gi:]:
                    self.status.pop(i, None)
                for b, _ in self.branch:
                    self.status.pop(b, None)
                self.branch = []
                self.replay_until = root if root in main and main.index(root) >= gi else e.goto
                what = f"replay the main path from {e.goto} to {self.replay_until}"
            else:  # forward to a later main node that checks the same fact; the ungated nodes between are skipped
                ni, gi = main.index(node.id), main.index(e.goto)
                self.status[node.id] = "recovered"
                for i in main[ni + 1: gi]:
                    self.status[i] = "skipped"
                self.replay_until = None
                what = f"{e.goto} stands in for {node.id}"
            txt = f"recovery edge {node.id} --{e.on}--> {e.goto} ({self.recovery_used[k]}/{e.max_times}): {what}"
            self.ev.note(self.turn, txt)
            self._feedback(node.id, "recovery", True, txt)
            return True
        return False

    def _finish(self, status: Status, summary: str, success: bool = False) -> LoopOutcome:
        out = LoopOutcome(status=status, success=success, summary=summary[:500], turns=self.turn, motions=self.steps.n_motions,
                          graph_version=self.graph.version if self.graph else 0, replans=self.replans, questions=self.questions,
                          strategies=self.strategy, reflections=list(self.reflections),
                          steps=[h.to_text(self.cfg.context.step_text_max_chars) for h in self.history], gate_log=str(self.gate_log.path))  # fmt: skip
        self.ev.finish(status, success, summary, {"turns": out.turns, "motions": out.motions, "graph_version": out.graph_version,
                                                  "replans": out.replans, "questions": out.questions, "strategies": out.strategies,
                                                  "gate_verdicts": len(self.gate_log.read())})  # fmt: skip
        return out


async def run_task(task: str, deps: LoopDeps, run_dir: str | Path, events: LoopEvents | None = None) -> LoopOutcome:
    """Run one task with the config files (``configs/taskloop.yaml`` + ``configs/taskloop_loop.yaml``).

    Example (a plan, then done; the scripted planner stands in for Claude):
        >>> import tempfile
        >>> from agentic_humanoids.taskloop import fakes
        >>> from agentic_humanoids.taskloop.brain import ScriptedBrain
        >>> from agentic_humanoids.taskloop.interfaces import TargetObs
        >>> t = TargetObs(phrase="cup", point_rb=(0.4, 0.0, 0.8), confidence=0.6, frame_id="f", stamp=0)
        >>> plan = {"task": "find the cup", "nodes": [{"id": "find", "tool": "locate", "inputs": {"object": "cup"},
        ...         "gate": "C0_target_fresh"}, {"id": "end", "tool": "done", "inputs": {"summary": "cup found"}}]}
        >>> deps = LoopDeps(fakes.FakePerceiver({"cup": [t]}), fakes.FakeStateReader(), fakes.FakeMotionGenerator(), fakes.FakeExecutor(),
        ...                 fakes.FakeHandActuator(), fakes.FakeUserAsker(), ScriptedBrain([
        ...                     {"tool": "plan_graph", "args": plan}, {"tool": "locate", "args": {}}, {"tool": "done", "args": {}}]))
        >>> asyncio.run(run_task("find the cup", deps, tempfile.mkdtemp())).status
        'done'
    """
    return await TaskLoop(deps, run_dir, load_taskloop_config(), load_loop_config(), events).run(task)
