"""Claude's side of the task loop: one catalogue tool call per turn over a text JSON protocol.

:class:`ClaudeBrain` sends a system prompt (the rules + the fixed tool catalogue, R10 CaP-X: no free code, no invented
tools) and a short per-turn prompt (:class:`BrainPrompt`: task, plan-graph status, current node, scene as text, the
bounded history of step feedback (R3 Inner Monologue / R10), the last structured failure (R6 REFLECT), budgets) to an
``agent.llm.backends`` backend's ``ask_text`` (the same protocol as ``real.claude_agent``), and parses the reply
``{"tool": ..., "args": {...}, "reasoning": ...}`` into a :class:`ToolCall` (the FIRST JSON object of the reply: text
after it is ignored, never a refusal). The prompt tells Claude to plan and recover on its own: ``ask_user`` is neither
offered nor mentioned unless ``autonomy.ask_user`` is on. The decision turns are text only. The
FIRST LOOK at the head-camera view happens in ``Perceiver.hypotheses`` (perceive track: Claude through ``ask_image``
ranks likely locations with the image once per object, then text; R10 CaP-X), and its ranked hypotheses reach this
turn as text ("camera suggests: ..."); later views come as ``visual_diff`` text.

:class:`ScriptedBrain` replays scripted calls for tests and records every prompt it was shown.

Example:
    >>> import asyncio
    >>> b = ScriptedBrain([{"tool": "reflect", "args": {"reason": "the top grasp slips"}}])
    >>> c = asyncio.run(b.decide(BrainPrompt(task="t", turn=0, user="...")))
    >>> c.tool, c.args["reason"], len(b.prompts)
    ('reflect', 'the top grasp slips', 1)
    >>> parse_reply('ok: {"tool": "locate", "args": {"object": "cup"}, "reasoning": "find it"}').args
    {'object': 'cup'}
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from pydantic import Field

from agentic_humanoids.schemas.base import AHModel
from agentic_humanoids.taskloop.catalogue import claude_tools
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.vocab import GATES, PRECONDITIONS

__all__ = ["ToolCall", "BrainPrompt", "Brain", "ClaudeBrain", "ScriptedBrain", "parse_reply", "system_prompt", "BrainError",
           "first_json_object"]  # fmt: skip


class BrainError(RuntimeError):
    """The brain could not produce a reply. ``retryable``: a call that may work on a second try (network, timeout);
    False for a missing backend / login and for an exhausted script (the loop then ends the run as ``error``).

    Example:
        >>> BrainError("timeout").retryable, BrainError("no login", retryable=False).retryable
        (True, False)
    """

    def __init__(self, msg: str, retryable: bool = True) -> None:
        super().__init__(msg)
        self.retryable = retryable


class ToolCall(AHModel):
    """One decision: a catalogue tool, its arguments, Claude's one-line reasoning.

    Example:
        >>> ToolCall(tool="walk", args={"dx_m": 0.2, "dy_m": 0, "dyaw_deg": 0}).tool
        'walk'
    """

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""
    model: str | None = None


class BrainPrompt(AHModel):
    """What the loop shows Claude in one turn (``user`` is the full per-turn text; the rest is for logs / tests).

    Example:
        >>> BrainPrompt(task="t", turn=2, user="Task: t", allowed=["locate"]).allowed
        ['locate']
    """

    task: str
    turn: int = Field(ge=0)
    user: str
    allowed: list[str] = Field(default_factory=list)
    node_id: str | None = None


@runtime_checkable
class Brain(Protocol):
    """Decides the next catalogue call from a :class:`BrainPrompt`.

    Example:
        >>> isinstance(ScriptedBrain([]), Brain)
        True
    """

    name: str

    async def decide(self, prompt: BrainPrompt) -> ToolCall: ...


def system_prompt(cfg: TaskloopConfig | None = None) -> str:
    """The fixed system prompt: rules, gates, preconditions and the tool catalogue (JSON schemas). ``ask_user`` is
    offered and mentioned only with ``cfg.autonomy.ask_user`` (default off: the agent plans and recovers on its own).

    Example:
        >>> s = system_prompt(); "plan_graph" in s and "C2_pregrasp" in s and '"tool"' in s
        True
        >>> "ask_user" in s, "report_infeasible" in s, "NOT probabilities" in s, "RECOVERY BRANCH" in s
        (False, False, True, True)
        >>> from agentic_humanoids.taskloop.config import AutonomyCfg
        >>> "ask_user" in system_prompt(TaskloopConfig(autonomy=AutonomyCfg(ask_user=True)))
        True
    """
    c = cfg or TaskloopConfig()
    ask = c.autonomy.ask_user
    gates = "\n".join(f"- {g.gate_id}: {g.checks} (code measures it with the {g.sensor_kind} sensor {g.deciding_sensor})" for g in GATES.values())
    pre = "\n".join(f"- {k}: {v}" for k, v in PRECONDITIONS.items())
    nobody = ("ask_user exists only for a fact no sensor can give, after the autonomous checks failed; never for a failure."
              if ask else "There is nobody to ask: no tool asks the user, and no failure is ever handed to a person.")  # fmt: skip
    return f"""You are the planner of a Unitree G1 humanoid with Inspire hands for ONE typed task. You plan, act, check and
recover ON YOUR OWN. {nobody}
Each reply calls exactly one tool from the fixed catalogue below. Code enforces every limit, retry cap and approval
and refuses anything else: there is no free code and no other tool.
Reply with ONLY one JSON object, no prose around it:
{{"tool": "<catalogue name>", "args": {{...}}, "reasoning": "<one short sentence>"}}
Robot (code already models all of this; never compensate yourself):
- Unitree G1 29-DoF with Inspire RH56 hands, 0.88 kg each (0.71 kg more than the controller's model hand): the
  balance check counts it and the arm references get the hand-weight gravity compensation.
- The hand target point (TCP) is the Inspire palm centre; code converts it for DreamControl and IK and sets the stop
  distance from the object's size. Hand position is measured by forward kinematics on the measured joints.
- Every motion (walk, reach, posture, retract / lift, place) is generated live by DreamControl and tracked by SONIC;
  own IK only corrects a small residual after a reach (ik_correct). Home / default pose: standing straight, both
  hands open.
Rules:
1. Before any motion declare the plan with plan_graph: nodes = tool calls with inputs, preconditions, a postcondition
   gate, and bounded recovery edges (on a gate / failure code / "any" go to a node, max_times).
   - MAIN PATH: the nodes run one after another in list order, up to the final done node.
   - RECOVERY BRANCH: a node with "role": "recovery" never runs in order. It runs ONLY when a recovery edge to it
     fires; then the failed node is retried (or counts as recovered when the branch proves the same fact, e.g. an
     explore that finds the object a locate missed). Put every node that should run only after a failure in a branch.
   - A recovery edge to an EARLIER main node replays the main path from that node (re-locate, re-plan, re-approach).
   The reply to an accepted plan lists the exact EXECUTION ORDER (main path, then each recovery edge and what it
   does): read it before going on. Code checks the plan statically; a refused plan comes back with each issue AND how
   to fix it: fix exactly those and resend (a refused plan costs nothing). The plan covers the WHOLE task up to its
   goal, every step that changes the world AND the gate that proves it; a recovery edge never replaces a step, and
   fixing an issue never means dropping the task's steps. Think about what each step needs: a grasp is never assumed
   (grasp_plan decides it from the perceived size / pose, or says why not); an object low on the floor / a low table
   is reached with ground_reach (crouch, feet planted), one at table height with dc_motion reach; picking up is only
   proven when the object has left its support with the hand (C5_lift after rise or a retract). Recovery edges retry
   with a change (re-locate, re-plan the grasp, re-approach), bounded.
2. Then advance the graph: each turn shows the current node; call its tool (fill or adjust its inputs, e.g. an explore
   node's hypotheses and move). To change the plan send plan_graph again (a replan; re-checked; it must change what
   is executed, an unchanged plan is refused).
3. Frame robot_base: metres, x forward, y left, z up from the foot soles. Never invent object coordinates and never
   write placeholder numbers: pass "object" and code fills the perceived point at run time (a walk to an object is
   {{"object": ..., "stance_for": "reach" | "ground_reach"}}; the stop distance comes from the object's measured size
   and grasp type).
4. Perception is decided by GATES, not by your impression of a number. Every step line ends with its gate verdict,
   e.g. "gate C0_target_fresh PASS: score 0.58 >= min {c.perception.min_confidence:g} (OWLv2 detector score, not a probability)". A PASS
   is settled: act on it, never re-check it and never call it low confidence. Locate scores are OWLv2 open-vocabulary
   detector scores, NOT probabilities: real objects score about 0.2 to 0.6 and the pass threshold is
   {c.perception.min_confidence:g}. Several detections of the same physical object are merged by code; two different matching objects
   are settled by code (a second look, then Claude vision on the image). If C0 still FAILS (NOT_FOUND / AMBIGUOUS /
   LOW_CONFIDENCE) the fix is another viewpoint: explore = rank where the object most likely is (with reasons) and
   make ONE small bounded move toward the best hypothesis (a turn in place to look around, a step), then it is
   re-located; repeat (recovery edge) until it is found.
5. A retry must change something: identical requests are refused. Failures come back as FAIL <gate> [code]: measured
   vs threshold; tried; likely cause; next. "REPLAN REQUIRED" means the local retries of a step are spent: send a
   plan_graph that does the failed part DIFFERENTLY (another viewpoint, stance, hand, grasp type, reach kind).
6. NEVER STOP ON A FAILURE. When a strategy's budget is spent, code re-perceives from scratch and you get a REFLECT
   summary of everything tried; send a plan_graph with a DIFFERENT strategy (it is compared with every earlier one).
   The reflect tool is your own way to do this early: say why the current approach cannot work and what you will
   change. The run ends only on done, the user's Stop, or a safety stop (fall, controller fault).
7. Every robot motion shows an approval card to the user; a rejection is the user's stop.
8. done only when every main-path node's gate passed (code checks).
Gates (postconditions a node declares; sensor names are NOT tools, only the catalogue tools below are):
{gates}
Preconditions:
{pre}
Tools (JSON schema of args):
{json.dumps(claude_tools(ask), separators=(",", ":"))}"""


def first_json_object(text: str) -> dict[str, Any]:
    """The first JSON object of ``text``; anything after it is ignored (a second object, prose, a code fence). When
    the text from the first brace is not valid JSON, the span up to the last closing brace is tried
    (``real.claude_agent.extract_json``); ``ValueError`` when there is none.

    Example (the reply the 2026-12-18 sim run lost with "Extra data: line 1 column 533"):
        >>> first_json_object('{"tool": "locate", "args": {"object": "box"}} {"tool": "done", "args": {}}')
        {'tool': 'locate', 'args': {'object': 'box'}}
        >>> first_json_object('```json {"a": {"b": 1}} ```  The plan is {ready}.')
        {'a': {'b': 1}}
    """
    i = text.find("{")
    if i != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text, i)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    from agentic_humanoids.real.claude_agent import extract_json

    return extract_json(text)


def parse_reply(text: str) -> ToolCall:
    """The first JSON object of ``text`` as a :class:`ToolCall` (accepts ``tool`` / ``name`` / ``tool_name`` and
    ``args`` / ``input`` / ``arguments``); ``ValueError`` when there is none.

    Example:
        >>> parse_reply('```json\\n{"name": "done", "input": {"summary": "ok"}}\\n```').tool
        'done'
        >>> parse_reply('{"tool": "walk", "args": {"object": "box"}} {"tool": "done"}').tool
        'walk'
    """
    raw = first_json_object(text)
    tool = raw.get("tool") or raw.get("name") or raw.get("tool_name")
    if not isinstance(tool, str) or not tool:
        raise ValueError(f"reply has no tool name: {text[:200]!r}")
    args = raw.get("args", raw.get("input", raw.get("arguments", {})))
    if not isinstance(args, dict):
        raise ValueError(f"args must be an object, got {type(args).__name__}")
    return ToolCall(tool=tool, args=args, reasoning=str(raw.get("reasoning") or "")[:500])


class ClaudeBrain:
    """The LLM of ``configs/llm.yaml`` (``agent.llm.backends.make_backend``) through ``ask_text``; the backend is
    built on the first call so a missing login / key becomes a :class:`BrainError` the loop reports.

    Example (a stub backend stands in for the LLM):
        >>> import asyncio
        >>> class B:
        ...     name, model = "stub", "m"
        ...     def ask_text(self, system, prompt): return '{"tool": "locate", "args": {"object": "cup"}}', {}
        >>> asyncio.run(ClaudeBrain(B()).decide(BrainPrompt(task="t", turn=0, user="go"))).args
        {'object': 'cup'}
    """

    def __init__(self, backend: Any = None, cfg: TaskloopConfig | None = None) -> None:
        self.backend = backend
        self.name = getattr(backend, "name", "llm")
        self.model: str | None = getattr(backend, "model", None)
        self.system = system_prompt(cfg)
        self.last_meta: dict[str, Any] = {}

    def _backend(self) -> Any:
        if self.backend is None:
            from agentic_humanoids.agent.llm.backends import make_backend

            try:
                self.backend = make_backend()
            except Exception as e:  # noqa: BLE001 - LLMError / ImportError: one typed error for the loop
                raise BrainError(f"LLM backend unavailable: {e}", retryable=False) from e
            self.name, self.model = getattr(self.backend, "name", "llm"), getattr(self.backend, "model", None)
        return self.backend

    async def decide(self, prompt: BrainPrompt) -> ToolCall:
        """One ``ask_text`` call (in a thread: the CLI backend blocks); a reply that does not parse raises
        ``ValueError`` (the loop counts it as an invalid reply).

        Example: see the class docstring.
        """
        b = self._backend()
        try:
            text, meta = await asyncio.to_thread(b.ask_text, self.system, prompt.user)
        except Exception as e:  # noqa: BLE001 - network / login / timeout
            raise BrainError(f"{self.name}: {type(e).__name__}: {e}"[:500]) from e
        self.last_meta = dict(meta or {})
        call = parse_reply(text)
        return call.model_copy(update={"model": self.last_meta.get("model") or self.model})


class ScriptedBrain:
    """Replays ``script`` (dicts ``{"tool", "args", "reasoning"}`` or callables ``prompt -> dict``) in order and
    records each :class:`BrainPrompt` in ``prompts``; raises :class:`BrainError` when the script is exhausted.

    Example: see the module docstring.
    """

    name = "scripted"
    model = None

    def __init__(self, script: list[dict[str, Any] | Callable[[BrainPrompt], dict[str, Any]]]) -> None:
        self.script = list(script)
        self.prompts: list[BrainPrompt] = []

    async def decide(self, prompt: BrainPrompt) -> ToolCall:
        self.prompts.append(prompt)
        if not self.script:
            raise BrainError("scripted brain: script exhausted", retryable=False)
        item = self.script.pop(0)
        raw = item(prompt) if callable(item) else item
        return ToolCall(tool=raw["tool"], args=dict(raw.get("args") or {}), reasoning=str(raw.get("reasoning") or ""))
