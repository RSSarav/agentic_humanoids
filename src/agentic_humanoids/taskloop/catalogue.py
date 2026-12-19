"""The fixed Claude tool catalogue of the task loop (R10 CaP-X context hygiene: a closed set of tools, no free code, no
invented skills). Claude orchestrates; code enforces limits, retries and approvals behind every tool.

Tools: ``plan_graph`` (R1 GaP: the declared subtask graph, statically checked before any motion), ``locate``,
``explore``, ``grasp_plan`` (no motion: a grasp planned from the perceived size / pose, or infeasible),
``ground_reach`` / ``rise`` (the pick's DreamControl crouch-reach to the planned grasp point and the stand-up holding
it), ``dc_motion``, ``ik_correct``, ``hand``, ``walk``, ``lidar`` (read-only walk-corridor summary of the head
LiDAR, callable any time), ``reflect`` (give up on the current STRATEGY, never the task: code starts a new one),
``done``. ``moves_robot`` tools always get an approval card (never auto-approved on a real robot).

Autonomy (``configs/taskloop.yaml`` ``autonomy.ask_user``, default false): ``ask_user`` stays defined here but is
NOT offered (:func:`claude_tools` / :func:`tool_names` leave it out, the loop refuses it, the static check refuses
``ask_user`` plan nodes). ``report_infeasible`` no longer exists: :data:`ALIASES` maps the old name to ``reflect``.

Example:
    >>> [t["name"] for t in claude_tools()][:4], "ask_user" in tool_names(), "ask_user" in tool_names(ask_user=True)
    (['plan_graph', 'locate', 'explore', 'grasp_plan'], False, True)
    >>> validate_tool_call("walk", {"dx_m": 0.3, "dy_m": 0, "dyaw_deg": 0, "reason": "closer"})
    []
    >>> validate_tool_call("hand", {"hand": "middle", "action": "grasp"})
    ["hand.hand: 'middle' not in ['left', 'right']"]
    >>> validate_tool_call("run_python", {"code": "..."})
    ["unknown tool 'run_python' (catalogue: plan_graph, locate, explore, grasp_plan, ground_reach, rise, dc_motion, ik_correct, hand, walk, lidar, reflect, done)"]
    >>> validate_tool_call("walk", {"object": "box", "stance_for": "ground_reach"})
    []
    >>> clip_strings("reflect", {"reason": "x" * 700})[1]
    ['reason: 700 -> 600 chars']
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentic_humanoids.taskloop.vocab import EXPLORE_KINDS, GATES, GRASP_TYPES, HAND_ACTIONS, HANDS, MOTION_KINDS, PRECONDITIONS

__all__ = ["ToolSpec", "TOOLS", "ALIASES", "claude_tools", "tool_names", "validate_tool_call", "clip_strings", "MOTION_TOOLS",
           "DC_EXCLUDED_KINDS"]  # fmt: skip

#: motion kinds ``dc_motion`` does not accept: they have their own bounded tools (``walk`` caps, explore caps, the pick's
#: ``ground_reach`` / ``rise`` that need a planned grasp)
DC_EXCLUDED_KINDS: tuple[str, ...] = ("walk", "explore", "ground_reach", "rise")


@dataclass(frozen=True)
class ToolSpec:
    """One catalogue tool: name, description for Claude, JSON-schema input, whether it moves the robot (approval
    card always asked), whether it may be a plan-graph node, whether it ends the task.

    Example:
        >>> TOOLS["dc_motion"].moves_robot, TOOLS["locate"].moves_robot, TOOLS["done"].terminal
        (True, False, True)
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    moves_robot: bool = False
    plan_node: bool = True
    terminal: bool = False

    def for_claude(self) -> dict[str, Any]:
        """``{"name", "description", "input_schema"}`` (Anthropic tool format; the other backends map from it).

        Example:
            >>> sorted(TOOLS["locate"].for_claude())
            ['description', 'input_schema', 'name']
        """
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


def _obj(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


_STR = {"type": "string", "minLength": 1, "maxLength": 300}
_LONG = {"type": "string", "minLength": 1, "maxLength": 600}
_VEC3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
_MOVE = _obj({"kind": {"type": "string", "enum": list(EXPLORE_KINDS)}, "magnitude": {"type": "number"}}, ["kind", "magnitude"])
_NODE = _obj({
    "id": {"type": "string", "pattern": "^[A-Za-z0-9_]{1,32}$"},
    "tool": {"type": "string"},
    "inputs": {"type": "object"},
    "preconditions": {"type": "array", "items": {"type": "string", "enum": list(PRECONDITIONS)}},
    "gate": {"type": "string", "enum": list(GATES)},
    "after": {"type": "array", "items": {"type": "string"}},
    "role": {"type": "string", "enum": ["main", "recovery"]},
    "recovery": {"type": "array", "items": _obj({"on": {"type": "string"}, "goto": {"type": "string"},
                                                 "max_times": {"type": "integer", "minimum": 1}}, ["on", "goto", "max_times"])},
}, ["id", "tool"])  # fmt: skip

TOOLS: dict[str, ToolSpec] = {t.name: t for t in (
    ToolSpec("plan_graph",
             "Declare (or revise) the subtask graph BEFORE any motion. nodes = tool calls with inputs, preconditions, a "
             "postcondition gate and bounded recovery edges {on, goto, max_times}. MAIN PATH: the nodes run in list "
             "order (or 'after'). RECOVERY BRANCH: a node that is only the goto of a recovery edge (give it "
             "\"role\": \"recovery\"; it may sit anywhere in the list, also after done) never runs in order: it runs "
             "only when its edge fires, then the failed node is retried (or counts as recovered when the branch node "
             "proves the same fact, e.g. explore_found for a failed C0). An edge to an EARLIER main node replays "
             "from there. on = a gate id (any failure of that gate), a failure code (NOT_FOUND, AMBIGUOUS, "
             "OUT_OF_STANCE_BAND, ERROR_ABOVE_WINDOW, NO_CONTACT, MISSING_CONTACTS, NO_CLOSURE_FORCE, "
             "LOST_AFTER_LIFT, NOT_LIFTED, ...) or any. Inputs that depend on perception are NOT numbers in the "
             "plan: give 'object' and code fills them from the located target at run time (never 0 placeholders). "
             "Code checks the graph and answers with the issues and how to fix each, or with the EXECUTION ORDER it "
             "will run (main path + recovery branches).",
             _obj({"task": _STR, "nodes": {"type": "array", "items": _NODE, "minItems": 1, "maxItems": 40},
                   "reason": _LONG}, ["task", "nodes"]), plan_node=False),
    ToolSpec("locate",
             "Locate an object in the head camera: 3D point in robot_base (m), extents, detector score. Code decides "
             "gate C0 and tells you PASS / FAIL with the numbers: the score is an OWLv2 open-vocabulary score, not a "
             "probability (real objects score 0.2-0.6; the pass line is in the verdict), so never judge the score "
             "yourself. Several boxes on the same physical object are merged by their 3D overlap; two different "
             "objects that score alike are resolved by code (a fresh frame, then your own box) before C0 fails "
             "AMBIGUOUS. method: detect (open-vocabulary detector, default; when it misses, code already falls back "
             "to claude once), colour, or claude (you draw the box on the camera frame yourself, then SAM + depth; "
             "one Claude call).",
             _obj({"object": _STR, "method": {"type": "string", "enum": ["detect", "colour", "claude"]},
                   "depth_source": {"type": "string", "enum": ["head_rgbd"]},
                   "min_score": {"type": "number", "minimum": 0.05, "maximum": 1.0}}, ["object"])),
    ToolSpec("explore",
             "The object is not in view (C0 NOT_FOUND) or cannot be told apart from here (AMBIGUOUS / "
             "LOW_CONFIDENCE): rank where it most likely is (hypotheses, with reasons) and make ONE small bounded "
             "move for a better view (turn in place any angle to search, step back / forward, sidestep, look lower, "
             "stand tall, walk). Code caps move size, count and total displacement; the move is a generated motion "
             "with an approval card; the object is re-located after it (gate explore_found). Normally a recovery "
             "branch of locate with a self edge (on explore_found, goto itself) to keep searching. Its hypotheses and "
             "move are filled when it runs, not in the plan.",
             _obj({"object": _STR,
                   "hypotheses": {"type": "array", "minItems": 1, "maxItems": 4, "items": _obj({
                       "where": _STR, "reason": _STR, "likelihood": {"type": "number", "minimum": 0, "maximum": 1},
                       "suggested": _MOVE}, ["where", "reason", "likelihood"])},
                   "move": _MOVE, "reason": _STR}, ["object", "hypotheses", "move"]), moves_robot=True),
    ToolSpec("grasp_plan",
             "Plan HOW to grasp a located object, from its perceived size and pose (no motion): which hand, grasp type "
             "(top / side ...), grasp point and palm yaw, the hand aperture it needs vs the Inspire hand's maximum, the "
             "finger close targets and which fingers must touch it. With reach_with ground_reach (default) code also "
             "asks the motion generator whether the ground reach can get the hand to that grasp height from the pick "
             "stance (measured limits; the other hand is tried when no hand is given). Infeasible (too big, too narrow, "
             "too low for the hand or the reach, ...) comes back with the measured reason: change something yourself "
             "(the other hand, reach_with, a re-locate from another viewpoint for a better size estimate) or reflect; "
             "a grasp is never forced or assumed. Code re-plans it, same hand, on every fresh view before a reach (the "
             "robot moved). Gate grasp_planned.",
             _obj({"object": _STR, "hand": {"type": "string", "enum": list(HANDS)},
                   "reach_with": {"type": "string", "enum": ["ground_reach", "dc_motion"]}, "reason": _STR}, ["object"])),
    ToolSpec("ground_reach",
             "Crouch with both feet planted and reach the PLANNED grasp point of a low object (on the floor or a low "
             "table) with the planned hand, open: DreamControl generates it live for this grasp point (balance and "
             "export checks refuse unsafe motions), it ends holding at the grasp. Needs grasp_plan of the object first "
             "and a stance from walk (stance_for ground_reach). Gate C2_pregrasp: palm by FK vs the re-planned grasp "
             "point; code corrects (own IK / regenerate) inside the HERO window.",
             _obj({"object": _STR, "hand": {"type": "string", "enum": list(HANDS)}, "reason": _STR}, ["object"]), moves_robot=True),
    ToolSpec("rise",
             "Stand up from the measured crouched pose holding the grasped object (DreamControl, live). Needs a grasp "
             "with C4 passed. Gate C5_lift: finger force sustained over the lift AND the head camera re-locates the "
             "object above its pre-grasp height, near the palm.",
             _obj({"object": _STR, "hand": {"type": "string", "enum": list(HANDS)}, "reason": _STR}, ["object"]), moves_robot=True),
    ToolSpec("dc_motion",
             "Generate a whole-body motion with DreamControl from text (live), optionally toward a located object with "
             "one hand (reach / place need 'object': a located object; walks and explore moves have their own tools); "
             "the stop distance comes from the object's measured size and the grasp type (you may adjust it "
             "within bounds). Feasibility is checked first; the export joint-limit / speed checks refuse unsafe motions; "
             "then an approval card; then SONIC plays it.",
             _obj({"text": _STR, "kind": {"type": "string", "enum": [k for k in MOTION_KINDS if k not in DC_EXCLUDED_KINDS]}, "object": _STR,
                   "target_rb": _VEC3, "hand": {"type": "string", "enum": list(HANDS)},
                   "grasp_type": {"type": "string", "enum": list(GRASP_TYPES)},
                   "standoff_adjust_m": {"type": "number", "minimum": -0.25, "maximum": 0.25}, "reason": _STR},
                  ["text", "kind"]), moves_robot=True),
    ToolSpec("ik_correct",
             "Small correction of the last reach: code measures palm (forward kinematics on the measured joints + palm "
             "offset) vs the re-located object and shifts the goal; below the IK window it is our own IK, above it "
             "DreamControl regenerates. Approval card before it plays. (A reach's own gate already runs this loop; "
             "use it as a recovery branch.)",
             _obj({"hand": {"type": "string", "enum": list(HANDS)}, "object": _STR}, ["hand", "object"]), moves_robot=True),
    ToolSpec("hand",
             "Open / close / grasp / release an Inspire hand. Contact and grasp are decided by finger force and angles. "
             "A grasp after grasp_plan + a reach closes to the plan's per-finger targets; gate C4_closure also checks C3 "
             "contact on the fingers the plan expects. A failed grasp opens the hand and stands up before recovery; the "
             "next reach then changes the grasp (R12).",
             _obj({"hand": {"type": "string", "enum": list(HANDS)}, "action": {"type": "string", "enum": list(HAND_ACTIONS)},
                   "grasp_type": {"type": "string", "enum": list(GRASP_TYPES)},
                   "closing": {"type": "number", "minimum": 0, "maximum": 1}, "object": _STR}, ["hand", "action"]),
             moves_robot=True),
    ToolSpec("walk",
             "Walk to a located object: give 'object' and stance_for (reach / ground_reach) and code computes the walk "
             "from the perceived point at run time (turn to face it first when needed, legs under the distance cap) so "
             "the grasp point ends where that reach needs it; gate C1_stance re-locates and checks it. Or a fixed walk "
             "in the current robot_base: forward dx_m, left dy_m, turn dyaw_deg (+ left), real non-zero numbers only "
             "(a plan never holds placeholder zeros). Generated (SONIC planner), approved, streamed.",
             _obj({"dx_m": {"type": "number"}, "dy_m": {"type": "number"}, "dyaw_deg": {"type": "number"}, "object": _STR,
                   "stance_for": {"type": "string", "enum": ["reach", "ground_reach"]},
                   "hand": {"type": "string", "enum": list(HANDS)}, "reason": _STR}, []), moves_robot=True),
    ToolSpec("lidar",
             "Read the head LiDAR (read-only, any time): the walk corridor straight ahead in robot_base - distance to the "
             "nearest surface and to a table edge (and its top height), obstacles in the corridor, the floor height "
             "check. Use it before and after walking toward a table: the walk step also reports its LiDAR-measured "
             "displacement. Also a read-only plan node (no motion): it never blocks the plan (no LiDAR in the run, or "
             "a failed read, skips the node with the reason).",
             _obj({"reason": _STR}, [])),
    ToolSpec("ask_user",
             "Ask the user a question (only offered when autonomy.ask_user is on; the card waits for a typed answer).",
             _obj({"question": _STR, "options": {"type": "array", "items": _STR, "maxItems": 6}, "evidence": _STR},
                  ["question"])),
    ToolSpec("reflect",
             "Give up on the CURRENT STRATEGY, never on the task: say what was measured, what was tried and why this "
             "strategy cannot reach the goal (reason), and what you will do differently (next). Code then starts a new "
             "strategy: a fresh look with the head camera, every retry counter restarts, and your next plan_graph must "
             "differ from every strategy tried so far (other hand, stance, approach, viewpoint, locate method, search "
             "pattern, recovery). The task itself ends only on done, the user's Stop, or a safety stop.",
             _obj({"reason": _LONG, "gate": {"type": "string"}, "next": _LONG}, ["reason"]), plan_node=False),
    ToolSpec("done", "The task is complete; give the evidence (gate verdicts) that shows it.",
             _obj({"summary": _LONG, "evidence": _LONG}, ["summary"]), terminal=True),
)}  # fmt: skip

#: old tool names Claude may still send, mapped to the catalogue tool (``report_infeasible`` ended the task; a task
#: failure never ends a run now, so it is the non-terminal ``reflect``)
ALIASES: dict[str, str] = {"report_infeasible": "reflect"}

#: tools that move the robot (always an approval card)
MOTION_TOOLS: frozenset[str] = frozenset(n for n, t in TOOLS.items() if t.moves_robot)


def tool_names(ask_user: bool = False) -> list[str]:
    """The catalogue names Claude is offered, in order; ``ask_user`` only with ``autonomy.ask_user`` on.

    Example: see the module docstring.
    """
    return [n for n in TOOLS if ask_user or n != "ask_user"]


def claude_tools(ask_user: bool = False) -> list[dict[str, Any]]:
    """The offered catalogue in Anthropic tool format, in a fixed order (``ask_user`` as in :func:`tool_names`).

    Example: see the module docstring.
    """
    return [TOOLS[n].for_claude() for n in tool_names(ask_user)]


_TYPES = {"string": str, "number": (int, float), "integer": int, "array": list, "object": dict, "boolean": bool}


def _check(path: str, v: Any, s: dict[str, Any], partial: bool, out: list[str]) -> None:
    t = s.get("type")
    if t and (not isinstance(v, _TYPES[t]) or (t in ("number", "integer") and isinstance(v, bool))):
        out.append(f"{path}: expected {t}, got {type(v).__name__}")
        return
    if "enum" in s and v not in s["enum"]:
        out.append(f"{path}: {v!r} not in {s['enum']}")
    if t == "string":
        if len(v) < s.get("minLength", 0) or len(v) > s.get("maxLength", 10**9):
            out.append(f"{path}: length {len(v)} outside [{s.get('minLength', 0)}, {s.get('maxLength', '-')}]")
        if "pattern" in s:
            import re

            if not re.match(s["pattern"], v):
                out.append(f"{path}: {v!r} does not match {s['pattern']}")
    if t in ("number", "integer"):
        if "minimum" in s and v < s["minimum"]:
            out.append(f"{path}: {v} < {s['minimum']}")
        if "maximum" in s and v > s["maximum"]:
            out.append(f"{path}: {v} > {s['maximum']}")
    if t == "array":
        if len(v) < s.get("minItems", 0) or len(v) > s.get("maxItems", 10**9):
            out.append(f"{path}: {len(v)} items outside [{s.get('minItems', 0)}, {s.get('maxItems', '-')}]")
        for i, x in enumerate(v):
            if "items" in s:
                _check(f"{path}[{i}]", x, s["items"], partial, out)
    if t == "object" and "properties" in s:
        props = s["properties"]
        if not partial:
            out.extend(f"{path}: missing {k}" for k in s.get("required", []) if k not in v)
        if s.get("additionalProperties") is False:
            out.extend(f"{path}: unknown argument {k!r}" for k in v if k not in props)
        for k, x in v.items():
            if k in props:
                _check(f"{path}.{k}", x, props[k], False, out)


def validate_tool_call(name: str, args: dict[str, Any], partial: bool = False) -> list[str]:
    """Issues of one call against the catalogue (empty = valid). ``partial``: required arguments may be missing (plan
    nodes declare inputs that are filled at run time, e.g. an explore node's hypotheses).

    Example: see the module docstring.
    """
    t = TOOLS.get(name)
    if t is None:
        return [f"unknown tool {name!r} (catalogue: {', '.join(tool_names())})"]
    out: list[str] = []
    _check(name, args, t.input_schema, partial, out)
    return out


def clip_strings(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``args`` with every over-long free-text string cut to its schema ``maxLength`` (a long ``reason`` /
    ``summary`` / ``evidence`` is clipped, never a refused reply), and what was clipped. Strings with an ``enum`` or a
    ``pattern`` (ids, kinds) are left alone: a wrong one is still refused by :func:`validate_tool_call`.

    Example:
        >>> a, notes = clip_strings("done", {"summary": "s" * 650, "evidence": "ok"}); len(a["summary"]), notes
        (600, ['summary: 650 -> 600 chars'])
        >>> clip_strings("no_such_tool", {"x": 1})
        ({'x': 1}, [])
    """
    t = TOOLS.get(name)
    notes: list[str] = []

    def walk(v: Any, sch: dict[str, Any], path: str) -> Any:
        ty = sch.get("type")
        if ty == "string" and isinstance(v, str) and "enum" not in sch and "pattern" not in sch:
            m = sch.get("maxLength")
            if m is not None and len(v) > m:
                notes.append(f"{path}: {len(v)} -> {m} chars")
                return v[:m]
        elif ty == "array" and isinstance(v, list) and "items" in sch:
            return [walk(x, sch["items"], f"{path}[{i}]") for i, x in enumerate(v)]
        elif ty == "object" and isinstance(v, dict) and "properties" in sch:
            return {k: walk(x, sch["properties"][k], f"{path}.{k}" if path else k) if k in sch["properties"] else x for k, x in v.items()}
        return v

    if t is None or not isinstance(args, dict):
        return args, notes
    return walk(args, t.input_schema, ""), notes
