"""The fixed Claude tool catalogue of the task loop (R10 CaP-X context hygiene: a closed set of tools, no free code, no
invented skills). Claude orchestrates; code enforces limits, retries and approvals behind every tool.

Tools: ``plan_graph`` (R1 GaP: the declared subtask graph, statically checked before any motion), ``locate``,
``explore``, ``grasp_plan`` (no motion: a grasp planned from the perceived size / pose, or infeasible),
``ground_reach`` / ``rise`` (the pick's DreamControl crouch-reach to the planned grasp point and the stand-up holding
it), ``dc_motion``, ``ik_correct``, ``hand``, ``walk``, ``lidar`` (read-only walk-corridor summary of the head
LiDAR, callable any time, not a plan node), ``ask_user`` (R9 KnowNo), ``done``, ``report_infeasible``. ``moves_robot`` tools always get an approval card (never auto-approved).

Example:
    >>> [t["name"] for t in claude_tools()][:4]
    ['plan_graph', 'locate', 'explore', 'grasp_plan']
    >>> validate_tool_call("walk", {"dx_m": 0.3, "dy_m": 0, "dyaw_deg": 0, "reason": "closer"})
    []
    >>> validate_tool_call("hand", {"hand": "middle", "action": "grasp"})
    ["hand.hand: 'middle' not in ['left', 'right']"]
    >>> validate_tool_call("run_python", {"code": "..."})
    ["unknown tool 'run_python' (catalogue: plan_graph, locate, explore, grasp_plan, ground_reach, rise, dc_motion, ik_correct, hand, walk, lidar, ask_user, done, report_infeasible)"]
    >>> validate_tool_call("walk", {"object": "box", "stance_for": "ground_reach"})
    []
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentic_humanoids.taskloop.vocab import EXPLORE_KINDS, GATES, GRASP_TYPES, HAND_ACTIONS, HANDS, MOTION_KINDS, PRECONDITIONS

__all__ = ["ToolSpec", "TOOLS", "claude_tools", "validate_tool_call", "MOTION_TOOLS", "DC_EXCLUDED_KINDS"]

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
            >>> sorted(TOOLS["ask_user"].for_claude())
            ['description', 'input_schema', 'name']
        """
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


def _obj(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


_STR = {"type": "string", "minLength": 1, "maxLength": 300}
_VEC3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
_MOVE = _obj({"kind": {"type": "string", "enum": list(EXPLORE_KINDS)}, "magnitude": {"type": "number"}}, ["kind", "magnitude"])
_NODE = _obj({
    "id": {"type": "string", "pattern": "^[A-Za-z0-9_]{1,32}$"},
    "tool": {"type": "string"},
    "inputs": {"type": "object"},
    "preconditions": {"type": "array", "items": {"type": "string", "enum": list(PRECONDITIONS)}},
    "gate": {"type": "string", "enum": list(GATES)},
    "after": {"type": "array", "items": {"type": "string"}},
    "recovery": {"type": "array", "items": _obj({"on": {"type": "string"}, "goto": {"type": "string"},
                                                 "max_times": {"type": "integer", "minimum": 1}}, ["on", "goto", "max_times"])},
}, ["id", "tool"])  # fmt: skip

TOOLS: dict[str, ToolSpec] = {t.name: t for t in (
    ToolSpec("plan_graph",
             "Declare (or revise) the subtask graph BEFORE any motion: nodes = tool calls with inputs, preconditions, a "
             "postcondition gate and bounded recovery edges. Code checks it (unknown tools, unperceived objects, place "
             "without pick, unbounded loops) and returns the issues; fix them and resend.",
             _obj({"task": _STR, "nodes": {"type": "array", "items": _NODE, "minItems": 1, "maxItems": 40},
                   "reason": _STR}, ["task", "nodes"]), plan_node=False),
    ToolSpec("locate",
             "Locate an object in the head camera: 3D point in robot_base (m), extents, confidence. Low-confidence or "
             "ambiguous results come back as such: ask the user instead of guessing. method: detect (open-vocabulary "
             "detector, default; when it misses, code already falls back to claude once), colour, or claude (you draw "
             "the box on the camera frame yourself, then SAM + depth; one Claude call).",
             _obj({"object": _STR, "method": {"type": "string", "enum": ["detect", "colour", "claude"]},
                   "depth_source": {"type": "string", "enum": ["head_rgbd"]},
                   "min_score": {"type": "number", "minimum": 0.05, "maximum": 1.0}}, ["object"])),
    ToolSpec("explore",
             "The object was not found: rank where it most likely is (hypotheses, with reasons) and make ONE small bounded "
             "move toward the best one (step back/forward, sidestep, turn any angle, look lower, stand tall, walk). Code "
             "caps move size, count and total displacement; the move is a generated motion with an approval card; the "
             "object is re-located after it.",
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
             "too low for the hand or the reach, ...) comes back with the reason: then ask_user or report_infeasible, "
             "never force a grasp. Code re-plans it, same hand, on every fresh view before a reach (the robot moved). "
             "Gate grasp_planned.",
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
             "DreamControl regenerates. Approval card before it plays.",
             _obj({"hand": {"type": "string", "enum": list(HANDS)}, "object": _STR}, ["hand", "object"]), moves_robot=True),
    ToolSpec("hand",
             "Open / close / grasp / release an Inspire hand. Contact and grasp are decided by finger force and angles. "
             "A grasp after grasp_plan + a reach closes to the plan's per-finger targets; gate C4_closure also checks C3 "
             "contact on the fingers the plan expects. A failed grasp opens the hand and stands up before recovery.",
             _obj({"hand": {"type": "string", "enum": list(HANDS)}, "action": {"type": "string", "enum": list(HAND_ACTIONS)},
                   "grasp_type": {"type": "string", "enum": list(GRASP_TYPES)},
                   "closing": {"type": "number", "minimum": 0, "maximum": 1}, "object": _STR}, ["hand", "action"]),
             moves_robot=True),
    ToolSpec("walk",
             "Walk in the current robot_base: forward dx_m, left dy_m, turn dyaw_deg (+ left). Or give 'object' (a "
             "located object) and stance_for (reach / ground_reach): code computes the walk from the perceived point "
             "(turn to face it first when needed) so the grasp point ends where that reach needs it; gate C1_stance "
             "re-locates and checks it. Generated (SONIC planner), approved, streamed.",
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
             "Ask the user (ambiguous or low-confidence perception, not found after exploring, repeated failures). "
             "Prefer asking to guessing.",
             _obj({"question": _STR, "options": {"type": "array", "items": _STR, "maxItems": 6}, "evidence": _STR},
                  ["question"])),
    ToolSpec("done", "The task is complete; give the evidence (gate verdicts) that shows it.",
             _obj({"summary": _STR, "evidence": _STR}, ["summary"]), terminal=True),
    ToolSpec("report_infeasible", "The task cannot be done safely or at all; say why (gate, measured values).",
             _obj({"reason": _STR, "gate": {"type": "string"}}, ["reason"]), plan_node=False, terminal=True),
)}  # fmt: skip

#: tools that move the robot (always an approval card)
MOTION_TOOLS: frozenset[str] = frozenset(n for n, t in TOOLS.items() if t.moves_robot)


def claude_tools() -> list[dict[str, Any]]:
    """The catalogue in Anthropic tool format, in a fixed order.

    Example: see the module docstring.
    """
    return [t.for_claude() for t in TOOLS.values()]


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
        return [f"unknown tool {name!r} (catalogue: {', '.join(TOOLS)})"]
    out: list[str] = []
    _check(name, args, t.input_schema, partial, out)
    return out
