"""DCMotionSpec -> API-1 ``MotionRequest`` (pure, any env): skill routing, the standoff, the Inspire palm point.

A reach puts the **Inspire palm point** (``palm_centre_m`` of ``configs/real/inspire_hand_model.yaml``) at

    palm_goal = target_rb + goal_shift_rb - approach * standoff_m

(``approach`` per grasp type, ``reach.approach``; ``goal_shift_rb`` is the HERO shift, R4). DreamControl's reach skills
aim the rubber-hand origin (``reach.dc_tip_m`` along the hand x axis), which lies ``palm_x - dc_tip_m`` (~0.12 m) behind
the Inspire palm along the hand, so API-1 gets ``aim = palm_goal - approach * (palm_x - dc_tip_m)``. The skill comes
from ``skills.reach[grasp]`` (or ``skills.place`` / ``skills.no_target``); the spec's ``text`` replaces the skill's own
prompt where API-1 allows it (``configs/motiongen/prompt.yaml``), and is the whole prompt of a target-free motion.
Explore moves and walks get their text from ``texts`` (:func:`explore_spec`, :func:`walk_spec`), and
:func:`expected_displacement` says what the generated clip must do (checked after generation, R12: a clip that walks
elsewhere is re-sampled with the next seed, never streamed).

Example:
    >>> from agentic_humanoids.taskloop.interfaces import DCMotionSpec
    >>> from agentic_humanoids.taskloop.motion.config import load_motion_config
    >>> mc = load_motion_config()
    >>> spec = DCMotionSpec(text="a person stands in place and grasps the bottle with the right hand", kind="reach",
    ...                     target_rb=(0.45, -0.15, 0.85), hand="right", standoff_m=0.07, grasp_type="power")
    >>> plan = plan_request(spec, mc, seed=3)
    >>> plan.skill_id, [round(x, 3) for x in plan.palm_goal_rb], [round(x, 3) for x in plan.aim_rb]
    ('pick_side_table', [0.38, -0.15, 0.85], [0.26, -0.15, 0.85])
    >>> r = plan.request; r.end_effector, r.options["mode"], r.options["variant"], r.options["prompt"][:18], r.seed
    ('right_rubber_hand', 'live', 'stand', 'a person stands in', 3)
    >>> plan_request(explore_spec(ExploreMove(kind="turn", magnitude=-30), mc), mc).request.text
    'a person turns in place to the right by 30 degrees and stands still'
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from agentic_humanoids.schemas.api import MotionRequest
from agentic_humanoids.taskloop.interfaces import DCMotionSpec, ExploreMove, Hand, Vec3, WalkSpec
from agentic_humanoids.taskloop.motion.config import MotionTrackConfig

__all__ = ["RequestPlan", "plan_request", "palm_offset_m", "explore_spec", "walk_spec", "expected_displacement", "side_of"]


@dataclass
class RequestPlan:
    """One API-1 request and where it aims: the skill, the palm goal (Inspire palm point) and the DreamControl aim point.

    Example: see the module docstring.
    """

    request: MotionRequest
    skill_id: str
    hand: Hand | None
    palm_goal_rb: Vec3 | None = None
    aim_rb: Vec3 | None = None
    approach: Vec3 | None = None
    notes: list[str] = field(default_factory=list)


def side_of(y: float) -> Hand:
    """API-1's arm rule (left hand for y > 0).

    Example:
        >>> side_of(0.2), side_of(-0.1)
        ('left', 'right')
    """
    return "left" if y > 0 else "right"


def palm_offset_m(hand: Hand, hand_model: str = "configs/real/inspire_hand_model.yaml") -> Vec3:
    """``palm_centre_m`` of ``hand`` (its ``*_wrist_yaw_link`` frame) from the Inspire hand model.

    Example:
        >>> palm_offset_m("right")
        (0.1611, 0.012296, 0.000368)
    """
    from agentic_humanoids.common.runs import repo_root
    from agentic_humanoids.real.hand_model import load_hand_model

    p = repo_root() / hand_model
    pc = load_hand_model(p).hands[hand].palm_centre_m
    if pc is None:
        raise ValueError(f"{hand_model}: no palm_centre_m for the {hand} hand")
    return (float(pc[0]), float(pc[1]), float(pc[2]))


def _unit(v: Any) -> Vec3:
    n = math.sqrt(sum(float(x) ** 2 for x in v)) or 1.0
    return (float(v[0]) / n, float(v[1]) / n, float(v[2]) / n)


def _prompt_ok(skill: str) -> bool:
    from agentic_humanoids.motiongen.prompt import load_prompt_config

    return skill in load_prompt_config()["skills"]


def plan_request(spec: DCMotionSpec, mc: MotionTrackConfig, *, seed: int | None = None, request_id: str | None = None,
                 hand_model: str = "configs/real/inspire_hand_model.yaml", timeout_s: float | None = None) -> RequestPlan:  # fmt: skip
    """The API-1 request of ``spec`` (live mode) and its aim (module docstring). ``seed`` overrides ``spec.seed``.

    Example: see the module docstring.
    """
    seed = spec.seed if seed is None else seed
    opts: dict[str, Any] = {"mode": "live"}
    if mc.api1.respacing:
        opts["sampling"] = {"respacing": mc.api1.respacing}
    base: dict[str, Any] = {"seed": seed, "num_candidates": mc.api1.num_candidates, "timeout_s": timeout_s}
    if request_id:
        base["request_id"] = request_id
    goal = spec.goal_rb()
    if goal is None or spec.kind not in ("reach", "place"):
        skill = mc.skills.no_target
        opts["robot_base_pose_world"] = {"pos": [0.0, 0.0, 0.0]}
        req = MotionRequest(skill_id=skill, text=spec.text, options=opts, **base)
        notes = [] if goal is None else [f"{spec.kind} ignores the target: generated from the text only"]
        return RequestPlan(req, skill, spec.hand, notes=notes)
    grasp = spec.grasp_type or mc.reach.default_grasp
    skill = mc.skills.place if spec.kind == "place" else mc.skills.reach.get(grasp, mc.skills.reach["default"])
    hand: Hand = spec.hand or side_of(goal[1])
    app = _unit(mc.reach.approach.get(grasp, mc.reach.approach["default"]))
    so = float(spec.standoff_m or 0.0)
    palm = (goal[0] - app[0] * so, goal[1] - app[1] * so, goal[2] - app[2] * so)
    back = palm_offset_m(hand, hand_model)[0] - mc.reach.dc_tip_m
    aim = (palm[0] - app[0] * back, palm[1] - app[1] * back, palm[2] - app[2] * back)
    notes = []
    if skill in mc.skills.variant:
        opts["variant"] = mc.skills.variant[skill]
    if _prompt_ok(skill):
        opts["prompt"] = spec.text
    else:
        notes.append(f"{skill} takes no request prompt: generated with the skill's own text")
    req = MotionRequest(skill_id=skill, end_effector=f"{hand}_rubber_hand", options=opts,
                        target={"position": list(aim), "frame": "robot_base", "frame_pose_world": {"pos": [0.0, 0.0, 0.0]}},
                        **base)  # fmt: skip
    return RequestPlan(req, skill, hand, palm, aim, app, notes)


def explore_spec(move: ExploreMove, mc: MotionTrackConfig, seed: int | None = None) -> DCMotionSpec:
    """The DreamControl spec of one explore move (text from ``texts``; every move is a generated motion).

    Example:
        >>> from agentic_humanoids.taskloop.motion.config import load_motion_config
        >>> s = explore_spec(ExploreMove(kind="sidestep", magnitude=0.2, reason="table left"), load_motion_config())
        >>> s.kind, s.text
        ('explore', 'a person side steps to the left about 0.20 meters and stands still')
    """
    k, m = move.kind, move.magnitude
    key = {"sidestep": "sidestep_left" if m > 0 else "sidestep_right", "turn": "turn_left" if m > 0 else "turn_right"}.get(k, k)
    text = mc.texts[key].format(m=abs(m))
    kind = "posture" if k in ("look_lower", "stand_tall") else ("walk" if k == "walk" else "explore")
    return DCMotionSpec(text=text, kind=kind, explore=move, seed=seed)


def walk_spec(walk: WalkSpec, mc: MotionTrackConfig, seed: int | None = None) -> DCMotionSpec:
    """A walk as a DreamControl spec (forward walk text; turns and side walks use the explore texts).

    Example:
        >>> from agentic_humanoids.taskloop.motion.config import load_motion_config
        >>> walk_spec(WalkSpec(dx_m=0.6), load_motion_config()).text
        'a person walks forward about 0.60 meters and stops'
    """
    if abs(walk.dyaw_deg) > 0 and walk.distance_m() == 0:
        key, m = ("turn_left" if walk.dyaw_deg > 0 else "turn_right"), abs(walk.dyaw_deg)
    elif abs(walk.dy_m) > abs(walk.dx_m):
        key, m = ("sidestep_left" if walk.dy_m > 0 else "sidestep_right"), abs(walk.dy_m)
    elif walk.dx_m < 0:
        key, m = "back", abs(walk.dx_m)
    else:
        key, m = "walk", walk.dx_m
    return DCMotionSpec(text=mc.texts[key].format(m=m), kind="walk", walk=walk, seed=seed)


def expected_displacement(spec: DCMotionSpec) -> tuple[float, float, float, float] | None:
    """``(dx_m, dy_m, dyaw_deg, pelvis_drop_m)`` a whole-body clip must produce (None: nothing to check).

    Example:
        >>> expected_displacement(DCMotionSpec(text="x", kind="explore", explore=ExploreMove(kind="back", magnitude=0.3)))
        (-0.3, 0.0, 0.0, 0.0)
        >>> expected_displacement(DCMotionSpec(text="x", kind="walk", walk=WalkSpec(dx_m=0.5, dyaw_deg=10)))
        (0.5, 0.0, 10.0, 0.0)
    """
    if spec.walk is not None:
        return (spec.walk.dx_m, spec.walk.dy_m, spec.walk.dyaw_deg, 0.0)
    e = spec.explore
    if e is None:
        return None
    return {"back": (-e.magnitude, 0.0, 0.0, 0.0), "forward": (e.magnitude, 0.0, 0.0, 0.0), "walk": (e.magnitude, 0.0, 0.0, 0.0),
            "sidestep": (0.0, e.magnitude, 0.0, 0.0), "turn": (0.0, 0.0, e.magnitude, 0.0),
            "look_lower": (0.0, 0.0, 0.0, e.magnitude), "stand_tall": (0.0, 0.0, 0.0, 0.0)}[e.kind]  # fmt: skip
