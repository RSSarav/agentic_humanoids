"""Planner side of the scripted hand skill: the two skills the planning agent can call (``close_hand``,
``open_hand``), the "hand step" record for one call, and merging a step into a motion step's hand schedule.

A plan can then be "run a reach or pick motion, then close the hand with the script". A hand step runs in one of two
ways, chosen by its ``when`` field:

* ``now``: a standalone step; ``command`` is the robot command (``scripts/real/robot/hand_skill.py grasp|release``).
* ``at_contact``: attached to the preceding motion step; :func:`add_to_schedule` turns it into a timed action in that
  step's ``hand_schedule.json``.

Nothing here talks to a hand or to the robot, and nothing here is wired into the agent, the executor or
``g1_task.sh`` yet. Guide: ``docs/hand_skills.md``. Only the ``power`` grasp has been tried on the real hands
(``HandStep.tried_on_real_hand``).

Example:
    >>> [s["skill_id"] for s in hand_skills()]
    ['close_hand', 'open_hand']
    >>> step = build_hand_step("close_hand", object_class="cube", extents_m=[0.025, 0.025, 0.025])
    >>> step.status, step.when, step.hand, step.grasp_type, step.tried_on_real_hand
    ('READY', 'now', 'right', 'pinch', False)
    >>> step.command
    'python3 ah_tools/hand_skill.py grasp --type pinch --hand right --grasps ah_tools/hand_grasps.json --config ah_tools/gripper.json --result ah_tools/hand_result.json'
    >>> timed = build_hand_step("close_hand", when="at_contact", motion_arm="left")
    >>> add_to_schedule({"version": 1, "fps": 50, "frames": 400, "before": [], "actions": []}, timed, t_s=3.2)["actions"]
    [{'t_s': 3.2, 'frame': 160, 'hand': 'left', 'action': 'grasp', 'grasp': 'power'}]
"""

from __future__ import annotations

import copy
import shlex
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from agentic_humanoids.common.errors import AHError, ErrorInfo, make_error
from agentic_humanoids.real.grasp_library import GraspLibrary, load_grasp_library, select_grasp

__all__ = ["HandStep", "hand_skills", "agent_skills", "prompt_text", "hand_action_of", "build_hand_step",
           "add_to_schedule", "SCHEDULE_ACTIONS"]  # fmt: skip

When = Literal["now", "at_contact"]
SIDES = ("left", "right")
#: Action names of ``hand_schedule.json`` (and of ``inspire_hand.py track``).
SCHEDULE_ACTIONS = ("open", "grasp", "release")

_CLOSE_TEXT = "Close the hand on what is between its fingers with a scripted grasp; each finger stops at contact. The body does not move."
_CLOSE_WHEN = ("The Inspire hands are mounted, and either the instruction asks for the hand action itself (\"close your "
               "right hand\", \"grip it\"), or this step follows a motion step that brings the hand to the object (reach "
               "or pick, then close_hand).")  # fmt: skip
_OPEN_TEXT = "Open the hand to let go of what it holds. The body does not move."
_OPEN_WHEN = ("The Inspire hands are mounted, and either the instruction asks for the hand action itself (\"open your "
              "hand\", \"let go\"), or this step follows a motion step that brings the held object to where it goes.")  # fmt: skip


class HandStep(BaseModel):
    """One planned hand action, JSON-serialisable (``model_dump(mode="json")``); nothing has been executed.

    ``when`` ``now``: ``argv`` / ``command`` is the robot command, relative to the robot's working folder; it asks
    before moving unless ``--yes`` is appended. ``when`` ``at_contact``: no command; ``schedule_actions`` are the
    entries :func:`add_to_schedule` adds to the preceding motion step's schedule. ``status`` ``ERROR``: ``error`` says
    why nothing was planned. ``why`` is how the grasp type was chosen.

    Example:
        >>> s = build_hand_step("close_hand", hand="right", object_class="tray", extents_m=[0.40, 0.30, 0.03])
        >>> s.status, s.error.detail["reason"], s.command
        ('ERROR', 'NEEDS_BOTH_HANDS', None)
    """

    model_config = ConfigDict(extra="forbid")

    skill_id: str
    action: Literal["grasp", "release"] | None = None
    when: When = "now"
    status: Literal["READY", "ERROR"]
    object_id: str | None = None
    object_class: str | None = None
    extents_m: list[float] | None = None
    hand: Literal["left", "right", "both"] | None = None
    hands: list[str] = []
    grasp_type: str | None = None
    why: str = ""
    tried_on_real_hand: bool = False
    argv: list[str] | None = None
    command: str | None = None
    result_file: str | None = None
    schedule_actions: list[dict[str, str]] = []
    operator_first: list[str] = []
    executed_on_robot: bool = False
    error: ErrorInfo | None = None


def hand_skills(library: GraspLibrary | None = None) -> list[dict[str, Any]]:
    """The two skills, registry style: id, one-line description, aliases, parameters, when to choose.

    For a keyword provider: ``skill_id`` and ``aliases``. For an LLM provider: ``description``, ``when_to_choose`` and
    ``parameters`` (a JSON-schema object; every parameter is optional). ``action`` is the robot / schedule action;
    ``requires`` / ``effects`` use the predicate vocabulary of ``configs/skills.yaml`` (``predicates``).

    Example:
        >>> close, open_ = hand_skills()
        >>> close["skill_id"], close["aliases"], close["action"]
        ('close_hand', ['close', 'grip', 'grasp', 'squeeze', 'hold', 'clamp'], 'grasp')
        >>> close["parameters"]["properties"]["hand"]["enum"], close["parameters"]["properties"]["grasp"]["enum"]
        (['left', 'right', 'both'], ['power', 'hook', 'pinch', 'tripod', 'clamp'])
        >>> open_["skill_id"], open_["aliases"], sorted(open_["parameters"]["properties"]), open_["action"]
        ('open_hand', ['open', 'release', 'let go', 'drop'], ['hand'], 'release')
    """
    lib = library or load_grasp_library()
    sk = lib.skill
    hand = {"type": "string", "enum": [*SIDES, "both"],
            "description": f"Which hand. Default: the arm the preceding motion step used, else {sk.default_hand}."}  # fmt: skip
    grasp = {"type": "string", "enum": list(lib.grasps),
             "description": ("Grasp type. Default: chosen from the grounded object's class and size when the step names "
                             f"an object, else {sk.default_grasp}. "
                             + " ".join(f"{n}: {g.use_for}" for n, g in lib.grasps.items()))}  # fmt: skip
    common = {"status": "experimental", "accepts_classes": ["*"], "object_optional": True, "moves_body": False,
              "deployment_only": True}  # fmt: skip
    return [
        {"skill_id": sk.close_id, "description": _CLOSE_TEXT, "aliases": list(sk.close_aliases),
         "parameters": {"type": "object", "properties": {"hand": hand, "grasp": grasp}, "required": []},
         "when_to_choose": _CLOSE_WHEN, "action": "grasp", "requires": ["standing", "hand_free"],
         "effects": ["holding($obj)"], **common},
        {"skill_id": sk.open_id, "description": _OPEN_TEXT, "aliases": list(sk.open_aliases),
         "parameters": {"type": "object", "properties": {"hand": hand}, "required": []},
         "when_to_choose": _OPEN_WHEN, "action": "release", "requires": ["standing"], "effects": ["hand_free"],
         **common},
    ]  # fmt: skip


def agent_skills(library: GraspLibrary | None = None) -> list[Any]:
    """:func:`hand_skills` as ``agent.semantics.AgentSkill`` objects, enabled, ready to add to the real runtime's
    registry (``real.runtime.agent_registry``) when the hands are mounted.

    Example:
        >>> s = agent_skills()[0]
        >>> s.skill_id, s.agent_enabled, s.deployment_only, s.aliases[:3], s.effects
        ('close_hand', True, True, ('close', 'grip', 'grasp'), ('holding($obj)',))
    """
    from agentic_humanoids.agent.semantics import AgentSkill

    return [AgentSkill(skill_id=d["skill_id"], description=f"{d['description']} Choose it when: {d['when_to_choose']}",
                       status=d["status"], in_registry=True, accepts_classes=tuple(d["accepts_classes"]),
                       requires=tuple(d["requires"]), effects=tuple(d["effects"]), aliases=tuple(d["aliases"]),
                       agent_enabled=True, deployment_only=True)
            for d in hand_skills(library)]  # fmt: skip


def prompt_text(library: GraspLibrary | None = None) -> str:
    """The lines to add to an LLM agent's system prompt when the hand skills are enabled (one skill per line).

    Example:
        >>> print(prompt_text().splitlines()[1])
        open_hand(hand): Open the hand to let go of what it holds. The body does not move. Choose it when: The Inspire hands are mounted, and either the instruction asks for the hand action itself ("open your hand", "let go"), or this step follows a motion step that brings the held object to where it goes. hand: Which hand. Default: the arm the preceding motion step used, else right.
    """
    lines = []
    for d in hand_skills(library):
        props = d["parameters"]["properties"]
        params = " ".join(f"{k}: {v['description']}" for k, v in props.items())
        lines.append(f"{d['skill_id']}({', '.join(props)}): {d['description']} Choose it when: {d['when_to_choose']} {params}")
    return "\n".join(lines)


def hand_action_of(skill_id: str, library: GraspLibrary | None = None) -> Literal["grasp", "release"] | None:
    """``grasp`` / ``release`` for one of the two hand skill ids, else None (how an executor recognises a hand step).

    Example:
        >>> hand_action_of("close_hand"), hand_action_of("open_hand"), hand_action_of("press_button_stand")
        ('grasp', 'release', None)
    """
    sk = (library or load_grasp_library()).skill
    return {sk.close_id: "grasp", sk.open_id: "release"}.get(skill_id)  # type: ignore[return-value]


def _bad(reason: str, message: str, code: str = "INVALID_REQUEST") -> ErrorInfo:
    return make_error(code, message, stage="real", retryable=False, detail={"reason": reason})


def build_hand_step(skill_id: str, *, hand: str | None = None, grasp: str | None = None, when: When = "now",
                    motion_arm: str | None = None, object_id: str | None = None, object_class: str | None = None,
                    extents_m: Sequence[float] | None = None, mounted: Sequence[str] = SIDES,
                    result_file: str | None = None, library: GraspLibrary | None = None) -> HandStep:  # fmt: skip
    """Build the hand step for one ``close_hand`` / ``open_hand`` call; never raises for a bad request (``status``
    ``ERROR`` with the reason instead).

    Args:
        skill_id: ``close_hand`` or ``open_hand``.
        hand: ``left`` | ``right`` | ``both``. Default: ``motion_arm``, else ``skill.default_hand`` (right). A
            two-hand grasp type always uses both hands.
        grasp: grasp type for ``close_hand``. Default: :func:`~agentic_humanoids.real.grasp_library.select_grasp` on
            ``object_class`` + ``extents_m`` when both are given, else ``skill.default_grasp`` (power). Ignored by
            ``open_hand``.
        when: ``now`` (standalone: the step carries the robot command) or ``at_contact`` (the step carries
            ``schedule_actions`` for :func:`add_to_schedule`).
        motion_arm: the arm the preceding motion step used (``left`` | ``right``), if there was one.
        object_id, object_class, extents_m: the grounded object, if the step names one.
        mounted: which hands are on the robot.
        result_file: where the robot writes the result JSON (default ``skill.result_file`` in the tools folder).

    Example:
        >>> s = build_hand_step("close_hand", motion_arm="left"); s.hand, s.grasp_type, s.why
        ('left', 'power', 'no grounded object: the default grasp, power')
        >>> s = build_hand_step("close_hand", object_class="tray", extents_m=[0.40, 0.30, 0.03]); s.grasp_type, s.hands
        ('clamp', ['left', 'right'])
        >>> s = build_hand_step("close_hand", grasp="tripod", hand="both", when="at_contact"); s.command, s.schedule_actions
        (None, [{'hand': 'left', 'action': 'grasp', 'grasp': 'tripod'}, {'hand': 'right', 'action': 'grasp', 'grasp': 'tripod'}])
        >>> s = build_hand_step("open_hand", motion_arm="left"); s.action, s.argv[2:5], s.schedule_actions
        ('release', ['release', '--hand', 'left'], [{'hand': 'left', 'action': 'release'}])
        >>> build_hand_step("close_hand", grasp="suction").error.detail, build_hand_step("wave").error.code.value
        ({'reason': 'UNKNOWN_GRASP'}, 'UNKNOWN_SKILL')
    """
    lib = library or load_grasp_library()
    sk = lib.skill
    action = hand_action_of(skill_id, lib)
    have = [h for h in SIDES if h in mounted]
    base: dict[str, Any] = {"skill_id": skill_id, "action": action, "when": when if when in ("now", "at_contact") else "now",
                            "object_id": object_id, "object_class": object_class,
                            "extents_m": None if extents_m is None else [float(v) for v in extents_m]}  # fmt: skip

    def fail(error: ErrorInfo) -> HandStep:
        return HandStep(**base, status="ERROR", why=error.message, error=error)

    if action is None:
        return fail(_bad("NOT_A_HAND_SKILL", f"{skill_id!r} is not a hand skill ({sk.close_id}, {sk.open_id})", "UNKNOWN_SKILL"))
    if when not in ("now", "at_contact"):
        return fail(_bad("BAD_WHEN", f"when must be now or at_contact, got {when!r}"))
    if hand not in (None, *SIDES, "both") or motion_arm not in (None, *SIDES):
        return fail(_bad("BAD_HAND", f"hand must be left, right or both and motion_arm left or right, got {hand!r}, {motion_arm!r}"))
    if not have:
        return fail(_bad("NO_HAND_MOUNTED", "no hand is mounted"))

    g, why, both_needed = None, "", False
    if action == "release":
        why = "open_hand opens the hand; no grasp type" + (f" ('{grasp}' ignored)" if grasp else "")
    elif grasp is not None:
        if grasp not in lib.grasps:
            return fail(_bad("UNKNOWN_GRASP", f"unknown grasp type {grasp!r}; the library has {sorted(lib.grasps)}"))
        g, why = lib.grasps[grasp], f"grasp type {grasp} asked for"
    elif object_class is not None and extents_m is not None:
        one_hand_only = hand in SIDES or motion_arm is not None or len(have) < 2
        choice = select_grasp(object_class, extents_m, both_hands=not one_hand_only, library=lib)
        if choice.error is not None:
            return fail(choice.error)
        grasp, g, why = choice.grasp_type, lib.grasps[choice.grasp_type], choice.rule
    else:
        grasp, g = sk.default_grasp, lib.grasps[sk.default_grasp]
        why = f"no grounded object: the default grasp, {grasp}"
    if g is not None and g.hands == "both":
        both_needed = True
        if hand in SIDES or len(have) < 2:
            return fail(_bad("NEEDS_BOTH_HANDS", f"{grasp} is a two-hand grasp; hand {hand or 'both'} asked for, mounted: {have}",
                             "NO_FEASIBLE_CANDIDATE"))  # fmt: skip
    want = "both" if both_needed else hand or motion_arm or (sk.default_hand if sk.default_hand in have else have[0])
    hands = list(SIDES) if want == "both" else [want]
    missing = [h for h in hands if h not in have]
    if missing:
        return fail(_bad("HAND_NOT_MOUNTED", f"the {' and '.join(missing)} hand is not mounted (mounted: {have})"))

    acts = [{"hand": h, "action": action, **({"grasp": grasp} if action == "grasp" else {})} for h in hands]
    first = [(g.operator_first if g is not None else lib.release.operator_first)] if when == "now" else []
    step = HandStep(**base, status="READY", hand=want, hands=hands, grasp_type=grasp if action == "grasp" else None,
                    why=why, tried_on_real_hand=g is None or g.status == "tried", schedule_actions=acts,
                    operator_first=[*first, sk.operator_always])  # fmt: skip
    if when == "at_contact":
        return step
    tools = sk.robot_tools_dir.rstrip("/")
    result = result_file or f"{tools}/{sk.result_file}"
    kind = ["grasp", "--type", grasp] if action == "grasp" else ["release"]
    argv = ["python3", f"{tools}/{sk.script}", *kind, "--hand", want, "--grasps", f"{tools}/{sk.grasps_file}",
            "--config", f"{tools}/{sk.hands_file}", "--result", result]  # fmt: skip
    return step.model_copy(update={"argv": argv, "command": shlex.join(argv), "result_file": result})


def add_to_schedule(schedule: dict[str, Any], step: HandStep, *, t_s: float | None = None, frame: int | None = None,
                    open_before: bool = True) -> dict[str, Any]:  # fmt: skip
    """Add an ``at_contact`` hand step to a motion step's hand schedule; returns a new schedule (the input is not
    changed).

    Schedule format (``hand_schedule.json``): ``{"version": 1, "motion", "fps", "frames", "duration_s", "arm",
    "before": [{"hand", "action"}], "actions": [{"t_s", "frame", "hand", "action"}]}``. One action is added per hand
    of the step, at the contact time: ``grasp`` (with the extra key ``"grasp": "<type>"``; a consumer that does not
    know the key still sees a plain ``grasp``) or ``release``. Give the contact as ``t_s`` (seconds from the start of
    the playback), as ``frame``, or both (they must agree within one frame); the other is computed from ``fps``. An
    action already at that frame for that hand is replaced; ``actions`` stay sorted by time. ``open_before``: a hand
    that is to grasp and has no ``before`` entry gets ``{"hand", "action": "open"}``, so it arrives open.

    Raises:
        AHError: ``INVALID_REQUEST`` with ``detail["reason"]`` ``STEP_NOT_READY``, ``STEP_NOT_AT_CONTACT``,
            ``BAD_SCHEDULE``, ``NO_CONTACT_TIME``, ``CONTACT_MISMATCH`` or ``CONTACT_OUT_OF_RANGE``.

    Example:
        >>> sched = {"version": 1, "motion": "pick_cube", "fps": 50, "frames": 400, "duration_s": 8.0, "arm": "right",
        ...          "before": [], "actions": [{"t_s": 6.0, "frame": 300, "hand": "right", "action": "release"}]}
        >>> step = build_hand_step("close_hand", grasp="pinch", when="at_contact", motion_arm=sched["arm"])
        >>> out = add_to_schedule(sched, step, frame=160)
        >>> out["before"], out["actions"][0], len(out["actions"]), len(sched["actions"])
        ([{'hand': 'right', 'action': 'open'}], {'t_s': 3.2, 'frame': 160, 'hand': 'right', 'action': 'grasp', 'grasp': 'pinch'}, 2, 1)
        >>> try:
        ...     add_to_schedule(sched, step, t_s=9.0)
        ... except AHError as e:
        ...     print(e.info.detail["reason"])
        CONTACT_OUT_OF_RANGE
    """

    def bad(reason: str, message: str) -> AHError:
        return AHError(_bad(reason, f"hand schedule: {message}"))

    if step.status != "READY" or not step.schedule_actions:
        raise bad("STEP_NOT_READY", f"the hand step is not ready ({step.why})")
    if step.when != "at_contact":
        raise bad("STEP_NOT_AT_CONTACT", "the hand step has when = now: it runs as its own robot command")
    fps = schedule.get("fps") if isinstance(schedule, dict) else None
    if not isinstance(schedule, dict) or schedule.get("version") != 1 or not isinstance(fps, (int, float)) or fps <= 0:
        raise bad("BAD_SCHEDULE", "want a schedule with version 1 and fps > 0")
    if not isinstance(schedule.get("actions", []), list) or not isinstance(schedule.get("before", []), list):
        raise bad("BAD_SCHEDULE", "actions and before must be lists")
    if t_s is None and frame is None:
        raise bad("NO_CONTACT_TIME", "give the contact as t_s, frame, or both")
    f = int(round(float(t_s) * fps)) if frame is None else int(frame)
    t = f / fps if t_s is None else float(t_s)
    if abs(t * fps - f) > 1.0:
        raise bad("CONTACT_MISMATCH", f"t_s {t} and frame {f} disagree at {fps} fps")
    frames, dur = schedule.get("frames"), schedule.get("duration_s")
    if f < 0 or t < 0 or (frames is not None and f > frames - 1) or (dur is not None and t > dur):
        raise bad("CONTACT_OUT_OF_RANGE", f"contact at {t} s (frame {f}) is outside the motion ({frames} frames, {dur} s)")
    out = copy.deepcopy(schedule)
    hands = {a["hand"] for a in step.schedule_actions}
    actions = [a for a in out.get("actions", []) if not (a.get("frame") == f and a.get("hand") in hands)]
    actions += [{"t_s": round(t, 4), "frame": f, **a} for a in step.schedule_actions]
    out["actions"] = sorted(actions, key=lambda a: (a["t_s"], a["hand"]))
    out["before"] = list(out.get("before", []))
    for a in step.schedule_actions:
        if open_before and a["action"] == "grasp" and not any(b.get("hand") == a["hand"] for b in out["before"]):
            out["before"].append({"hand": a["hand"], "action": "open"})
    return out
