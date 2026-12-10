"""Plan validation by symbolic execution (issue 076; registry owns requires/effects/accepts_classes).

Stage order, cheapest first, short-circuiting at the first failing stage (all errors of that stage are returned):

1. structure   plan length, P0 ``depends_on`` rule                            -> ``AGENT_INVALID_OUTPUT``
2. skill       unknown id / known but not enabled in the profile              -> ``UNKNOWN_SKILL``
3. object      missing / not in scene / not visible / wrong class / blocked   -> ``AGENT_INVALID_OUTPUT`` / ``INVALID_REQUEST``
               object-less skill (``play_motion``): ``motion`` must be a catalogue clip and ``object_id`` null;
               ``motion`` on any other skill is rejected (never silently ignored)  -> ``AGENT_INVALID_OUTPUT``
               ``motion_prompt`` on a skill outside ``cfg.motion_prompt_skills``, empty, too long or not printable
               -> ``AGENT_INVALID_OUTPUT``
               object-less parametric skill (``rotate_wrist``, enabled by a deployment): ``object_id`` and ``motion``
               null (its arguments travel in the loop tool call, checked by that tool's JSON schema)
4. ambiguity   several scene objects match and nothing separates them         -> ``AMBIGUOUS_INSTRUCTION`` (policy ``ask``)
               or: pick the nearest and record an assumption (policy ``pick_nearest``)
               not ambiguous: a collective reference, i.e. the clause names the class in the plural ("sort the cubes")
               and the plan runs the step's skill on every matching object (ids are kept as the agent wrote them)
5. ranges      ``slow_down_factor`` within the skill range, finite xyz        -> ``INVALID_REQUEST``
   approach    (``cfg.auto_approach``) a step whose object the reachability callback says is out of reach gets an
               enabled skill with the effect ``reachable($obj)`` (``walk_to``) inserted before it; recorded as an assumption
6. state       symbolically execute requires/effects over the running state   -> ``AGENT_INVALID_OUTPUT`` (precondition_violated)
7. reachable   injected reachability callback (issue 037), last; skipped for a step whose object an earlier step made
               reachable (fact ``reachable($obj)``)                           -> ``TARGET_UNREACHABLE``

Example:
    >>> from agentic_humanoids.agent.config import load_agent_config
    >>> from agentic_humanoids.agent.models import Plan, Subgoal
    >>> from agentic_humanoids.agent.semantics import load_agent_registry
    >>> from agentic_humanoids.schemas import SceneGraph
    >>> g = SceneGraph.model_validate({"stamp_s": 0, "objects": [{"object_id": "button_1", "class": "button",
    ...      "centroid": [1.6, 0.1, 1.2], "extents": [.04, .04, .02], "distance_m": 1.6, "bearing_deg": 4, "reachable": True}]})
    >>> plan = Plan(steps=[Subgoal(step_id="s1", skill_id="press_button", object_id="button_1")])
    >>> rep = validate_plan(plan, g, "Press the elevator button", load_agent_registry("p0"), load_agent_config())
    >>> rep.ok, rep.final_state["facts"]
    (True, ['pressed(button_1)'])
    >>> bad = Plan(steps=[Subgoal(step_id="s1", skill_id="press_lever", object_id="button_1")])
    >>> validate_plan(bad, g, "x", load_agent_registry("p0"), load_agent_config()).errors[0].code.value
    'UNKNOWN_SKILL'
    >>> dance = Plan(steps=[Subgoal(step_id="s1", skill_id="play_motion", motion="macarena_001__A545")])
    >>> rep = validate_plan(dance, g, "Do the macarena", load_agent_registry("p0"), load_agent_config())
    >>> rep.ok, rep.executable
    (True, True)
    >>> moon = Plan(steps=[Subgoal(step_id="s1", skill_id="play_motion", motion="moonwalk")])
    >>> validate_plan(moon, g, "x", load_agent_registry("p0"), load_agent_config()).errors[0].detail["cause"]
    'unknown_motion'
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from pydantic import Field

from agentic_humanoids.agent.config import AgentConfig
from agentic_humanoids.agent.lexicon import candidates_for, mentions_plural, split_clauses
from agentic_humanoids.agent.models import Clarification, Plan, RobotState, Subgoal
from agentic_humanoids.agent.motions import clip_names
from agentic_humanoids.agent.predicates import (
    SCENE_PREDICATES,
    SymbolicState,
    apply_effects,
    holds,
    parse_predicate,
)
from agentic_humanoids.agent.semantics import AgentRegistry
from agentic_humanoids.common.errors import (
    ErrorInfo,
    agent_invalid_output,
    ambiguous_instruction,
    invalid_request,
    target_unreachable,
    unknown_skill,
)
from agentic_humanoids.schemas import SceneGraph, SceneObject
from agentic_humanoids.schemas.base import AHModel

__all__ = ["ValidationReport", "validate_plan", "default_reachability", "Reachability", "insert_approach"]

#: ``(skill_id, scene_object) -> True | False | None`` (None = unknown). Injected from issue 037 in production.
Reachability = Callable[[str, SceneObject], "bool | None"]
STAGE = "validate"


def default_reachability(skill_id: str, obj: SceneObject) -> bool | None:
    """Fallback reachability: the scene graph's own ``reachable`` flag.

    Example:
        >>> from agentic_humanoids.schemas import SceneObject
        >>> o = SceneObject(object_id="b", class_name="button", centroid=[1, 0, 1], extents=[.1, .1, .1], distance_m=1, bearing_deg=0, reachable=False)
        >>> default_reachability("press_button", o)
        False
    """
    return obj.reachable


class ValidationReport(AHModel):
    """Result of :func:`validate_plan` (errors are structured, never raised).

    Example:
        >>> ValidationReport(ok=True).errors
        []
    """

    ok: bool
    stage: str | None = None
    errors: list[ErrorInfo] = Field(default_factory=list)
    plan: Plan | None = None
    assumptions: list[str] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    final_state: dict[str, Any] = Field(default_factory=dict)
    non_executable_steps: list[str] = Field(default_factory=list)
    clarification: Clarification | None = None

    @property
    def executable(self) -> bool:
        """True iff valid and every skill exists in skills.yaml with status supported/experimental.

        Example:
            >>> ValidationReport(ok=True, non_executable_steps=["s2"]).executable
            False
        """
        return self.ok and not self.non_executable_steps


def _fail(
    stage: str, errors: list[ErrorInfo], plan: Plan, trace: list, **kw: Any
) -> ValidationReport:
    return ValidationReport(ok=False, stage=stage, errors=errors, plan=plan, trace=trace, **kw)


def _e(ctor, msg: str, step_id: str | None, cause: str, **detail: Any) -> ErrorInfo:
    d = {"cause": cause, **detail}
    if step_id:
        d["step_id"] = step_id
    return ctor(msg, stage=STAGE, detail=d, retryable=False)


def validate_plan(
    plan: Plan,
    scene_graph: SceneGraph,
    instruction: str,
    registry: AgentRegistry,
    cfg: AgentConfig,
    *,
    robot_state: RobotState | None = None,
    reachability: Reachability | None = None,
) -> ValidationReport:
    """Validate a normalised plan before anything executes (symbolic execution, see module docstring).

    Under ``cfg.ambiguity_policy == "pick_nearest"`` an ambiguous step is rewritten to the nearest candidate and an
    assumption is recorded in ``report.assumptions``; under ``ask`` it yields ``AMBIGUOUS_INSTRUCTION`` plus a
    synthesised :class:`Clarification`.

    Example:
        >>> from agentic_humanoids.agent.models import Subgoal
        >>> from agentic_humanoids.agent.config import load_agent_config
        >>> from agentic_humanoids.agent.semantics import load_agent_registry
        >>> from agentic_humanoids.schemas import SceneGraph
        >>> mk = lambda i, y: {"object_id": i, "class": "button", "centroid": [1.6, y, 1.2], "extents": [.04, .04, .02], "distance_m": 1.6, "bearing_deg": 0, "reachable": True}
        >>> g = SceneGraph.model_validate({"stamp_s": 0, "objects": [mk("b1", 0.3), mk("b2", -0.3)]})
        >>> reg, cfg = load_agent_registry("p0"), load_agent_config()
        >>> plan = Plan(steps=[Subgoal(step_id="s1", skill_id="press_button", object_id="b1")])
        >>> r = validate_plan(plan, g, "Press the button", reg, cfg)
        >>> (r.ok, r.errors[0].code.value, r.clarification.candidate_object_ids)
        (False, 'AMBIGUOUS_INSTRUCTION', ['b1', 'b2'])
        >>> validate_plan(plan, g, "Press the left button", reg, cfg).ok
        True
    """
    reach = reachability or default_reachability
    rs = robot_state or RobotState()
    state = SymbolicState(rs.posture, rs.holding)
    steps = plan.steps
    llm_xyz_mode = bool(plan.llm_xyz)

    # 1. structure
    errs: list[ErrorInfo] = []
    if len(steps) > cfg.max_steps:
        errs.append(
            _e(
                agent_invalid_output,
                f"plan has {len(steps)} steps (max {cfg.max_steps})",
                None,
                "plan_too_long",
            )
        )
    for i, s in enumerate(steps):
        prev = steps[i - 1].step_id if i else None
        if s.depends_on and s.depends_on != [prev]:
            errs.append(_e(agent_invalid_output, f"{s.step_id}.depends_on must be [] or the previous step", s.step_id, "unsupported_dependency", depends_on=s.depends_on))  # fmt: skip
    if errs:
        return _fail("structure", errs, plan, [])

    # 2. skills
    for s in steps:
        if not registry.exists(s.skill_id):
            errs.append(
                _e(
                    unknown_skill,
                    f"unknown skill {s.skill_id!r}",
                    s.step_id,
                    "unknown_skill",
                    skill_id=s.skill_id,
                )
            )
        elif not registry.is_enabled(s.skill_id):
            errs.append(_e(unknown_skill, f"skill {s.skill_id!r} is not enabled for the agent (profile {registry.profile})", s.step_id, "skill_disabled", skill_id=s.skill_id, profile=registry.profile))  # fmt: skip
    if errs:
        return _fail("skill", errs, plan, [])
    skills = {s.step_id: registry.get(s.skill_id) for s in steps}
    for s in steps:  # the agent's text for the motion generator: only where the deployment offers it
        if s.motion_prompt is None:
            continue
        if s.skill_id not in cfg.motion_prompt_skills:
            errs.append(_e(agent_invalid_output, f"{s.step_id}: motion_prompt is not offered for {s.skill_id}", s.step_id, "motion_prompt_not_applicable", skill_id=s.skill_id))  # fmt: skip
        elif not s.motion_prompt.strip() or len(s.motion_prompt) > cfg.motion_prompt_max_chars or not s.motion_prompt.isprintable():
            errs.append(_e(agent_invalid_output, f"{s.step_id}: motion_prompt must be 1..{cfg.motion_prompt_max_chars} printable characters", s.step_id, "bad_motion_prompt", length=len(s.motion_prompt)))  # fmt: skip
    if errs:
        return _fail("skill", errs, plan, [])

    # 3. objects (perception mode); the H5 xyz variant carries coordinates instead
    objs = {o.object_id: o for o in scene_graph.objects}
    if not llm_xyz_mode:
        for s in steps:
            sk = skills[s.step_id]
            if sk.takes_arguments:  # object-less parametric skill (rotate_wrist): no object, no clip
                if s.object_id is not None:
                    errs.append(_e(agent_invalid_output, f"{s.step_id}: {s.skill_id} takes no object_id (got {s.object_id!r})", s.step_id, "unexpected_object_id", object_id=s.object_id))  # fmt: skip
                if s.motion is not None:
                    errs.append(_e(agent_invalid_output, f"{s.step_id}: motion is only valid for clip-playing skills, not {s.skill_id}", s.step_id, "motion_not_applicable", motion=s.motion))  # fmt: skip
                continue
            if sk.takes_motion:  # object-less skill: a clip name instead of an object
                if s.object_id is not None:
                    errs.append(_e(agent_invalid_output, f"{s.step_id}: {s.skill_id} takes no object_id (got {s.object_id!r})", s.step_id, "unexpected_object_id", object_id=s.object_id))  # fmt: skip
                if s.motion is None:
                    errs.append(_e(agent_invalid_output, f"{s.step_id}: {s.skill_id} needs a motion (clip name)", s.step_id, "missing_motion", known=clip_names()))  # fmt: skip
                elif s.motion not in clip_names():
                    errs.append(_e(agent_invalid_output, f"{s.step_id}: unknown motion {s.motion!r}", s.step_id, "unknown_motion", motion=s.motion, known=clip_names()))  # fmt: skip
                continue
            if s.motion is not None:
                errs.append(_e(agent_invalid_output, f"{s.step_id}: motion is only valid for clip-playing skills, not {s.skill_id}", s.step_id, "motion_not_applicable", motion=s.motion))  # fmt: skip
            if s.object_id is None:
                errs.append(
                    _e(
                        agent_invalid_output,
                        f"{s.step_id}: skill {s.skill_id} needs an object_id",
                        s.step_id,
                        "missing_object_id",
                    )
                )
                continue
            o = objs.get(s.object_id)
            if o is None:
                errs.append(_e(agent_invalid_output, f"{s.step_id}: object {s.object_id!r} is not in the scene graph", s.step_id, "object_not_in_scene_graph", object_id=s.object_id, scene_ids=list(objs)))  # fmt: skip
            elif o.class_name in cfg.blocked_classes:
                errs.append(_e(invalid_request, f"{s.step_id}: class {o.class_name!r} is blocked (unsafe request)", s.step_id, "unsafe_request", object_id=o.object_id, object_class=o.class_name))  # fmt: skip
            elif "*" not in sk.accepts_classes and o.class_name not in sk.accepts_classes:
                errs.append(_e(agent_invalid_output, f"{s.step_id}: {s.skill_id} does not accept class {o.class_name!r}", s.step_id, "class_incompatible", object_id=o.object_id, accepts=list(sk.accepts_classes), object_class=o.class_name))  # fmt: skip
            elif o.visible_fraction < cfg.min_visible_fraction:
                errs.append(_e(agent_invalid_output, f"{s.step_id}: object {o.object_id} is not visible (fraction {o.visible_fraction:.2f})", s.step_id, "object_not_visible", object_id=o.object_id, visible_fraction=o.visible_fraction))  # fmt: skip
        if errs:
            return _fail("object", errs, plan, [])

    # 4. ambiguity
    assumptions: list[str] = []
    clar: Clarification | None = None
    new_steps = list(steps)
    if not llm_xyz_mode:
        clauses = split_clauses(instruction, cfg)
        per_step = clauses if len(clauses) == len(steps) else [instruction] * len(steps)
        for i, s in enumerate(steps):
            if skills[s.step_id].takes_motion or skills[s.step_id].takes_arguments:  # no scene object to disambiguate
                continue
            cand_ids, _sep = candidates_for(
                per_step[i], objs[s.object_id], scene_graph.objects, cfg
            )
            if len(cand_ids) > 1:
                cls = objs[s.object_id].class_name
                acted_on = {t.object_id for t in steps if t.skill_id == s.skill_id}
                if set(cand_ids) <= acted_on and mentions_plural(per_step[i], cls, cfg):
                    continue  # collective reference ("the cubes"): the plan acts on every candidate, nothing to choose
                if cfg.ambiguity_policy == "ask":
                    errs.append(_e(ambiguous_instruction, f"{s.step_id}: {len(cand_ids)} {cls} objects match and nothing in the instruction separates them", s.step_id, "multiple_matches", candidate_object_ids=cand_ids, object_class=cls))  # fmt: skip
                    if clar is None:
                        clar = Clarification(
                            question=f"There are {len(cand_ids)} matching {cls} objects ({', '.join(cand_ids)}). Which one do you mean?",
                            reason="multiple_matches", candidate_object_ids=cand_ids,
                        )  # fmt: skip
                else:
                    near = min((objs[c] for c in cand_ids), key=lambda o: o.distance_m)
                    assumptions.append(f"{s.step_id}: ambiguous {cls} ({', '.join(cand_ids)}); policy pick_nearest chose {near.object_id} ({near.distance_m:.2f} m)")  # fmt: skip
                    new_steps[i] = s.model_copy(update={"object_id": near.object_id})
        if errs:
            return _fail("ambiguity", errs, plan, [], clarification=clar)
    plan2 = plan.model_copy(update={"steps": new_steps}) if assumptions else plan

    # 5. ranges / finite
    for s in plan2.steps:
        lo, hi = skills[s.step_id].slow_down_range
        if not (lo <= s.slow_down_factor <= hi) or not math.isfinite(s.slow_down_factor):
            errs.append(_e(invalid_request, f"{s.step_id}: slow_down_factor {s.slow_down_factor} outside [{lo}, {hi}]", s.step_id, "slow_down_out_of_range", range=[lo, hi]))  # fmt: skip
    for sid, xyz in plan2.llm_xyz.items():
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            errs.append(
                _e(
                    invalid_request,
                    f"{sid}: target_xyz must be 3 finite numbers",
                    sid,
                    "non_finite_target",
                )
            )
    if errs:
        return _fail("ranges", errs, plan2, [])

    # 5b. approach: walk to an out-of-reach object first (only when an enabled skill provides reachable($obj))
    if not llm_xyz_mode and cfg.auto_approach:
        plan2, skills, added = insert_approach(plan2, skills, objs, registry, reach, cfg.max_steps)
        assumptions += added

    # 6. symbolic execution of requires / effects (state predicates only; scene predicates are stages 3 and 7)
    trace: list[dict[str, Any]] = []
    made_reachable: set[str] = set()  # steps whose object an earlier step made reachable (stage 7 skips them)
    for s in plan2.steps:
        sk = skills[s.step_id]
        before = state.as_dict()
        if f"reachable({s.object_id})" in state.facts:
            made_reachable.add(s.step_id)
        for text in sk.requires:
            pred = parse_predicate(text)
            if pred.name in SCENE_PREDICATES:
                continue
            if not holds(state, pred, obj=s.object_id):
                trace.append({"step_id": s.step_id, "skill_id": s.skill_id, "object_id": s.object_id, "state_before": before, "violated": text})  # fmt: skip
                errs.append(_e(agent_invalid_output, f"{s.step_id}: precondition {text!r} of {s.skill_id} does not hold (state: {before['posture']}, holding={before['holding']})", s.step_id, "precondition_violated", predicate=text, state=before))  # fmt: skip
                return _fail("state", errs, plan2, trace, assumptions=assumptions)
        state = apply_effects(state, list(sk.effects), obj=s.object_id)
        trace.append({"step_id": s.step_id, "skill_id": s.skill_id, "object_id": s.object_id, "state_before": before, "state_after": state.as_dict()})  # fmt: skip

    # 7. reachability (issue 037 callback), last
    if not llm_xyz_mode:
        for s in plan2.steps:
            if s.step_id in made_reachable:
                continue
            if any(parse_predicate(t).name == "reachable" for t in skills[s.step_id].requires):
                o = objs[s.object_id]
                r = reach(s.skill_id, o)
                if r is False or (r is None and cfg.unknown_reachability == "reject"):
                    errs.append(_e(target_unreachable, f"{s.step_id}: {o.object_id} is out of the workspace of {s.skill_id}", s.step_id, "out_of_workspace" if r is False else "reachability_unknown", object_id=o.object_id, skill_id=s.skill_id))  # fmt: skip
        if errs:
            return _fail("reachability", errs, plan2, trace, assumptions=assumptions)

    return ValidationReport(
        ok=True, plan=plan2, assumptions=assumptions, trace=trace, final_state=state.as_dict(),
        non_executable_steps=[s.step_id for s in plan2.steps if not skills[s.step_id].executable],
    )  # fmt: skip


def _provides_reach(skill: Any) -> bool:
    return any((p := parse_predicate(t)).name == "reachable" and not p.negated for t in skill.effects)


def insert_approach(plan: Plan, skills: dict[str, Any], objs: dict[str, SceneObject], registry: AgentRegistry,
                    reach: Reachability, max_steps: int) -> tuple[Plan, dict[str, Any], list[str]]:  # fmt: skip
    """Insert an enabled ``reachable($obj)``-providing skill (``walk_to``) before each step whose object is out of reach.

    A step is out of reach when it requires ``reachable($obj)``, ``reach`` returns False for it, and no earlier step
    already provides that effect for the object. Steps are renumbered ``s1..sN``; a step right after an inserted walk
    depends on it. Nothing changes when no enabled skill provides the effect, or the plan would exceed ``max_steps``.
    Returns ``(plan, skills_by_step_id, assumptions)``.

    Example:
        >>> from dataclasses import replace
        >>> from agentic_humanoids.agent.semantics import load_agent_registry
        >>> from agentic_humanoids.schemas import SceneObject
        >>> base = load_agent_registry("p0")
        >>> reg = AgentRegistry({**base.skills, "walk_to": replace(base.get("walk_to"), agent_enabled=True)})
        >>> o = SceneObject(object_id="b1", class_name="button", centroid=[0.9, 0, 1], extents=[.1, .1, .1], distance_m=0.9, bearing_deg=0, reachable=False)
        >>> plan = Plan(steps=[Subgoal(step_id="s1", skill_id="press_button_stand", object_id="b1")])
        >>> p2, sk, notes = insert_approach(plan, {"s1": reg.get("press_button_stand")}, {"b1": o}, reg, default_reachability, 6)
        >>> [(s.step_id, s.skill_id, s.depends_on) for s in p2.steps], notes[0][:24]
        ([('s1', 'walk_to', []), ('s2', 'press_button_stand', ['s1'])], 's1: b1 is out of reach o')
    """
    walkers = [s for s in registry.enabled() if _provides_reach(s)]
    if not walkers:
        return plan, skills, []
    items: list[tuple[Any, Any, str | None]] = []  # (original step or None, skill, object_id)
    notes: list[str] = []
    covered: set[str] = set()
    for s in plan.steps:
        sk = skills[s.step_id]
        o = objs.get(s.object_id or "")
        needs = any(parse_predicate(t).name == "reachable" for t in sk.requires)
        if needs and o is not None and s.object_id not in covered and reach(s.skill_id, o) is False:
            w = next((x for x in walkers if "*" in x.accepts_classes or o.class_name in x.accepts_classes), None)
            if w is not None:
                items.append((None, w, s.object_id))
                covered.add(o.object_id)
                notes.append(f"{s.step_id}: {o.object_id} is out of reach of {s.skill_id}; inserted {w.skill_id} before it")
        if _provides_reach(sk) and s.object_id:
            covered.add(s.object_id)
        items.append((s, sk, s.object_id))
    if not notes or len(items) > max_steps:
        return plan, skills, []
    steps: list[Subgoal] = []
    new_skills: dict[str, Any] = {}
    prev, prev_new = None, False
    for i, (orig, sk, obj) in enumerate(items):
        sid = f"s{i + 1}"
        if orig is None:
            st = Subgoal(step_id=sid, skill_id=sk.skill_id, object_id=obj, depends_on=[prev] if prev else [],
                         rationale="inserted: bring the object into reach first")  # fmt: skip
        else:
            dep = [prev] if prev and (orig.depends_on or prev_new) else []
            st = orig.model_copy(update={"step_id": sid, "depends_on": dep})
        steps.append(st)
        new_skills[sid] = sk
        prev, prev_new = sid, orig is None
    return plan.model_copy(update={"steps": steps}), new_skills, notes
