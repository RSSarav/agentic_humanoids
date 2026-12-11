"""Tool definitions generated from the skill registry (issue 072).

``build_tools(registry, scene_graph)`` emits provider-neutral JSON Schema (draft 2020-12) tool specs:
``plan_sequence`` (1..N steps), ``select_skill`` (1-step alias), ``ask_clarification``, ``report_infeasible``.
Enums are filled per request: ``skill_id`` from the *enabled* skills of the profile, ``object_id`` from the scene
graph ids. There is no coordinate field in the default tools (ADR-09); ``coordinate_source="llm"`` swaps
``select_skill`` for the H5 variant carrying ``target_xyz``. When a ``named_clip`` skill (``play_motion``) is visible,
``plan_sequence`` steps gain an optional ``motion`` field (enum of the clip catalogue in ``configs/agent/motions.yaml``,
described in the schema); without such a skill the schema is unchanged. ``select_skill`` never offers those skills
(it has no ``motion`` field): use ``plan_sequence``. When ``AgentConfig.motion_prompt_skills`` names a visible skill,
``plan_sequence`` steps also gain an optional ``motion_prompt`` (free text for the motion generator: how to move, never
where); with the default empty list the schema is unchanged. Adapters give OpenAI-style and Anthropic-style dicts
(pure dicts, no SDK import).

``derive_tools(registry, scene_graph, cfg)`` (ticket M0f) emits the *loop-mode* tools instead: ``perceive``,
``get_state``, one tool per configured skill (``pick_side_table(object_id)``, ``place(object_id)``, the ``object_id``
enum = scene objects whose class the skill accepts; an object-less skill with semantic ``arguments`` such as
``rotate_wrist(side, axis, angle_deg | target_deg)`` gets those properties instead), ``done(summary)`` and
``report_infeasible(reason)``. Skills with ``arguments`` never appear in the plan-mode tools (``plan_sequence`` has no
field for them).

Example:
    >>> from agentic_humanoids.agent.semantics import load_agent_registry
    >>> from agentic_humanoids.schemas import SceneGraph
    >>> g = SceneGraph.model_validate({"stamp_s": 0, "objects": [{"object_id": "button_1", "class": "button",
    ...      "centroid": [1.6, 0.1, 1.2], "extents": [.04, .04, .02], "distance_m": 1.6, "bearing_deg": 4}]})
    >>> tools = build_tools(load_agent_registry("p0"), g)
    >>> [t.name for t in tools]
    ['plan_sequence', 'select_skill', 'ask_clarification', 'report_infeasible']
    >>> tools[0].parameters["properties"]["steps"]["items"]["properties"]["skill_id"]["enum"]
    ['press_button', 'press_button_stand', 'play_motion']
    >>> tools[0].parameters["properties"]["steps"]["items"]["properties"]["motion"]["enum"][:2]
    ['dance_in_da_party_001__A464', 'dance_in_da_party_001__A464_M']
    >>> tools[1].parameters["properties"]["skill_id"]["enum"]      # select_skill has no motion field
    ['press_button', 'press_button_stand']
    >>> sorted(tools[1].to_anthropic())
    ['description', 'input_schema', 'name']
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.agent.config import AgentConfig, load_agent_config
from agentic_humanoids.agent.loop_config import LoopToolsConfig, load_loop_config
from agentic_humanoids.agent.models import CLARIFY_REASONS, INFEASIBLE_CODES
from agentic_humanoids.agent.motions import clip_names, describe_clips
from agentic_humanoids.agent.semantics import AgentRegistry, AgentSkill
from agentic_humanoids.schemas import SceneGraph
from agentic_humanoids.schemas.base import AHModel

__all__ = ["ToolSpec", "build_tools", "derive_tools", "accepted_ids", "validate_tool_schemas", "catalogue_text",
           "LOOP_META_TOOLS", "MOTION_PROMPT_ARG", "sensor_tool_specs", "sensor_of_tool"]

SCHEMA_URI = "https://json-schema.org/draft/2020-12/schema"
#: catalogue ``semantics.arguments`` name of the agent's text for DreamControl (wave6): a loop tool offers it only with
#: ``LoopToolsConfig.motion_prompt``; the skill receives it as ``SkillRequest.options["motion_prompt"]``
MOTION_PROMPT_ARG = "motion_prompt"


class ToolSpec(AHModel):
    """Provider-neutral tool spec with adapters.

    Example:
        >>> t = ToolSpec(name="x", description="d", parameters={"type": "object", "properties": {}})
        >>> t.to_openai()["function"]["name"], t.to_anthropic()["input_schema"]["type"]
        ('x', 'object')
    """

    name: str
    description: str
    parameters: dict[str, Any]

    def to_neutral(self) -> dict[str, Any]:
        """Neutral dict (what the prompt hash covers).

        Example:
            >>> ToolSpec(name="x", description="d", parameters={}).to_neutral()["name"]
            'x'
        """
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def to_openai(self) -> dict[str, Any]:
        """OpenAI-style ``{"type": "function", "function": {...}}``.

        Example:
            >>> ToolSpec(name="x", description="d", parameters={}).to_openai()["type"]
            'function'
        """
        return {"type": "function", "function": self.to_neutral()}

    def to_anthropic(self) -> dict[str, Any]:
        """Anthropic-style ``{"name", "description", "input_schema"}``.

        Example:
            >>> sorted(ToolSpec(name="x", description="d", parameters={}).to_anthropic())
            ['description', 'input_schema', 'name']
        """
        return {"name": self.name, "description": self.description, "input_schema": self.parameters}


def catalogue_text(registry: AgentRegistry) -> str:
    """Human-readable skill catalogue for the prompt (generated, never hand-written).

    Example:
        >>> from agentic_humanoids.agent.semantics import load_agent_registry
        >>> catalogue_text(load_agent_registry("p0")).splitlines()[0][:40]
        '- press_button: Walk up to a wall button'
    """
    lines = []
    for s in registry.enabled():
        if s.takes_arguments:  # loop tools only (plan_sequence cannot carry their arguments)
            continue
        lines.append(
            f"- {s.skill_id}: {s.description} accepts={list(s.accepts_classes)} "
            f"requires={list(s.requires)} effects={list(s.effects)} slow_down_factor={list(s.slow_down_range)}"
        )
    return "\n".join(lines)


def _enum(values: list[Any], strict: bool) -> dict[str, Any]:
    return {"enum": values} if strict else {}


def build_tools(
    registry: AgentRegistry,
    scene_graph: SceneGraph,
    provider_format: str = "neutral",
    *,
    cfg: AgentConfig | None = None,
    strict_enums: bool = True,
) -> list[ToolSpec] | list[dict[str, Any]]:
    """Generate the tool list for one request.

    ``provider_format``: ``neutral`` (list of :class:`ToolSpec`), ``openai`` or ``anthropic`` (list of dicts).
    ``strict_enums=False`` drops the skill/object enums (used for *structural* parsing so that an out-of-enum
    skill id is reported as ``UNKNOWN_SKILL`` by the validator instead of a generic schema error).

    Example:
        >>> from agentic_humanoids.agent.semantics import load_agent_registry
        >>> from agentic_humanoids.schemas import SceneGraph
        >>> tools = build_tools(load_agent_registry("p0"), SceneGraph(stamp_s=0.0), "openai")
        >>> tools[0]["function"]["name"]
        'plan_sequence'
        >>> "target_xyz" in str(tools)
        False
    """
    cfg = cfg or load_agent_config()
    skills = [k for k in registry.enabled_ids() if not registry.get(k).takes_arguments]  # loop tools only
    objs: list[Any] = [*scene_graph.ids(), None]
    lo = min((registry.get(k).slow_down_range[0] for k in skills), default=1.0)
    hi = max((registry.get(k).slow_down_range[1] for k in skills), default=3.0)
    slow = {"type": "number", "minimum": lo, "maximum": hi, "default": 1.0}
    sid = {"type": "string", **_enum(skills, strict_enums)}
    oid = {"type": ["string", "null"], **_enum(objs, strict_enums)}
    motion_skills = [k for k in skills if registry.get(k).takes_motion]
    step_extra: dict[str, Any] = {}
    sid_select = sid
    if (
        motion_skills
    ):  # plan_sequence only; select_skill has no motion field, so it must not offer these skills
        step_extra["motion"] = {
            "type": ["string", "null"],
            **_enum([*clip_names(), None], strict_enums),
            "description": (
                f"Clip to play; required for {', '.join(motion_skills)} (with object_id null), null for every other "
                "skill. A name ending in _M is the left-right mirrored version; use the unmirrored clip unless the "
                "user asks for the other side. Clips:\n" + describe_clips()
            ),
        }
        sid_select = {
            "type": "string",
            **_enum([k for k in skills if k not in motion_skills], strict_enums),
        }

    prompt_skills = [k for k in skills if k in cfg.motion_prompt_skills]
    if prompt_skills:  # the agent's own text for the DreamControl sampler (API-1 options.prompt)
        step_extra["motion_prompt"] = {
            "type": ["string", "null"],
            "maxLength": cfg.motion_prompt_max_chars,
            "description": (
                f"Optional, only for {', '.join(prompt_skills)}: one short caption for the motion generator. It generates "
                "ONLY the final reach with the skill's hand while the robot stands still; a walk to the object (also in "
                "press_button) is planned separately and must not appear here. So always begin with 'a person stands in "
                "place' and never mention walking, stepping, turning or bending, e.g. 'a person stands in place, "
                "presses elevator button'. Adapt only the manner to the instruction (gently, slowly, with a "
                "fingertip, ...). The object's position comes from perception: never write coordinates, object ids or "
                "distances. "
                "null uses the skill's own text."
            ),
        }

    plan = ToolSpec(
        name="plan_sequence",
        description=(
            f"Return an ordered plan of 1..{cfg.max_steps} steps (one action = one step). Each step names a catalogue "
            "skill and a scene-graph object_id; never coordinates. Preconditions/effects are owned by the catalogue."
            + (f" {', '.join(motion_skills)} takes no object: object_id null, clip name in motion." if motion_skills else "")
        ),
        parameters={
            "$schema": SCHEMA_URI,
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array", "minItems": 1, "maxItems": cfg.max_steps,
                    "items": {
                        "type": "object",
                        "properties": {
                            "step_id": {"type": "string", "pattern": r"^s[1-9][0-9]?$"},
                            "skill_id": sid,
                            "object_id": oid,
                            **step_extra,
                            "slow_down_factor": slow,
                            "depends_on": {"type": "array", "items": {"type": "string"}},
                            "rationale": {"type": "string", "maxLength": 200},
                        },
                        "required": ["step_id", "skill_id", "object_id"],
                        "additionalProperties": False,
                    },
                },
                "assumptions": {"type": "array", "items": {"type": "string"}},
                "rationale": {"type": "string", "maxLength": 300},
            },
            "required": ["steps"],
            "additionalProperties": False,
        },
    )  # fmt: skip
    if cfg.coordinate_source == "llm":
        select = ToolSpec(
            name="select_skill",
            description="H5 ablation: choose a skill and emit the target position target_xyz in robot_base (metres).",
            parameters={
                "$schema": SCHEMA_URI, "type": "object",
                "properties": {
                    "skill_id": sid_select,
                    "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "slow_down_factor": slow,
                    "rationale": {"type": "string"},
                },
                "required": ["skill_id", "target_xyz"], "additionalProperties": False,
            },
        )  # fmt: skip
    else:
        select = ToolSpec(
            name="select_skill",
            description="One-step alias of plan_sequence: choose one catalogue skill and one scene-graph object_id.",
            parameters={
                "$schema": SCHEMA_URI, "type": "object",
                "properties": {
                    "skill_id": sid_select, "object_id": oid, "slow_down_factor": slow,
                    "rationale": {"type": "string"},
                },
                "required": ["skill_id", "object_id"], "additionalProperties": False,
            },
        )  # fmt: skip
    ask = ToolSpec(
        name="ask_clarification",
        description="The instruction is ambiguous or missing a referent: ask one question instead of guessing.",
        parameters={
            "$schema": SCHEMA_URI, "type": "object",
            "properties": {
                "question": {"type": "string", "minLength": 1},
                "reason": {"type": "string", "enum": list(CLARIFY_REASONS)},
                "candidate_object_ids": {
                    "type": "array",
                    "items": {"type": "string", **_enum(scene_graph.ids(), strict_enums)},
                },
            },
            "required": ["question"], "additionalProperties": False,
        },
    )  # fmt: skip
    infeasible = ToolSpec(
        name="report_infeasible",
        description="No catalogue skill / scene object can satisfy the instruction.",
        parameters={
            "$schema": SCHEMA_URI, "type": "object",
            "properties": {
                "reason": {"type": "string", "minLength": 1},
                "reason_code": {"type": "string", "enum": list(INFEASIBLE_CODES)},
                "nearest_skill_id": {"type": ["string", "null"], **_enum([*skills, None], strict_enums)},
            },
            "required": ["reason"], "additionalProperties": False,
        },
    )  # fmt: skip
    tools = [plan]
    if cfg.expose_select_skill:
        tools.append(select)
    tools += [ask, infeasible]
    if provider_format == "neutral":
        return tools
    if provider_format == "openai":
        return [t.to_openai() for t in tools]
    if provider_format == "anthropic":
        return [t.to_anthropic() for t in tools]
    raise ValueError(f"unknown provider_format {provider_format!r}")


#: Tools of the loop that are not skills (handled by the loop itself or by ``ToolEnv.perceive/get_state``).
LOOP_META_TOOLS = ("perceive", "get_state", "locate", "inspect", "verify_placed", "done", "report_infeasible")
#: P1 perception tools (``LoopToolsConfig.perception_tools``); the configuration, never the model, picks the algorithm
PERCEPTION_TOOLS = ("locate", "inspect", "verify_placed")


def perception_tool_specs(names: list[str] | tuple[str, ...], scene_graph: SceneGraph) -> list[ToolSpec]:
    """Tool specs of the perception tools ``locate(phrase)``, ``inspect(object_id, question)`` (P1) and
    ``verify_placed(object_id, container_id)`` (wave6 camera completion check), in ``names`` order (``inspect`` and
    ``verify_placed`` need at least one scene object). No tool takes a coordinate the model must supply.

    Example:
        >>> from agentic_humanoids.agent.fake_sort import FakeSortExecutor
        >>> t = perception_tool_specs(["locate", "inspect"], FakeSortExecutor().perceive())
        >>> [x.name for x in t], t[0].parameters["required"], t[1].parameters["properties"]["object_id"]["enum"][:1]
        (['locate', 'inspect'], ['phrase'], ['cube_red'])
    """
    out: list[ToolSpec] = []
    ids = [o.object_id for o in scene_graph.objects]
    for n in names:
        if n == "locate":
            out.append(ToolSpec(name="locate", description=(
                "Look for an object the scene graph lacks, described in words (e.g. 'the small red block'). The camera "
                "pipeline (fixed by configuration) finds it and returns its id, class, colour, position (robot_base m) and "
                "the detector confidence; a found object is added to the scene graph."),
                parameters={"$schema": SCHEMA_URI, "type": "object", "properties": {"phrase": {"type": "string", "minLength": 1}},
                            "required": ["phrase"], "additionalProperties": False}))  # fmt: skip
        elif n == "inspect" and ids:
            out.append(ToolSpec(name="inspect", description=(
                "Ask a yes/no question about what the camera sees around one object (e.g. 'is cube_red inside "
                "bucket_red?'). A vision-language model answers yes / no / unsure with a reason. It never gives positions."),
                parameters={"$schema": SCHEMA_URI, "type": "object", "properties": {
                    "object_id": {"type": "string", "enum": ids}, "question": {"type": "string", "minLength": 1}},
                    "required": ["object_id", "question"], "additionalProperties": False}))  # fmt: skip
        elif n == "verify_placed" and ids:
            out.append(ToolSpec(name="verify_placed", description=(
                "Check with the camera whether an object is inside a container (e.g. after a place). A fixed camera above "
                "the robot (the head camera cannot see the buckets) takes a depth image; the container's colour pixels "
                "give its opening and floor, the object's colour pixels give its 3D points; the verdict is 'inside' (object "
                "points within the opening between floor and rim), 'not_inside' (the object is seen elsewhere; its "
                "position is given) or 'unsure' (not visible, e.g. a hand still over the opening: return_to_ready and "
                "check again). It runs automatically after every place that released the object (camera_check in the "
                "place result)."),
                parameters={"$schema": SCHEMA_URI, "type": "object", "properties": {
                    "object_id": {"type": "string", "enum": ids}, "container_id": {"type": "string", "enum": ids}},
                    "required": ["object_id", "container_id"], "additionalProperties": False}))  # fmt: skip
        elif n not in PERCEPTION_TOOLS:
            raise ValueError(f"unknown perception tool {n!r}; known: {PERCEPTION_TOOLS}")
    return out


def sensor_tool_specs(names: list[str] | tuple[str, ...]) -> list[ToolSpec]:
    """Tool specs of robot sensors (``library/sensors.yaml``: description and arguments verbatim; tool name
    ``read_<name>``, or ``<name>`` for an output-only device such as the speaker).

    Example:
        >>> t = sensor_tool_specs(["imu", "hand_force"])
        >>> [x.name for x in t], t[1].parameters["properties"]["hand"]["enum"], t[1].parameters["required"]
        (['read_imu', 'read_hand_force'], ['left', 'right', 'both'], [])
    """
    from agentic_humanoids.perception.sensors.config import default_sensors_config

    cfg = default_sensors_config()
    out: list[ToolSpec] = []
    for n in names:
        if n not in cfg.sensors:
            raise ValueError(f"unknown sensor {n!r}; known: {list(cfg.sensors)} (library/sensors.yaml)")
        sp = cfg.sensors[n]
        req = list(sp.arguments) if sp.arguments_required is None else list(sp.arguments_required)
        out.append(ToolSpec(name=sp.tool_name(n), description=sp.description, parameters={
            "$schema": SCHEMA_URI, "type": "object", "properties": dict(sp.arguments), "required": req,
            "additionalProperties": False}))  # fmt: skip
    return out


def sensor_of_tool(name: str) -> str | None:
    """Sensor name of a sensor tool name (None for any other tool).

    Example:
        >>> sensor_of_tool("read_lidar"), sensor_of_tool("speaker"), sensor_of_tool("place")
        ('lidar', 'speaker', None)
    """
    from agentic_humanoids.perception.sensors.config import default_sensors_config

    return default_sensors_config().by_tool().get(name)


def accepted_ids(skill: AgentSkill, scene_graph: SceneGraph, extra_classes: list[str] | None = None) -> list[str]:
    """Scene object ids (scene order) whose class the skill accepts (``*`` accepts every object).

    Example:
        >>> from agentic_humanoids.agent.semantics import load_agent_registry
        >>> from agentic_humanoids.schemas import SceneGraph
        >>> g = SceneGraph.model_validate({"stamp_s": 0, "objects": [
        ...     {"object_id": "cube_red", "class": "cube", "centroid": [.4, 0, .8], "extents": [.06] * 3,
        ...      "distance_m": .4, "bearing_deg": 0},
        ...     {"object_id": "mug_1", "class": "mug", "centroid": [.4, .2, .8], "extents": [.08] * 3,
        ...      "distance_m": .45, "bearing_deg": 26}]})
        >>> pick = load_agent_registry("all_skills").get("pick_side_table")
        >>> accepted_ids(pick, g), accepted_ids(pick, g, ["cube"])
        (['mug_1'], ['cube_red', 'mug_1'])
    """
    classes = {*skill.accepts_classes, *(extra_classes or [])}
    return [o.object_id for o in scene_graph.objects if "*" in classes or o.class_name in classes]


def _skill_description(skill: AgentSkill, note: str | None) -> str:
    parts = [skill.description.rstrip(".") + "."]
    if note:
        parts.append(note)
    if skill.requires:
        parts.append("Requires: " + ", ".join(skill.requires) + ".")
    if skill.effects:
        parts.append("Effects: " + ", ".join(skill.effects) + ".")
    parts.append(f"Status: {skill.status}.")
    return " ".join(parts)


def derive_tools(
    registry: AgentRegistry,
    scene_graph: SceneGraph,
    cfg: LoopToolsConfig | None = None,
    provider_format: str = "neutral",
) -> list[ToolSpec] | list[dict[str, Any]]:
    """Loop-mode tools for the current scene, derived from the registry (the catalogue ``configs/skills.yaml``).

    One tool per skill in ``cfg.skills`` (named after the skill; its required argument ``object_id`` is an enum of the
    scene objects whose class is in ``accepts_classes`` + ``cfg.extra_accepts[skill]``; with ``cfg.skill_options`` also the
    skill's optional ``option_arguments`` from the catalogue ``semantics.arguments``, e.g. ``place`` ``release_height_m``, except
    ``motion_prompt``, which ``cfg.motion_prompt`` adds on its own); a skill with no matching object in the scene gets no tool. An object-less skill with semantic ``arguments`` (``rotate_wrist``) always gets
    its tool, with exactly those properties (``required`` = the semantics ``arguments_required``, default all; enums
    and bounds from the catalogue ``semantics.arguments``). The skill list of ``cfg`` overrides the registry profile's ``agent_enabled``
    (the loop profile is chosen by configuration). Then ``perceive()``, ``get_state()``, ``done(summary)`` and
    ``report_infeasible(reason)``. No tool carries a coordinate.

    Example:
        >>> from agentic_humanoids.agent.semantics import load_agent_registry
        >>> from agentic_humanoids.agent.fake_sort import FakeSortExecutor
        >>> g = FakeSortExecutor().perceive()
        >>> tools = derive_tools(load_agent_registry("all_skills"), g)
        >>> [t.name for t in tools]
        ['perceive', 'get_state', 'pick_side_table', 'place', 'done', 'report_infeasible']
        >>> tools[2].parameters["properties"]["object_id"]["enum"]
        ['cube_red', 'cube_green', 'cube_blue']
        >>> tools[3].parameters["properties"]["object_id"]["enum"]
        ['bucket_green', 'bucket_blue', 'bucket_red']
        >>> "target_xyz" in str(tools)
        False
        >>> from agentic_humanoids.agent.loop_config import LoopToolsConfig
        >>> w = derive_tools(load_agent_registry("all_skills"), g, LoopToolsConfig(skills=["rotate_wrist"]))[2]
        >>> w.name, w.parameters["required"], w.parameters["properties"]["axis"]["enum"]
        ('rotate_wrist', ['side', 'axis'], ['roll', 'pitch', 'yaw'])
        >>> sorted(w.parameters["properties"])
        ['angle_deg', 'axis', 'side', 'target_deg']
        >>> from agentic_humanoids.agent.loop_config import load_loop_config
        >>> mp = load_loop_config().tools.model_copy(update={"motion_prompt": True})   # the yaml's cube/bucket accepts
        >>> p = derive_tools(load_agent_registry("all_skills"), g, mp)[2]
        >>> p.name, sorted(p.parameters["properties"]), p.parameters["properties"]["motion_prompt"]["maxLength"]
        ('pick_side_table', ['motion_prompt', 'object_id'], 200)
    """
    cfg = cfg or load_loop_config().tools
    empty = {"$schema": SCHEMA_URI, "type": "object", "properties": {}, "additionalProperties": False}
    tools = [
        ToolSpec(name="perceive", description="Look at the scene again; returns the scene graph (object ids, "
                 "classes, colours, positions in robot_base metres, x forward, y left, z up).", parameters=empty),
        ToolSpec(name="get_state", description="What the robot holds and which objects were placed in which "
                 "container.", parameters=empty),
    ]  # fmt: skip
    tools += perception_tool_specs(cfg.perception_tools, scene_graph)
    tools += sensor_tool_specs(cfg.sensor_tools)
    for sid in cfg.skills:
        if not registry.exists(sid):
            raise ValueError(f"loop tool skill {sid!r} is not in the skill catalogue (configs/skills.yaml)")
        skill = registry.get(sid)
        if skill.takes_arguments:  # object-less, semantic arguments only (never coordinates)
            tools.append(ToolSpec(
                name=sid, description=_skill_description(skill, cfg.notes.get(sid)),
                parameters={"$schema": SCHEMA_URI, "type": "object", "properties": {k: dict(v) for k, v in skill.arguments.items()},
                            "required": list(skill.arguments_required or skill.arguments), "additionalProperties": False},
            ))  # fmt: skip
            continue
        ids = accepted_ids(skill, scene_graph, cfg.extra_accepts.get(sid))
        if not ids:
            continue
        props: dict[str, Any] = {"object_id": {"type": "string", "enum": ids}}
        # optional "how" choices (hand, release height, ...) with skill_options; the agent's text for DreamControl
        # (motion_prompt) with cfg.motion_prompt; both off by default (recorded cassettes)
        props |= {k: dict(v) for k, v in skill.option_arguments.items()
                  if (cfg.motion_prompt if k == MOTION_PROMPT_ARG else cfg.skill_options)}
        tools.append(ToolSpec(
            name=sid, description=_skill_description(skill, cfg.notes.get(sid)),
            parameters={"$schema": SCHEMA_URI, "type": "object", "properties": props,
                        "required": ["object_id"], "additionalProperties": False},
        ))  # fmt: skip
    tools += [
        ToolSpec(name="done", description="The instruction is fulfilled: stop and summarise in one sentence.",
                 parameters={"$schema": SCHEMA_URI, "type": "object",
                             "properties": {"summary": {"type": "string", "minLength": 1}},
                             "required": ["summary"], "additionalProperties": False}),
        ToolSpec(name="report_infeasible", description="The instruction cannot be fulfilled: stop and say why.",
                 parameters={"$schema": SCHEMA_URI, "type": "object",
                             "properties": {"reason": {"type": "string", "minLength": 1},
                                            "reason_code": {"type": "string", "enum": list(INFEASIBLE_CODES)}},
                             "required": ["reason"], "additionalProperties": False}),
    ]  # fmt: skip
    if provider_format == "neutral":
        return tools
    if provider_format == "openai":
        return [t.to_openai() for t in tools]
    if provider_format == "anthropic":
        return [t.to_anthropic() for t in tools]
    raise ValueError(f"unknown provider_format {provider_format!r}")


def validate_tool_schemas(tools: list[ToolSpec]) -> None:
    """Assert every tool's parameters are a valid JSON Schema (draft 2020-12).

    Example:
        >>> from agentic_humanoids.agent.semantics import load_agent_registry
        >>> from agentic_humanoids.schemas import SceneGraph
        >>> validate_tool_schemas(build_tools(load_agent_registry("p0"), SceneGraph(stamp_s=0.0)))
    """
    import jsonschema

    for t in tools:
        jsonschema.Draft202012Validator.check_schema(t.parameters)
