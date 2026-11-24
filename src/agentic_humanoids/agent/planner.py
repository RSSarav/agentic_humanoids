"""Prompt building and schema-enforced parsing of tool calls (issue 074).

``build_messages`` renders the versioned template ``configs/agent/prompts/v1.md`` (skill catalogue generated from the
registry, scene graph <= 2 KB without normals, robot state, instruction, optional structured failure record).
``parse_response`` accepts exactly one tool call, validates its arguments against the tool's JSON Schema and then the
pydantic model, and normalises everything to :class:`Plan` / :class:`Clarification` / :class:`Infeasible`.

Example:
    >>> from agentic_humanoids.agent.llm.base import response_from_raw
    >>> from agentic_humanoids.agent.config import load_agent_config
    >>> from agentic_humanoids.agent.semantics import load_agent_registry
    >>> from agentic_humanoids.agent.tools import build_tools
    >>> from agentic_humanoids.schemas import SceneGraph
    >>> cfg, g = load_agent_config(), SceneGraph(stamp_s=0.0)
    >>> structural = {t.name: t.parameters for t in build_tools(load_agent_registry("p0"), g, cfg=cfg, strict_enums=False)}
    >>> raw = {"tool_name": "select_skill", "skill_id": "press_button", "object_id": "button_1"}
    >>> parsed, err = parse_response(response_from_raw(raw), structural, cfg)
    >>> (err, parsed.steps[0].skill_id, parsed.source_tool)
    (None, 'press_button', 'select_skill')
    >>> parse_response(response_from_raw("press the button"), structural, cfg)[1].code.value
    'AGENT_INVALID_OUTPUT'
"""

from __future__ import annotations

import json
from typing import Any

import jsonschema
from pydantic import ValidationError

from agentic_humanoids.agent.config import AgentConfig, repo_root
from agentic_humanoids.agent.llm.base import LLMResponse
from agentic_humanoids.agent.models import (
    AskClarification,
    Clarification,
    FailureRecord,
    Infeasible,
    Plan,
    PlanSequenceCall,
    ReportInfeasible,
    RobotState,
    SelectSkillXyzCall,
    normalise_call,
)
from agentic_humanoids.agent.semantics import AgentRegistry
from agentic_humanoids.agent.tools import catalogue_text
from agentic_humanoids.common.errors import ErrorInfo, agent_invalid_output
from agentic_humanoids.schemas import SceneGraph, SelectSkillCall

__all__ = [
    "build_messages",
    "scene_prompt_json",
    "parse_response",
    "repair_messages",
    "to_proposal_json",
    "POLICY_TEXT",
]

POLICY_TEXT = {
    "ask": "If more than one scene object matches the instruction and nothing in it separates them, call ask_clarification; never guess.",  # noqa: E501
    "pick_nearest": "If more than one scene object matches and nothing separates them, choose the nearest one (smallest distance_m) and say so in assumptions.",  # noqa: E501
}


def scene_prompt_json(scene: SceneGraph) -> str:
    """Compact scene JSON for the prompt (class key as ``class``, no normals, 3 decimals).

    Example:
        >>> from agentic_humanoids.schemas import SceneGraph
        >>> g = SceneGraph.model_validate({"stamp_s": 0, "objects": [{"object_id": "b1", "class": "button", "centroid": [1.60001, 0, 1.2], "extents": [.04, .04, .02], "normal": [-1, 0, 0], "distance_m": 1.6, "bearing_deg": 0}]})
        >>> json.loads(scene_prompt_json(g))["objects"][0]["centroid"]
        [1.6, 0.0, 1.2]
        >>> "normal" in scene_prompt_json(g)
        False
    """
    d = scene.model_dump(by_alias=True, mode="json", exclude={"schema_version", "stamp_s"})
    for o in d["objects"]:
        o.pop("normal", None)
        for k in ("centroid", "extents"):
            o[k] = [round(v, 3) for v in o[k]]
        for k in ("distance_m", "bearing_deg", "visible_fraction"):
            o[k] = round(o[k], 3)
    return json.dumps(d, separators=(",", ":"))


def _template(cfg: AgentConfig) -> str:
    return (repo_root() / cfg.prompt_path).read_text()


def build_messages(
    instruction: str,
    scene: SceneGraph,
    registry: AgentRegistry,
    cfg: AgentConfig,
    *,
    robot_state: RobotState | None = None,
    failures: list[FailureRecord] | None = None,
    user_reply: str | None = None,
    previous_question: str | None = None,
) -> list[dict[str, str]]:
    """System + user messages (deterministic: the same inputs give byte-identical messages).

    Example:
        >>> from agentic_humanoids.agent.config import load_agent_config
        >>> from agentic_humanoids.agent.semantics import load_agent_registry
        >>> from agentic_humanoids.schemas import SceneGraph
        >>> m = build_messages("Press the button", SceneGraph(stamp_s=0.0), load_agent_registry("p0"), load_agent_config())
        >>> [x["role"] for x in m], "press_button" in m[0]["content"], m[1]["content"].endswith("</instruction>")
        (['system', 'user'], True, True)
    """
    rs = robot_state or RobotState()
    sys_txt = (
        _template(cfg)
        .replace("{{max_steps}}", str(cfg.max_steps))
        .replace("{{policy_text}}", POLICY_TEXT[cfg.ambiguity_policy])
        .replace("{{catalogue}}", catalogue_text(registry))
        .replace("{{robot_state}}", json.dumps(rs.model_dump(), separators=(",", ":")))
    )
    prev = ""
    if failures:
        prev = "<previous_steps>\n" + json.dumps([f.model_dump(mode="json") for f in failures], separators=(",", ":")) + "\n</previous_steps>\n"  # fmt: skip
    if user_reply is not None:
        prev += f"<clarification>\nQuestion: {previous_question or ''}\nUser reply: {user_reply}\n</clarification>\n"
    user = (
        "Scene graph (robot_base frame, metres):\n"
        f"<scene_graph>\n{scene_prompt_json(scene)}\n</scene_graph>\n{prev}"
        f"<instruction>\n{instruction}\n</instruction>"
    )
    return [{"role": "system", "content": sys_txt.rstrip()}, {"role": "user", "content": user}]


def repair_messages(
    messages: list[dict[str, str]], resp: LLMResponse, err: ErrorInfo
) -> list[dict[str, str]]:
    """Append the invalid reply and the validation error for the single repair round.

    Example:
        >>> from agentic_humanoids.agent.llm.base import LLMResponse
        >>> from agentic_humanoids.common.errors import agent_invalid_output
        >>> m = repair_messages([{"role": "user", "content": "x"}], LLMResponse(text="oops"), agent_invalid_output("bad"))
        >>> [x["role"] for x in m]
        ['user', 'assistant', 'user']
    """
    shown = (
        resp.text
        if resp.text is not None
        else json.dumps(
            [{"name": c.name, "arguments": c.arguments} for c in resp.tool_calls], sort_keys=True
        )
    )
    return [
        *messages,
        {"role": "assistant", "content": shown},
        {
            "role": "user",
            "content": f"Your previous response was invalid: {err.message}. Respond with exactly one valid tool call.",
        },  # noqa: E501
    ]


def _invalid(msg: str, **detail: Any) -> ErrorInfo:
    return agent_invalid_output(msg, stage="parse", detail={"cause": "schema", **detail})


def parse_response(
    resp: LLMResponse, structural_schemas: dict[str, dict[str, Any]], cfg: AgentConfig
) -> tuple[Plan | Clarification | Infeasible | None, ErrorInfo | None]:
    """Parse one provider response into a normalised object, or a typed ``AGENT_INVALID_OUTPUT``.

    Rejects: plain text, zero or several tool calls, unknown tool, JSON-Schema violations (extra fields such as
    numeric coordinates, missing fields, out-of-range numbers) and pydantic violations. Enum membership of
    ``skill_id`` / ``object_id`` is *not* decided here (structural schemas carry no enums): the validator reports
    ``UNKNOWN_SKILL`` etc. with the precise code.

    Example:
        >>> from agentic_humanoids.agent.llm.base import response_from_raw
        >>> from agentic_humanoids.agent.config import load_agent_config
        >>> from agentic_humanoids.agent.semantics import load_agent_registry
        >>> from agentic_humanoids.agent.tools import build_tools
        >>> from agentic_humanoids.schemas import SceneGraph
        >>> cfg = load_agent_config()
        >>> sch = {t.name: t.parameters for t in build_tools(load_agent_registry("p0"), SceneGraph(stamp_s=0.0), cfg=cfg, strict_enums=False)}
        >>> bad = {"tool_name": "plan_sequence", "steps": [{"step_id": "s1", "skill_id": "press_button", "object_id": "b", "target_xyz": [1, 0, 1]}]}
        >>> parse_response(response_from_raw(bad), sch, cfg)[1].detail["errors"][0]
        "steps.0: Additional properties are not allowed ('target_xyz' was unexpected)"
    """
    if resp.text is not None and not resp.tool_calls:
        return None, _invalid("model returned plain text instead of a tool call", got="text")
    if len(resp.tool_calls) != 1:
        return None, _invalid(
            f"expected exactly one tool call, got {len(resp.tool_calls)}", got=len(resp.tool_calls)
        )
    call = resp.tool_calls[0]
    schema = structural_schemas.get(call.name)
    if schema is None:
        return None, _invalid(
            f"unknown tool {call.name!r}", tool=call.name, known=sorted(structural_schemas)
        )
    v = jsonschema.Draft202012Validator(schema)
    errs = sorted(v.iter_errors(call.arguments), key=lambda e: list(e.absolute_path))
    if errs:
        msgs = [
            f"{'.'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
            for e in errs[:5]
        ]
        return None, _invalid(
            f"arguments violate the {call.name} schema: {msgs[0]}", tool=call.name, errors=msgs
        )
    payload = {"tool_name": call.name, **call.arguments}
    model = {
        "plan_sequence": PlanSequenceCall,
        "select_skill": SelectSkillXyzCall if cfg.coordinate_source == "llm" else SelectSkillCall,
        "ask_clarification": AskClarification,
        "report_infeasible": ReportInfeasible,
    }[call.name]
    try:
        obj = normalise_call(model.model_validate(payload))
    except (ValidationError, ValueError) as exc:
        return None, _invalid(
            f"{call.name} failed model validation: {str(exc).splitlines()[0]}", tool=call.name
        )
    return obj, None


def to_proposal_json(
    step: Any, scene: SceneGraph, registry: AgentRegistry, text_prompt: str | None = None
) -> dict[str, Any]:
    """Compatibility view producing the proposal's ``{skill_prompt, target_coordinate, slow_down_factor}`` shape.

    The coordinate comes from the scene graph (perception), the prompt string from the caller (the registry's
    ``text_prompt`` when motiongen's registry is available).

    Example:
        >>> from agentic_humanoids.agent.models import Subgoal
        >>> from agentic_humanoids.agent.semantics import load_agent_registry
        >>> from agentic_humanoids.schemas import SceneGraph
        >>> g = SceneGraph.model_validate({"stamp_s": 0, "objects": [{"object_id": "b1", "class": "button", "centroid": [1.6, 0.1, 1.2], "extents": [.04, .04, .02], "distance_m": 1.6, "bearing_deg": 0}]})
        >>> to_proposal_json(Subgoal(step_id="s1", skill_id="press_button", object_id="b1"), g, load_agent_registry("p0"))["target_coordinate"]
        [1.6, 0.1, 1.2]
    """
    if text_prompt is None:
        try:
            from agentic_humanoids.motiongen.registry import load_registry

            text_prompt = load_registry().get(step.skill_id).text_prompt
        except Exception:
            text_prompt = registry.get(step.skill_id).description
    return {
        "skill_prompt": text_prompt,
        "target_coordinate": list(scene.get(step.object_id).centroid),
        "slow_down_factor": step.slow_down_factor,
    }
