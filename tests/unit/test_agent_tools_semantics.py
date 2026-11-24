"""Issue 072 (tools generated from the registry) + registry/semantics merge."""

from __future__ import annotations

import json

import jsonschema
import pytest
import yaml
from agent_helpers import ALL, CFG, P0, obj, scene

from agentic_humanoids.agent.config import repo_root
from agentic_humanoids.agent.fixtures import GoldenSet, default_golden_dir
from agentic_humanoids.agent.predicates import SymbolicState, apply_effects, holds, parse_predicate
from agentic_humanoids.agent.semantics import load_agent_registry
from agentic_humanoids.agent.tools import build_tools, catalogue_text, validate_tool_schemas

GOLD = default_golden_dir() / "golden_tools"


@pytest.mark.parametrize(
    "name,args",
    [
        ("p0_btn_lr.neutral", ("btn_lr", "p0", "neutral")),
        ("p0_btn_lr.openai", ("btn_lr", "p0", "openai")),
        ("p0_btn_lr.anthropic", ("btn_lr", "p0", "anthropic")),
        ("all_skills_table_ball_basket.neutral", ("table_ball_basket", "all_skills", "neutral")),
    ],
)
def test_tools_match_golden_files(name, args):
    gs = GoldenSet.load()
    tools = build_tools(load_agent_registry(args[1]), gs.scene(args[0]), args[2], cfg=CFG)
    if args[2] == "neutral":
        tools = [t.to_neutral() for t in tools]
    assert json.loads(json.dumps(tools)) == json.loads((GOLD / f"{name}.json").read_text())


def test_tool_schemas_are_valid_draft_2020_12():
    for reg in (P0, ALL):
        tools = build_tools(reg, scene(obj("b", "button", (1, 0, 1))), cfg=CFG)
        validate_tool_schemas(tools)
        for t in tools:
            assert t.parameters["$schema"].endswith("2020-12/schema")
            jsonschema.Draft202012Validator.check_schema(t.parameters)


def test_p0_enum_is_exactly_the_agent_enabled_skills():
    tools = build_tools(P0, scene(obj("b", "button", (1, 0, 1))), cfg=CFG)
    step = tools[0].parameters["properties"]["steps"]["items"]["properties"]
    assert step["skill_id"]["enum"] == ["press_button", "press_button_stand"]
    assert step["object_id"]["enum"] == ["b", None]


def test_no_coordinate_field_in_default_tools_and_llm_variant_has_one():
    g = scene(obj("b", "button", (1, 0, 1)))
    assert "target_xyz" not in json.dumps([t.to_neutral() for t in build_tools(P0, g, cfg=CFG)])
    cfg_llm = CFG.model_copy(update={"coordinate_source": "llm"})
    sel = [t for t in build_tools(P0, g, cfg=cfg_llm) if t.name == "select_skill"][0]
    assert (
        "target_xyz" in sel.parameters["properties"]
        and "object_id" not in sel.parameters["properties"]
    )


def test_expose_select_skill_switch_and_max_steps_in_schema():
    g = scene()
    names = [
        t.name
        for t in build_tools(P0, g, cfg=CFG.model_copy(update={"expose_select_skill": False}))
    ]
    assert names == ["plan_sequence", "ask_clarification", "report_infeasible"]
    plan = build_tools(P0, g, cfg=CFG.model_copy(update={"max_steps": 3}))[0]
    assert plan.parameters["properties"]["steps"]["maxItems"] == 3


def test_adding_a_skill_to_the_registry_changes_tools_without_code_edits(tmp_path):
    skills = yaml.safe_load((repo_root() / "configs/skills.yaml").read_text())
    skills["skills"]["press_button_stand"]["agent"] = {"description": "x"}
    new = dict(skills["skills"]["press_button"])
    new["agent_enabled"] = True
    skills["skills"]["press_lever"] = new
    sp = tmp_path / "skills.yaml"
    sp.write_text(yaml.safe_dump(skills))
    sem = yaml.safe_load((repo_root() / "configs/skill_semantics.yaml").read_text())
    sem["skills"]["press_lever"] = {
        "agent_enabled": True,
        "accepts_classes": ["lever"],
        "requires": ["standing"],
        "effects": ["pressed($obj)"],
    }
    mp = tmp_path / "sem.yaml"
    mp.write_text(yaml.safe_dump(sem))
    reg = load_agent_registry("p0", skills_path=sp, semantics_path=mp)
    assert "press_lever" in reg.enabled_ids()
    tools = build_tools(reg, scene(), cfg=CFG)
    assert (
        "press_lever"
        in tools[0].parameters["properties"]["steps"]["items"]["properties"]["skill_id"]["enum"]
    )
    assert "press_lever" not in P0.enabled_ids()


def test_p0_and_all_skills_membership_and_plan_only_place():
    assert P0.enabled_ids() == ["press_button", "press_button_stand"]
    assert {"reach", "pick_side_table", "kick_ball", "sit", "place"} <= set(ALL.enabled_ids())
    place = ALL.get("place")
    assert not place.in_registry and place.status == "planned" and not place.executable
    assert place.accepts_classes == ("basket", "box", "bin")
    assert ALL.get("pick_side_table").executable and not ALL.get("sit").executable


def test_builtin_fallback_when_skills_yaml_is_absent():
    r = load_agent_registry("all_skills", skills_path="/nonexistent/skills.yaml")
    assert r.source == "builtin"
    assert {
        "press_button",
        "press_button_stand",
        "reach",
        "pick_side_table",
        "kick_ball",
        "sit",
        "place",
    } <= set(r.skills)
    assert load_agent_registry("p0", skills_path="/nonexistent/skills.yaml").enabled_ids() == [
        "press_button",
        "press_button_stand",
    ]


def test_registry_veto_and_unknown_profile_and_bad_predicate(tmp_path):
    sem = yaml.safe_load((repo_root() / "configs/skill_semantics.yaml").read_text())
    sem["skills"]["sit"]["agent_enabled"] = True  # registry says unsupported -> vetoed
    mp = tmp_path / "s.yaml"
    mp.write_text(yaml.safe_dump(sem))
    r = load_agent_registry("p0", semantics_path=mp)
    assert not r.is_enabled("sit") and any("vetoed" in w for w in r.warnings)
    with pytest.raises(ValueError):
        load_agent_registry("nope")
    sem["skills"]["sit"]["requires"] = ["flies($obj)"]
    mp.write_text(yaml.safe_dump(sem))
    with pytest.raises(ValueError, match="unknown predicate"):
        load_agent_registry("p0", semantics_path=mp)


def test_catalogue_text_is_generated_from_the_registry():
    txt = catalogue_text(P0)
    assert txt.count("\n") == 1 and "requires=['standing', 'hand_free'" in txt


def test_predicate_state_machine():
    s = SymbolicState()
    assert holds(s, parse_predicate("standing")) and holds(s, parse_predicate("hand_free"))
    s = apply_effects(s, ["holding($obj)"], obj="ball_1")
    assert holds(s, parse_predicate("holding(*)")) and not holds(s, parse_predicate("hand_free"))
    s = apply_effects(s, ["in($held,$obj)", "!holding($held)"], obj="basket_1")
    assert s.holding is None and "in(ball_1,basket_1)" in s.facts
    s = apply_effects(s, ["seated", "!standing"])
    assert s.posture == "seated" and not holds(s, parse_predicate("standing"))
    with pytest.raises(ValueError):
        parse_predicate("holding")  # wrong arity


def test_semantics_predicate_vocabulary_matches_code():
    from agentic_humanoids.agent.predicates import DEFAULT_ARITY

    sem = yaml.safe_load((repo_root() / "configs/skill_semantics.yaml").read_text())
    assert sem["predicates"] == DEFAULT_ARITY
