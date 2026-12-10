"""Issue 072 (tools generated from the registry) + the agent view of the skill catalogue (G1: configs/skills.yaml is
the one source of ids, descriptions, semantics and the p0 switch)."""

from __future__ import annotations

import copy
import json

import jsonschema
import pytest
import yaml
from agent_helpers import ALL, CFG, P0, obj, scene

from agentic_humanoids.agent.config import repo_root
from agentic_humanoids.agent.fixtures import GoldenSet, default_golden_dir
from agentic_humanoids.agent.motions import clip_names
from agentic_humanoids.agent.predicates import SymbolicState, apply_effects, holds, parse_predicate
from agentic_humanoids.agent.semantics import load_agent_registry
from agentic_humanoids.agent.tools import build_tools, catalogue_text, validate_tool_schemas
from agentic_humanoids.tracking.example_clips import list_example_clips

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
    assert step["skill_id"]["enum"] == ["press_button", "press_button_stand", "play_motion"]
    assert step["object_id"]["enum"] == ["b", None]


def _catalogue_copy(tmp_path, edit):
    doc = yaml.safe_load((repo_root() / "configs/skills.yaml").read_text())
    edit(doc["skills"])
    sp = tmp_path / "skills.yaml"
    sp.write_text(yaml.safe_dump(doc, sort_keys=False))
    return sp


def _no_play_motion_registry(tmp_path):
    sp = _catalogue_copy(tmp_path, lambda sk: sk["play_motion"]["agent"].update(enabled=False))
    return load_agent_registry("p0", skills_path=sp)


def test_motion_field_only_when_play_motion_is_visible(tmp_path):
    g = scene(obj("b", "button", (1, 0, 1)))
    step = build_tools(P0, g, cfg=CFG)[0].parameters["properties"]["steps"]["items"]
    assert step["properties"]["motion"]["enum"] == [*clip_names(), None]
    assert "motion" not in step["required"] and step["additionalProperties"] is False
    desc = step["properties"]["motion"]["description"]
    assert all(c in desc for c in clip_names()) and "mirrored" in desc
    # without play_motion the schema carries no motion field and no play_motion text anywhere
    off = build_tools(_no_play_motion_registry(tmp_path), g, cfg=CFG)
    assert "motion" not in json.dumps([t.to_neutral() for t in off])
    assert off[0].parameters["properties"]["steps"]["items"]["properties"]["skill_id"]["enum"] == [
        "press_button",
        "press_button_stand",
    ]


def test_select_skill_does_not_offer_play_motion():
    sel = {t.name: t for t in build_tools(P0, scene(), cfg=CFG)}["select_skill"]
    assert sel.parameters["properties"]["skill_id"]["enum"] == [
        "press_button",
        "press_button_stand",
    ]


def test_motion_catalogue_names_equal_the_shipped_clips():
    shipped = list_example_clips()
    if not shipped:
        pytest.skip("SONIC example clips are not on this host")
    assert sorted(clip_names()) == shipped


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
    def edit(sk):  # one catalogue entry (agent + semantics) is the whole change
        sk["press_button_stand"]["agent"]["description"] = "x"
        new = copy.deepcopy(sk["press_button"])
        new["agent"]["enabled"] = True
        new["semantics"] = {"accepts_classes": ["lever"], "requires": ["standing"], "effects": ["pressed($obj)"]}
        sk["press_lever"] = new

    reg = load_agent_registry("p0", skills_path=_catalogue_copy(tmp_path, edit))
    assert "press_lever" in reg.enabled_ids() and reg.get("press_lever").accepts_classes == ("lever",)
    tools = build_tools(reg, scene(), cfg=CFG)
    assert (
        "press_lever"
        in tools[0].parameters["properties"]["steps"]["items"]["properties"]["skill_id"]["enum"]
    )
    assert "press_lever" not in P0.enabled_ids()


def test_p0_and_all_skills_membership_and_plan_only_place():
    assert P0.enabled_ids() == ["press_button", "press_button_stand", "play_motion"]
    pm = P0.get("play_motion")
    assert pm.accepts_classes == () and not pm.takes_object and pm.takes_motion and pm.executable
    assert pm.requires == ("standing",) and pm.effects == () and pm.status == "experimental"
    assert not P0.get("press_button").takes_motion
    assert {"reach", "pick_side_table", "kick_ball", "sit", "place"} <= set(ALL.enabled_ids())
    place = ALL.get("place")
    assert place.in_registry and place.status == "planned" and not place.executable   # G1: in the catalogue, still plan-only
    assert place.accepts_classes == ("basket", "box", "bin")
    assert ALL.get("pick_side_table").executable and not ALL.get("sit").executable


def test_no_builtin_fallback_a_missing_catalogue_raises(tmp_path):
    """G1: the catalogue is the only source; there is no built-in skill list to fall back to."""
    with pytest.raises(FileNotFoundError):
        load_agent_registry("all_skills", skills_path=tmp_path / "missing.yaml")
    assert load_agent_registry("p0").source == "skills.yaml"


def test_unsupported_cannot_be_enabled_unknown_profile_and_bad_predicate(tmp_path):
    # G1: one switch (agent.enabled); enabling an unsupported skill is a load error, not a silent AND-veto
    sp = _catalogue_copy(tmp_path, lambda sk: sk["sit"]["agent"].update(enabled=True))
    with pytest.raises(ValueError, match="cannot be agent-enabled"):
        load_agent_registry("p0", skills_path=sp)
    with pytest.raises(ValueError):
        load_agent_registry("nope")
    sp = _catalogue_copy(tmp_path, lambda sk: sk["sit"]["semantics"].update(requires=["flies($obj)"]))
    with pytest.raises(ValueError, match="unknown predicate"):
        load_agent_registry("p0", skills_path=sp)


def test_catalogue_text_is_generated_from_the_registry():
    txt = catalogue_text(P0)
    assert txt.count("\n") == 2 and "requires=['standing', 'hand_free'" in txt
    assert (
        txt.splitlines()[2].startswith("- play_motion: ")
        and "accepts=[] requires=['standing']" in txt
    )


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

    cat = yaml.safe_load((repo_root() / "configs/skills.yaml").read_text())
    assert cat["predicates"] == DEFAULT_ARITY
