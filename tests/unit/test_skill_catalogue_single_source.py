"""Ticket G1: configs/skills.yaml is the one source of skill ids, agent-facing descriptions/semantics and executor kinds.

- every skill the agent sees (registry, plan tools, loop tools) is a catalogue entry, and its text/semantics are the
  catalogue's;
- every executor kind API-2 dispatches on is the catalogue's ``executor.kind`` (and is a registered kind);
- the values equal the frozen snapshot of origin/main before G1 merged (``tests/fixtures/agent/g1_main_snapshot.json``,
  main 83df310 incl. M3 free_motion): the tool texts Claude used in the Isaac sort runs are unchanged. The documented differences are listed below.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from agentic_humanoids.agent.config import load_agent_config
from agentic_humanoids.agent.fake_sort import FakeSortExecutor
from agentic_humanoids.agent.loop_config import load_loop_config
from agentic_humanoids.agent.semantics import load_agent_registry
from agentic_humanoids.agent.tools import build_tools, catalogue_text, derive_tools
from agentic_humanoids.orchestrator.execute_skill import executor_path, validate_request
from agentic_humanoids.orchestrator.executors import executor_kinds, kind_for_skill, load_executors_config
from agentic_humanoids.schemas import SkillRequest
from agentic_humanoids.skills import load_catalogue

REPO = Path(__file__).resolve().parents[2]
SNAP = json.loads((REPO / "tests/fixtures/agent/g1_main_snapshot.json").read_text())

#: Documented dispatch differences vs main (src/agentic_humanoids/orchestrator/README.md "Which file decides the
#: executor"): rotate_wrist / shift_stance run through their catalogue kinds instead of the import-time override layer
#: (same validator and executor; only the why.executor label changes); reach / pick_top_table now carry their catalogue
#: kind generated_reach (no grasp param), which is the same press path and the same skill_not_executable error.
DISPATCH_CHANGES = {
    "rotate_wrist": {"path": "mechanical", "kind": ["mechanical", {}]},
    "shift_stance": {"path": "walk_bank_step", "kind": ["walk_bank_step", {}]},
    "reach": {"kind": ["generated_reach", {}]},
    "pick_top_table": {"kind": ["generated_reach", {}]},
    "return_to_ready": {"kind": ["ready", SNAP["ready"]]},   # the ready numbers are now the kind's catalogue params
}

#: wave6 (live DreamControl + the agent's text): the generated target skills declare the optional `motion_prompt` loop
#: argument in semantics.arguments. It is offered only with loop tools.motion_prompt (off by default and in the recorded
#: Isaac sort profile), so every tool text below is unchanged; only the registry's `arguments` field differs.
MOTION_PROMPT_SKILLS = ("press_button", "press_button_stand", "pick_side_table", "pick_ground")


def _plain(x):
    return json.loads(json.dumps(x, default=str))


def _isaac_sort_tools_cfg():
    pick = yaml.safe_load((REPO / "configs/orchestrator_pick.yaml").read_text())["sort"]["agent"]
    lc = load_loop_config(pick["loop_set"])
    return lc.tools.model_copy(update={"notes": {**lc.tools.notes, **pick["notes"]}})


def test_the_duplicate_files_are_gone_and_nothing_reads_them():
    assert not (REPO / "configs/skill_semantics.yaml").exists()
    assert not (REPO / "configs/orchestrator_executors.yaml").exists()
    out = subprocess.run(["git", "grep", "-n", "-E", r"""load_config\(\s*["']orchestrator_executors|/\s*["']skill_semantics\.yaml""",
                          "--", "src", "scripts", "services"], cwd=REPO, capture_output=True, text=True)
    assert out.stdout == "", out.stdout


def test_every_skill_the_agent_sees_is_a_catalogue_entry_with_the_catalogue_text():
    cat = load_catalogue()
    for prof in ("p0", "all_skills"):
        reg = load_agent_registry(prof)
        assert list(reg.skills) == list(cat.skills)
        for sid, s in reg.skills.items():
            spec = cat.skills[sid]
            sm = spec.semantics
            assert s.description == spec.agent.description and s.status == spec.status
            assert s.agent_enabled == spec.agent.enabled and s.aliases == tuple(spec.aliases)
            assert (s.accepts_classes, s.requires, s.effects) == (tuple(sm.accepts_classes), tuple(sm.requires), tuple(sm.effects))
            assert s.arguments == sm.arguments and s.deployment_only == sm.deployment_only
            assert s.arguments_required == (None if sm.arguments_required is None else tuple(sm.arguments_required))
    g = FakeSortExecutor().perceive()
    loop = derive_tools(load_agent_registry("all_skills"), g, _isaac_sort_tools_cfg())
    for t in loop:
        if t.name in cat.skills:
            assert t.description.startswith(cat.skills[t.name].agent.description.rstrip(".") + ".")
    for prof in ("p0", "all_skills"):
        plan = build_tools(load_agent_registry(prof), g, cfg=load_agent_config())[0]
        assert set(plan.parameters["properties"]["steps"]["items"]["properties"]["skill_id"]["enum"]) <= set(cat.skills)


#: M14 skills (squat, punch, press_table, place_generated): catalogue entries with semantics.deployment_only (no API-2
#: executor yet), so they are in the registry but never enabled for the agent; the pre-G1 snapshot predates them
M14_DEPLOYMENT_ONLY = ("squat", "punch", "press_table", "place_generated")


def test_agent_view_equals_main_before_g1():
    reg = load_agent_registry("all_skills")
    now = {k: {f: (list(v) if isinstance(v, tuple) else v) for f, v in dataclasses.asdict(s).items()} for k, s in reg.skills.items()}
    before = SNAP["registry_all_skills"]   # key-sorted JSON: order is pinned by the enabled lists and tool lists below
    extra = sorted(set(now) - set(before))  # M14 (after G1): deployment-only entries, never offered to the agent
    assert extra == sorted(M14_DEPLOYMENT_ONLY), extra
    for sid in extra:
        assert now[sid]["deployment_only"] is True and sid not in reg.enabled_ids(), sid
    assert sorted(set(now) - set(extra)) == sorted(before)
    for sid in before:
        diff = {f: (now[sid][f], before[sid][f]) for f in before[sid] if _plain(now[sid][f]) != before[sid][f]}
        if sid in MOTION_PROMPT_SKILLS:                          # documented (wave6): + the motion_prompt argument
            now_args, before_args = diff.pop("arguments")
            assert set(now_args) == set(before_args or {}) | {"motion_prompt"}, (sid, now_args)
            assert {k: v for k, v in now_args.items() if k != "motion_prompt"} == (before_args or {}), sid
        if sid in ("place", "return_to_ready", "shift_stance"):   # documented: now catalogue entries (in_registry True)
            assert diff == {"in_registry": (True, False)}, (sid, diff)
        else:
            assert diff == {}, (sid, diff)
    assert load_agent_registry("p0").enabled_ids() == SNAP["enabled_p0"]
    assert reg.enabled_ids() == SNAP["enabled_all_skills"]
    assert catalogue_text(load_agent_registry("p0")) == SNAP["catalogue_text_p0"]
    assert catalogue_text(reg) == SNAP["catalogue_text_all_skills"]


#: P1 camera tools the sort loop offers on top of the pre-G1 snapshot (sort.agent.loop_set in configs/orchestrator_pick.yaml)
P1_SORT_TOOLS = ("locate", "inspect", "verify_placed")  # verify_placed: wave6 camera completion check


@pytest.mark.parametrize("name", ["loop_tools_isaac_sort", "loop_tools_with_wrist", "loop_tools_with_free_motion",
                                  "loop_tools_default", "plan_tools_p0", "plan_tools_all_skills"])
def test_tool_texts_equal_main_before_g1(name):
    """The tools Claude saw (Isaac sort: pick hand, place release options, return_to_ready, shift_stance) are identical."""
    g = FakeSortExecutor().perceive()
    reg_all = load_agent_registry("all_skills")
    if name == "loop_tools_isaac_sort":
        tools = derive_tools(reg_all, g, _isaac_sort_tools_cfg(), "anthropic")
    elif name == "loop_tools_with_wrist":
        cfg = load_loop_config(yaml.safe_load((REPO / "configs/orchestrator_pick.yaml").read_text())["sort"]["agent"]["loop_set"]).tools
        cfg = cfg.model_copy(update={"skills": ["rotate_wrist", "pick_side_table", "place", "return_to_ready", "shift_stance"]})
        tools = derive_tools(reg_all, g, cfg, "anthropic")
    elif name == "loop_tools_with_free_motion":   # M3: the free_motion(text) loop tool (semantics now in skills.yaml)
        cfg = load_loop_config(yaml.safe_load((REPO / "configs/orchestrator_pick.yaml").read_text())["sort"]["agent"]["loop_set"]).tools
        tools = derive_tools(reg_all, g, cfg.model_copy(update={"skills": ["pick_side_table", "place", "free_motion"]}), "anthropic")
    elif name == "loop_tools_default":
        tools = derive_tools(reg_all, g, load_loop_config().tools, "anthropic")
    else:
        tools = build_tools(load_agent_registry(name.removeprefix("plan_tools_")), g, "anthropic", cfg=load_agent_config())
    got = _plain(tools)
    if name != "loop_tools_default" and name.startswith("loop_tools_"):   # P1 (after G1): the sort loop adds the camera
        p1 = [t for t in got if t.get("name") in P1_SORT_TOOLS]          # tools; every earlier tool is unchanged
        assert sorted(t["name"] for t in p1) == sorted(P1_SORT_TOOLS), name
        got = [t for t in got if t.get("name") not in P1_SORT_TOOLS]
    assert got == SNAP[name]


def test_every_executor_kind_comes_from_the_catalogue_and_is_registered():
    cat = load_catalogue()
    cfg = load_executors_config()
    assert set(cfg.skills) == {sid for sid, s in cat.skills.items() if s.executor is not None}
    for sid, spec in cat.skills.items():
        kp = kind_for_skill(sid)
        if spec.executor is None:
            assert kp is None, sid
            continue
        assert spec.executor.kind in executor_kinds(), sid
        assert (kp[0].name, kp[1]) == (spec.executor.kind, spec.executor.params), sid
    assert cfg.ready.model_dump() == SNAP["ready"] == cat.get("return_to_ready").executor.params


def test_dispatch_outcomes_equal_main_except_the_documented_changes():
    for sid, before in SNAP["dispatch"].items():
        row = {"path": executor_path(sid)}
        kp = kind_for_skill(sid)
        row["kind"] = None if kp is None else [kp[0].name, kp[1]]
        for tag, req in (("tgt", SkillRequest(skill_id=sid, target={"position": [0.5, -0.2, 1.0]})), ("none", SkillRequest(skill_id=sid))):
            s, e = validate_request(req)
            row[tag] = [s, None if e is None else e.code.value, None if e is None else (e.detail or {}).get("reason")]
        assert row == {**before, **DISPATCH_CHANGES.get(sid, {})}, sid


def test_motion_prompt_argument_matches_the_prompt_allow_list_and_is_off_by_default():
    """wave6: the catalogue's `motion_prompt` arguments are the one list of skills whose DreamControl text the agent may
    write; it equals the target skills of configs/motiongen/prompt.yaml (API-1's allow-list), and its limits are
    API-1's. The loop tools offer it only with tools.motion_prompt."""
    from agentic_humanoids.agent.tools import MOTION_PROMPT_ARG
    from agentic_humanoids.motiongen.prompt import load_prompt_config

    cat = load_catalogue()
    declared = sorted(sid for sid, sp in cat.skills.items() if MOTION_PROMPT_ARG in (sp.semantics.arguments or {}))
    pc = load_prompt_config()
    assert declared == sorted(MOTION_PROMPT_SKILLS) == sorted(pc["skills"])
    for sid in declared:
        arg = cat.skills[sid].semantics.arguments[MOTION_PROMPT_ARG]
        assert arg["type"] == "string" and arg["maxLength"] == pc["max_chars"] and cat.skills[sid].motion is not None
        assert sid not in (cat.skills[sid].semantics.arguments_required or [])
    g = FakeSortExecutor().perceive()
    reg = load_agent_registry("all_skills")
    off = derive_tools(reg, g, _isaac_sort_tools_cfg())
    assert all(MOTION_PROMPT_ARG not in t.parameters["properties"] for t in off)
    on = derive_tools(reg, g, _isaac_sort_tools_cfg().model_copy(update={"motion_prompt": True}))
    pick = next(t for t in on if t.name == "pick_side_table")
    assert sorted(pick.parameters["properties"]) == ["hand", "motion_prompt", "object_id"]
    assert pick.parameters["required"] == ["object_id"]
    place = next(t for t in on if t.name == "place")
    assert MOTION_PROMPT_ARG not in place.parameters["properties"]          # engineered: nothing is generated
