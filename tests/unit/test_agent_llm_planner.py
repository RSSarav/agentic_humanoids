"""Issues 073/074: providers (replay by case / by hash, mock, faults) and schema-enforced parsing + driver."""

from __future__ import annotations

import json

import pytest
from agent_helpers import CFG, P0, obj, scene

from agentic_humanoids.agent.driver import AgentDriver
from agentic_humanoids.agent.fixtures import GoldenSet, default_golden_dir
from agentic_humanoids.agent.llm.base import ReplayMiss, request_key, response_from_raw
from agentic_humanoids.agent.llm.mock import MockProvider
from agentic_humanoids.agent.llm.replay import ReplayProvider
from agentic_humanoids.agent.models import AgentStatus
from agentic_humanoids.agent.pipeline import check_case, run_case
from agentic_humanoids.agent.planner import (
    build_messages,
    parse_response,
    scene_prompt_json,
    to_proposal_json,
)
from agentic_humanoids.agent.tools import build_tools

GS = GoldenSet.load()
CASSETTE = default_golden_dir() / "cassettes" / "provider_contract.jsonl"


def structural(g=None):
    g = g or scene(obj("button_1", "button", (1.6, 0.1, 1.2)))
    return {t.name: t.parameters for t in build_tools(P0, g, cfg=CFG, strict_enums=False)}


def parse(raw):
    return parse_response(response_from_raw(raw), structural(), CFG)


# ---- 074: schema-enforced calls, malformed outputs -> defined error or repair ----------------------------------
GOOD = {
    "tool_name": "plan_sequence",
    "steps": [{"step_id": "s1", "skill_id": "press_button", "object_id": "button_1"}],
}
MALFORMED = {
    "plain_text": "press the button",
    "two_calls": [GOOD, GOOD],
    "no_calls": [],
    "unknown_tool": {
        "tool_name": "execute_skill",
        "skill_id": "press_button",
        "object_id": "button_1",
    },
    "missing_skill": {
        "tool_name": "plan_sequence",
        "steps": [{"step_id": "s1", "object_id": "button_1"}],
    },
    "numeric_coords": {
        "tool_name": "plan_sequence",
        "steps": [
            {"step_id": "s1", "skill_id": "press_button", "object_id": "b", "target_xyz": [1, 0, 1]}
        ],
    },
    "slow_5": {
        "tool_name": "plan_sequence",
        "steps": [
            {"step_id": "s1", "skill_id": "press_button", "object_id": "b", "slow_down_factor": 5.0}
        ],
    },
    "nan_slow": {
        "tool_name": "select_skill",
        "skill_id": "press_button",
        "object_id": "b",
        "slow_down_factor": float("nan"),
    },
    "bad_step_id": {
        "tool_name": "plan_sequence",
        "steps": [{"step_id": "first", "skill_id": "press_button", "object_id": "b"}],
    },
    "empty_steps": {"tool_name": "plan_sequence", "steps": []},
    "dup_step_ids": {
        "tool_name": "plan_sequence",
        "steps": [
            {"step_id": "s1", "skill_id": "press_button", "object_id": "b"},
            {"step_id": "s1", "skill_id": "press_button", "object_id": "b"},
        ],
    },
    "extra_field": {"tool_name": "ask_clarification", "question": "q", "target_xyz": [0, 0, 0]},
    "bad_reason_code": {"tool_name": "report_infeasible", "reason": "r", "reason_code": "because"},
    "select_missing_object": {"tool_name": "select_skill", "skill_id": "press_button"},
}


@pytest.mark.parametrize("name", list(MALFORMED))
def test_every_malformed_output_maps_to_agent_invalid_output(name):
    parsed, err = parse(MALFORMED[name])
    assert parsed is None and err.code.value == "AGENT_INVALID_OUTPUT" and err.stage == "parse"


def test_valid_calls_normalise_to_a_list_of_subgoals():
    plan, err = parse(GOOD)
    assert err is None and [s.skill_id for s in plan.steps] == ["press_button"]
    sel, err = parse(
        {
            "tool_name": "select_skill",
            "skill_id": "press_button",
            "object_id": "button_1",
            "slow_down_factor": 2.0,
        }
    )
    assert (
        err is None
        and sel.source_tool == "select_skill"
        and sel.steps[0].step_id == "s1"
        and sel.steps[0].slow_down_factor == 2.0
    )
    ask, _ = parse(
        {
            "tool_name": "ask_clarification",
            "question": "Which?",
            "reason": "missing_referent",
            "candidate_object_ids": ["button_1"],
        }
    )
    assert ask.reason == "missing_referent"
    inf, _ = parse(
        {
            "tool_name": "report_infeasible",
            "reason": "no",
            "reason_code": "no_matching_skill",
            "nearest_skill_id": None,
        }
    )
    assert inf.reason_code == "no_matching_skill"


def test_out_of_enum_skill_parses_but_the_validator_reports_unknown_skill():
    parsed, err = parse(
        {"tool_name": "select_skill", "skill_id": "press_lever", "object_id": "button_1"}
    )
    assert (
        err is None and parsed.steps[0].skill_id == "press_lever"
    )  # UNKNOWN_SKILL comes from validate_plan (tested there)


def test_single_repair_round_repairs_or_gives_up():
    fixed = GS.get("fault_014")
    assert not check_case(fixed, run_case(fixed, GS))
    out = run_case(fixed, GS)
    assert out.first.repaired and out.first.llm_calls == 2 and out.first.status is AgentStatus.PLAN
    stubborn = GS.get("fault_004")
    o2 = run_case(stubborn, GS)
    assert (
        o2.first.llm_calls == 2
        and o2.first.errors[0].detail["repair_attempted"] is True
        and o2.first.error_code == "AGENT_INVALID_OUTPUT"
    )
    cfg0 = CFG.model_copy(update={"repair_rounds": 0})
    o3 = run_case(fixed, GS, cfg=cfg0)
    assert o3.first.llm_calls == 1 and o3.first.error_code == "AGENT_INVALID_OUTPUT"


def test_prompt_is_deterministic_and_scene_json_is_small():
    for sid in {c.scene_id for c in GS.cases.values()}:
        g = GS.scene(sid)
        assert len(scene_prompt_json(g).encode()) <= 2048, sid
        assert "normal" not in scene_prompt_json(g)
    c = GS.get("direct_001")
    a = build_messages(c.instruction, GS.scene(c), P0, CFG)
    b = build_messages(c.instruction, GS.scene(c), P0, CFG)
    assert a == b and "numeric" in a[0]["content"] and "ROBOT's viewpoint" in a[0]["content"]
    assert (
        "press_button_stand" in a[0]["content"] and "kick_ball" not in a[0]["content"]
    )  # catalogue = enabled skills only


def test_failure_record_and_user_reply_enter_the_prompt():
    from agentic_humanoids.agent.models import FailureRecord

    c = GS.get("direct_001")
    m = build_messages(c.instruction, GS.scene(c), P0, CFG, failures=[FailureRecord(step_id="s2", skill_id="press_button", error_code="GENERATION_FAILED", retryable=True)], user_reply="the right one", previous_question="Which?")  # fmt: skip
    assert (
        "<previous_steps>" in m[1]["content"]
        and "GENERATION_FAILED" in m[1]["content"]
        and "the right one" in m[1]["content"]
    )


def test_proposal_format_export_uses_scene_coordinates():
    from agentic_humanoids.agent.models import Subgoal

    c = GS.get("direct_001")
    out = to_proposal_json(
        Subgoal(step_id="s1", skill_id="press_button", object_id="button_1", slow_down_factor=1.5),
        GS.scene(c),
        P0,
    )
    assert set(out) == {"skill_prompt", "target_coordinate", "slow_down_factor"}
    assert out["target_coordinate"] == [1.6, 0.1, 1.2] and "elevator" in out["skill_prompt"]


# ---- 073: providers -------------------------------------------------------------------------------------------
def test_replay_by_case_returns_prebuilt_output_and_needs_no_network(monkeypatch):
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    import socket

    monkeypatch.setattr(
        socket, "socket", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used"))
    )
    rp = ReplayProvider(store=GS)
    r = rp.complete([], [], metadata={"case_id": "direct_001"})
    assert r.tool_calls[0].name == "plan_sequence" and r.cassette_hit is True
    # lookup without case_id: (scene, instruction, profile, policy)
    r2 = rp.complete(
        [],
        [],
        metadata={
            "scene_id": "btn_lr",
            "instruction": "Press the left button",
            "registry_profile": "p0",
            "ambiguity_policy": "ask",
        },
    )
    assert r2.tool_calls[0].arguments["steps"][0]["object_id"] == "button_1"


def test_replay_by_case_is_byte_identical_across_calls():
    rp = ReplayProvider(store=GS)
    a = rp.complete([], [], metadata={"case_id": "attr_003"}).model_dump(exclude={"latency_s"})
    b = rp.complete([], [], metadata={"case_id": "attr_003"}).model_dump(exclude={"latency_s"})
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_replay_miss_is_a_defined_error_mapped_to_internal():
    rp = ReplayProvider(store=GS)
    with pytest.raises(ReplayMiss) as e:
        rp.complete([], [], metadata={"case_id": "does_not_exist", "instruction": "zzz"})
    assert e.value.code.value == "INTERNAL"
    drv = AgentDriver(
        ReplayProvider(mode="by_hash"), registry=P0, cfg=CFG
    )  # empty cassette -> miss, typed result
    res = drv.run("Press the button", GS.scene("btn_far"))
    assert res.status is AgentStatus.ERROR and res.error_code == "INTERNAL"


def test_injected_provider_faults_map_to_error_codes():
    assert run_case(GS.get("fault_012"), GS).first.error_code == "TIMEOUT"
    assert run_case(GS.get("fault_013"), GS).first.error_code == "SERVICE_UNAVAILABLE"


def test_mock_provider_is_deterministic_over_100_calls_and_rule_based():
    g = scene(
        obj("button_1", "button", (1.6, 0.1, 1.2), "red"),
        obj("button_2", "button", (1.6, -0.3, 1.2), "blue"),
    )
    mock = MockProvider.from_registry(P0)
    drv = AgentDriver(mock, registry=P0, cfg=CFG)
    outs = {
        json.dumps(
            drv.run("Press the red button", g).model_dump(
                mode="json", exclude={"usage", "validation"}
            ),
            sort_keys=True,
        )
        for _ in range(100)
    }
    assert len(outs) == 1
    r = drv.run("Press the red button", g)
    assert r.ok and r.decisions[0].object_id == "button_1"
    assert drv.run("Press the button", g).status is AgentStatus.CLARIFICATION
    assert drv.run("Do a backflip", g).status is AgentStatus.INFEASIBLE
    assert drv.run("Press the green button", g).errors[0].code.value == "PERCEPTION_FAILED"


# ---- provider-contract test: hash cassette ---------------------------------------------------------------------
def test_hash_cassette_replays_every_non_fault_case_identically():
    n = 0
    for c in GS.cases.values():
        if c.category == "fault":
            continue
        out = run_case(c, GS, provider=ReplayProvider(cassette=CASSETTE, mode="by_hash"))
        assert check_case(c, out) == [], c.case_id
        n += 1
    assert n >= 60


def test_request_bytes_are_stable_and_prompt_changes_invalidate_the_key():
    c = GS.get("direct_001")
    g = GS.scene(c)
    tools = [t.to_neutral() for t in build_tools(P0, g, cfg=CFG)]
    msgs = build_messages(c.instruction, g, P0, CFG)
    k = request_key(msgs, tools, [], 0.0, CFG.model)
    assert (
        k in ReplayProvider(cassette=CASSETTE, mode="by_hash").cassette
    )  # the recorded request is byte-identical
    msgs2 = [dict(msgs[0], content=msgs[0]["content"] + " "), msgs[1]]
    assert (
        request_key(msgs2, tools, [], 0.0, CFG.model) != k
    )  # any prompt edit -> miss (regenerate with record_cassette.py)
