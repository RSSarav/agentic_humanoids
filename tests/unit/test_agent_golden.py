"""Issue 145: golden fixture set (>= 60 cases), coverage, round trips, fault injections, regression gate."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from agentic_humanoids.agent.fixtures import CATEGORIES, GoldenSet, default_golden_dir
from agentic_humanoids.agent.pipeline import check_case, run_case
from agentic_humanoids.agent.scoring import matches
from agentic_humanoids.agent.semantics import load_agent_registry

GS = GoldenSet.load()
IDS = sorted(GS.cases)


def test_at_least_sixty_instruction_cases_one_json_per_file():
    files = sorted((default_golden_dir() / "cases").glob("*.json"))
    assert len(files) == len(GS.cases) >= 60
    non_fault = [c for c in GS.cases.values() if c.category not in ("fault",)]
    assert len(non_fault) >= 60
    assert all(json.loads(p.read_text())["case_id"] == p.stem for p in files)


def test_category_counts_follow_the_spec():
    n = Counter(c.category for c in GS.cases.values())
    assert (
        n["direct"] >= 10 and n["attribute"] >= 12 and n["spatial"] >= 10 and n["paraphrase"] >= 10
    )
    assert n["ambiguous"] >= 8 and n["infeasible"] >= 6 and n["oov"] >= 4
    assert n["multi_step"] >= 5 and n["fault"] >= 20 and n["policy"] >= 2
    assert set(n) <= set(CATEGORIES)


def test_registry_profiles_and_scene_files_resolve():
    for c in GS.cases.values():
        assert c.registry_profile in ("p0", "all_skills")
        GS.scene(c)  # scene file exists and validates as a SceneGraph


def test_expected_is_separate_from_replay_response():
    differ = 0
    for c in GS.cases.values():
        if c.category == "fault":
            continue
        # positives: the replay output equals the expected decision (by skill/object or tool)
        r = c.replay_response
        assert r["tool_name"] == c.expected["tool"], c.case_id
        if c.expected["tool"] == "plan_sequence":
            assert [(s["skill_id"], s["object_id"]) for s in r["steps"]] == [(s["skill_id"], s["object_id"]) for s in c.expected["steps"]], c.case_id  # fmt: skip
    for c in GS.cases.values():
        if c.category == "fault" and c.pipeline_expect.get("matches_expected") is False:
            differ += 1
    assert differ >= 15


def test_every_fixture_round_trips_through_the_pipeline():
    failures = {}
    for cid in IDS:
        c = GS.get(cid)
        bad = check_case(c, run_case(c, GS))
        if bad:
            failures[cid] = bad
    assert not failures, failures


@pytest.mark.parametrize("cid", IDS)
def test_fixture_pipeline_expect(cid):
    c = GS.get(cid)
    out = run_case(c, GS)
    assert check_case(c, out) == []
    if (
        out.validate_.startswith("error:")
        or out.task_status.value in ("TASK_FAILED", "ERROR")
        and not out.execute_calls
    ):
        assert (
            out.execute_calls == [] or c.fake_executor
        )  # failing validation never reaches the executor (spy)


def test_fault_injections_produce_the_right_typed_errors():
    want = {
        "fault_001": "UNKNOWN_SKILL", "fault_002": "UNKNOWN_SKILL", "fault_003": "AGENT_INVALID_OUTPUT",
        "fault_004": "AGENT_INVALID_OUTPUT", "fault_005": "AGENT_INVALID_OUTPUT", "fault_006": "AGENT_INVALID_OUTPUT",
        "fault_009": "AMBIGUOUS_INSTRUCTION", "fault_010": "TARGET_UNREACHABLE", "fault_012": "TIMEOUT",
        "fault_013": "SERVICE_UNAVAILABLE", "fault_015": "AGENT_INVALID_OUTPUT", "fault_016": "UNKNOWN_SKILL",
        "fault_021": "INVALID_REQUEST",
    }  # fmt: skip
    for cid, code in want.items():
        out = run_case(GS.get(cid), GS)
        assert out.first.error_code == code, cid
        assert out.execute_calls == [], cid
    # unknown / disabled skill causes
    assert run_case(GS.get("fault_001"), GS).first.errors[0].detail["cause"] == "unknown_skill"
    assert run_case(GS.get("fault_002"), GS).first.errors[0].detail["cause"] == "skill_disabled"
    assert (
        run_case(GS.get("fault_015"), GS).first.errors[0].detail["cause"] == "precondition_violated"
    )
    assert (
        run_case(GS.get("fault_006"), GS)
        .first.errors[0]
        .detail["errors"][0]
        .endswith("'target_xyz' was unexpected)")
    )


def test_one_case_per_agent_causable_error_code():
    codes = Counter()
    for cid in IDS:
        out = run_case(GS.get(cid), GS)
        for r in out.results:
            for e in r.errors:
                codes[e.code.value] += 1
    for code in ("UNKNOWN_SKILL", "AGENT_INVALID_OUTPUT", "AMBIGUOUS_INSTRUCTION", "TARGET_UNREACHABLE", "PERCEPTION_FAILED", "INVALID_REQUEST", "TIMEOUT", "SERVICE_UNAVAILABLE"):  # fmt: skip
        assert codes[code] >= 1, code


def test_ambiguous_cases_expect_a_clarification():
    for cid in GS.by_category()["ambiguous"]:
        c = GS.get(cid)
        assert c.expected["tool"] == "ask_clarification"
        out = run_case(c, GS)
        assert (
            out.first.status.value == "CLARIFICATION"
            and out.first.error_code == "AMBIGUOUS_INSTRUCTION"
        )


def test_ball_to_basket_is_plan_only_with_the_ball_on_a_table_and_a_missing_place_skill():
    c = GS.get("multi_001")
    scene = GS.scene(c)
    ball, table = scene.get("ball_1"), scene.get("table_1")
    assert (
        ball.centroid[2] > 0.5 and table.class_name == "table"
    )  # ball is on the table, not on the floor
    reg = load_agent_registry("all_skills")
    assert [s["skill_id"] for s in c.expected["steps"]] == ["pick_side_table", "place"]
    # G1: place is a catalogue entry now, still status planned, so the plan-mode validator treats it as plan-only
    assert reg.exists("place") and reg.get("place").status == "planned" and not reg.get("place").executable
    out = run_case(c, GS)
    assert (
        out.validate_ == "ok"
        and out.plan_only
        and out.executable is False
        and out.task_status.value == "ABORTED"
    )
    assert out.execute_calls == []  # nothing is executed; targets are still grounded from the scene
    assert out.grounded_targets["basket_1"] == scene.get("basket_1").centroid
    # under p0 the same plan names disabled skills -> UNKNOWN_SKILL
    assert run_case(GS.get("fault_016"), GS).first.error_code == "UNKNOWN_SKILL"
    # the negative twin: place before pick is a precondition violation
    assert run_case(GS.get("fault_015"), GS).first.errors[0].detail["predicate"] == "holding(*)"


def test_r4_example_pairs_are_present():
    r4 = {"direct_001": "E1", "direct_002": "E2", "spatial_001": "E3", "amb_001": "E4", "direct_009": "E5", "attr_003": "E6",
          "multi_002": "E7", "multi_001": "E8", "infeas_001": "E9", "infeas_002": "E10a", "fault_010": "E10b"}  # fmt: skip
    for cid, tag in r4.items():
        assert tag in GS.get(cid).description, (cid, tag)


def test_scorer_detects_wrong_outputs_and_accepts_right_ones():
    wrong = 0
    for c in GS.cases.values():
        out = run_case(c, GS)
        ok = matches(c.expected, out.first)
        if c.category != "fault":
            assert ok, c.case_id
        elif not ok:
            wrong += 1
    assert wrong >= 20  # the scorer proves it can see known-wrong outputs


def test_multi_turn_clarification_and_replan_flows():
    o = run_case(GS.get("amb_008"), GS)
    assert (
        o.first.status.value == "CLARIFICATION"
        and o.task_status.value == "SUCCEEDED"
        and o.execute_calls == ["press_button"]
    )
    r = run_case(GS.get("multi_replan_001"), GS)
    assert r.replans_used == 1 and r.task_status.value == "SUCCEEDED"
    d = run_case(GS.get("multi_replan_002"), GS)  # object disappears between steps
    assert d.replans_used == 1 and "button_3" in d.grounded_targets
    b = run_case(GS.get("multi_replan_003"), GS)  # budget exhausted
    assert (
        b.task_status.value == "TASK_FAILED"
        and b.replans_used == 1
        and b.error_codes == ["GENERATION_FAILED"]
    )
    f = run_case(GS.get("multi_replan_004"), GS)  # non-retryable: no replan
    assert f.replans_used == 0 and f.error_codes == ["ROBOT_FELL"]


def test_left_right_are_from_the_robots_viewpoint_in_the_fixtures():
    sg = GS.scene("btn_lr")
    assert sg.get("button_1").centroid[1] > 0 > sg.get("button_2").centroid[1]  # left = +y
    assert GS.get("spatial_001").expected["steps"][0]["object_id"] == "button_1"
    assert GS.get("spatial_002").expected["steps"][0]["object_id"] == "button_2"


def test_golden_index_matches_case_files():
    idx = default_golden_dir().parent / "agent_golden.jsonl"
    rows = [json.loads(line) for line in idx.read_text().splitlines()]
    assert sorted(r["case_id"] for r in rows) == IDS
