"""Issue 076: validator (table-driven, one test per code), symbolic execution, ambiguity, reachability, spy."""

from __future__ import annotations

import time

import pytest
from agent_helpers import ALL, CFG, P0, obj, scene

from agentic_humanoids.agent.lexicon import candidates_for, resolve_spatial, split_clauses, tokenize
from agentic_humanoids.agent.models import Plan, RobotState, Subgoal
from agentic_humanoids.agent.validation import validate_plan


def plan(*steps):
    return Plan(steps=[Subgoal(step_id=f"s{i + 1}", skill_id=s[0], object_id=s[1], slow_down_factor=s[2] if len(s) > 2 else 1.0) for i, s in enumerate(steps)])  # fmt: skip


BTN = obj("button_1", "button", (1.6, 0.1, 1.2))
TWO = scene(obj("b1", "button", (1.6, 0.35, 1.2)), obj("b2", "button", (1.6, -0.35, 1.2)))
BALL_BASKET = scene(
    obj("ball_1", "ball", (0.9, 0.1, 0.83)), obj("basket_1", "basket", (1.3, -0.3, 0.15))
)

# (case name, plan, scene, instruction, registry, expected code, expected cause)
TABLE = [
    ("unknown_skill", plan(("press_lever", "button_1")), scene(BTN), "press", P0, "UNKNOWN_SKILL", "unknown_skill"),
    ("disabled_skill", plan(("kick_ball", "ball_1")), scene(obj("ball_1", "ball", (1, 0, 0.1))), "kick the ball", P0, "UNKNOWN_SKILL", "skill_disabled"),
    ("object_missing", plan(("press_button", None)), scene(BTN), "press", P0, "AGENT_INVALID_OUTPUT", "missing_object_id"),
    ("object_not_in_scene", plan(("press_button", "button_9")), scene(BTN), "press", P0, "AGENT_INVALID_OUTPUT", "object_not_in_scene_graph"),
    ("class_incompatible", plan(("press_button", "mug_1")), scene(obj("mug_1", "mug", (1, 0, 0.8))), "press", P0, "AGENT_INVALID_OUTPUT", "class_incompatible"),
    ("not_visible", plan(("press_button", "button_1")), scene(obj("button_1", "button", (1.6, 0, 1.2), visible=0.0)), "press", P0, "AGENT_INVALID_OUTPUT", "object_not_visible"),
    ("unsafe_class", plan(("kick_ball", "person_1")), scene(obj("person_1", "person", (2, 0, 0.9))), "kick the person", ALL, "INVALID_REQUEST", "unsafe_request"),
    ("ambiguous", plan(("press_button", "b1")), TWO, "Press the button", P0, "AMBIGUOUS_INSTRUCTION", "multiple_matches"),
    ("unreachable", plan(("press_button", "button_1")), scene(obj("button_1", "button", (1.6, 0, 2.3), reachable=False)), "press the button", P0, "TARGET_UNREACHABLE", "out_of_workspace"),
    ("slow_out_of_range", Plan(steps=[Subgoal(step_id="s1", skill_id="press_button", object_id="button_1").model_copy(update={"slow_down_factor": 4.0})]), scene(BTN), "press the button", P0, "INVALID_REQUEST", "slow_down_out_of_range"),
    ("place_before_pick", plan(("place", "basket_1"), ("pick_side_table", "ball_1")), BALL_BASKET, "put the ball in the basket", ALL, "AGENT_INVALID_OUTPUT", "precondition_violated"),
    ("press_with_full_hand", plan(("pick_side_table", "ball_1"), ("press_button", "button_1")), scene(obj("ball_1", "ball", (0.9, 0, 0.83)), BTN), "pick up the ball then press the button", ALL, "AGENT_INVALID_OUTPUT", "precondition_violated"),
    ("kick_while_seated", plan(("sit", "chair_1"), ("kick_ball", "ball_1")), scene(obj("chair_1", "chair", (2, 0, 0.45)), obj("ball_1", "ball", (1, 0, 0.1))), "sit then kick the ball", ALL, "AGENT_INVALID_OUTPUT", "precondition_violated"),
    ("too_long", plan(*[("press_button", "button_1")] * 7), scene(BTN), "press", P0, "AGENT_INVALID_OUTPUT", "plan_too_long"),
    ("bad_dependency", Plan(steps=[Subgoal(step_id="s1", skill_id="press_button", object_id="button_1"), Subgoal(step_id="s2", skill_id="press_button", object_id="button_1"), Subgoal(step_id="s3", skill_id="press_button", object_id="button_1", depends_on=["s1"])]), scene(BTN), "press", P0, "AGENT_INVALID_OUTPUT", "unsupported_dependency"),
]  # fmt: skip


@pytest.mark.parametrize("name,pl,sg,instr,reg,code,cause", TABLE, ids=[t[0] for t in TABLE])
def test_each_failure_has_the_specified_code(name, pl, sg, instr, reg, code, cause):
    rep = validate_plan(pl, sg, instr, reg, CFG)
    assert not rep.ok and rep.errors
    assert rep.errors[0].code.value == code
    assert rep.errors[0].detail["cause"] == cause
    assert rep.errors[0].stage == "validate" and rep.errors[0].retryable is False


def test_all_error_codes_the_agent_can_cause_are_covered():
    assert {t[5] for t in TABLE} == {
        "UNKNOWN_SKILL",
        "AGENT_INVALID_OUTPUT",
        "AMBIGUOUS_INSTRUCTION",
        "TARGET_UNREACHABLE",
        "INVALID_REQUEST",
    }


def test_valid_plan_symbolic_trace_pick_then_place():
    rep = validate_plan(
        plan(("pick_side_table", "ball_1"), ("place", "basket_1")),
        BALL_BASKET,
        "put the ball in the basket",
        ALL,
        CFG,
    )
    assert rep.ok
    assert rep.trace[0]["state_after"]["holding"] == "ball_1"
    assert rep.final_state["holding"] is None and "in(ball_1,basket_1)" in rep.final_state["facts"]
    assert rep.non_executable_steps == ["s2"] and not rep.executable  # place is not in skills.yaml


def test_initial_robot_state_matters():
    holding = RobotState(holding="ball_1")
    ok = validate_plan(
        plan(("place", "basket_1")),
        BALL_BASKET,
        "put it in the basket",
        ALL,
        CFG,
        robot_state=holding,
    )
    assert ok.ok
    bad = validate_plan(plan(("place", "basket_1")), BALL_BASKET, "put it in the basket", ALL, CFG)
    assert bad.errors[0].detail["predicate"] == "holding(*)"


def test_two_red_buttons_clarify_one_red_one_blue_ok():
    two_red = scene(
        obj("b1", "button", (1.6, 0.3, 1.2), "red"), obj("b2", "button", (1.6, -0.3, 1.2), "red")
    )
    r = validate_plan(plan(("press_button", "b1")), two_red, "press the red button", P0, CFG)
    assert r.errors[
        0
    ].code.value == "AMBIGUOUS_INSTRUCTION" and r.clarification.candidate_object_ids == ["b1", "b2"]
    red_blue = scene(
        obj("b1", "button", (1.6, 0.3, 1.2), "red"), obj("b2", "button", (1.6, -0.3, 1.2), "blue")
    )
    assert validate_plan(plan(("press_button", "b1")), red_blue, "press the red button", P0, CFG).ok


def test_left_is_plus_y_from_the_robot_viewpoint_and_right_is_minus_y():
    objs = TWO.objects
    assert [o.object_id for o in resolve_spatial(["left"], objs, 0.05)[0]] == ["b1"]  # y=+0.35
    assert [o.object_id for o in resolve_spatial(["right"], objs, 0.05)[0]] == ["b2"]
    assert candidates_for("press the left button", objs[1], objs, CFG)[0] == ["b1"]


def test_spatial_word_that_does_not_separate_stays_ambiguous():
    close = scene(obj("b1", "button", (1.6, 0.02, 1.2)), obj("b2", "button", (1.6, -0.02, 1.2)))
    assert (
        validate_plan(plan(("press_button", "b1")), close, "press the left button", P0, CFG)
        .errors[0]
        .code.value
        == "AMBIGUOUS_INSTRUCTION"
    )


def test_per_clause_spatial_words_in_multi_step_instructions():
    ok = validate_plan(
        plan(("press_button", "b1"), ("press_button", "b2")),
        TWO,
        "Press the left button and then the right button",
        P0,
        CFG,
    )
    assert ok.ok
    mixed = validate_plan(
        plan(("press_button", "b1"), ("press_button", "b2")),
        TWO,
        "Press the button and then the right button",
        P0,
        CFG,
    )
    assert mixed.errors[0].detail["step_id"] == "s1"


def test_pick_nearest_policy_rewrites_and_records_assumption():
    cfg = CFG.model_copy(update={"ambiguity_policy": "pick_nearest"})
    g = scene(obj("far", "button", (1.6, 0.0, 1.2)), obj("near", "button", (0.4, 0.0, 1.2)))
    rep = validate_plan(plan(("press_button", "far")), g, "Press the button", P0, cfg)
    assert rep.ok and rep.plan.steps[0].object_id == "near"
    assert (
        len(rep.assumptions) == 1
        and "pick_nearest" in rep.assumptions[0]
        and "near" in rep.assumptions[0]
    )


def test_injected_reachability_callback_is_authoritative():
    g = scene(obj("button_1", "button", (1.6, 0, 1.2), reachable=False))
    pl = plan(("press_button", "button_1"))
    assert (
        validate_plan(pl, g, "press the button", P0, CFG).errors[0].code.value
        == "TARGET_UNREACHABLE"
    )
    assert validate_plan(
        pl, g, "press the button", P0, CFG, reachability=lambda s, o: True
    ).ok  # 037 says reachable
    g2 = scene(obj("button_1", "button", (1.6, 0, 1.2), reachable=True))
    calls = []
    rep = validate_plan(
        pl,
        g2,
        "press the button",
        P0,
        CFG,
        reachability=lambda s, o: calls.append((s, o.object_id)) or False,
    )
    assert rep.errors[0].code.value == "TARGET_UNREACHABLE" and calls == [
        ("press_button", "button_1")
    ]


def test_unknown_reachability_policy():
    g = scene(obj("button_1", "button", (1.6, 0, 1.2), reachable=None))
    pl = plan(("press_button", "button_1"))
    assert validate_plan(pl, g, "press the button", P0, CFG).ok
    strict = CFG.model_copy(update={"unknown_reachability": "reject"})
    assert (
        validate_plan(pl, g, "press the button", P0, strict).errors[0].detail["cause"]
        == "reachability_unknown"
    )


def test_short_circuit_order_skill_before_object_before_reachability():
    g = scene(obj("button_1", "button", (1.6, 0, 2.3), reachable=False))
    # unknown skill AND unreachable object -> skill error only
    assert validate_plan(plan(("press_lever", "button_1")), g, "x", P0, CFG).stage == "skill"
    assert validate_plan(plan(("press_button", "nope")), g, "x", P0, CFG).stage == "object"
    assert (
        validate_plan(plan(("press_button", "button_1")), g, "x", P0, CFG).stage == "reachability"
    )


def test_validation_is_fast():
    t0 = time.perf_counter()
    for _ in range(50):
        validate_plan(
            plan(("pick_side_table", "ball_1"), ("place", "basket_1")),
            BALL_BASKET,
            "put the ball in the basket",
            ALL,
            CFG,
        )
    assert (time.perf_counter() - t0) / 50 < 0.05  # < 50 ms per validation (issue 076)


def test_lexicon_helpers():
    assert tokenize("Press the button right in front of you", CFG) == [
        "press",
        "the",
        "button",
        "of",
        "you",
    ]
    assert split_clauses("Kick the ball, then sit on the chair", CFG) == [
        "Kick the ball",
        "sit on the chair",
    ]
    assert split_clauses("Press it", CFG) == ["Press it"]


# --- play_motion (ticket 155): object-less step, the clip is named in `motion` -------------------------------------------
def pm(motion, *, skill="play_motion", object_id=None):
    return Plan(steps=[Subgoal(step_id="s1", skill_id=skill, object_id=object_id, motion=motion)])


def test_play_motion_valid_needs_no_object_and_is_executable():
    for g in (scene(), scene(BTN)):
        rep = validate_plan(pm("squat_001__A359"), g, "Do a squat", P0, CFG)
        assert rep.ok and rep.executable and rep.final_state["facts"] == []
        assert rep.trace[0]["object_id"] is None


@pytest.mark.parametrize(
    "plan_,cause",
    [
        (pm("moonwalk"), "unknown_motion"),
        (pm(None), "missing_motion"),
        (pm("squat_001__A359", object_id="button_1"), "unexpected_object_id"),
        (
            pm("squat_001__A359", skill="press_button", object_id="button_1"),
            "motion_not_applicable",
        ),
    ],
)
def test_play_motion_typed_errors(plan_, cause):
    rep = validate_plan(plan_, scene(BTN), "x", P0, CFG)
    assert not rep.ok and rep.stage == "object"
    assert (
        rep.errors[0].code.value == "AGENT_INVALID_OUTPUT"
        and rep.errors[0].detail["cause"] == cause
    )


def test_play_motion_while_seated_violates_standing_precondition():
    rep = validate_plan(
        pm("squat_001__A359"),
        scene(),
        "Do a squat",
        P0,
        CFG,
        robot_state=RobotState(posture="seated"),
    )
    assert rep.stage == "state" and rep.errors[0].detail["predicate"] == "standing"
