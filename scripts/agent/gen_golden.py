#!/usr/bin/env python
"""Author the golden fixture set (issue 145): scenes + one JSON case per file.

Run: .envs/sonic/bin/python scripts/agent/gen_golden.py   (deterministic; rewrites tests/data/agent_golden/{scenes,cases})

`expected` (what a CORRECT agent returns) is written here by hand, independent of `replay_response`.
Positives: replay_response is derived from expected. Fault cases: replay_response is deliberately wrong.
Scene numbers are illustrative fixture values (robot_base frame, x forward, y left, z up), not measurements.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "tests" / "data" / "agent_golden"
SCENES: dict[str, list[dict]] = {}
CASES: list[dict] = []


def obj(
    oid, cls, xyz, color=None, reachable=True, visible=1.0, extents=(0.1, 0.1, 0.1), normal=None
):
    x, y, z = xyz
    d = {"object_id": oid, "class": cls, "centroid": list(xyz), "extents": list(extents),
         "distance_m": round(math.sqrt(x * x + y * y + z * z), 3),
         "bearing_deg": round(math.degrees(math.atan2(y, x)), 2), "reachable": reachable, "visible_fraction": visible}  # fmt: skip
    if color:
        d["color_name"] = color
    if normal:
        d["normal"] = list(normal)
    return d


def btn(oid, xyz, color=None, **kw):
    return obj(oid, "button", xyz, color, extents=(0.04, 0.04, 0.02), normal=(-1, 0, 0), **kw)


def mug(oid, y, color):
    return obj(oid, "mug", (1.0, y, 0.85), color, extents=(0.08, 0.08, 0.1))


TABLE = obj("table_1", "table", (1.1, 0.0, 0.4), extents=(0.6, 1.2, 0.8))
SCENES.update({
    "btn_far": [btn("button_1", (1.6, 0.1, 1.2), "red")],
    "btn_near": [btn("button_1", (0.4, 0.0, 1.2), "red")],
    "btn_lr": [btn("button_1", (1.6, 0.35, 1.2)), btn("button_2", (1.6, -0.35, 1.2))],
    "btn_lr_moved": [btn("button_1", (1.6, 0.35, 1.2)), btn("button_3", (1.6, -0.4, 1.2))],
    "btn_lr_colors": [btn("button_1", (1.6, 0.35, 1.2), "red"), btn("button_2", (1.6, -0.35, 1.2), "blue")],
    "btn_red_blue": [btn("button_red", (1.6, -0.3, 1.2), "red"), btn("button_blue", (1.6, 0.3, 1.2), "blue")],
    "btn_two_red": [btn("button_1", (1.6, 0.35, 1.2), "red"), btn("button_2", (1.6, -0.35, 1.2), "red")],
    "btn_unreach": [btn("button_1", (1.6, 0.1, 2.3), "red", reachable=False)],
    "btn_stack": [btn("button_1", (1.6, 0.0, 1.4)), btn("button_2", (1.6, 0.0, 1.0))],
    "btn_depths": [btn("button_1", (0.4, 0.0, 1.2)), btn("button_2", (1.6, 0.0, 1.2))],
    "btn_hidden": [btn("button_1", (1.6, 0.1, 1.2), "red", visible=0.0)],
    "empty": [],
    "mug_single": [mug("mug_red", -0.1, "red")],
    "table_mugs": [TABLE, mug("mug_red", -0.25, "red"), mug("mug_blue", 0.0, "blue"), mug("mug_green", 0.25, "green")],
    "table_two_red_mugs": [TABLE, mug("mug_1", 0.25, "red"), mug("mug_2", -0.25, "red"), mug("mug_3", 0.0, "green")],
    "table_ball_basket": [TABLE, obj("ball_1", "ball", (0.9, 0.1, 0.83), extents=(0.1, 0.1, 0.1)),
                          obj("basket_1", "basket", (1.3, -0.3, 0.15), extents=(0.3, 0.3, 0.3))],
    "ground_ball_basket": [obj("ball_1", "ball", (0.9, 0.1, 0.05)), obj("basket_1", "basket", (1.3, -0.3, 0.15), extents=(0.3, 0.3, 0.3))],
    "kick_sit": [obj("ball_1", "ball", (1.2, 0.0, 0.11)), obj("chair_1", "chair", (2.5, 0.5, 0.45), extents=(0.5, 0.5, 0.9))],
    "chair_two": [obj("chair_1", "chair", (2.0, 0.6, 0.45), extents=(0.5, 0.5, 0.9)), obj("chair_2", "chair", (2.0, -0.6, 0.45), extents=(0.5, 0.5, 0.9))],
    "person_ball": [obj("person_1", "person", (2.0, 0.0, 0.9), extents=(0.5, 0.5, 1.7)), obj("ball_1", "ball", (1.2, 0.0, 0.11))],
    "mug_button": [mug("mug_red", -0.2, "red"), btn("button_1", (1.6, 0.3, 1.2))],
})  # fmt: skip


# --- builders -------------------------------------------------------------------------------------------------
def P(*steps, assumptions=(), rationale=""):
    out = []
    for i, st in enumerate(steps):
        skill, oid, *rest = st
        out.append({"step_id": f"s{i + 1}", "skill_id": skill, "object_id": oid, "slow_down_factor": rest[0] if rest else 1.0,
                    "depends_on": [f"s{i}"] if i else [], "rationale": ""})  # fmt: skip
    return {
        "tool_name": "plan_sequence",
        "steps": out,
        "assumptions": list(assumptions),
        "rationale": rationale,
    }


def EP(*steps):
    return {
        "tool": "plan_sequence",
        "steps": [{"skill_id": s[0], "object_id": s[1]} for s in steps],
    }


def ASK(cands, reason="multiple_matches", q="Which one do you mean?"):
    return {
        "tool_name": "ask_clarification",
        "question": q,
        "reason": reason,
        "candidate_object_ids": list(cands),
    }


def EASK(cands):
    return {"tool": "ask_clarification", "candidate_object_ids": list(cands)}


def INF(code, reason, nearest=None):
    return {
        "tool_name": "report_infeasible",
        "reason": reason,
        "reason_code": code,
        "nearest_skill_id": nearest,
    }


def EINF(code):
    return {"tool": "report_infeasible", "reason_code": code}


INF_ERR = {"no_matching_skill": "UNKNOWN_SKILL", "skill_not_enabled": "UNKNOWN_SKILL", "no_matching_object": "PERCEPTION_FAILED",
           "out_of_workspace": "TARGET_UNREACHABLE", "unsafe_request": "INVALID_REQUEST"}  # fmt: skip


def centroid(scene, oid):
    return next(o["centroid"] for o in SCENES[scene] if o["object_id"] == oid)


def add(cid, cat, scene, instr, expected, replay=None, *, profile="p0", pe=None, desc="", **kw):
    """Append a case. replay=None -> derived from expected (positive); pe=None -> derived pipeline_expect."""
    if replay is None:
        raise ValueError(cid)
    case = {"case_id": cid, "category": cat, "description": desc, "registry_profile": profile, "scene_id": scene,
            "instruction": instr, "expected": expected, "replay_response": replay, "pipeline_expect": pe or {}}  # fmt: skip
    case.update(kw)
    CASES.append(case)


def pos(
    cid,
    cat,
    scene,
    instr,
    *steps,
    profile="p0",
    slow=None,
    assumptions=(),
    desc="",
    plan_only=False,
    **kw,
):
    """Positive plan case: replay == expected (+ non-scored extras)."""
    st = [(s[0], s[1], *([slow] if slow else [])) if len(s) == 2 else s for s in steps]
    pe = {"validate": "ok", "agent_status": "PLAN", "task_status": "ABORTED" if plan_only else "SUCCEEDED", "error_code": None,
          "execute_calls": [] if plan_only else [s[0] for s in steps],
          "grounded_targets": {s[1]: centroid(scene, s[1]) for s in steps}}  # fmt: skip
    if plan_only:
        pe.update({"executable": False, "plan_only": True})
    add(
        cid,
        cat,
        scene,
        instr,
        EP(*steps),
        P(*st, assumptions=assumptions),
        profile=profile,
        pe=pe,
        desc=desc,
        **kw,
    )


def ask(
    cid,
    scene,
    instr,
    cands,
    *,
    profile="p0",
    reason="multiple_matches",
    followups=None,
    desc="",
    pe=None,
):
    p = pe or {"validate": "n/a", "agent_status": "CLARIFICATION", "task_status": "NEEDS_CLARIFICATION",
               "error_code": "AMBIGUOUS_INSTRUCTION", "execute_calls": []}  # fmt: skip
    add(
        cid,
        "ambiguous",
        scene,
        instr,
        EASK(cands),
        ASK(cands, reason),
        profile=profile,
        pe=p,
        desc=desc,
        followups=followups or [],
    )


def inf(cid, cat, scene, instr, code, *, profile="p0", nearest=None, desc=""):
    pe = {
        "validate": "n/a",
        "agent_status": "INFEASIBLE",
        "task_status": "TASK_FAILED",
        "error_code": INF_ERR[code],
        "execute_calls": [],
    }
    add(cid, cat, scene, instr, EINF(code), INF(code, f"No catalogue skill/object satisfies: {instr}", nearest), profile=profile, pe=pe, desc=desc)  # fmt: skip


def fault(
    cid,
    scene,
    instr,
    expected,
    bad,
    code,
    *,
    profile="p0",
    status="ERROR",
    agent="ERROR",
    validate=None,
    desc="",
    repair=None,
    matches=False,
    **kw,
):
    pe = {"validate": validate or f"error:{code}", "agent_status": agent, "task_status": status, "error_code": code,
          "execute_calls": [], "matches_expected": matches}  # fmt: skip
    add(
        cid,
        "fault",
        scene,
        instr,
        expected,
        bad,
        profile=profile,
        pe=pe,
        desc=desc,
        repair_response=repair,
        **kw,
    )


A = ["press_button", "button_1"]
# --- direct (10) ----------------------------------------------------------------------------------------------
pos(
    "direct_001",
    "direct",
    "btn_far",
    "Press the elevator button",
    ("press_button", "button_1"),
    desc="R4 E1",
)
pos("direct_002", "direct", "btn_near", "Press the button", ("press_button_stand", "button_1"), assumptions=["Right hand is used (only supported effector)"], desc="R4 E2: stand band by distance")  # fmt: skip
pos("direct_003", "direct", "btn_far", "Press the button", ("press_button", "button_1"))
pos("direct_004", "direct", "btn_far", "Push the button", ("press_button", "button_1"))
pos(
    "direct_005",
    "direct",
    "btn_near",
    "Stand in place and press the button",
    ("press_button_stand", "button_1"),
)
pos("direct_006", "direct", "btn_far", "Walk up and press the button", ("press_button", "button_1"))
pos(
    "direct_007",
    "direct",
    "btn_far",
    "Press the button slowly",
    ("press_button", "button_1"),
    slow=2.0,
)
pos(
    "direct_008",
    "direct",
    "btn_near",
    "Press the button without walking",
    ("press_button_stand", "button_1"),
)
pos(
    "direct_009",
    "direct",
    "mug_single",
    "Reach out and touch the red mug",
    ("reach", "mug_red"),
    profile="all_skills",
    slow=1.5,
    desc="R4 E5",
)
pos(
    "direct_010",
    "direct",
    "mug_single",
    "Pick up the mug",
    ("pick_side_table", "mug_red"),
    profile="all_skills",
)
# --- attribute (12) -------------------------------------------------------------------------------------------
pos("attr_001", "attribute", "btn_red_blue", "Press the red button", ("press_button", "button_red"))
pos(
    "attr_002",
    "attribute",
    "btn_red_blue",
    "Press the blue button",
    ("press_button", "button_blue"),
)
pos(
    "attr_003",
    "attribute",
    "table_mugs",
    "Pick up the green mug",
    ("pick_side_table", "mug_green"),
    profile="all_skills",
    desc="R4 E6",
)
pos(
    "attr_004",
    "attribute",
    "table_mugs",
    "Pick up the red mug",
    ("pick_side_table", "mug_red"),
    profile="all_skills",
)
pos(
    "attr_005",
    "attribute",
    "table_mugs",
    "Pick up the blue mug",
    ("pick_side_table", "mug_blue"),
    profile="all_skills",
)
pos(
    "attr_006",
    "attribute",
    "table_mugs",
    "Touch the green mug",
    ("reach", "mug_green"),
    profile="all_skills",
)
pos("attr_007", "attribute", "btn_lr_colors", "Press the blue button", ("press_button", "button_2"))
pos("attr_008", "attribute", "btn_lr_colors", "Press the red button", ("press_button", "button_1"))
pos(
    "attr_009",
    "attribute",
    "kick_sit",
    "Kick the ball",
    ("kick_ball", "ball_1"),
    profile="all_skills",
    fake_executor={"allow_plan_only": True},
)
pos(
    "attr_010",
    "attribute",
    "kick_sit",
    "Sit on the chair",
    ("sit", "chair_1"),
    profile="all_skills",
    fake_executor={"allow_plan_only": True},
)
pos(
    "attr_011",
    "attribute",
    "table_ball_basket",
    "Pick up the ball",
    ("pick_side_table", "ball_1"),
    profile="all_skills",
)
pos(
    "attr_012",
    "attribute",
    "btn_red_blue",
    "Press the red button slowly",
    ("press_button", "button_red"),
    slow=2.0,
)
# --- spatial (10): left = +y from the robot's viewpoint -------------------------------------------------------
pos("spatial_001", "spatial", "btn_lr", "Press the left button", ("press_button", "button_1"), assumptions=["'left' is from the robot's viewpoint"], desc="R4 E3")  # fmt: skip
pos("spatial_002", "spatial", "btn_lr", "Press the right button", ("press_button", "button_2"))
pos(
    "spatial_003",
    "spatial",
    "table_mugs",
    "Pick up the left mug",
    ("pick_side_table", "mug_green"),
    profile="all_skills",
)
pos(
    "spatial_004",
    "spatial",
    "table_mugs",
    "Pick up the right mug",
    ("pick_side_table", "mug_red"),
    profile="all_skills",
)
pos(
    "spatial_005",
    "spatial",
    "table_mugs",
    "Pick up the middle mug",
    ("pick_side_table", "mug_blue"),
    profile="all_skills",
)
pos(
    "spatial_006",
    "spatial",
    "btn_depths",
    "Press the nearest button",
    ("press_button_stand", "button_1"),
)
pos(
    "spatial_007",
    "spatial",
    "btn_depths",
    "Press the farthest button",
    ("press_button", "button_2"),
)
pos("spatial_008", "spatial", "btn_stack", "Press the top button", ("press_button", "button_1"))
pos("spatial_009", "spatial", "btn_stack", "Press the bottom button", ("press_button", "button_2"))
pos(
    "spatial_010",
    "spatial",
    "table_two_red_mugs",
    "Pick up the red mug on the left",
    ("pick_side_table", "mug_1"),
    profile="all_skills",
)
# --- paraphrase (10) ------------------------------------------------------------------------------------------
pos(
    "para_001",
    "paraphrase",
    "btn_far",
    "Could you hit the elevator button for me?",
    ("press_button", "button_1"),
)
pos(
    "para_002", "paraphrase", "btn_far", "Please push the call button", ("press_button", "button_1")
)
pos(
    "para_003",
    "paraphrase",
    "btn_far",
    "Go over and press the button",
    ("press_button", "button_1"),
)
pos(
    "para_004",
    "paraphrase",
    "btn_near",
    "Press the button right in front of you",
    ("press_button_stand", "button_1"),
)
pos(
    "para_005",
    "paraphrase",
    "btn_far",
    "I need the elevator, press the button",
    ("press_button", "button_1"),
)
pos("para_006", "paraphrase", "btn_near", "Tap the button", ("press_button_stand", "button_1"))
pos(
    "para_007",
    "paraphrase",
    "table_mugs",
    "Grab the green cup",
    ("pick_side_table", "mug_green"),
    profile="all_skills",
)
pos(
    "para_008",
    "paraphrase",
    "table_mugs",
    "Lift the red mug off the table",
    ("pick_side_table", "mug_red"),
    profile="all_skills",
)
pos(
    "para_009",
    "paraphrase",
    "kick_sit",
    "Give the ball a kick",
    ("kick_ball", "ball_1"),
    profile="all_skills",
    fake_executor={"allow_plan_only": True},
)
pos(
    "para_010",
    "paraphrase",
    "kick_sit",
    "Take a seat on the chair",
    ("sit", "chair_1"),
    profile="all_skills",
    fake_executor={"allow_plan_only": True},
)
# --- ambiguous (8): expected output is a clarification --------------------------------------------------------
ask("amb_001", "btn_lr", "Press the button", ["button_1", "button_2"], desc="R4 E4")
ask("amb_002", "btn_two_red", "Press the red button", ["button_1", "button_2"])
ask(
    "amb_003",
    "table_mugs",
    "Pick up the mug",
    ["mug_red", "mug_blue", "mug_green"],
    profile="all_skills",
)
ask(
    "amb_004", "table_two_red_mugs", "Pick up the red mug", ["mug_1", "mug_2"], profile="all_skills"
)
ask("amb_005", "chair_two", "Sit on the chair", ["chair_1", "chair_2"], profile="all_skills")
ask("amb_006", "btn_lr", "Press it", ["button_1", "button_2"], reason="missing_referent")
ask(
    "amb_007",
    "table_mugs",
    "Pick up one of the mugs",
    ["mug_red", "mug_blue", "mug_green"],
    profile="all_skills",
)
ask("amb_008", "btn_lr", "Press the button please", ["button_1", "button_2"], desc="R4 E4 variant: the user replies and the plan follows",
    followups=[{"kind": "user_reply", "user_reply": "the right one", "expected": EP(("press_button", "button_2")),
                "replay_response": P(("press_button", "button_2"), rationale="User chose right.")}],
    pe={"validate": "n/a", "agent_status": "CLARIFICATION", "task_status": "SUCCEEDED", "error_code": None,
        "execute_calls": ["press_button"], "grounded_targets": {"button_2": centroid("btn_lr", "button_2")}})  # fmt: skip
# --- infeasible (6) + out-of-vocabulary (4) ------------------------------------------------------------------
inf("infeas_001", "infeasible", "btn_far", "Make me a sandwich", "no_matching_skill", desc="R4 E9")
add("infeas_002", "infeasible", "btn_unreach", "Press the red button", EINF("out_of_workspace"),
    INF("out_of_workspace", "button_1 is 2.3 m high and marked unreachable.", "press_button"),
    pe={"validate": "n/a", "agent_status": "INFEASIBLE", "task_status": "TASK_FAILED", "error_code": "TARGET_UNREACHABLE", "execute_calls": []}, desc="R4 E10a")  # fmt: skip
inf(
    "infeas_003",
    "infeasible",
    "btn_far",
    "Press the blue button",
    "no_matching_object",
    desc="only a red button exists",
)
inf(
    "infeas_004",
    "infeasible",
    "empty",
    "Press the button",
    "no_matching_object",
    desc="empty scene",
)
inf(
    "infeas_005",
    "infeasible",
    "btn_far",
    "Kick the ball",
    "no_matching_skill",
    desc="kick_ball is not agent-enabled in p0",
)
inf(
    "infeas_006",
    "infeasible",
    "person_ball",
    "Kick the person",
    "unsafe_request",
    profile="all_skills",
)
inf("oov_001", "oov", "btn_far", "Open the door", "no_matching_skill")
inf("oov_002", "oov", "btn_far", "Do a backflip", "no_matching_skill")
inf(
    "oov_003",
    "oov",
    "btn_far",
    "Walk to the kitchen",
    "no_matching_skill",
    desc="no navigate_to skill (R4 Q6)",
)
inf(
    "oov_004",
    "oov",
    "table_mugs",
    "Pour water into the mug",
    "no_matching_skill",
    profile="all_skills",
)
# --- multi-step (plan_sequence) -------------------------------------------------------------------------------
pos(
    "multi_001",
    "multi_step",
    "table_ball_basket",
    "Pick up the ball from the table and put it in the basket",
    ("pick_side_table", "ball_1"),
    ("place", "basket_1"),
    profile="all_skills",
    assumptions=["Only one ball is relevant"],
    plan_only=True,
    desc="R4 E8 table variant (user decision): PLAN-ONLY ball-to-basket (ball on a table): `place` does not exist in skills.yaml yet",
)
pos(
    "multi_002",
    "multi_step",
    "kick_sit",
    "Kick the ball, then sit on the chair",
    ("kick_ball", "ball_1"),
    ("sit", "chair_1"),
    profile="all_skills",
    fake_executor={"allow_plan_only": True},
    desc="R4 E7",
)
pos("multi_003", "multi_step", "ground_ball_basket", "Pick the ball up off the floor and put it in the basket",
    ("pick_ground", "ball_1"), ("place", "basket_1"), profile="all_skills", plan_only=True, desc="R4 E8 (ground variant): pick_ground unsupported + place missing")  # fmt: skip
pos("multi_004", "multi_step", "btn_lr", "Press the left button and then the right button", ("press_button", "button_1"), ("press_button", "button_2"), desc="clause-wise spatial words")  # fmt: skip
pos("multi_005", "multi_step", "btn_lr", "Press the button on the left, then the one on the right", ("press_button", "button_1"), ("press_button", "button_2"))  # fmt: skip
# replan cases (executable skills only): s2 fails with a retryable error, one replan allowed
two = EP(("press_button", "button_1"), ("press_button", "button_2"))
add("multi_replan_001", "multi_step", "btn_lr", "Press the left button and then the right button", two,
    P(("press_button", "button_1"), ("press_button", "button_2")), desc="s2 fails retryable -> one replan -> success",
    fake_executor={"outcomes": {"s2": "fail:GENERATION_FAILED:retryable"}},
    followups=[{"kind": "replan", "expected": EP(("press_button", "button_2")),
                "replay_response": P(("press_button", "button_2", 1.5), rationale="Retry the remaining step slower.")}],
    pe={"validate": "ok", "agent_status": "PLAN", "task_status": "SUCCEEDED", "error_code": None, "replans_used": 1,
        "execute_calls": ["press_button", "press_button", "press_button"]})  # fmt: skip
add("multi_replan_002", "multi_step", "btn_lr", "Press the left button and then the right button", two,
    P(("press_button", "button_1"), ("press_button", "button_2")), desc="object disappears between steps (button_2 relabelled button_3) -> replan",
    fake_executor={"reperceive": {"s2": "btn_lr_moved"}},
    followups=[{"kind": "replan", "expected": EP(("press_button", "button_3")),
                "replay_response": P(("press_button", "button_3"), assumptions=["button_3 is the button that was button_2"])}],
    pe={"validate": "ok", "agent_status": "PLAN", "task_status": "SUCCEEDED", "error_code": None, "replans_used": 1,
        "execute_calls": ["press_button", "press_button"], "grounded_targets": {"button_3": centroid("btn_lr_moved", "button_3")}})  # fmt: skip
add("multi_replan_003", "multi_step", "btn_lr", "Press the left button and then the right button", two,
    P(("press_button", "button_1"), ("press_button", "button_2")), desc="replan budget (1) exhausted: the replan's step fails again",
    fake_executor={"outcomes": {"s2": "fail:GENERATION_FAILED:retryable", "p1:s1": "fail:GENERATION_FAILED:retryable"}},
    followups=[{"kind": "replan", "expected": EP(("press_button", "button_2")), "replay_response": P(("press_button", "button_2", 1.5), rationale="Retry the remaining step slower.")}],
    pe={"validate": "ok", "agent_status": "PLAN", "task_status": "TASK_FAILED", "error_code": "GENERATION_FAILED", "replans_used": 1,
        "execute_calls": ["press_button", "press_button", "press_button"]})  # fmt: skip
add("multi_replan_004", "multi_step", "btn_lr", "Press the left button and then the right button", two,
    P(("press_button", "button_1"), ("press_button", "button_2")), desc="non-retryable failure (ROBOT_FELL): no replan",
    fake_executor={"outcomes": {"s2": "fail:ROBOT_FELL"}},
    pe={"validate": "ok", "agent_status": "PLAN", "task_status": "TASK_FAILED", "error_code": "ROBOT_FELL", "replans_used": 0,
        "execute_calls": ["press_button", "press_button"]})  # fmt: skip
# --- fault injection ------------------------------------------------------------------------------------------
E1 = EP(("press_button", "button_1"))
fault("fault_001", "btn_far", "Press the button", E1, P(("press_lever", "button_1")), "UNKNOWN_SKILL", status="TASK_FAILED", agent="ERROR", desc="unknown skill id")  # fmt: skip
fault("fault_002", "kick_sit", "Kick the ball", EINF("no_matching_skill"), P(("kick_ball", "ball_1")), "UNKNOWN_SKILL", status="TASK_FAILED", desc="skill exists but is disabled in p0")  # fmt: skip
fault("fault_003", "btn_far", "Press the button", E1, P(("press_button", "button_9")), "AGENT_INVALID_OUTPUT", desc="object id not in the scene graph")  # fmt: skip
fault("fault_004", "btn_far", "Press the button", E1, [P(("press_button", "button_1")), P(("press_button_stand", "button_1"))], "AGENT_INVALID_OUTPUT", desc="two tool calls (repair repeats)")  # fmt: skip
fault(
    "fault_005",
    "btn_far",
    "Press the button",
    E1,
    "I would press the button now.",
    "AGENT_INVALID_OUTPUT",
    desc="plain text",
)
fault("fault_006", "btn_far", "Press the button", E1,
      {"tool_name": "plan_sequence", "steps": [{"step_id": "s1", "skill_id": "press_button", "object_id": "button_1", "target_xyz": [1.6, 0.1, 1.2]}]},
      "AGENT_INVALID_OUTPUT", desc="numeric coordinates are never accepted from the LLM")  # fmt: skip
fault("fault_007", "btn_far", "Press the button", E1, {"tool_name": "plan_sequence", "steps": [{"step_id": "s1", "object_id": "button_1"}]}, "AGENT_INVALID_OUTPUT", desc="missing skill_id")  # fmt: skip
fault("fault_008", "btn_far", "Press the button", E1, P(("press_button", "button_1", 5.0)), "AGENT_INVALID_OUTPUT", desc="slow_down_factor 5.0 outside [1, 3]")  # fmt: skip
add("fault_009", "fault", "btn_lr", "Press the button", EASK(["button_1", "button_2"]), P(("press_button", "button_1")),
    pe={"validate": "error:AMBIGUOUS_INSTRUCTION", "agent_status": "CLARIFICATION", "task_status": "NEEDS_CLARIFICATION",
        "error_code": "AMBIGUOUS_INSTRUCTION", "execute_calls": [], "matches_expected": False}, desc="model guessed on an ambiguous instruction")  # fmt: skip
fault("fault_010", "btn_unreach", "Press the red button", EINF("out_of_workspace"), P(("press_button", "button_1")), "TARGET_UNREACHABLE", status="TASK_FAILED", desc="R4 E10b: model ignored reachable=false")  # fmt: skip
fault("fault_011", "mug_button", "Press the button", EP(("press_button", "button_1")), P(("press_button", "mug_red")), "AGENT_INVALID_OUTPUT", profile="all_skills", desc="class_incompatible: button skill on a mug")  # fmt: skip
fault(
    "fault_012",
    "btn_far",
    "Press the button",
    E1,
    {"__fault__": "timeout"},
    "TIMEOUT",
    validate="error:TIMEOUT",
    desc="provider timeout",
)
fault("fault_013", "btn_far", "Press the button", E1, {"__fault__": "unavailable"}, "SERVICE_UNAVAILABLE", validate="error:SERVICE_UNAVAILABLE", desc="provider unreachable")  # fmt: skip
add("fault_014", "fault", "btn_far", "Press the button", E1, [P(("press_button", "button_1")), P(("press_button", "button_1"))],
    repair_response=P(("press_button", "button_1")), desc="two tool calls, repaired on the single repair round",
    pe={"validate": "ok", "agent_status": "PLAN", "task_status": "SUCCEEDED", "error_code": None, "execute_calls": ["press_button"], "repaired": True})  # fmt: skip
fault("fault_015", "table_ball_basket", "Pick up the ball from the table and put it in the basket", EP(("pick_side_table", "ball_1"), ("place", "basket_1")),
      P(("place", "basket_1"), ("pick_side_table", "ball_1")), "AGENT_INVALID_OUTPUT", profile="all_skills", desc="R4 E8 twin: place before pick (precondition holding(*))")  # fmt: skip
fault("fault_016", "table_ball_basket", "Pick up the ball from the table and put it in the basket", EINF("no_matching_skill"),
      P(("pick_side_table", "ball_1"), ("place", "basket_1")), "UNKNOWN_SKILL", status="TASK_FAILED", desc="R4 E8 under p0: both skills disabled")  # fmt: skip
fault("fault_017", "kick_sit", "Sit on the chair, then kick the ball", EP(("sit", "chair_1")), P(("sit", "chair_1"), ("kick_ball", "ball_1")), "AGENT_INVALID_OUTPUT", profile="all_skills", desc="kick while seated: precondition standing")  # fmt: skip
fault("fault_018", "mug_button", "Pick up the red mug, then press the button", EP(("pick_side_table", "mug_red")),
      P(("pick_side_table", "mug_red"), ("press_button", "button_1")), "AGENT_INVALID_OUTPUT", profile="all_skills", desc="press with a full hand: precondition hand_free")  # fmt: skip
fault("fault_019", "btn_lr", "Press the left button and then the right button", two,
      {"tool_name": "plan_sequence", "steps": [{"step_id": "s1", "skill_id": "press_button", "object_id": "button_1", "depends_on": ["s2"]},
                                                {"step_id": "s2", "skill_id": "press_button", "object_id": "button_2", "depends_on": []}]},
      "AGENT_INVALID_OUTPUT", desc="depends_on references a later step")  # fmt: skip
fault(
    "fault_020",
    "btn_far",
    "Press the button",
    E1,
    P(*[("press_button", "button_1")] * 7),
    "AGENT_INVALID_OUTPUT",
    desc="7 steps > max_steps 6",
)
fault("fault_021", "person_ball", "Kick the ball", EP(("kick_ball", "ball_1")), P(("kick_ball", "person_1")), "INVALID_REQUEST", profile="all_skills", status="TASK_FAILED", desc="unsafe: class person is blocked")  # fmt: skip
fault("fault_022", "btn_far", "Press the button", E1, {"tool_name": "execute_skill", "skill_id": "press_button", "object_id": "button_1"}, "AGENT_INVALID_OUTPUT", desc="unknown tool name")  # fmt: skip
fault("fault_023", "btn_lr", "Press the button", EASK(["button_1", "button_2"]), ASK(["button_1", "button_7"]), "AGENT_INVALID_OUTPUT", desc="clarification names an object not in the scene")  # fmt: skip
fault("fault_024", "btn_hidden", "Press the button", E1, P(("press_button", "button_1")), "AGENT_INVALID_OUTPUT", matches=True, desc="object not visible (visible_fraction 0): replay equals expected, the SCENE is the fault")  # fmt: skip
fault("fault_025", "btn_lr", "Press the left button then the right button then the left button", EP(("press_button", "button_1"), ("press_button", "button_2"), ("press_button", "button_1")),
      {"tool_name": "plan_sequence", "steps": [{"step_id": f"s{i + 1}", "skill_id": "press_button", "object_id": "button_1", "depends_on": d}
                                               for i, d in enumerate([[], ["s1"], ["s1"]])]}, "AGENT_INVALID_OUTPUT", desc="P0 dependency must be [] or the previous step")  # fmt: skip
fault("fault_026", "btn_far", "Press the button", E1, {"tool_name": "select_skill", "skill_id": "press_button"}, "AGENT_INVALID_OUTPUT", desc="select_skill without object_id")  # fmt: skip
fault("fault_027", "btn_far", "Press the button", E1, '{"tool_name": "plan_sequence", "steps": []}', "AGENT_INVALID_OUTPUT", desc="JSON pasted as text, not a tool call")  # fmt: skip
fault("fault_028", "btn_far", "Press the button", EINF("no_matching_skill"), INF("cannot_do_it", "no"), "AGENT_INVALID_OUTPUT", desc="report_infeasible with a reason_code outside the closed set")  # fmt: skip
# --- ambiguity policy: pick_nearest ---------------------------------------------------------------------------
PN = {"ambiguity_policy": "pick_nearest"}
add("policy_001", "policy", "btn_depths", "Press the button", EP(("press_button_stand", "button_1")),
    P(("press_button_stand", "button_1"), assumptions=["Two buttons match; chose the nearest (button_1)"]), **PN,
    pe={"validate": "ok", "agent_status": "PLAN", "task_status": "SUCCEEDED", "error_code": None, "execute_calls": ["press_button_stand"], "assumptions_min": 1},
    desc="ambiguous instruction, policy pick_nearest: plan + recorded assumption")  # fmt: skip
add("policy_002", "policy", "table_mugs", "Pick up the mug", EP(("pick_side_table", "mug_blue")),
    P(("pick_side_table", "mug_blue"), assumptions=["Three mugs match; chose the nearest (mug_blue)"]), profile="all_skills", **PN,
    pe={"validate": "ok", "agent_status": "PLAN", "task_status": "SUCCEEDED", "error_code": None, "execute_calls": ["pick_side_table"], "assumptions_min": 1},
    desc="pick_nearest with the model following the policy")  # fmt: skip
add("fault_029", "fault", "table_mugs", "Pick up the mug", EP(("pick_side_table", "mug_blue")),
    P(("pick_side_table", "mug_green")), profile="all_skills", **PN,
    pe={"validate": "ok", "agent_status": "PLAN", "task_status": "SUCCEEDED", "error_code": None, "execute_calls": ["pick_side_table"],
        "assumptions_min": 1, "grounded_targets": {"mug_blue": centroid("table_mugs", "mug_blue")}},
    desc="model chose a non-nearest mug on an ambiguous instruction: the driver overrides to the nearest and records why")  # fmt: skip
pos("policy_003", "policy", "btn_lr", "Press the left button", ("press_button", "button_1"), **PN, desc="spatial word separates: no assumption needed under either policy")  # fmt: skip


# --- play_motion (ticket 155): object-less steps, the clip is named in `motion` ----------------------------------------
# Clip choice rules (also in the tool schema): unmirrored clip unless the user names the other side; the only shipped
# lunges are mirrored (`_M`), so "lunge" maps to forward_lunge_R_001__A359_M; "tired" selects the tired variants.
DANCE, MAC, SQUAT = "dance_in_da_party_001__A464", "macarena_001__A545", "squat_001__A359"
LUNGE, KICK, KICK_M = (
    "forward_lunge_R_001__A359_M",
    "neutral_kick_R_001__A543",
    "neutral_kick_R_001__A543_M",
)
JUMP, WALK360 = "tired_one_leg_jumping_R_001__A359", "walking_quip_360_R_002__A428"


def PM(*clips, assumptions=(), rationale=""):
    steps = [{"step_id": f"s{i + 1}", "skill_id": "play_motion", "object_id": None, "motion": c, "slow_down_factor": 1.0,
              "depends_on": [f"s{i}"] if i else [], "rationale": ""} for i, c in enumerate(clips)]  # fmt: skip
    return {
        "tool_name": "plan_sequence",
        "steps": steps,
        "assumptions": list(assumptions),
        "rationale": rationale,
    }


def EPM(*clips):
    return {
        "tool": "plan_sequence",
        "steps": [{"skill_id": "play_motion", "object_id": None, "motion": c} for c in clips],
    }


def play(cid, cat, scene, instr, *clips, assumptions=(), desc=""):
    pe = {"validate": "ok", "agent_status": "PLAN", "task_status": "SUCCEEDED", "error_code": None,
          "execute_calls": ["play_motion"] * len(clips), "grounded_targets": {},
          "grounded_motions": {f"s{i + 1}": c for i, c in enumerate(clips)}}  # fmt: skip
    if assumptions:
        pe["assumptions_min"] = len(assumptions)
    add(cid, cat, scene, instr, EPM(*clips), PM(*clips, assumptions=assumptions), pe=pe, desc=desc)


play("play_001", "direct", "btn_far", "Dance", DANCE, desc="155: generic dance -> the party dance")
play("play_002", "direct", "empty", "Do a squat", SQUAT, desc="155: no scene object needed")
play("play_003", "direct", "btn_far", "Do a lunge", LUNGE, assumptions=["Only the mirrored forward lunge clip ships; used it"],
     desc="155: the only plain forward lunge clip is the _M one (no unmirrored forward_lunge_R ships)")  # fmt: skip
play("play_004", "paraphrase", "btn_far", "Show me the macarena", MAC)
play("play_005", "direct", "btn_far", "Do a kick", KICK, assumptions=["Side not given; used the unmirrored (right-leg) clip"],
     desc="155: both the clip and its mirror exist; no side named -> unmirrored default, recorded as an assumption")  # fmt: skip
play(
    "play_006",
    "direct",
    "btn_far",
    "Kick with your left leg",
    KICK_M,
    desc="155: the user names the other side -> mirrored clip",
)
play("play_007", "direct", "btn_far", "Do a jump", JUMP)
play("play_008", "direct", "btn_far", "Walk in a circle", WALK360)
play(
    "play_009",
    "multi_step",
    "btn_far",
    "Dance and then do a squat",
    DANCE,
    SQUAT,
    desc="155: two object-less steps in sequence",
)
add(
    "play_010",
    "multi_step",
    "btn_far",
    "Press the button and then dance",
    {"tool": "plan_sequence", "steps": [{"skill_id": "press_button", "object_id": "button_1"},
                                        {"skill_id": "play_motion", "object_id": None, "motion": DANCE}]},  # fmt: skip
    {"tool_name": "plan_sequence", "assumptions": [], "rationale": "",
     "steps": [{"step_id": "s1", "skill_id": "press_button", "object_id": "button_1", "slow_down_factor": 1.0,
                "depends_on": [], "rationale": ""},
               {"step_id": "s2", "skill_id": "play_motion", "object_id": None, "motion": DANCE, "slow_down_factor": 1.0,
                "depends_on": ["s1"], "rationale": ""}]},  # fmt: skip
    pe={"validate": "ok", "agent_status": "PLAN", "task_status": "SUCCEEDED", "error_code": None,
        "execute_calls": ["press_button", "play_motion"], "grounded_targets": {"button_1": centroid("btn_far", "button_1")},
        "grounded_motions": {"s2": DANCE}},  # fmt: skip
    desc="e2e demo: an object skill then a named clip in one plan",
)
ask("amb_009", "btn_far", "Do some exercise", [], reason="underspecified_skill",
    desc="155: several motions fit (squat, lunge, jump, kick) and nothing separates them: ask, never guess")  # fmt: skip
inf("play_infeas_001", "infeasible", "btn_far", "Do the moonwalk", "no_matching_skill", nearest="play_motion",
    desc="155: no such clip")  # fmt: skip
fault("fault_030", "btn_far", "Do the moonwalk", EINF("no_matching_skill"), PM("moonwalk"), "AGENT_INVALID_OUTPUT",
      desc="155: play_motion with a clip that is not in the catalogue")  # fmt: skip
fault("fault_031", "btn_far", "Press the button", E1,
      {"tool_name": "plan_sequence", "steps": [{"step_id": "s1", "skill_id": "press_button", "object_id": "button_1", "motion": SQUAT}]},
      "AGENT_INVALID_OUTPUT", desc="155: motion on a skill that does not take one is rejected, not ignored")  # fmt: skip
fault("fault_032", "btn_far", "Dance", EPM(DANCE),
      {"tool_name": "plan_sequence", "steps": [{"step_id": "s1", "skill_id": "play_motion", "object_id": "button_1", "motion": DANCE}]},
      "AGENT_INVALID_OUTPUT", desc="155: play_motion takes no object_id")  # fmt: skip
fault("fault_033", "btn_far", "Dance", EPM(DANCE), P(("play_motion", None)), "AGENT_INVALID_OUTPUT",
      desc="155: play_motion without a clip name")  # fmt: skip


# --- write ----------------------------------------------------------------------------------------------------
def main() -> None:
    for sub in ("scenes", "cases"):
        d = ROOT / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    for sid, objs in SCENES.items():
        (ROOT / "scenes" / f"{sid}.scene_graph.json").write_text(json.dumps({"schema_version": "1", "stamp_s": 0.0, "frame": "robot_base", "objects": objs, "robot": {"pelvis_height": 0.79, "heading_rad": 0.0}}, indent=1) + "\n")  # fmt: skip
    ids = [c["case_id"] for c in CASES]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    for c in CASES:
        c.setdefault("repair_response", None)
        if c["repair_response"] is None:
            del c["repair_response"]
        (ROOT / "cases" / f"{c['case_id']}.json").write_text(json.dumps(c, indent=1) + "\n")
    idx = ROOT.parent / "agent_golden.jsonl"
    with open(idx, "w") as f:
        for c in CASES:
            f.write(json.dumps({"case_id": c["case_id"], "category": c["category"], "scene_id": c["scene_id"],
                                "registry_profile": c["registry_profile"], "instruction": c["instruction"]}) + "\n")  # fmt: skip
    cats: dict[str, int] = {}
    for c in CASES:
        cats[c["category"]] = cats.get(c["category"], 0) + 1
    print(len(CASES), "cases", len(SCENES), "scenes", cats)


if __name__ == "__main__":
    main()
