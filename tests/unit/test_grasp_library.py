"""Tests for the scripted grasp library (``configs/real/hand_grasps.yaml``, ``real.grasp_library``), its selection
rules, its export for the robot, and the planner-side hand step (``real.hand_skill_plan``). No hardware, no sockets.

Run (CPU):
    python -m pytest tests/unit/test_grasp_library.py -q
"""

from __future__ import annotations

import copy
import importlib.util
import itertools
import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from agentic_humanoids.real import grasp_library as gl
from agentic_humanoids.real import hand_skill_plan as hp

ROOT = Path(__file__).resolve().parents[2]
RAW = yaml.safe_load((ROOT / "configs/real/hand_grasps.yaml").read_text())


def _robot_script():
    spec = importlib.util.spec_from_file_location("hand_skill", ROOT / "scripts/real/robot/hand_skill.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hs = _robot_script()


# ---------------------------------------------------------------- library
def test_library_has_the_grasp_types_and_only_power_is_marked_tried():
    lib = gl.load_grasp_library()
    assert set(lib.grasps) == {"power", "hook", "pinch", "tripod", "clamp"}
    assert {n for n, g in lib.grasps.items() if g.status == "tried"} == {"power"}
    assert {n for n, g in lib.grasps.items() if g.hands == "both"} == {"clamp"}
    assert lib.grasps["clamp"].stages == [] and lib.grasps["clamp"].hold_wait_s > 0
    assert lib.release.pose == dict.fromkeys(gl.JOINTS, 1000)
    # the staging measured on the real hands: four fingers, then thumb rotation, then thumb bend
    assert [sorted(s.goals) for s in lib.grasps["power"].stages] == [["index", "middle", "pinky", "ring"], ["thumb_rot"], ["thumb_bend"]]


def _broken(edit) -> dict:
    raw = copy.deepcopy(RAW)
    edit(raw)
    return raw


@pytest.mark.parametrize(
    ("edit", "says"),
    [
        (lambda r: r["grasps"]["pinch"]["stages"][0]["goals"].update(thumb_rot=500), "stages may only close"),
        (lambda r: r["grasps"]["pinch"]["held_when"].append({"joints": ["pinky"], "at_least": 1}), "no stage closes"),
        (lambda r: r["grasps"]["pinch"]["preshape"].pop("ring"), "all six joints"),
        (lambda r: r["grasps"]["pinch"]["preshape"].update(index=1001), "less than or equal to 1000"),
        (lambda r: r["grasps"]["pinch"]["stages"][0]["goals"].update(elbow=0), "elbow"),
        (lambda r: r["grasps"]["pinch"].update(width_m=[0.03, 0.01]), "width_m"),
        (lambda r: r["grasps"]["pinch"]["held_when"][0].update(at_least=2), "at_least"),
        (lambda r: r["grasps"]["pinch"].update(hold_wait_s=5.0), "not both"),
        (lambda r: r["grasps"]["clamp"].update(hold_wait_s=0.0), "not both"),
        (lambda r: r["grasps"].update(open=r["grasps"]["hook"]), "release pose"),
        (lambda r: r["selection"]["candidates"]["block"].append("suction"), "unknown grasp types"),
        (lambda r: r["defaults"].update(idle_force_max=150), "idle_force_max"),
        (lambda r: r["grasps"]["pinch"].update(contact_force=80), "contact_force"),
        (lambda r: r["grasps"]["pinch"].update(squeeze=1), "squeeze"),
    ],
)
def test_invalid_libraries_are_rejected(edit, says, tmp_path):
    raw = _broken(edit)
    with pytest.raises(ValidationError, match=says):
        gl.GraspLibrary.model_validate(raw)
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="bad.yaml"):
        gl.load_grasp_library(bad)


# ---------------------------------------------------------------- selection
@pytest.mark.parametrize(
    ("class_name", "extents", "both", "want"),
    [
        ("cube", [0.02, 0.02, 0.02], True, "pinch"),
        ("cube", [0.03, 0.03, 0.03], True, "pinch"),        # ranges overlap: the first candidate wins
        ("cube", [0.04, 0.04, 0.04], True, "tripod"),
        ("cube", [0.06, 0.06, 0.06], True, "tripod"),
        ("cube", [0.07, 0.07, 0.07], False, "power"),
        ("box", [0.10, 0.10, 0.10], True, "clamp"),         # the box class of configs/real/g1_real.yaml
        ("box", [0.10, 0.10, 0.10], False, None),
        ("handle", [0.03, 0.03, 0.12], False, "power"),
        ("handle", [0.03, 0.03, 0.03], False, "power"),     # a listed class keeps its shape whatever the extents
        ("bottle", [0.07, 0.07, 0.22], False, "power"),     # unlisted class, long: a bar from its extents
        ("pole", [0.10, 0.10, 1.00], False, "hook"),        # too thick to wrap
        ("strap", [0.30, 0.03, 0.005], False, "hook"),
        ("strap", [0.30, 0.01, 0.005], False, None),
        ("tray", [0.40, 0.30, 0.03], True, "clamp"),
        ("tray", [0.40, 0.30, 0.03], False, None),
        ("book", [0.25, 0.18, 0.03], True, "clamp"),
        ("panel", [0.90, 0.60, 0.02], True, None),          # wider than the clamp range
        ("thing", [0.001, 0.001, 0.001], True, None),
    ],
)
def test_selection_rules(class_name, extents, both, want):
    for perm in itertools.permutations(extents):            # the order of the extents never matters
        c = gl.select_grasp(class_name, list(perm), both_hands=both)
        assert c.grasp_type == want, c.rule
        assert c.ok == (want is not None) and (c.error is None) == c.ok
    assert gl.select_grasp(class_name, list(perm), both_hands=both) == c   # deterministic
    if want:
        lo, hi = gl.load_grasp_library().grasps[want].width_m
        assert lo <= c.width_m <= hi and c.considered[-1]["grasp"] == want and want in c.rule
    else:
        assert c.error.code.value == "NO_FEASIBLE_CANDIDATE" and c.error.retryable is False
        assert c.error.detail["reason"] in ("NEEDS_BOTH_HANDS", "NO_GRASP_FITS") and c.error.detail["considered"] == c.considered


def test_selection_reasons_and_bad_input():
    assert gl.select_grasp("tray", [0.40, 0.30, 0.03], both_hands=False).error.detail["reason"] == "NEEDS_BOTH_HANDS"
    assert gl.select_grasp("panel", [0.90, 0.60, 0.02]).error.detail["reason"] == "NO_GRASP_FITS"
    for bad in ([0.05, 0.05], [0.05, -0.05, 0.05], [0.05, float("nan"), 0.05], ["a", 1, 1], None):
        c = gl.select_grasp("cube", bad)
        assert not c.ok and c.error.code.value == "INVALID_REQUEST" and c.error.detail["reason"] == "BAD_EXTENTS"
    json.dumps(gl.select_grasp("cube", [0.05] * 3).model_dump(mode="json"))   # serialisable


def test_every_grasp_type_can_be_selected():
    objects = [("cube", [0.02] * 3), ("cube", [0.05] * 3), ("handle", [0.03, 0.03, 0.12]), ("strap", [0.3, 0.03, 0.005]),
               ("tray", [0.4, 0.3, 0.03])]
    assert {gl.select_grasp(c, e).grasp_type for c, e in objects} == set(gl.load_grasp_library().grasps)


# ---------------------------------------------------------------- export for the robot
def test_export_round_trip_into_the_robot_script(tmp_path, capsys):
    lib = gl.load_grasp_library()
    out = gl.write_robot_json(tmp_path / "sub" / "hand_grasps.json")
    assert json.loads(out.read_text()) == lib.robot_json() and not list(out.parent.glob("*.tmp"))
    robot = hs.load_library(str(out))                        # the standard-library check on the robot accepts it
    assert robot["format"] == gl.ROBOT_FORMAT == hs.FORMAT and tuple(robot["joints"]) == gl.JOINTS == hs.ih.FINGERS
    assert set(robot) == {"format", "joints", "defaults", "release", "grasps"}   # no planner-side blocks on the robot
    for name, g in lib.grasps.items():
        r = robot["grasps"][name]
        assert r["preshape"] == g.preshape and r["hands"] == g.hands and r["status"] == g.status
        assert [(s["name"], s["goals"]) for s in r["stages"]] == [(s.name, s.goals) for s in g.stages]
        for flags in itertools.product([False, True], repeat=6):   # both sides give the same held verdict
            assert hs.held(r, list(flags)) == g.held(dict(zip(gl.JOINTS, flags)))
    p = hs.Params(robot, robot["grasps"]["pinch"])
    assert (p.speed, p.force, p.contact_force, p.tol) == (lib.defaults.speed, lib.defaults.force_limit,
                                                          lib.defaults.contact_force, lib.defaults.tol)
    assert gl.main(["export", "--out", str(tmp_path / "cli.json")]) == 0
    assert json.loads((tmp_path / "cli.json").read_text()) == lib.robot_json() and "5 grasp types" in capsys.readouterr().out


def test_robot_script_rejects_a_library_it_cannot_run(tmp_path):
    good = gl.load_grasp_library().robot_json()
    edits = [lambda d: d.update(format="hand_grasps/0"), lambda d: d["grasps"]["pinch"]["stages"][0]["goals"].update(index=1000, thumb_rot=10),
             lambda d: d["grasps"]["pinch"]["preshape"].pop("ring"), lambda d: d["defaults"].pop("contact_force"),
             lambda d: d["grasps"]["pinch"]["held_when"].clear(), lambda d: d.update(joints=list(reversed(d["joints"]))),
             lambda d: d["defaults"].update(idle_force_max=500), lambda d: d["grasps"]["pinch"].pop("stages")]
    for edit in edits:
        bad = copy.deepcopy(good)
        edit(bad)
        with pytest.raises(hs.SkillError) as e:
            hs.check_library(bad)
        assert e.value.code == "LIBRARY_INVALID"
    (tmp_path / "broken.json").write_text("{not json")
    with pytest.raises(hs.SkillError, match="export"):
        hs.load_library(str(tmp_path / "broken.json"))


# ---------------------------------------------------------------- planner side: the skills the agent can call
def test_the_two_hand_skills_are_described_for_keyword_and_llm_providers():
    from agentic_humanoids.agent.predicates import parse_predicate

    close, open_ = hp.hand_skills()
    assert (close["skill_id"], open_["skill_id"]) == ("close_hand", "open_hand")
    assert close["aliases"] == ["close", "grip", "grasp", "squeeze", "hold", "clamp"]
    assert open_["aliases"] == ["open", "release", "let go", "drop"]
    lib = gl.load_grasp_library()
    for d in (close, open_):
        assert "\n" not in d["description"] and "hands are mounted" in d["when_to_choose"]
        assert "asks for the hand action itself" in d["when_to_choose"] and "follows a motion step" in d["when_to_choose"]
        par = d["parameters"]
        assert par["type"] == "object" and par["required"] == [] and par["properties"]["hand"]["enum"] == ["left", "right", "both"]
        assert "preceding motion step" in par["properties"]["hand"]["description"]
        for text in [*d["requires"], *d["effects"]]:
            parse_predicate(text)                            # only the agent's closed predicate vocabulary
    assert close["parameters"]["properties"]["grasp"]["enum"] == list(lib.grasps) and "grasp" not in open_["parameters"]["properties"]
    assert "else power" in close["parameters"]["properties"]["grasp"]["description"]
    json.dumps(hp.hand_skills())
    assert (hp.hand_action_of("close_hand"), hp.hand_action_of("open_hand"), hp.hand_action_of("walk_to")) == ("grasp", "release", None)
    lines = hp.prompt_text().splitlines()
    assert len(lines) == 2 and lines[0].startswith("close_hand(hand, grasp): Close the hand") and lines[1].startswith("open_hand(hand): ")


def test_hand_skills_fit_the_agent_registry_and_the_keyword_provider():
    from agentic_humanoids.agent.llm.mock import MockProvider
    from agentic_humanoids.agent.predicates import SymbolicState, apply_effects
    from agentic_humanoids.agent.semantics import AgentRegistry, load_agent_registry

    # the hook real.runtime.agent_registry needs: add agent_skills() to the registry's skills
    base = load_agent_registry("p0")
    reg = AgentRegistry({**base.skills, **{s.skill_id: s for s in hp.agent_skills()}}, "p0", base.source, base.version)
    assert reg.is_enabled("close_hand") and reg.is_enabled("open_hand") and reg.get("close_hand").executable
    close, open_ = hp.agent_skills()
    held = apply_effects(SymbolicState(), list(close.effects), obj="cube_1")
    assert held.holding == "cube_1" and apply_effects(held, list(open_.effects)).holding is None
    assert apply_effects(SymbolicState(), list(open_.effects)).holding is None      # opening an empty hand is fine
    mock = MockProvider.from_registry(AgentRegistry({s.skill_id: s for s in hp.agent_skills()}))
    scene = json.dumps({"objects": [{"object_id": "cube_1", "class": "cube", "centroid": [0.3, -0.1, 0.9]}]})
    for words, skill in (("grip the cube", "close_hand"), ("close your hand on the cube", "close_hand"),
                         ("squeeze the cube", "close_hand"), ("let go of the cube", "open_hand"),
                         ("open the hand over the cube", "open_hand"), ("drop the cube", "open_hand")):
        msg = [{"role": "user", "content": f"<instruction>\n{words}\n</instruction>\n<scene_graph>\n{scene}\n</scene_graph>"}]
        call = mock.complete(msg, []).tool_calls[0]
        assert call.name == "plan_sequence" and call.arguments["steps"][0]["skill_id"] == skill, words


# ---------------------------------------------------------------- planner side: the hand step
def test_hand_step_now_carries_the_robot_command():
    s = hp.build_hand_step("close_hand", object_id="cube_1", object_class="cube", extents_m=[0.025] * 3)
    assert (s.status, s.action, s.when, s.hand, s.hands, s.grasp_type) == ("READY", "grasp", "now", "right", ["right"], "pinch")
    assert s.argv == ["python3", "ah_tools/hand_skill.py", "grasp", "--type", "pinch", "--hand", "right", "--grasps",
                      "ah_tools/hand_grasps.json", "--config", "ah_tools/gripper.json", "--result", "ah_tools/hand_result.json"]
    assert s.command == " ".join(s.argv) and "--yes" not in s.argv and s.executed_on_robot is False
    assert s.tried_on_real_hand is False and "pinch is the first" in s.why
    assert s.operator_first[0].startswith("Hold the cube between") and len(s.operator_first) == 2
    assert s.schedule_actions == [{"hand": "right", "action": "grasp", "grasp": "pinch"}]
    assert hp.HandStep.model_validate(json.loads(s.model_dump_json())) == s
    o = hp.build_hand_step("open_hand", hand="both", result_file="runs/x/hand.json")
    assert (o.action, o.hands, o.grasp_type, o.tried_on_real_hand) == ("release", ["left", "right"], None, True)
    assert o.argv[2:5] == ["release", "--hand", "both"] and o.argv[-1] == o.result_file == "runs/x/hand.json"


def test_hand_step_defaults_for_hand_and_grasp():
    build = hp.build_hand_step
    # hand: named, else the preceding motion's arm, else right
    assert [build("close_hand", **kw).hand for kw in ({}, {"motion_arm": "left"}, {"motion_arm": "left", "hand": "right"},
                                                      {"hand": "both"}, {"mounted": ["left"]})] == ["right", "left", "right", "both", "left"]
    assert [build("open_hand", **kw).hand for kw in ({}, {"motion_arm": "left"}, {"hand": "both"})] == ["right", "left", "both"]
    # grasp: named, else chosen from the grounded object, else power
    assert build("close_hand").grasp_type == "power" and build("close_hand").tried_on_real_hand is True
    assert build("close_hand", object_class="cube").grasp_type == "power"            # no extents: nothing to choose from
    assert build("close_hand", object_class="cube", extents_m=[0.05] * 3).grasp_type == "tripod"
    assert build("close_hand", grasp="hook", object_class="cube", extents_m=[0.05] * 3).grasp_type == "hook"
    assert build("open_hand", grasp="hook").grasp_type is None
    # a two-hand grasp uses both hands; with one arm in play only one-hand grasps are chosen
    tray = {"object_class": "tray", "extents_m": [0.40, 0.30, 0.03]}
    assert (build("close_hand", **tray).hand, build("close_hand", grasp="clamp").hands) == ("both", ["left", "right"])
    assert build("close_hand", **tray).argv[2:7] == ["grasp", "--type", "clamp", "--hand", "both"]
    assert build("close_hand", grasp="power", hand="both").argv[2:7] == ["grasp", "--type", "power", "--hand", "both"]
    for step, reason in [(build("close_hand", motion_arm="right", **tray), "NEEDS_BOTH_HANDS"),
                         (build("close_hand", hand="left", **tray), "NEEDS_BOTH_HANDS"),
                         (build("close_hand", mounted=["right"], **tray), "NEEDS_BOTH_HANDS"),
                         (build("close_hand", grasp="clamp", hand="right"), "NEEDS_BOTH_HANDS"),
                         (build("close_hand", grasp="clamp", mounted=["left"]), "NEEDS_BOTH_HANDS"),
                         (build("close_hand", object_class="panel", extents_m=[0.9, 0.6, 0.02]), "NO_GRASP_FITS"),
                         (build("close_hand", object_class="cube", extents_m=[0.05, 0.05]), "BAD_EXTENTS"),
                         (build("close_hand", grasp="suction"), "UNKNOWN_GRASP"),
                         (build("close_hand", hand="middle"), "BAD_HAND"), (build("close_hand", motion_arm="both"), "BAD_HAND"),
                         (build("close_hand", hand="left", mounted=["right"]), "HAND_NOT_MOUNTED"),
                         (build("open_hand", hand="both", mounted=["right"]), "HAND_NOT_MOUNTED"),
                         (build("close_hand", motion_arm="left", mounted=["right"]), "HAND_NOT_MOUNTED"),
                         (build("close_hand", mounted=[]), "NO_HAND_MOUNTED"),
                         (build("close_hand", when="later"), "BAD_WHEN"), (build("scripted_grasp"), "NOT_A_HAND_SKILL")]:
        assert step.status == "ERROR" and step.error.detail["reason"] == reason, step
        assert step.argv is None and step.command is None and step.schedule_actions == [] and step.hands == []
        assert step.why == step.error.message
        json.dumps(step.model_dump(mode="json"))


# ---------------------------------------------------------------- planner side: at_contact and the hand schedule
SCHEDULE = {"version": 1, "motion": "pick_cube", "fps": 50, "frames": 400, "duration_s": 8.0, "arm": "right",
            "before": [], "actions": []}


def test_hand_step_at_contact_has_no_command_and_merges_into_the_schedule():
    step = hp.build_hand_step("close_hand", when="at_contact", motion_arm=SCHEDULE["arm"], object_class="cube", extents_m=[0.05] * 3)
    assert (step.status, step.when, step.hand, step.grasp_type) == ("READY", "at_contact", "right", "tripod")
    assert step.argv is None and step.command is None and step.result_file is None
    before = copy.deepcopy(SCHEDULE)
    out = hp.add_to_schedule(SCHEDULE, step, t_s=3.2)
    assert SCHEDULE == before                                # the input schedule is not changed
    assert out["actions"] == [{"t_s": 3.2, "frame": 160, "hand": "right", "action": "grasp", "grasp": "tripod"}]
    assert out["before"] == [{"hand": "right", "action": "open"}]
    assert {k: out[k] for k in out if k not in ("actions", "before")} == {k: before[k] for k in before if k not in ("actions", "before")}
    assert hp.add_to_schedule(SCHEDULE, step, frame=160) == out == hp.add_to_schedule(SCHEDULE, step, t_s=3.2, frame=160)
    assert hp.add_to_schedule(out, step, frame=160) == out   # adding the same step again changes nothing
    # a release later in the same motion, then a re-timed grasp: sorted by time, one grasp per hand and frame
    release = hp.build_hand_step("open_hand", when="at_contact", motion_arm="right")
    out = hp.add_to_schedule(out, release, t_s=6.5)
    assert [(a["t_s"], a["frame"], a["action"]) for a in out["actions"]] == [(3.2, 160, "grasp"), (6.5, 325, "release")]
    assert "grasp" not in out["actions"][1] and out["before"] == [{"hand": "right", "action": "open"}]
    pinch = hp.build_hand_step("close_hand", grasp="pinch", when="at_contact", motion_arm="right")
    assert [a.get("grasp") for a in hp.add_to_schedule(out, pinch, frame=160)["actions"]] == ["pinch", None]
    assert all(a["action"] in hp.SCHEDULE_ACTIONS for a in out["actions"] + out["before"])
    json.dumps(out)


def test_schedule_keeps_an_existing_before_entry_and_handles_both_hands():
    sched = dict(SCHEDULE, before=[{"hand": "right", "action": "grasp"}])
    both = hp.build_hand_step("close_hand", grasp="clamp", when="at_contact")
    out = hp.add_to_schedule(sched, both, t_s=2.0)
    assert [(a["hand"], a["action"], a["grasp"], a["frame"]) for a in out["actions"]] == [("left", "grasp", "clamp", 100), ("right", "grasp", "clamp", 100)]
    assert out["before"] == [{"hand": "right", "action": "grasp"}, {"hand": "left", "action": "open"}]
    assert hp.add_to_schedule(sched, both, t_s=2.0, open_before=False)["before"] == sched["before"]


def test_schedule_merge_refuses_what_it_cannot_place():
    from agentic_humanoids.common.errors import AHError

    at = hp.build_hand_step("close_hand", when="at_contact")
    now = hp.build_hand_step("close_hand")
    failed = hp.build_hand_step("close_hand", grasp="suction", when="at_contact")
    for args, reason in [((SCHEDULE, now, {"t_s": 1.0}), "STEP_NOT_AT_CONTACT"), ((SCHEDULE, failed, {"t_s": 1.0}), "STEP_NOT_READY"),
                         ((SCHEDULE, at, {}), "NO_CONTACT_TIME"), ((SCHEDULE, at, {"t_s": 1.0, "frame": 80}), "CONTACT_MISMATCH"),
                         ((SCHEDULE, at, {"t_s": 8.5}), "CONTACT_OUT_OF_RANGE"), ((SCHEDULE, at, {"frame": 400}), "CONTACT_OUT_OF_RANGE"),
                         ((SCHEDULE, at, {"t_s": -0.1}), "CONTACT_OUT_OF_RANGE"),
                         ((dict(SCHEDULE, version=2), at, {"t_s": 1.0}), "BAD_SCHEDULE"),
                         (({"version": 1, "actions": []}, at, {"t_s": 1.0}), "BAD_SCHEDULE"),
                         ((dict(SCHEDULE, actions={}), at, {"t_s": 1.0}), "BAD_SCHEDULE")]:
        with pytest.raises(AHError) as e:
            hp.add_to_schedule(args[0], args[1], **args[2])
        assert e.value.info.code.value == "INVALID_REQUEST" and e.value.info.detail["reason"] == reason
    assert hp.add_to_schedule(SCHEDULE, at, frame=399)["actions"][0]["t_s"] == 7.98      # the last frame is allowed


def test_merged_schedule_is_read_by_todays_timed_consumer(tmp_path):
    # scripts/real/robot/inspire_hand.py track --track FILE reads {"actions": [{"t_s", "hand", "action"}]}
    out = hp.add_to_schedule(SCHEDULE, hp.build_hand_step("close_hand", grasp="pinch", when="at_contact", motion_arm="right"), t_s=3.2)
    out = hp.add_to_schedule(out, hp.build_hand_step("open_hand", when="at_contact", motion_arm="right"), t_s=6.5)
    path = tmp_path / "hand_schedule.json"
    path.write_text(json.dumps(out))
    args = type("A", (), {"track": str(path), "at": None})()
    assert hs.ih.parse_track(args, {"left", "right"}) == [(3.2, "right", "grasp"), (6.5, "right", "release")]
