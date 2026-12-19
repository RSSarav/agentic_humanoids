"""Task-loop interfaces: config, catalogue, plan-graph static check (R1), verifier rule (R11), retry guard (R12),
HERO window (R4), standoff, explore bounds, gate log (R13), fakes satisfy the Protocols, stubs fail loudly."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import yaml

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.taskloop import fakes, stubs
from agentic_humanoids.taskloop.config import TaskloopConfig, load_taskloop_config
from agentic_humanoids.taskloop.interfaces import (GATES, TOOLS, DCMotionSpec, Executor, ExploreMove, FailureExplanation, GateLog,
                                                   HandActuator, Monitor, MonitorBreach, MotionGenerator, Perceiver,
                                                   RetryGuard, StateReader, StepFeedback, TargetObs, TaskGraph, UserAsker,
                                                   Vote, claude_tools, decide, hero_decision, stance_check, standoff_m,
                                                   static_check, summarize_history, validate_tool_call, verify_palm)  # fmt: skip

CFG = TaskloopConfig()


# ------------------------------------------------------------------------------------------------ config
def test_config_file_matches_model_defaults_and_task_numbers() -> None:
    raw = yaml.safe_load((repo_root() / "configs/taskloop.yaml").read_text())
    c = load_taskloop_config()
    assert TaskloopConfig.model_validate(raw) == c
    assert c == TaskloopConfig()  # the model's defaults are the file
    assert (c.tolerances.position_m, c.retries.max_tries_per_gate, c.hero.ik_max_m) == (0.02, 3, 0.10)
    assert (c.hero.pass_m, c.hero.shift_gain, c.hero.abort_m, c.retries.identical_failures_escalate) == (0.02, 1.6, 0.15, 3)
    assert c.generation.host == "local"


def test_config_rejects_bad_hero_order_and_unknown_keys() -> None:
    with pytest.raises(ValueError):
        TaskloopConfig.model_validate({"hero": {"pass_m": 0.2}})
    with pytest.raises(ValueError):
        TaskloopConfig.model_validate({"tolerances": {"position_m": 0.02, "typo": 1}})


def test_ssh_generation_host_comes_from_hosts_env_keys() -> None:
    g = CFG.generation.model_copy(update={"host": "ssh"})
    with pytest.raises(ValueError, match="AH_TASKLOOP_GEN_HOST"):
        g.resolve_ssh({})
    assert g.resolve_ssh({"AH_TASKLOOP_GEN_HOST": "u@h", "AH_TASKLOOP_GEN_REPO": "r", "AH_TASKLOOP_GEN_PY": "p"}) == ("u@h", "r", "p")


# ------------------------------------------------------------------------------------------------ catalogue (R10)
def test_catalogue_is_fixed_and_motion_tools_move_the_robot() -> None:
    names = [t["name"] for t in claude_tools()]
    assert names == ["plan_graph", "locate", "explore", "grasp_plan", "ground_reach", "rise", "dc_motion", "ik_correct", "hand",
                     "walk", "lidar", "reflect", "done"]  # fmt: skip
    assert "ask_user" not in names and "report_infeasible" not in TOOLS       # nobody to ask; no tool ends a task on a failure
    assert [t["name"] for t in claude_tools(ask_user=True)].count("ask_user") == 1   # the opt-in (autonomy.ask_user)
    assert {n for n, t in TOOLS.items() if t.moves_robot} == {"explore", "ground_reach", "rise", "dc_motion", "ik_correct", "hand", "walk"}
    for t in claude_tools():
        assert t["input_schema"]["type"] == "object" and t["input_schema"]["additionalProperties"] is False


@pytest.mark.parametrize("name,args,ok", [
    ("locate", {"object": "red cup"}, True),
    ("locate", {"object": "red cup", "min_score": 0.01}, False),
    ("locate", {}, False),
    ("explore", {"object": "cup", "hypotheses": [{"where": "left table", "reason": "seen", "likelihood": 0.7}],
                 "move": {"kind": "turn", "magnitude": 35}}, True),
    ("explore", {"object": "cup", "hypotheses": [], "move": {"kind": "teleport", "magnitude": 1}}, False),
    ("dc_motion", {"text": "reach the cup", "kind": "reach", "object": "cup", "hand": "right"}, True),
    ("dc_motion", {"text": "reach", "kind": "reach", "code": "import os"}, False),
    ("walk", {"dx_m": True, "dy_m": 0, "dyaw_deg": 0}, False),
    ("free_code", {}, False),
])  # fmt: skip
def test_validate_tool_call(name: str, args: dict, ok: bool) -> None:
    assert (validate_tool_call(name, args) == []) is ok, validate_tool_call(name, args)


# ------------------------------------------------------------------------------------------------ plan graph (R1)
def _pick_graph() -> TaskGraph:
    return TaskGraph.model_validate({"task": "put the red cup in the bowl", "nodes": [
        {"id": "find_cup", "tool": "locate", "inputs": {"object": "red cup"}, "gate": "C0_target_fresh"},
        {"id": "reach", "tool": "dc_motion", "inputs": {"text": "reach the red cup", "kind": "reach", "object": "red cup", "hand": "right"},
         "preconditions": ["target_fresh", "stance_ok"], "gate": "C2_pregrasp",
         "recovery": [{"on": "C2_pregrasp", "goto": "find_cup", "max_times": 2}]},
        {"id": "grip", "tool": "hand", "inputs": {"hand": "right", "action": "grasp", "object": "red cup"}, "gate": "C4_closure"},
        {"id": "find_bowl", "tool": "locate", "inputs": {"object": "bowl"}, "gate": "C0_target_fresh"},
        {"id": "place", "tool": "dc_motion", "inputs": {"text": "put it in the bowl", "kind": "place", "object": "bowl", "hand": "right"},
         "preconditions": ["holding", "target_fresh"], "gate": "C7_place"},
        {"id": "let_go", "tool": "hand", "inputs": {"hand": "right", "action": "release"}, "gate": "C8_release"},
        {"id": "end", "tool": "done", "inputs": {"summary": "cup in the bowl"}},
    ]})  # fmt: skip


def test_valid_graph_passes_and_has_an_order() -> None:
    g = _pick_graph()
    assert static_check(g, cfg=CFG) == []
    assert g.order() == [n.id for n in g.nodes]


def _codes(g: TaskGraph, **kw) -> list[str]:
    return [i.code for i in static_check(g, cfg=CFG, **kw)]


def test_graph_rejects_unknown_tool_and_non_node_tools() -> None:
    g = _pick_graph()
    g.nodes[0].tool = "teleport"
    assert "UNKNOWN_TOOL" in _codes(g)
    g2 = _pick_graph()
    g2.nodes[-1].tool = "reflect"
    assert "NOT_A_NODE_TOOL" in _codes(g2)


def test_graph_rejects_unperceived_object_unless_known() -> None:
    g = _pick_graph()
    g.nodes.pop(3)  # no locate of the bowl
    assert _codes(g).count("UNPERCEIVED_OBJECT") == 1
    assert "UNPERCEIVED_OBJECT" not in _codes(g, known_objects={"Bowl"})


def test_graph_rejects_place_without_pick() -> None:
    g = _pick_graph()
    g.nodes.pop(2)  # no grasp
    c = _codes(g)
    assert c.count("PLACE_WITHOUT_PICK") == 2 and "PRECONDITION_UNMET" in c  # place + release; 'holding' unmet
    g2 = _pick_graph()
    g2.nodes[2].inputs["hand"] = "left"  # grasp with the other hand
    assert "PLACE_WITHOUT_PICK" in _codes(g2)


def test_graph_rejects_unbounded_loops_and_cycles() -> None:
    g = _pick_graph()
    g.nodes[1].recovery[0].max_times = 99
    assert "UNBOUNDED_RECOVERY" in _codes(g)
    g2 = _pick_graph()
    g2.nodes[0].after = ["end"]  # find_cup after end -> cycle
    assert "CYCLE" in _codes(g2)
    g3 = _pick_graph()
    g3.nodes[1].recovery[0].goto = "nowhere"
    assert "BAD_RECOVERY" in _codes(g3)


def test_graph_rejects_gate_free_motion_unknown_gate_precondition_duplicates_after_done() -> None:
    g = _pick_graph()
    g.nodes[1].gate = None
    g.nodes[2].gate = "C9_magic"
    g.nodes[3].preconditions = ["feels_right"]
    g.nodes[4].id = "reach"
    g.nodes.append(g.nodes[0].model_copy(update={"id": "late"}))
    c = _codes(g)
    for code in ("MOTION_WITHOUT_GATE", "UNKNOWN_GATE", "UNKNOWN_PRECONDITION", "DUPLICATE_ID", "AFTER_TERMINAL"):
        assert code in c, (code, c)
    assert _codes(TaskGraph(task="t")) == ["EMPTY_GRAPH"]


def test_replan_revises_and_is_rechecked() -> None:
    g = _pick_graph()
    g2 = g.revised([n for n in g.nodes if n.id != "find_bowl"], "bowl already seen")
    assert g2.version == 2 and g2.revisions == ["bowl already seen"]
    assert "UNPERCEIVED_OBJECT" in _codes(g2) and _codes(g2, known_objects={"bowl"}) == []


# ------------------------------------------------------------------------------------------------ gates (R11, R6, R13)
def test_primary_fail_overrides_visual_success() -> None:
    vlm_ok = Vote(source="claude_image", sensor_kind="vlm", passed=True)
    force_fail = Vote(source="inspire_finger_force", sensor_kind="tactile", passed=False, value=0.2)
    g = decide("C4_closure", "grip", 1, vlm_ok, [force_fail], measured={"force_n": 0.2}, threshold={"min_force_n": 1.5})
    assert not g.passed and g.overridden and g.failure_code == "PRIMARY_SENSOR_FAIL"
    g2 = decide("C4_closure", "grip", 1, Vote(source="inspire_finger_force", sensor_kind="tactile", passed=True), [
        Vote(source="claude_image", sensor_kind="vlm", passed=False)])  # fmt: skip
    assert g2.passed and not g2.overridden  # a visual FAIL is only a secondary vote
    assert not decide("C0_target_fresh", "f", 1, Vote(source="x", sensor_kind="geometric", passed=None)).passed
    assert all(GATES[k].sensor_kind in ("tactile",) for k in ("C3_contact", "C4_closure", "C5_lift", "C8_release"))
    assert GATES["C2_pregrasp"].sensor_kind == "geometric"


def test_failure_explanation_and_gate_log(tmp_path: Path) -> None:
    g = decide("C2_pregrasp", "reach", 2, Vote(source="fk_palm_vs_reperceived_target", sensor_kind="geometric", passed=False),
               measured={"error_m": 0.18}, threshold={"abort_m": 0.15}, failure_code="ERROR_ABOVE_WINDOW")  # fmt: skip
    f = FailureExplanation.from_gate(g, ["ik_correct x1"], likely_cause="stance too far")
    assert f.to_text().startswith("FAIL C2_pregrasp [ERROR_ABOVE_WINDOW]: error_m=0.18 vs abort_m=0.15")
    log = GateLog(tmp_path / CFG.logging.gate_log)
    log.write(g, task="t", graph_version=1)
    rows = [json.loads(x) for x in (tmp_path / "gate_verdicts.jsonl").read_text().splitlines()]
    assert rows[0]["measured"] == {"error_m": 0.18} and rows[0]["threshold"] == {"abort_m": 0.15} and rows[0]["graph_version"] == 1
    fb = StepFeedback(node_id="reach", tool="dc_motion", ok=False, text="palm 18 cm off", failure=f)
    assert len(fb.to_text(80)) == 80


def test_history_is_bounded() -> None:
    steps = [StepFeedback(node_id=f"n{i}", tool="locate", ok=True, text="y" * 300) for i in range(100)]
    out = summarize_history(steps, CFG)
    assert len(out) <= CFG.context.max_history_chars and out.startswith("[") and out.endswith("y")


# ------------------------------------------------------------------------------------------------ retry guard (R12)
def test_retry_guard_refuses_identical_caps_and_escalates() -> None:
    t = [0.0]
    g = RetryGuard(CFG, clock=lambda: t[0])
    a = DCMotionSpec(text="reach the cup", target_rb=(0.4, -0.1, 0.8), hand="right", standoff_m=0.07)
    assert g.check("reach", "C2_pregrasp", a.fingerprint()).allowed
    g.record("reach", "C2_pregrasp", a.fingerprint(), passed=False, failure_code="E1")
    assert not g.check("reach", "C2_pregrasp", a.model_copy().fingerprint()).allowed  # identical
    noise = a.model_copy(update={"target_rb": (0.4002, -0.1, 0.8)})
    assert not g.check("reach", "C2_pregrasp", noise.fingerprint()).allowed  # sub-millimetre noise is not a change
    b = a.model_copy(update={"goal_shift_rb": (0.03, 0, 0)})
    assert g.check("reach", "C2_pregrasp", b.fingerprint()).allowed
    g.record("reach", "C2_pregrasp", b.fingerprint(), passed=False, failure_code="E2")
    g.record("reach", "C2_pregrasp", "c", passed=False, failure_code="E3")
    d = g.check("reach", "C2_pregrasp", "d")
    assert not d.allowed and d.escalate and "budget" in d.reason  # max_tries_per_gate = 3
    g2 = RetryGuard(TaskloopConfig.model_validate({"retries": {"max_tries_per_gate": 10}}), clock=lambda: 0.0)
    for k in "xyz":
        g2.record("n", "C4_closure", k, passed=False, failure_code="NO_FORCE")
    d2 = g2.check("n", "C4_closure", "w")
    assert d2.escalate and "3 identical failures" in d2.reason


# ------------------------------------------------------------------------------------------------ HERO, standoff, stance, explore
@pytest.mark.parametrize("err,decision", [(0.0, "pass"), (0.019, "pass"), (0.02, "ik_correct"), (0.099, "ik_correct"),
                                          (0.10, "regenerate"), (0.15, "regenerate"), (0.151, "reapproach")])  # fmt: skip
def test_hero_window(err: float, decision: str) -> None:
    assert hero_decision(err, CFG) == decision


def test_verify_palm_shifts_goal_opposite_the_error() -> None:
    v = verify_palm((0.45, -0.1, 0.8), (0.40, -0.1, 0.8), "right", CFG)  # palm 5 cm too far forward
    assert v.decision == "ik_correct" and not v.within_tol
    assert v.shift_rb[0] == pytest.approx(-0.08) and v.shift_rb[1:] == (0.0, 0.0)
    assert verify_palm((0.41, -0.1, 0.8), (0.40, -0.1, 0.8), "right", CFG).within_tol


def test_standoff_from_extents_and_grasp_with_bounded_claude_adjust() -> None:
    assert standoff_m(0.08, "power", CFG) == pytest.approx(0.07)
    assert standoff_m(0.08, "pinch", CFG) == pytest.approx(0.08)
    assert standoff_m(0.08, "power", CFG, claude_adjust_m=-5) == pytest.approx(0.02)  # -0.05 clip, then min_m
    assert standoff_m(2.0, "power", CFG) == CFG.standoff.max_m
    assert standoff_m(None, "power", CFG) == pytest.approx(CFG.standoff.default_depth_m / 2 + CFG.standoff.palm_clearance_m)


def test_stance_band() -> None:
    assert stance_check((0.4, 0.0, 0.8), CFG) == []
    assert len(stance_check((0.1, 0.6, 0.2), CFG)) == 3


@pytest.mark.parametrize("kind,mag,ok", [("back", 0.3, True), ("back", 0.6, False), ("back", -0.1, False), ("forward", 0.5, True),
                                         ("sidestep", -0.3, True), ("sidestep", 0.4, False), ("turn", 137.0, False),
                                         ("turn", -17.5, True), ("look_lower", 0.2, True), ("look_lower", 0.3, False),
                                         ("stand_tall", 0.0, True), ("stand_tall", 0.1, False), ("walk", 1.5, True),
                                         ("walk", 1.6, False)])  # fmt: skip
def test_explore_move_bounds(kind: str, mag: float, ok: bool) -> None:
    assert (ExploreMove(kind=kind, magnitude=mag).check(CFG) == []) is ok


def test_target_ambiguity_is_r9() -> None:
    t = TargetObs(phrase="cup", point_rb=(0.4, 0, 0.8), confidence=0.8, second_score=0.75, n_candidates=2, frame_id="f", stamp=0)
    assert t.is_ambiguous(CFG.perception.min_confidence, CFG.perception.ambiguity_margin)
    t2 = t.model_copy(update={"second_score": 0.3})
    assert not t2.is_ambiguous(CFG.perception.min_confidence, CFG.perception.ambiguity_margin)


# ------------------------------------------------------------------------------------------------ protocols, fakes, stubs
def test_fakes_and_stubs_implement_the_protocols() -> None:
    pairs = [(Perceiver, fakes.FakePerceiver, stubs.LivePerceiver), (StateReader, fakes.FakeStateReader, stubs.LowstateReader),
             (MotionGenerator, fakes.FakeMotionGenerator, stubs.DreamControlGenerator),
             (Executor, fakes.FakeExecutor, stubs.SonicExecutor), (HandActuator, fakes.FakeHandActuator, stubs.InspireHandActuator),
             (Monitor, fakes.FakeMonitor, stubs.SonicMonitor), (UserAsker, fakes.FakeUserAsker, stubs.UiUserAsker)]  # fmt: skip
    for proto, fake, stub in pairs:
        assert isinstance(fake(), proto) and isinstance(stub(), proto), proto.__name__


def test_fake_executor_refuses_failed_export_and_reports_breach() -> None:
    async def run() -> None:
        bad = await fakes.FakeMotionGenerator(checks_ok=False).generate(DCMotionSpec(text="x", kind="posture"))
        ex = fakes.FakeExecutor()
        r = await ex.approve_and_stream(bad, "x")
        assert r.stop == "export_refused" and not r.approved and ex.calls[0]["card"] is False
        ok = await fakes.FakeMotionGenerator().generate(DCMotionSpec(text="x", kind="posture"))
        ex2 = fakes.FakeExecutor(breach=MonitorBreach(monitor="tilt", value=15, threshold=12, t_s=0.5))
        r2 = await ex2.approve_and_stream(ok, "x")
        assert r2.stop == "monitor" and r2.breach is not None and ex2.soft_stops == ["tilt"]

    asyncio.run(run())


def test_stubs_raise_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="DreamControlGenerator.ik_correct"):
        asyncio.run(stubs.DreamControlGenerator().ik_correct((0, 0, 0), "right"))
