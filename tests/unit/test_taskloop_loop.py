"""Task loop (track L), dry runs on the taskloop fakes + a scripted Claude: no robot, camera, GPU or LLM.

Scenarios: invalid graph refused before any motion (R1); reach in 2 iterations with one IK correction (R4); explore
when not in view (hypothesis -> small step back -> found, R10 visual diff); monitor breach -> soft stop -> structured
failure to Claude (R8 / R6); ambiguous detection -> ask_user (R9); rejection at approval stops; identical retry
refused (R12); infeasible before generating -> report_infeasible (R7); authored recovery replays without Claude (R2);
refused replies are capped; gate log (R13); UI cards."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agentic_humanoids.common.events import EventEmitter, MemorySink
from agentic_humanoids.schemas.ui_events import parse_event
from agentic_humanoids.taskloop import fakes
from agentic_humanoids.taskloop.brain import ClaudeBrain, ScriptedBrain, parse_reply, system_prompt
from agentic_humanoids.taskloop.interfaces import (LocationHypothesis, MonitorBreach, RobotStateObs, TargetObs, Executor, HandActuator,
                                                   MotionGenerator, Perceiver, StateReader, UserAsker)  # fmt: skip
from agentic_humanoids.taskloop.loop import LoopDeps, TaskLoop
from agentic_humanoids.taskloop.loop_config import LoopConfig, load_loop_config
from agentic_humanoids.taskloop.loop_events import LoopEvents

BOTTLE = TargetObs(phrase="bottle", point_rb=(0.42, -0.10, 0.80), extents_m=(0.07, 0.07, 0.20), confidence=0.9, frame_id="f1",
                   stamp=0.0, evidence={"image": "frames/f1.jpg", "box": [10, 20, 60, 120], "uv": [35, 70]})  # fmt: skip
# standoff = 0.07 / 2 + 0.03 (power) = 0.065 -> pre-grasp x = 0.355
PRE_X = 0.355
REACH = {"text": "reach the bottle with the right hand", "kind": "reach", "object": "bottle", "hand": "right"}


def plan(*nodes: dict) -> dict:
    return {"tool": "plan_graph", "args": {"task": "reach the bottle", "nodes": list(nodes)}}


FIND = {"id": "find", "tool": "locate", "inputs": {"object": "bottle"}, "gate": "C0_target_fresh"}
REACH_NODE = {"id": "reach", "tool": "dc_motion", "inputs": REACH, "preconditions": ["target_fresh"], "gate": "C2_pregrasp"}
END = {"id": "end", "tool": "done", "inputs": {"summary": "palm at the bottle"}}
CALL = lambda tool, **args: {"tool": tool, "args": args}  # noqa: E731


class PalmByCards:
    """Palm x (FK) depends on how many approval cards the executor has shown: ``xs[n_cards]`` (last repeats)."""

    def __init__(self, ex: fakes.FakeExecutor, xs: list[float]) -> None:
        self.ex, self.xs = ex, xs

    async def read(self) -> RobotStateObs:
        n = sum(1 for c in self.ex.calls if c.get("card"))
        x = self.xs[min(n, len(self.xs) - 1)]
        return RobotStateObs(stamp=0.0, q=[0.0] * 29, palm_rb={"right": (x, -0.10, 0.80), "left": (0.3, 0.2, 0.9)})


def run_loop(tmp_path: Path, script: list, *, perceiver=None, xs=(0.3, PRE_X), ex=None, gen=None, asker=None, lcfg=None, sink=None,
             lidar=None):
    ex = ex or fakes.FakeExecutor()
    gen = gen or fakes.FakeMotionGenerator()
    per = perceiver or fakes.FakePerceiver({"bottle": [BOTTLE]})
    asker = asker or fakes.FakeUserAsker()
    brain = ScriptedBrain(script)
    deps = LoopDeps(per, PalmByCards(ex, list(xs)), gen, ex, fakes.FakeHandActuator(), asker, brain, lidar=lidar)
    ev = LoopEvents(EventEmitter(sink, "r", strict=True), tmp_path) if sink is not None else None
    loop = TaskLoop(deps, tmp_path, lcfg=lcfg, events=ev, wall=lambda: 0.5)
    out = asyncio.run(loop.run("reach the bottle"))
    return out, loop, brain, ex, gen, per


def gen_tools(gen: fakes.FakeMotionGenerator) -> list[str]:
    return [c["tool"] for c in gen.calls]


# ------------------------------------------------------------------------------------------------ scenarios
def test_invalid_graph_is_refused_before_any_motion(tmp_path):
    bad_order = plan(REACH_NODE, FIND, END)                                   # reach before the bottle is located
    unknown = plan({"id": "fly", "tool": "fly_to", "inputs": {}}, END)
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [CALL("dc_motion", **REACH), bad_order, unknown,
                                                       CALL("report_infeasible", reason="cannot plan it")])  # fmt: skip
    assert out.status == "infeasible" and loop.graph is None
    assert gen.calls == [] and ex.calls == []                                   # nothing generated, nothing streamed
    p = [x.user for x in brain.prompts]
    assert "declare the plan first" in p[1]
    assert "REFUSED" in p[2] and "UNPERCEIVED_OBJECT" in p[2]
    assert "UNKNOWN_TOOL" in p[3]
    assert brain.prompts[1].allowed == ["plan_graph", "ask_user", "report_infeasible"]


def test_reach_succeeds_in_two_iterations_with_one_ik_correction(tmp_path):
    sink = MemorySink()
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"), CALL("done")],
                                            xs=[0.3, PRE_X - 0.05, PRE_X + 0.003], sink=sink)  # fmt: skip
    assert out.status == "done" and out.success and out.motions == 2 and out.turns == 4
    assert gen_tools(gen) == ["feasibility", "generate", "ik_correct"]       # R7 before generating; one own-IK correction
    assert gen.calls[2]["error_rb"][0] == pytest.approx(-0.05, abs=1e-6) and gen.calls[2]["hand"] == "right"
    spec = gen.calls[1]["spec"]
    assert spec.standoff_m == pytest.approx(0.065) and spec.target_rb == BOTTLE.point_rb
    assert [c["card"] for c in ex.calls] == [True, True] and all(c["moves_robot"] for c in ex.calls)
    assert ex.calls[0]["details"]["moves_robot"] is True and ex.calls[0]["details"]["dreamcontrol_text"] == REACH["text"]
    # R13 gate log: C0 pass, C2 fail (IK window), C2 pass
    log = [json.loads(x) for x in (tmp_path / "gate_verdicts.jsonl").read_text().splitlines()]
    c2 = [r for r in log if r["gate_id"] == "C2_pregrasp"]
    assert [r["passed"] for r in c2] == [False, True] and c2[0]["failure_code"] == "ERROR_IK_WINDOW"
    assert c2[0]["measured"]["error_m"] == pytest.approx(0.05, abs=1e-4) and c2[0]["threshold"]["ik_max_m"] == 0.1
    # R3: Claude saw the reach outcome as short text before calling done
    assert "palm 0.3 cm from the pre-grasp point" in brain.prompts[3].user
    # UI cards: every event valid; tool cards, perception overlay, verify numbers, gate statuses
    evs = [parse_event(json.dumps(e.model_dump(mode="json"))) for e in sink.events]
    kinds = [e.kind for e in evs]
    assert [e.skill for e in evs if e.kind == "tool_call_start"] == ["plan_graph", "locate", "dc_motion", "done"]
    assert kinds[-1] == "task_complete" and evs[-1].success and "agent_prompt" in kinds and "perception_result" in kinds
    cam = [e for e in evs if e.kind == "sensor_call"][0]
    assert {o.type for o in cam.media[0].overlays} == {"box", "point"}
    ver = [e for e in evs if e.kind == "skill_stage" and e.stage == "verify"]
    assert [v.status for v in ver] == ["failed", "ok"] and ver[0].numbers["error_cm"] == pytest.approx(5.0, abs=0.01)
    # the 3D view's event scene: verify carries the measured palm + the palm goal, plan / generate the motion's goal
    assert ver[0].numbers["hand"] == "right" and ver[0].numbers["target_rb"][0] == pytest.approx(PRE_X, abs=1e-3)
    assert ver[0].numbers["palm_rb"][0] == pytest.approx(PRE_X - 0.05, abs=1e-3)
    pl = [e for e in evs if e.kind == "skill_stage" and e.stage == "plan" and e.skill == "dc_motion"][0]
    gen_ev = [e for e in evs if e.kind == "skill_stage" and e.stage == "generate" and e.status == "ok"]
    for n in (pl.numbers, gen_ev[0].numbers):
        assert n["kind"] == "reach" and n["hand"] == "right" and n["goal_rb"] == pytest.approx(list(BOTTLE.point_rb))
    assert {e.stage for e in evs if e.kind == "skill_stage"} >= {"perceive", "localize", "plan", "generate", "execute", "verify", "refine"}
    assert [e.name for e in evs if e.kind == "detector_status"] == ["C0_target_fresh", "C2_pregrasp", "C2_pregrasp"]


def test_explore_when_not_in_view_then_found(tmp_path):
    per = fakes.FakePerceiver({"bottle": [None, None, None, None, BOTTLE]},  # detect, detect@low, colour, claude: not found
                              hypotheses=[LocationHypothesis(where="on the table behind the robot", reason="tables there", likelihood=0.4)])  # fmt: skip
    find = {**FIND, "recovery": [{"on": "NOT_FOUND", "goto": "search", "max_times": 1}]}
    search = {"id": "search", "tool": "explore", "inputs": {"object": "bottle"}, "gate": "explore_found"}
    explore = CALL("explore", hypotheses=[{"where": "on the table behind me, out of view", "reason": "the camera sees only the front edge",
                                           "likelihood": 0.6, "suggested": {"kind": "back", "magnitude": 0.3}}],
                   move={"kind": "back", "magnitude": 0.3})  # fmt: skip
    out, loop, brain, ex, gen, per = run_loop(tmp_path, [plan(find, search, REACH_NODE, END), CALL("locate"), explore, CALL("dc_motion"),
                                                         CALL("done")], perceiver=per, xs=[PRE_X])  # fmt: skip
    assert out.status == "done", out.steps
    locs = [c for c in per.calls if c["tool"] == "locate_rb"]
    assert [(c["method"], c["min_score"]) for c in locs[:4]] == [(None, None), (None, 0.09), ("colour", 0.09), ("claude", None)]   # step 0, no motion
    assert "NOT_FOUND" in brain.prompts[2].user and "camera suggests: on the table behind the robot" in brain.prompts[2].user
    assert loop.status["find"] == "recovered" and loop.status["search"] == "passed"
    specs = [c["spec"] for c in gen.calls if c["tool"] == "generate"]
    assert specs[0].kind == "explore" and specs[0].explore.kind == "back" and specs[0].text.startswith("step back 0.30 meters")
    assert specs[1].kind == "reach"
    assert any(c["tool"] == "visual_diff" for c in per.calls) and "view changed" in brain.prompts[3].user   # R10 text diff
    assert loop.steps.explore_disp["bottle"] == pytest.approx(0.3)


def test_explore_move_out_of_bounds_is_refused_without_motion(tmp_path):
    per = fakes.FakePerceiver({"bottle": [None]})
    search = {"id": "search", "tool": "explore", "inputs": {"object": "bottle"}, "gate": "explore_found"}
    big = CALL("explore", hypotheses=[{"where": "far away", "reason": "x", "likelihood": 0.5}], move={"kind": "back", "magnitude": 0.9})
    out, *_rest = run_loop(tmp_path, [plan(search, REACH_NODE, END), big, CALL("report_infeasible", reason="not found")], perceiver=per)
    gen, ex = _rest[3], _rest[2]
    assert out.status == "infeasible" and gen.calls == [] and ex.calls == []
    assert "back 0.9 m exceeds max_step_m 0.5" in _rest[1].prompts[2].user


def test_monitor_breach_soft_stops_and_explains_to_claude(tmp_path):
    ex = fakes.FakeExecutor(breach=MonitorBreach(monitor="tilt", value=15.2, threshold=12.0, t_s=0.8, detail="pelvis roll"))
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"),
                                                       CALL("report_infeasible", reason="balance at risk")], ex=ex)  # fmt: skip
    assert ex.soft_stops == ["tilt"] and out.status == "infeasible"
    last = brain.prompts[-1].user
    assert "FAIL motion_done [MONITOR_TILT]: tilt=15.2" in last and "tilt=12.0" in last and "likely: balance disturbed" in last
    assert loop.status["reach"] == "failed" and loop.steps.fresh == set()    # the robot moved: targets are stale


def test_ambiguous_detection_asks_the_user_instead_of_guessing(tmp_path):
    two = BOTTLE.model_copy(update={"confidence": 0.62, "second_score": 0.58, "n_candidates": 2})
    left = BOTTLE.model_copy(update={"phrase": "left bottle"})
    per = fakes.FakePerceiver({"bottle": [two], "left bottle": [left]})
    asker = fakes.FakeUserAsker(["the left one"])
    replan = {"tool": "plan_graph", "args": {"task": "reach the bottle", "reason": "user: the left one", "nodes": [
        {**FIND, "id": "find2", "inputs": {"object": "left bottle"}},
        {**REACH_NODE, "id": "reach2", "inputs": {**REACH, "object": "left bottle"}}, END]}}
    script = [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"),
              CALL("ask_user", question="I see two bottles. Which one?", options=["left", "right"]), replan, CALL("locate"),
              CALL("dc_motion"), CALL("done")]  # fmt: skip
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, script, perceiver=per, asker=asker, xs=[PRE_X])
    assert out.status == "done" and out.questions == 1 and out.replans == 1, out.steps
    assert asker.questions == ["I see two bottles. Which one?"]
    p = brain.prompts[2]
    assert "ESCALATION" in p.user and p.allowed == ["ask_user", "report_infeasible"]
    assert "dc_motion refused" in brain.prompts[3].user                       # no guessing: the motion was refused
    assert [c["spec"].target_rb for c in gen.calls if c["tool"] == "generate"] == [left.point_rb]   # motion only after the answer
    assert loop.graph.version == 2


def test_rejection_at_approval_stops_the_task(tmp_path):
    ex = fakes.FakeExecutor(answers=[False])
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"), CALL("done")], ex=ex)
    assert out.status == "rejected" and not out.success and len(brain.prompts) == 3 and len(ex.calls) == 1
    assert out.motions == 0 and gen_tools(gen) == ["feasibility", "generate"]


def test_identical_retry_is_refused_and_a_changed_one_runs(tmp_path):
    # 0.2 m short (above the HERO window) -> fail; identical dc_motion -> refused, no generation; standoff +3 cm -> runs
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"), CALL("dc_motion"),
                                                       CALL("dc_motion", standoff_adjust_m=0.03), CALL("done")],
                                            xs=[0.3, PRE_X - 0.2, PRE_X - 0.03])  # fmt: skip
    assert out.status == "done", out.steps
    assert "FAIL C2_pregrasp [ERROR_ABOVE_WINDOW]" in brain.prompts[3].user
    assert "IDENTICAL_RETRY" in brain.prompts[4].user and "nothing changed" in brain.prompts[4].user
    specs = [c["spec"] for c in gen.calls if c["tool"] == "generate"]
    assert len(specs) == 2 and specs[1].standoff_m == pytest.approx(0.095) and specs[1].attempt_of == specs[0].fingerprint()


def test_infeasible_before_generating_then_report_infeasible(tmp_path):
    gen = fakes.FakeMotionGenerator(feasible=False)
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"),
                                                       CALL("report_infeasible", reason="out of reach", gate="C2_pregrasp")], gen=gen)  # fmt: skip
    assert out.status == "infeasible" and gen_tools(gen) == ["feasibility"] and ex.calls == []
    assert "[INFEASIBLE]" in brain.prompts[-1].user and "fake: out of reach" in brain.prompts[-1].user


def test_out_of_stance_band_suggests_a_walk_before_generating(tmp_path):
    far = BOTTLE.model_copy(update={"point_rb": (0.9, -0.1, 0.8)})
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"),
                                                       CALL("report_infeasible", reason="x")], perceiver=fakes.FakePerceiver({"bottle": [far]}))  # fmt: skip
    assert gen.calls == [] and "OUT_OF_STANCE_BAND" in brain.prompts[-1].user and "walk dx_m=0.4" in brain.prompts[-1].user


def test_authored_recovery_replays_without_claude(tmp_path):
    moved = BOTTLE.model_copy(update={"point_rb": (0.40, -0.12, 0.80), "frame_id": "f2"})
    per = fakes.FakePerceiver({"bottle": [BOTTLE, BOTTLE, moved]})   # locate, verify re-locate, then the replayed locate
    reach = {**REACH_NODE, "recovery": [{"on": "ERROR_ABOVE_WINDOW", "goto": "find", "max_times": 1}]}
    # 1st reach 0.2 m short -> recovery edge -> locate + reach replayed by code (no Claude turns) -> pass
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, reach, END), CALL("locate"), CALL("dc_motion"), CALL("done")],
                                            perceiver=per, xs=[0.3, PRE_X - 0.2, PRE_X - 0.02])  # fmt: skip
    assert out.status == "done" and len(brain.prompts) == 4 and out.motions == 2, out.steps
    assert "recovery edge reach --ERROR_ABOVE_WINDOW--> find (1/1)" in brain.prompts[3].user
    assert [c["spec"].target_rb for c in gen.calls if c["tool"] == "generate"] == [BOTTLE.point_rb, moved.point_rb]


def test_refused_replies_are_capped(tmp_path):
    out, loop, brain, *_ = run_loop(tmp_path, [CALL("run_python", code="x"), CALL("walk", dx_m=1, dy_m=0, dyaw_deg=0), CALL("fly")])
    assert out.status == "failed" and len(brain.prompts) == 3 and "3 refused replies" in out.summary


def test_turn_budget_ends_the_task(tmp_path):
    lc = LoopConfig.model_validate({"turns": {"max_turns": 2}})
    out, *_ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion")], lcfg=lc)
    assert out.status == "budget" and out.turns == 2


def test_done_refused_until_every_gate_passed(tmp_path):
    g = plan(FIND, REACH_NODE, END)
    out, loop, brain, *_ = run_loop(tmp_path, [g, CALL("done", summary="finished"), CALL("report_infeasible", reason="x")])
    assert "done refused" in brain.prompts[2].user or "current node find is a locate call" in brain.prompts[2].user


def test_auto_advance_runs_complete_nodes_without_claude(tmp_path):
    lc = LoopConfig.model_validate({"turns": {"auto_advance": True}})
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("done")], xs=[PRE_X], lcfg=lc)
    assert out.status == "done" and len(brain.prompts) == 2 and out.motions == 1


class FakeLidar:
    def __init__(self) -> None:
        self.reads = 0

    async def read(self) -> dict:
        self.reads += 1
        return {"ok": True, "text": "corridor clear for 2.0 m"}


SCAN = {"id": "scan", "tool": "lidar", "inputs": {"reason": "check the corridor"}}


def test_lidar_is_a_read_only_plan_node(tmp_path):
    # the static check (R1) accepts it: the robot hit NOT_A_NODE_TOOL for a lidar node
    from agentic_humanoids.taskloop.graph import TaskGraph, static_check
    from agentic_humanoids.taskloop.interfaces import SubtaskNode

    g = TaskGraph(task="t", nodes=[SubtaskNode.model_validate(n) for n in (SCAN, FIND, REACH_NODE, END)])
    assert static_check(g) == []
    lc = LoopConfig.model_validate({"turns": {"auto_advance": True}})
    lid = FakeLidar()
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(SCAN, FIND, REACH_NODE, END), CALL("done")], xs=[PRE_X], lcfg=lc, lidar=lid)
    assert out.status == "done" and loop.status["scan"] == "passed" and lid.reads == 1 and out.motions == 1


def test_lidar_node_without_a_lidar_is_skipped_not_blocking(tmp_path):
    lc = LoopConfig.model_validate({"turns": {"auto_advance": True}})
    out, loop, *_ = run_loop(tmp_path, [plan(SCAN, FIND, REACH_NODE, END), CALL("done")], xs=[PRE_X], lcfg=lc)
    assert out.status == "done" and loop.status["scan"] == "skipped"


# ------------------------------------------------------------------------------------------------ Claude protocol
# ------------------------------------------------------------------------------------------------ review fixes
def test_recovery_edges_cannot_turn_a_failed_gate_into_done():
    from agentic_humanoids.taskloop.interfaces import TaskGraph, static_check

    to_end = {**REACH_NODE, "recovery": [{"on": "any", "goto": "end", "max_times": 1}]}
    grip = {"id": "grip", "tool": "hand", "inputs": {"hand": "right", "action": "grasp"}, "gate": "C4_closure"}
    skip = {**FIND, "recovery": [{"on": "any", "goto": "grip", "max_times": 1}]}
    codes = lambda *n: [i.code for i in static_check(TaskGraph.model_validate({"task": "t", "nodes": list(n)}))]  # noqa: E731
    assert "BAD_RECOVERY" in codes(FIND, to_end, END)
    assert "RECOVERY_SKIPS_GATE" in codes(skip, REACH_NODE, grip, END)
    assert codes(FIND, REACH_NODE, END) == []
    ask = {"id": "ask", "tool": "ask_user", "inputs": {"question": "where is the bottle?"}}
    find_or_ask = {**FIND, "recovery": [{"on": "any", "goto": "ask", "max_times": 1}]}
    assert codes(find_or_ask, REACH_NODE, ask, END) == []  # an ask_user edge skips nothing: allowed


def test_dc_motion_refuses_walk_explore_kinds_and_bare_targets(tmp_path):
    from agentic_humanoids.taskloop.interfaces import SubtaskNode, validate_tool_call
    from agentic_humanoids.taskloop.steps import Steps

    assert validate_tool_call("dc_motion", {"text": "walk 3 meters forward", "kind": "walk"})          # not in the enum
    st = Steps(fakes.FakePerceiver(), fakes.FakeStateReader(), fakes.FakeMotionGenerator(), fakes.FakeExecutor(), None)
    n = SubtaskNode(id="m", tool="dc_motion", gate="motion_done")
    r = asyncio.run(st.dc_motion(None, n, {"text": "walk 3 meters forward", "kind": "walk"}))
    assert r.failure.failure_code == "USE_WALK_OR_EXPLORE_TOOL" and st.d.generator.calls == []
    r = asyncio.run(st.dc_motion(None, n, {"text": "reach there", "kind": "reach", "hand": "right", "target_rb": [0.4, -0.1, 0.8]}))
    assert r.failure.failure_code == "NEEDS_PERCEIVED_OBJECT" and st.d.generator.calls == []


def test_c2_gate_of_another_object_does_not_reuse_the_last_reach(tmp_path):
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"), CALL("done")],
                                            xs=[PRE_X])  # fmt: skip
    assert out.status == "done"
    from agentic_humanoids.taskloop.interfaces import SubtaskNode

    n = SubtaskNode(id="c", tool="dc_motion", inputs={"object": "mug", "hand": "right"}, gate="C2_pregrasp")
    r = asyncio.run(loop.steps.eval_gate(None, "dc_motion", n, "C2_pregrasp", "mug", None, "x"))
    assert not r.ok and r.failure.failure_code == "NO_REACH"


def test_not_reperceived_after_a_reach_never_corrects_from_the_stale_target(tmp_path):
    per = fakes.FakePerceiver({"bottle": [BOTTLE, None]})              # the hand hides the bottle after the reach
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"),
                                                       CALL("report_infeasible", reason="x")], perceiver=per, xs=[0.3, PRE_X - 0.05])  # fmt: skip
    assert gen_tools(gen) == ["feasibility", "generate"] and len(ex.calls) == 1        # no ik_correct, no regenerate
    assert "TARGET_NOT_REPERCEIVED" in brain.prompts[-1].user
    ok, *_r = run_loop(tmp_path / "b", [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"), CALL("done")],
                       perceiver=fakes.FakePerceiver({"bottle": [BOTTLE, None]}), xs=[PRE_X])  # fmt: skip
    assert ok.status == "done"                                                          # a stale target may confirm a pass
    two = BOTTLE.model_copy(update={"confidence": 0.62, "second_score": 0.58, "n_candidates": 2})
    out, loop, brain, ex, gen, _ = run_loop(tmp_path / "c", [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"),
                                                             CALL("report_infeasible", reason="x")],
                                            perceiver=fakes.FakePerceiver({"bottle": [BOTTLE, two]}), xs=[0.3, PRE_X - 0.05])  # fmt: skip
    assert gen_tools(gen) == ["feasibility", "generate"] and brain.prompts[-1].allowed == ["ask_user", "report_infeasible"]


def test_failed_explore_moves_count_and_identical_ones_are_refused(tmp_path):
    ex = fakes.FakeExecutor(breach=MonitorBreach(monitor="tilt", value=15.0, threshold=12.0, t_s=0.5))
    search = {"id": "search", "tool": "explore", "inputs": {"object": "bottle"}, "gate": "explore_found"}
    mv = CALL("explore", hypotheses=[{"where": "behind me", "reason": "x", "likelihood": 0.5}], move={"kind": "back", "magnitude": 0.3})
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(search, REACH_NODE, END), mv, mv, CALL("report_infeasible", reason="x")],
                                            perceiver=fakes.FakePerceiver({"bottle": [None]}), ex=ex)  # fmt: skip
    assert loop.steps.explore_disp["bottle"] == pytest.approx(0.3) and len(loop.steps.explore_steps["bottle"]) == 1
    assert len([c for c in gen.calls if c["tool"] == "generate"]) == 1 and "IDENTICAL_RETRY" in brain.prompts[3].user


def test_identical_hand_retry_is_refused(tmp_path):
    grip = {"id": "grip", "tool": "hand", "inputs": {"hand": "right", "action": "grasp"}, "gate": "C4_closure"}
    out, loop, brain, *_ = run_loop(tmp_path, [plan(grip, END), CALL("hand"), CALL("hand"), CALL("report_infeasible", reason="x")])
    assert "NO_TACTILE" in brain.prompts[2].user and "IDENTICAL_RETRY" in brain.prompts[3].user
    assert len(loop.steps.d.hands.calls) == 1


def test_targets_go_stale_after_any_approved_motion(tmp_path):
    from agentic_humanoids.taskloop.interfaces import ExecutionResult

    class Errs(fakes.FakeExecutor):
        async def approve_and_stream(self, motion, summary, details=None, monitor=None):
            self.calls.append({"motion_id": motion.motion_id, "card": True, "moves_robot": True})
            return ExecutionResult(motion_id=motion.motion_id, approved=True, streamed=False, stop="error", note="ssh dropped")

    out, loop, *_ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"), CALL("report_infeasible", reason="x")],
                             ex=Errs())  # fmt: skip
    assert loop.steps.fresh == set() and loop.steps.n_motions == 1


def test_claude_brain_json_protocol_with_a_stub_backend():
    seen = {}

    class B:
        name, model = "stub", "m-1"

        def ask_text(self, system, prompt):
            seen["system"], seen["prompt"] = system, prompt
            return 'Sure.\n```json\n{"tool": "locate", "args": {"object": "bottle"}, "reasoning": "find it first"}\n```', {"model": "m-1"}

    from agentic_humanoids.taskloop.brain import BrainPrompt

    c = asyncio.run(ClaudeBrain(B()).decide(BrainPrompt(task="t", turn=0, user="Task: t")))
    assert (c.tool, c.args, c.reasoning, c.model) == ("locate", {"object": "bottle"}, "find it first", "m-1")
    assert seen["system"] == system_prompt() and '"name":"plan_graph"' in seen["system"]
    with pytest.raises(ValueError):
        parse_reply("no json here")


def test_loop_config_file_matches_model_defaults():
    assert load_loop_config() == LoopConfig()


def test_fakes_satisfy_the_protocols_the_loop_uses():
    for obj, proto in ((fakes.FakePerceiver(), Perceiver), (fakes.FakeStateReader(), StateReader), (fakes.FakeMotionGenerator(), MotionGenerator),
                       (fakes.FakeExecutor(), Executor), (fakes.FakeHandActuator(), HandActuator), (fakes.FakeUserAsker(), UserAsker)):
        assert isinstance(obj, proto)
