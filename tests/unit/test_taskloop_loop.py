"""Task loop (track L), dry runs on the taskloop fakes + a scripted Claude: no robot, camera, GPU or LLM.

Scenarios: invalid graph refused before any motion (R1); reach in 2 iterations with one IK correction (R4); explore
when not in view (hypothesis -> small step back -> found, R10 visual diff); monitor breach -> soft stop -> structured
failure to Claude (R8 / R6) or a safety stop; ambiguous detection -> settled by sensing, never asked (R9); rejection at
approval stops; identical retry refused (R12); infeasible before generating (R7); authored recovery replays without
Claude (R2); spent budgets start a new strategy, they never end the run (D5); gate log (R13); UI cards.

A scripted Claude whose script ends raises a non-retryable ``BrainError``: such a run ends as ``error`` ("the script
ended"), which is how these tests stop a run that the loop itself would never stop on a failure."""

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
from agentic_humanoids.taskloop.config import TaskloopConfig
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
             lidar=None, cfg=None, clock=None, state=None):
    ex = ex or fakes.FakeExecutor()
    gen = gen or fakes.FakeMotionGenerator()
    per = perceiver or fakes.FakePerceiver({"bottle": [BOTTLE]})
    asker = asker or fakes.FakeUserAsker()
    brain = ScriptedBrain(script)
    deps = LoopDeps(per, state or PalmByCards(ex, list(xs)), gen, ex, fakes.FakeHandActuator(), asker, brain, lidar=lidar)
    ev = LoopEvents(EventEmitter(sink, "r", strict=True), tmp_path) if sink is not None else None
    loop = TaskLoop(deps, tmp_path, cfg=cfg, lcfg=lcfg, events=ev, wall=lambda: 0.5, **({"clock": clock} if clock else {}))
    out = asyncio.run(loop.run("reach the bottle"))
    return out, loop, brain, ex, gen, per


def gen_tools(gen: fakes.FakeMotionGenerator) -> list[str]:
    return [c["tool"] for c in gen.calls]


# ------------------------------------------------------------------------------------------------ scenarios
def test_invalid_graph_is_refused_before_any_motion(tmp_path):
    bad_order = plan(REACH_NODE, FIND, END)                                   # reach before the bottle is located
    unknown = plan({"id": "fly", "tool": "fly_to", "inputs": {}}, END)
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [CALL("dc_motion", **REACH), bad_order, unknown])
    assert out.status == "error" and "script exhausted" in out.summary and loop.graph is None   # the script ended
    assert gen.calls == [] and ex.calls == []                                   # nothing generated, nothing streamed
    p = [x.user for x in brain.prompts]
    assert "declare the plan first" in p[1]
    assert "REFUSED" in p[2] and "UNPERCEIVED_OBJECT" in p[2] and "put a locate node of 'bottle' before" in p[2]   # how to fix it
    assert "UNKNOWN_TOOL" in p[3] and "ask_user" not in p[3]
    assert brain.prompts[1].allowed == ["plan_graph"]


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
    out, *_rest = run_loop(tmp_path, [plan(search, REACH_NODE, END), big], perceiver=per)
    gen, ex = _rest[3], _rest[2]
    assert gen.calls == [] and ex.calls == []
    assert "back 0.9 m exceeds max_step_m 0.5" in _rest[1].prompts[2].user


def test_monitor_breach_soft_stops_and_explains_to_claude(tmp_path):
    ex = fakes.FakeExecutor(breach=MonitorBreach(monitor="tilt", value=15.2, threshold=12.0, t_s=0.8, detail="pelvis roll"))
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion")], ex=ex)
    assert ex.soft_stops == ["tilt"] and out.status == "error"                # the robot stands: the run went on until the script ended
    last = brain.prompts[-1].user
    assert "FAIL motion_done [MONITOR_TILT]: tilt=15.2" in last and "tilt=12.0" in last and "likely: balance disturbed" in last
    assert "It FAILED on the last try" in last and brain.prompts[-1].allowed == ["dc_motion", "plan_graph", "reflect"]
    assert loop.status["reach"] == "failed" and loop.steps.fresh == set()    # the robot moved: targets are stale


def test_safety_stops_end_the_run_soft_stop_exit_fall_and_controller_fault(tmp_path):
    from agentic_humanoids.taskloop.interfaces import ExecutionResult

    script = [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"), CALL("dc_motion"), CALL("dc_motion"), CALL("dc_motion")]
    # 1. the breach stop was the controller's exit (Init needed again): nothing can continue
    ex = fakes.FakeExecutor(breach=MonitorBreach(monitor="tracking", value=0.9, threshold=0.5, t_s=0.8))
    lc = LoopConfig.model_validate({"safety": {"soft_stop_ends_run": "always"}})
    out, *_ = run_loop(tmp_path / "a", list(script), ex=ex, lcfg=lc)
    assert out.status == "safety_stop" and not out.success and "SAFETY STOP" in out.summary and out.turns == 3

    # 2. the IMU says the robot fell
    class Fallen:
        async def read(self):
            return RobotStateObs(stamp=0.0, q=[0.0] * 29, imu_rpy_rad=(1.2, 0.0, 0.0), palm_rb={"right": (0.3, -0.1, 0.8)})

    out, loop, *_ = run_loop(tmp_path / "b", list(script), state=Fallen())
    assert out.status == "safety_stop" and "fell" in out.summary
    assert [g["failure_code"] for g in loop.gate_log.read() if not g["passed"]] == ["FALL"]

    # 3. motions that cannot be sent at all, safety.max_executor_errors (3) in a row = a controller fault
    class Unsent(fakes.FakeExecutor):
        async def approve_and_stream(self, motion, summary, details=None, monitor=None):
            self.calls.append({"motion_id": motion.motion_id, "card": True, "moves_robot": True})
            return ExecutionResult(motion_id=motion.motion_id, approved=True, streamed=False, stop="error", note=f"not in walk mode {len(self.calls)}")

    class Wobbly(fakes.FakePerceiver):  # the bottle is re-located a little elsewhere each time: every retry is a changed request
        async def locate_rb(self, phrase, method=None, depth_source=None, min_score=None):
            r = await super().locate_rb(phrase, method, depth_source, min_score)
            return r.model_copy(update={"point_rb": (0.42 + 0.001 * len(self.calls), -0.10, 0.80)})

    ex = Unsent()
    out, loop, brain, *_ = run_loop(tmp_path / "c", list(script), ex=ex, perceiver=Wobbly({"bottle": [BOTTLE]}))
    assert out.status == "safety_stop" and "controller fault" in out.summary and len(ex.calls) == 3


def _cand(score: float, y: float) -> dict:
    return {"score": score, "point_rb": [0.42, y, 0.80], "extents_m": [0.07, 0.07, 0.20]}


def test_second_detection_of_the_same_object_is_merged_not_ambiguous(tmp_path):
    """The failed sim run's fear ("0.58 is low confidence, ask the user") made real: two close scores, one object."""
    dup = BOTTLE.model_copy(update={"confidence": 0.58, "second_score": 0.55, "n_candidates": 2, "evidence": {"candidates": [
        _cand(0.58, -0.10), {"score": 0.55, "point_rb": [0.40, -0.10, 0.82], "extents_m": [0.03, 0.06, 0.10]}]}})  # its upper part
    asker = fakes.FakeUserAsker(["never used"])
    out, loop, brain, ex, gen, per = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"), CALL("done")],
                                              perceiver=fakes.FakePerceiver({"bottle": [dup]}), asker=asker, xs=[PRE_X])  # fmt: skip
    assert out.status == "done" and asker.questions == [] and out.questions == 0
    c0 = loop.gate_log.read()[0]
    assert c0["passed"] and c0["measured"]["merged_same_object"] == 1 and c0["measured"]["second_score"] is None
    line = brain.prompts[2].user                                              # D2: the step line carries the gate verdict
    assert "gate C0_target_fresh PASS: score 0.58 >= min 0.15 (OWLv2 detector score, not a probability)" in line
    assert "1 duplicate detection(s) of the same object merged" in line
    assert all("ask_user" not in p.user and "ask_user" not in p.allowed for p in brain.prompts)


def test_two_distinct_objects_are_settled_by_sensing_never_by_asking(tmp_path):
    two = BOTTLE.model_copy(update={"confidence": 0.62, "second_score": 0.58, "n_candidates": 2,
                                    "evidence": {"candidates": [_cand(0.62, -0.10), _cand(0.58, 0.30)]}})  # two bottles 40 cm apart
    by_claude = BOTTLE.model_copy(update={"point_rb": (0.42, 0.30, 0.80), "confidence": 0.9, "method": "claude(box)+segment+deproject",
                                          "evidence": {"vlm_disagree": True, "vlm_iou": 0.0}})  # Claude: the one on the left

    class P(fakes.FakePerceiver):
        async def locate_rb(self, phrase, method=None, depth_source=None, min_score=None):
            self.calls.append({"tool": "locate_rb", "phrase": phrase, "method": method})
            return by_claude if method == "claude" else two

    asker = fakes.FakeUserAsker(["never used"])
    out, loop, brain, ex, gen, per = run_loop(tmp_path, [plan(FIND, END), CALL("locate"), CALL("done")], perceiver=P(), asker=asker)
    assert out.status == "done" and asker.questions == []
    assert [c["method"] for c in per.calls] == [None, None, "claude"]         # the frame, a second look, then Claude vision
    c0 = loop.gate_log.read()[0]
    assert c0["passed"] and c0["measured"]["resolved_by"].startswith("Claude vision") and loop.steps.targets["bottle"].point_rb[1] == 0.30

    # Claude's box on NEITHER detector candidate: nothing is guessed; C0 fails and the plan's recovery changes the viewpoint
    nowhere = by_claude.model_copy(update={"point_rb": (0.42, 0.75, 0.80)})

    class Q(P):
        def __init__(self):
            super().__init__()
            self.moved = False

        async def locate_rb(self, phrase, method=None, depth_source=None, min_score=None):
            self.calls.append({"tool": "locate_rb", "phrase": phrase, "method": method})
            return BOTTLE if self.moved else (nowhere if method == "claude" else two)

    per2 = Q()

    class Ex(fakes.FakeExecutor):
        async def approve_and_stream(self, motion, summary, details=None, monitor=None):
            per2.moved = True                                                 # from the new viewpoint only one bottle matches
            return await super().approve_and_stream(motion, summary, details, monitor)

    find = {**FIND, "recovery": [{"on": "ambiguous", "goto": "look", "max_times": 2}]}       # lower case, as Claude wrote it
    look = {"id": "look", "tool": "explore", "inputs": {"object": "bottle"}, "gate": "explore_found", "role": "recovery"}
    step = CALL("explore", hypotheses=[{"where": "the nearer one, seen from the side", "reason": "two match", "likelihood": 0.6}],
                move={"kind": "sidestep", "magnitude": 0.2})  # fmt: skip
    out, loop, brain, ex, gen, _ = run_loop(tmp_path / "b", [plan(find, REACH_NODE, look, END), CALL("locate"), step, CALL("dc_motion"),
                                                             CALL("done")], perceiver=per2, ex=Ex(), asker=asker, xs=[0.3, PRE_X, PRE_X])  # fmt: skip
    assert out.status == "done" and asker.questions == [], out.steps
    assert "[AMBIGUOUS]" in brain.prompts[2].user and "explore: one bounded move to another viewpoint" in brain.prompts[2].user
    assert brain.prompts[2].node_id == "look" and loop.status == {"find": "recovered", "look": "passed", "reach": "passed", "end": "passed"}


def test_ask_user_is_not_a_tool_unless_switched_on(tmp_path):
    from agentic_humanoids.taskloop.config import AutonomyCfg

    ask = {"id": "ask", "tool": "ask_user", "inputs": {"question": "which bottle?"}}
    find = {**FIND, "recovery": [{"on": "AMBIGUOUS", "goto": "ask", "max_times": 1}]}
    asker = fakes.FakeUserAsker(["the left one"])
    out, loop, brain, *_ = run_loop(tmp_path, [plan(find, ask, REACH_NODE, END), CALL("ask_user", question="which bottle?"),
                                               plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"), CALL("done")],
                                    asker=asker, xs=[PRE_X])  # fmt: skip
    assert out.status == "done" and asker.questions == []
    assert "ASK_USER_DISABLED" in brain.prompts[1].user and "use an explore recovery branch" in brain.prompts[1].user
    assert "ask_user is not available: there is nobody to ask" in brain.prompts[2].user
    assert "ask_user" not in system_prompt() and "nobody to ask" in system_prompt()
    on = TaskloopConfig(autonomy=AutonomyCfg(ask_user=True))                  # the opt-in switch
    out, loop, brain, *_ = run_loop(tmp_path / "b", [plan(FIND, REACH_NODE, END), CALL("ask_user", question="which bottle?"),
                                                     CALL("locate"), CALL("dc_motion"), CALL("done")], asker=asker, xs=[PRE_X], cfg=on)  # fmt: skip
    assert out.status == "done" and asker.questions == ["which bottle?"] and "ask_user" in brain.prompts[1].allowed
    assert "ask_user" in system_prompt(on)


def test_sim_auto_approve_never_answers_a_question(tmp_path):
    from agentic_humanoids.real.approval import ApprovalGate, write_answer
    from agentic_humanoids.taskloop.wiring import UiUserAsker

    sink = MemorySink()
    gate = ApprovalGate(EventEmitter(sink, "r"), tmp_path, poll_s=0.01, ui_url="", auto_approve="sim robot: auto-approved", auto_delay_s=0.0)

    async def go():
        assert await gate.ask_async("walk", {}, "walk 0.3 m", always=True) == (True, "sim robot: auto-approved")   # a motion card
        asker = UiUserAsker(gate)
        with pytest.raises(asyncio.TimeoutError):                             # the question waits for a person
            await asyncio.wait_for(asker.ask("Which box?", ["left", "right"]), 0.15)
        t = asyncio.get_running_loop().call_later(0.05, lambda: write_answer(tmp_path, "a2", "approved", "the left one"))
        ans = await asyncio.wait_for(asker.ask("Which box?", ["left", "right"]), 2.0)
        t.cancel()
        return ans

    assert asyncio.run(go()) == "the left one"
    asks = [e for e in sink.events if e.kind == "approval_request" and e.tool == "ask_user"]
    assert asks and "sim auto-approve never answers" in asks[0].details["answer"]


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


def test_infeasible_before_generating_is_explained_and_reflect_is_not_an_end(tmp_path):
    from agentic_humanoids.taskloop.config import AutonomyCfg

    gen = fakes.FakeMotionGenerator(feasible=False)
    long_reason = "out of reach " * 30                                        # 390 chars: clipped, never refused (D4)
    script = [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"),
              CALL("report_infeasible", reason=long_reason, gate="C2_pregrasp")]  # the old tool name = reflect now
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, script, gen=gen)
    assert gen_tools(gen) == ["feasibility"] and ex.calls == []
    assert "[INFEASIBLE]" in brain.prompts[3].user and "fake: out of reach" in brain.prompts[3].user
    assert out.status == "error" and out.strategies == 2                      # not an end: strategy 2 began, then the script ended
    assert "Claude's reflection: out of reach" in out.reflections[0] and "[INFEASIBLE]" in out.reflections[0]
    last = brain.prompts[-1]
    assert last.allowed == ["plan_graph"] and "NEW STRATEGY REQUIRED (strategy 2)" in last.user and "REFLECT" in last.user
    assert "fresh_look locate OK" in last.user and "refused" not in last.user.split("STRATEGY 1 ENDED")[1]
    capped = TaskloopConfig(autonomy=AutonomyCfg(max_strategies=1))           # the opt-in cap (unattended runs)
    out, *_ = run_loop(tmp_path / "b", list(script), gen=fakes.FakeMotionGenerator(feasible=False), cfg=capped)
    assert out.status == "strategy_cap" and not out.success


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


def test_refused_replies_start_a_new_strategy_they_never_end_the_run(tmp_path):
    out, loop, brain, *_ = run_loop(tmp_path, [CALL("run_python", code="x"), CALL("walk", dx_m=1, dy_m=0, dyaw_deg=0), CALL("fly")])
    assert out.status == "error" and len(brain.prompts) == 4 and out.strategies == 2     # ended by the script, not by the refusals
    assert "3 refused replies in a row" in out.reflections[0] and loop.invalid == 0


def test_spent_budget_resets_the_strategy_and_a_different_plan_succeeds(tmp_path):
    lc = LoopConfig.model_validate({"turns": {"max_turns": 3, "auto_advance": True}})
    other = {**REACH_NODE, "inputs": {**REACH, "text": "reach the bottle from slightly above with the right hand"}}
    again = {"tool": "plan_graph", "args": {"task": "reach the bottle", "reason": "try again", "nodes": [FIND, REACH_NODE, END]}}
    new = {"tool": "plan_graph", "args": {"task": "reach the bottle", "reason": "come from above", "nodes": [FIND, other, END]}}
    sink = MemorySink()
    script = [plan(FIND, REACH_NODE, END), CALL("dc_motion"), CALL("dc_motion"),     # strategy 1: the reach ends 20 cm off, retries unchanged
              again, new, CALL("done")]                                              # strategy 2: the same plan is refused, a new one works
    out, loop, brain, ex, gen, per = run_loop(tmp_path, script, xs=[0.3, PRE_X - 0.2, PRE_X], lcfg=lc, sink=sink)
    assert out.status == "done" and out.success and out.strategies == 2, out.steps
    assert "3 Claude turns used in this strategy" in out.reflections[0] and "ERROR_ABOVE_WINDOW" in out.reflections[0]
    p = [x.user for x in brain.prompts]
    assert "IDENTICAL_RETRY" in p[2] and "NEW STRATEGY REQUIRED (strategy 2)" in p[3] and brain.prompts[3].allowed == ["plan_graph"]
    assert "IDENTICAL_STRATEGY" in p[4] and "Budget of strategy 2: turn 2/3, replans 0/3" in p[4]      # counters restarted
    assert loop.graph.version == 2 and loop.graph.strategy == 2 and loop.graph.revisions[-1] == "strategy 2: come from above"
    assert out.replans == 0                                                   # a new strategy's plan is not a replan
    looks = [c for c in per.calls if c["tool"] == "locate_rb"]
    assert len(looks) >= 3                                                    # the fresh look of strategy 2 re-perceived from scratch
    assert {g["strategy"] for g in loop.gate_log.read()} == {1, 2}
    graphs = [e.data["graph"] for e in sink.events if e.kind == "tool_call_result" and e.data and "graph" in e.data]
    assert [g["version"] for g in graphs] == [1, 2] and graphs[1]["revisions"][-1].startswith("strategy 2")   # the Plan panel's label


def test_strategy_wall_clock_triggers_a_reset_not_an_end(tmp_path):
    t = [0.0]

    def late_locate(_p):
        t[0] = 5000.0                                                         # past retries.wall_clock_s (900 s) of strategy 1
        return CALL("locate")

    out, loop, brain, *_ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), late_locate], clock=lambda: t[0])
    assert out.status == "error" and out.strategies == 2 and "wall clock 900 s is spent" in out.reflections[0]
    assert loop.guard.elapsed_s() == 0.0 and loop.steps.guard is loop.guard   # the new strategy has its own clock and guard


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
    from agentic_humanoids.taskloop.config import AutonomyCfg
    from agentic_humanoids.taskloop.interfaces import TaskGraph, static_check

    to_end = {**REACH_NODE, "recovery": [{"on": "any", "goto": "end", "max_times": 1}]}
    grip = {"id": "grip", "tool": "hand", "inputs": {"hand": "right", "action": "grasp"}, "gate": "C4_closure", "role": "main"}
    skip = {**FIND, "recovery": [{"on": "any", "goto": "grip", "max_times": 1}]}
    search = {"id": "search", "tool": "explore", "inputs": {"object": "bottle"}, "gate": "explore_found", "role": "main"}
    jump = {**FIND, "recovery": [{"on": "any", "goto": "search", "max_times": 1}]}
    check = lambda *n, **kw: static_check(TaskGraph.model_validate({"task": "t", "nodes": list(n)}), **kw)  # noqa: E731
    codes = lambda *n, **kw: [i.code for i in check(*n, **kw)]  # noqa: E731
    assert "BAD_RECOVERY" in codes(FIND, to_end, END)
    assert codes(skip, REACH_NODE, grip, END) == ["FORWARD_EDGE_NO_PROOF"]    # a later main node that proves something else
    assert codes(jump, REACH_NODE, search, END) == ["RECOVERY_SKIPS_GATE"]    # the same fact, but the reach would be skipped
    assert all("Fix:" in i.message and '"role": "recovery"' in i.message for i in check(skip, REACH_NODE, grip, END) + check(jump, REACH_NODE, search, END))
    assert codes(FIND, REACH_NODE, END) == []
    ask = {"id": "ask", "tool": "ask_user", "inputs": {"question": "where is the bottle?"}}
    find_or_ask = {**FIND, "recovery": [{"on": "any", "goto": "ask", "max_times": 1}]}
    assert codes(find_or_ask, REACH_NODE, ask, END) == ["ASK_USER_DISABLED"]  # nobody to ask (autonomy.ask_user off)
    assert codes(find_or_ask, REACH_NODE, ask, END, cfg=TaskloopConfig(autonomy=AutonomyCfg(ask_user=True))) == []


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
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion")],
                                            perceiver=per, xs=[0.3, PRE_X - 0.05])  # fmt: skip
    assert gen_tools(gen) == ["feasibility", "generate"] and len(ex.calls) == 1        # no ik_correct, no regenerate
    assert "TARGET_NOT_REPERCEIVED" in brain.prompts[-1].user
    ok, *_r = run_loop(tmp_path / "b", [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"), CALL("done")],
                       perceiver=fakes.FakePerceiver({"bottle": [BOTTLE, None]}), xs=[PRE_X])  # fmt: skip
    assert ok.status == "done"                                                          # a stale target may confirm a pass
    # two candidates after the reach and no way to tell which is the bottle: not re-perceived (no correction, no question)
    two = BOTTLE.model_copy(update={"confidence": 0.62, "second_score": 0.58, "n_candidates": 2})
    out, loop, brain, ex, gen, _ = run_loop(tmp_path / "c", [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion")],
                                            perceiver=fakes.FakePerceiver({"bottle": [BOTTLE, two]}), xs=[0.3, PRE_X - 0.05])  # fmt: skip
    assert gen_tools(gen) == ["feasibility", "generate"] and "TARGET_NOT_REPERCEIVED" in brain.prompts[-1].user
    assert brain.prompts[-1].allowed == ["dc_motion", "plan_graph", "reflect"]
    # ... but with the candidates' positions the bottle is the one where it was (track_radius_m): the correction runs
    seen = two.model_copy(update={"point_rb": (0.42, 0.35, 0.80), "evidence": {"candidates": [_cand(0.62, 0.35), _cand(0.58, -0.10)]}})
    out, loop, brain, ex, gen, _ = run_loop(tmp_path / "d", [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion"), CALL("done")],
                                            perceiver=fakes.FakePerceiver({"bottle": [BOTTLE, seen]}), xs=[0.3, PRE_X - 0.05, PRE_X])  # fmt: skip
    assert out.status == "done" and gen_tools(gen) == ["feasibility", "generate", "ik_correct"]
    assert loop.steps.targets["bottle"].point_rb == (0.42, -0.10, 0.80)


def test_failed_explore_moves_count_and_identical_ones_are_refused(tmp_path):
    ex = fakes.FakeExecutor(breach=MonitorBreach(monitor="tilt", value=15.0, threshold=12.0, t_s=0.5))
    search = {"id": "search", "tool": "explore", "inputs": {"object": "bottle"}, "gate": "explore_found"}
    mv = CALL("explore", hypotheses=[{"where": "behind me", "reason": "x", "likelihood": 0.5}], move={"kind": "back", "magnitude": 0.3})
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, [plan(search, REACH_NODE, END), mv, mv],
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

    out, loop, *_ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("dc_motion")], ex=Errs())
    assert loop.steps.fresh == set() and loop.steps.n_motions == 1 and loop.steps.exec_errors == 1


# ------------------------------------------------------------------------------------------------ the 2026-12-18 sim run, replayed
#: Claude's first plan of the failed run ui_20261218_172016 (verbatim structure: recovery-only nodes in list order, ask_user
#: nodes, lower-case "on" codes, a walk with placeholder zeros)
RUN_V1 = [
    {"id": "locate_box", "tool": "locate", "inputs": {"object": "bottle", "method": "detect", "depth_source": "head_rgbd"},
     "gate": "C0_target_fresh", "recovery": [{"on": "not_found", "goto": "explore_box", "max_times": 3},
                                             {"on": "ambiguous", "goto": "ask_which_box", "max_times": 1},
                                             {"on": "low_confidence", "goto": "ask_which_box", "max_times": 1}]},
    {"id": "explore_box", "tool": "explore", "inputs": {"object": "bottle"}, "gate": "explore_found",
     "recovery": [{"on": "any", "goto": "ask_where_box", "max_times": 1}]},
    {"id": "ask_where_box", "tool": "ask_user", "inputs": {"question": "I cannot find the box. Where is it relative to me?"}},
    {"id": "ask_which_box", "tool": "ask_user", "inputs": {"question": "The box detection is ambiguous or low-confidence. Which box?"}},
    {"id": "lidar_corridor", "tool": "lidar", "inputs": {"reason": "check the walk corridor"}, "after": ["locate_box"]},
    {"id": "walk_closer", "tool": "walk", "inputs": {"dx_m": 0.0, "dy_m": 0.0, "dyaw_deg": 0.0, "reason": "values set once located"},
     "preconditions": ["target_fresh"], "gate": "C1_stance", "after": ["lidar_corridor"],
     "recovery": [{"on": "C1_stance", "goto": "relocate_box", "max_times": 2}]},
    {"id": "relocate_box", "tool": "locate", "inputs": {"object": "bottle", "method": "detect", "depth_source": "head_rgbd"},
     "gate": "C0_target_fresh", "after": ["walk_closer"], "recovery": [{"on": "any", "goto": "ask_which_box", "max_times": 1}]},
    {"id": "reach_box", "tool": "dc_motion", "inputs": {**REACH, "grasp_type": "power"},
     "preconditions": ["target_fresh", "stance_ok", "reachable", "hand_empty"], "gate": "C2_pregrasp", "after": ["relocate_box"],
     "recovery": [{"on": "C2_pregrasp", "goto": "ik_fix", "max_times": 2}]},
    {"id": "ik_fix", "tool": "ik_correct", "inputs": {"hand": "right", "object": "bottle"}, "gate": "C2_pregrasp",
     "recovery": [{"on": "any", "goto": "ask_reach_fail", "max_times": 1}]},
    {"id": "ask_reach_fail", "tool": "ask_user", "inputs": {"question": "My palm cannot reach the box. Retry or stop?"}},
    {"id": "finish", "tool": "done", "inputs": {"summary": "reached"}, "after": ["reach_box"]}]  # fmt: skip


def _without_asking(nodes: list[dict]) -> list[dict]:
    asks = {n["id"] for n in nodes if n["tool"] == "ask_user"}
    return [{**n, "recovery": [e for e in n.get("recovery", []) if e["goto"] not in asks]} for n in nodes if n["id"] not in asks]


def test_replay_of_the_failed_run_plan_semantics_d1_d6(tmp_path):
    from agentic_humanoids.taskloop.interfaces import TaskGraph, static_check

    issues = static_check(TaskGraph.model_validate({"task": "t", "nodes": RUN_V1}))
    by_code = {i.code: i.message for i in issues}                             # each with how to fix it
    assert sorted(i.code for i in issues) == ["ASK_USER_DISABLED"] * 3 + ["EMPTY_WALK", "FORWARD_EDGE_NO_PROOF"]
    assert "code computes the walk from the perceived point" in by_code["EMPTY_WALK"]
    assert "relocate_box does not prove what walk_closer checks" in by_code["FORWARD_EDGE_NO_PROOF"]
    v1 = _without_asking(RUN_V1)
    walk = v1[[n["id"] for n in v1].index("walk_closer")]
    walk["inputs"] = {"object": "bottle", "stance_for": "reach"}              # D6: filled by code from the located bottle
    walk["recovery"] = [{"on": "C1_stance", "goto": "walk_closer", "max_times": 2}]   # a retry (each leg re-locates first)
    g = TaskGraph.model_validate({"task": "t", "nodes": v1})
    assert static_check(g) == [] and g.recovery_only() == {"explore_box", "ik_fix"}     # D1: never run in order
    assert g.main_order() == ["locate_box", "lidar_corridor", "walk_closer", "relocate_box", "reach_box", "finish"]
    script = [{"tool": "plan_graph", "args": {"task": "reach the bottle", "nodes": v1}}, CALL("locate"), CALL("lidar"), CALL("walk"),
              CALL("locate"), CALL("dc_motion"), CALL("done")]  # fmt: skip
    out, loop, brain, ex, gen, _ = run_loop(tmp_path, script, xs=[PRE_X])
    assert out.status == "done", out.steps
    assert brain.prompts[2].node_id == "lidar_corridor"                       # after the locate PASSED: not explore_box (the run's bug)
    accepted = brain.prompts[1].user
    assert "EXECUTION ORDER:" in accepted and "locate_box --not_found x3--> explore_box:explore [branch: then locate_box counts as recovered" in accepted
    assert "reach_box --C2_pregrasp x2--> ik_fix:ik_correct [branch: then reach_box counts as recovered" in accepted
    assert loop.status.get("explore_box") is None and loop.status.get("ik_fix") is None
    assert "already at the reach stance: no walk" in " ".join(out.steps)      # the walk came from the located bottle, not from zeros

    # the bottle is not in view at first: the lower-case "not_found" edge fires the explore branch, then the plan goes on
    per = fakes.FakePerceiver({"bottle": [None, None, None, None, BOTTLE]})
    back = CALL("explore", hypotheses=[{"where": "behind me", "reason": "desk behind", "likelihood": 0.6}], move={"kind": "back", "magnitude": 0.3})
    out, loop, brain, ex, gen, _ = run_loop(tmp_path / "b", [script[0], CALL("locate"), back, *script[2:]], perceiver=per, xs=[0.3, PRE_X, PRE_X])
    assert out.status == "done" and loop.status["locate_box"] == "recovered" and loop.status["explore_box"] == "passed", out.steps
    assert brain.prompts[2].node_id == "explore_box" and "recovery branch after locate_box failed" in brain.prompts[2].user


def test_replay_of_the_failed_run_budgets_and_parsing_d3_d4(tmp_path):
    # D4: a reply with a second object after the first ("Extra data: line 1 column 533") is used, not refused
    two = '{"tool": "locate", "args": {"object": "bottle"}, "reasoning": "find it"}\n{"tool": "done", "args": {}}'
    assert parse_reply(two).tool == "locate" and parse_reply(two + " trailing prose {x}").args == {"object": "bottle"}
    # D3: refused plans and unchanged replans cost no replan; only an accepted, changed one counts
    bad = plan(REACH_NODE, END)
    same = {"tool": "plan_graph", "args": {"task": "reach the bottle", "reason": "reworded only", "nodes": [
        {**FIND, "id": "find_it"}, {**REACH_NODE, "id": "reach_it"}, {**END, "inputs": {"summary": "other words"}}]}}
    changed = {"tool": "plan_graph", "args": {"task": "reach the bottle", "reason": "pinch", "nodes": [
        FIND, {**REACH_NODE, "inputs": {**REACH, "grasp_type": "pinch"}}, END]}}
    out, loop, brain, *_ = run_loop(tmp_path, [plan(FIND, REACH_NODE, END), CALL("locate"), bad, same, changed])
    p = [x.user for x in brain.prompts]
    assert "a refused plan costs no replan" in p[3] and "REPLAN_NO_CHANGE" in p[4] and "ids and wording do not count" in p[4]
    assert "plan v2 accepted" in p[5] and "replans 1/3" in p[5] and out.replans == 1 and loop.graph.version == 2
    assert loop.status == {"find": "passed"}                                  # the unchanged, finished prefix stays finished


def test_identical_failures_require_a_changed_plan_not_a_question(tmp_path):
    grip = {"id": "grip", "tool": "hand", "inputs": {"hand": "right", "action": "grasp"}, "gate": "C4_closure"}
    left = {**grip, "inputs": {"hand": "left", "action": "grasp"}}
    script = [plan(grip, END), CALL("hand"), CALL("hand", closing=0.9), CALL("hand", closing=0.8), CALL("hand", closing=0.7),
              CALL("hand", closing=0.6), plan(grip, END), plan(left, END)]  # fmt: skip
    out, loop, brain, *_ = run_loop(tmp_path, script)
    p = brain.prompts
    assert "[IDENTICAL_FAILURES]" in p[5].user and "REPLAN REQUIRED: grip:" in p[5].user and p[5].allowed == ["plan_graph", "reflect"]
    assert "hand refused: a changed plan is required" in p[6].user            # the step may not simply be repeated
    assert "REPLAN_NO_CHANGE" in p[7].user                                    # nor the same plan
    assert "plan v2 accepted" in p[8].user and loop.must_replan is None and p[8].allowed == ["hand", "plan_graph", "reflect"]
    assert len(loop.steps.d.hands.calls) == 3 and out.questions == 0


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


def test_a_step_that_raises_is_a_failed_step_and_only_a_broken_component_ends_the_run(tmp_path):
    class Flaky(fakes.FakePerceiver):
        def __init__(self, fails: int) -> None:
            super().__init__({"bottle": [BOTTLE]})
            self.fails = fails

        async def locate_rb(self, phrase, method=None, depth_source=None, min_score=None):
            if self.fails > 0:
                self.fails -= 1
                raise RuntimeError("perception server closed the connection")
            return await super().locate_rb(phrase, method=method, depth_source=depth_source, min_score=min_score)

    # one crash: Claude reads STEP_ERROR like any failure, calls the node again, the task goes on to success
    script = [plan(FIND, REACH_NODE, END), CALL("locate"), CALL("locate"), CALL("dc_motion"), CALL("done")]
    out, loop, brain, *_ = run_loop(tmp_path / "a", script, perceiver=Flaky(1), xs=(PRE_X,))
    assert out.status == "done", out.summary
    first = [g for g in loop.gate_log.read() if g["node_id"] == "find"][0]
    assert first["failure_code"] == "STEP_ERROR" and "RuntimeError: perception server closed" in first["deciding"]["note"]
    assert "STEP_ERROR" in brain.prompts[2].user and loop.step_errors == 0
    # the same crash every time is a broken component, not a task failure: the run ends as `error` after
    # safety.max_step_errors in a row (3), never silently and never as "infeasible"
    script = [plan(FIND, REACH_NODE, END)] + [CALL("locate")] * 6
    out, loop, *_ = run_loop(tmp_path / "b", script, perceiver=Flaky(99))
    assert out.status == "error" and "3 steps in a row raised" in out.summary and "perception server" in out.summary
