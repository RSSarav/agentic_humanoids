"""The pick of a small box on the floor through the task loop, on a small fake world (no robot, camera, GPU or LLM).

The world keeps the robot's planar pose, the box (world frame, on the floor) and the palm; the fake perceiver sees the
box only inside a head-camera field of view, the fake executor moves the robot / palm / box the way the motion's spec
says, the fake hands load the fingers only when the palm is really at the box's grasp point. The grasp planner and
the motion kinds ``ground_reach`` / ``rise`` are the other tracks' interfaces (``taskloop.grasp_plan.plan_grasp``,
``vocab.MotionKind``): faked / widened here with their agreed names until those tracks merge.
"""

from __future__ import annotations

import asyncio
import math
import tempfile
from types import SimpleNamespace as N
from typing import Any, Literal

import pytest

from agentic_humanoids.taskloop import interfaces as I
from agentic_humanoids.taskloop import vocab
from agentic_humanoids.taskloop.brain import ScriptedBrain
from agentic_humanoids.taskloop.fakes import FakeMotionGenerator, FakeUserAsker
from agentic_humanoids.taskloop.graph import TaskGraph, static_check
from agentic_humanoids.taskloop.interfaces import ExecutionResult, NotFound, RobotStateObs, TargetObs
from agentic_humanoids.taskloop.loop import LoopDeps, TaskLoop
from agentic_humanoids.taskloop.loop_config import LoopConfig
from agentic_humanoids.taskloop.perceive.verify import check_lift
from agentic_humanoids.taskloop.steps import pick_stance

BOX = 0.055


@pytest.fixture(autouse=True)
def _pick_motion_kinds():
    """``ground_reach`` / ``rise`` are the reach track's ``MotionKind`` addition; widen the Literal until it lands."""
    if {"ground_reach", "rise"} <= set(vocab.MOTION_KINDS):
        yield
        return
    f = I.DCMotionSpec.model_fields["kind"]
    old = f.annotation
    f.annotation = Literal[tuple([*vocab.MOTION_KINDS, "ground_reach", "rise"])]  # type: ignore[assignment]
    I.DCMotionSpec.model_rebuild(force=True)
    yield
    f.annotation = old
    I.DCMotionSpec.model_rebuild(force=True)


class World:
    """Robot pose (x, y, yaw), box centre (world, z up from the floor), palm (world), hand state."""

    def __init__(self, box_xy=(0.6, 1.9), reach_errors=((0.04, 0.0, 0.0),), grasp_tol_m=0.012, fov_deg=35.0,
                 support_z=0.0) -> None:
        self.rx = self.ry = self.ryaw = 0.0
        self.box = [box_xy[0], box_xy[1], support_z + BOX / 2]  # on the floor (support 0) or on a table top
        self.palm: list[float] | None = None
        self.held = False
        self.crouched = False
        self.reach_errors = list(reach_errors)  # palm error (robot_base) of each ground_reach, in order (then 0)
        self.grasp_tol_m, self.fov = grasp_tol_m, math.radians(fov_deg)
        self.frame = 0
        self.weak = 0  # this many grasps close on the box without closure force (contact only): a C4 failure
        self.weak_now = False
        self.log: list[str] = []

    def to_rb(self, p) -> tuple[float, float, float]:
        dx, dy = p[0] - self.rx, p[1] - self.ry
        c, s = math.cos(self.ryaw), math.sin(self.ryaw)
        return (round(c * dx + s * dy, 6), round(-s * dx + c * dy, 6), round(p[2], 6))

    def to_w(self, p) -> list[float]:
        c, s = math.cos(self.ryaw), math.sin(self.ryaw)
        return [self.rx + c * p[0] - s * p[1], self.ry + s * p[0] + c * p[1], p[2]]

    def grasp_point_w(self) -> list[float]:
        return [self.box[0], self.box[1], self.box[2] + BOX / 2 - 0.01]  # top grasp: palm 1 cm below the top face

    def forces(self) -> list[float]:
        if self.weak_now:
            return [0.0, 0.0, 1.2, 1.2, 1.2, 0.0]  # touching (>= contact_force_n 1.0) but not closed (< closure_force_n 1.5)
        return [0.0, 0.0, 3.0, 3.0, 3.0, 0.0] if self.held else [0.0] * 6


class WorldPerceiver:
    def __init__(self, w: World) -> None:
        self.w, self.calls = w, []

    async def locate_rb(self, phrase, method=None, depth_source=None, min_score=None):
        self.calls.append(phrase)
        self.w.frame += 1
        p = self.w.to_rb(self.w.box)
        if p[0] <= 0 or abs(math.atan2(p[1], p[0])) > self.w.fov or math.hypot(p[0], p[1]) > 3.5:
            return NotFound(phrase=phrase, reason="not in the head camera's view", frame_id=f"f{self.w.frame}")
        return TargetObs(phrase=phrase, point_rb=p, extents_m=(BOX, BOX, BOX), confidence=0.6, frame_id=f"f{self.w.frame}", stamp=0.0)

    async def hypotheses(self, phrase, history):
        return []

    async def visual_diff(self, before, after):
        return "view changed"


class WorldState:
    def __init__(self, w: World) -> None:
        self.w = w

    async def read(self) -> RobotStateObs:
        palm = {"right": self.w.to_rb(self.w.palm)} if self.w.palm is not None else {"right": (0.3, -0.2, 0.9)}
        closing = [0.0, 0.0, 0.5, 0.5, 0.5, 0.0] if self.w.held else [0.0] * 6
        return RobotStateObs(stamp=0, q=[0.0] * 29, palm_rb=palm, hand_force_n={"right": self.w.forces()}, hand_angles={"right": closing})


class WorldExecutor:
    """Plays a motion on the world: walks / turns move the base, a ground reach puts the palm at the goal (+ the
    scripted error), an IK correction puts it on the grasp point, a rise lifts the palm (and the box if held)."""

    def __init__(self, w: World) -> None:
        self.w, self.calls = w, []

    async def approve_and_stream(self, motion, summary, details=None, monitor=None) -> ExecutionResult:
        s, w = motion.spec, self.w
        self.calls.append((s.kind, motion.source, summary))
        if s.kind == "walk" or s.kind == "explore":
            wk = s.walk or I.WalkSpec()
            dyaw = wk.dyaw_deg + (s.explore.magnitude if s.explore is not None and s.explore.kind == "turn" else 0.0)
            w.ryaw += math.radians(dyaw)
            p = w.to_w((wk.dx_m, wk.dy_m, 0.0))
            w.rx, w.ry = p[0], p[1]
        elif s.kind == "ground_reach" and motion.source == "dreamcontrol":
            e = w.reach_errors.pop(0) if w.reach_errors else (0.0, 0.0, 0.0)
            g = s.goal_rb()
            w.palm, w.crouched = w.to_w((g[0] + e[0], g[1] + e[1], g[2] + e[2])), True
        elif motion.source == "ik_correction":
            w.palm = w.grasp_point_w()
        elif s.kind == "rise":
            w.crouched = False
            if w.palm is not None:
                w.palm[2] = 0.65
            if w.held:
                w.box[2] = 0.65 - BOX / 2 + 0.01
        return ExecutionResult(motion_id=motion.motion_id, approved=True, streamed=True, completed=True, duration_s=1.0)

    async def soft_stop(self, reason: str) -> None:
        pass


class WorldHands:
    def __init__(self, w: World) -> None:
        self.w, self.calls = w, []

    async def approve_and_act(self, cmd, summary) -> ExecutionResult:
        w = self.w
        self.calls.append(cmd)
        w.weak_now = False
        if cmd.action in ("grasp", "close"):
            w.held = w.palm is not None and math.dist(w.palm, w.grasp_point_w()) <= w.grasp_tol_m
            if w.held and w.weak > 0:  # the fingers touch the box but do not hold it
                w.weak, w.held, w.weak_now = w.weak - 1, False, True
        else:
            w.held = False
        return ExecutionResult(motion_id=f"hand{len(self.calls)}", approved=True, streamed=True, completed=True)


def planner_for(feasible: bool = True, by_side: bool = False):
    """A fake grasp planner with the agreed GraspPlan fields: a top grasp 1 cm below the top face; the right hand, or
    with ``by_side`` the hand on the box's side unless ``hand`` pins it (like ``grasp_plan.plan_grasp``)."""

    calls: list[tuple[TargetObs, str | None]] = []

    def plan(t: TargetObs, hand: str | None = None) -> Any:
        calls.append((t, hand))
        top = t.point_rb[2] + (t.extents_m or (0, 0, 0))[2] / 2
        h = hand or (("left" if t.point_rb[1] > 0 else "right") if by_side else "right")
        return N(feasible=feasible, reason="fits" if feasible else "aperture 0.30 m > 0.09 m", hand=h, grasp_type="top",
                 approach="top", grasp_point_rb=(t.point_rb[0], t.point_rb[1], round(top - 0.01, 6)), palm_yaw_rad=0.0,
                 standoff_m=0.03, aperture_needed_m=0.065, aperture_max_m=0.09,
                 close_targets={"thumb": 100, "index": 100, "middle": 100}, expected_contacts=["thumb", "index", "middle"])  # fmt: skip

    plan.calls = calls  # type: ignore[attr-defined]
    return plan


PLAN = {"task": "pick up the box", "nodes": [
    {"id": "find", "tool": "locate", "inputs": {"object": "box"}, "gate": "C0_target_fresh",
     "recovery": [{"on": "NOT_FOUND", "goto": "search", "max_times": 1}]},
    {"id": "search", "tool": "explore", "inputs": {"object": "box"}, "gate": "explore_found",
     "recovery": [{"on": "explore_found", "goto": "search", "max_times": 3}]},
    {"id": "grasp", "tool": "grasp_plan", "inputs": {"object": "box"}, "gate": "grasp_planned"},
    {"id": "approach", "tool": "walk", "inputs": {"object": "box", "stance_for": "ground_reach"}, "gate": "C1_stance",
     "recovery": [{"on": "C1_stance", "goto": "approach", "max_times": 2}]},
    {"id": "reach", "tool": "ground_reach", "inputs": {"object": "box"}, "preconditions": ["grasp_planned"], "gate": "C2_pregrasp"},
    {"id": "grip", "tool": "hand", "inputs": {"hand": "right", "action": "grasp", "object": "box"}, "gate": "C4_closure",
     "recovery": [{"on": "any", "goto": "grasp", "max_times": 2}]},
    {"id": "lift", "tool": "rise", "inputs": {"object": "box", "hand": "right"}, "gate": "C5_lift",
     "recovery": [{"on": "C5_lift", "goto": "grasp", "max_times": 1}]},
    {"id": "end", "tool": "done", "inputs": {"summary": "holding the box off the floor"}}]}  # fmt: skip
EXPLORE = {"tool": "explore", "args": {"hypotheses": [{"where": "to my left", "reason": "not in front", "likelihood": 0.6}],
                                       "move": {"kind": "turn", "magnitude": 60}}}  # fmt: skip


class ReachLimitsGenerator(FakeMotionGenerator):
    """R7 like the reach track's ground_reach limits (``motion.feasibility.ground_reach_limits``: grasp z within
    [0.20, 0.45] m, the right hand only); everything else as the fake."""

    async def feasibility(self, spec, state=None):
        if spec.kind != "ground_reach":
            return await super().feasibility(spec, state)
        self.calls.append({"tool": "feasibility", "spec": spec})
        z, why = spec.goal_rb()[2], []
        if z < 0.20:
            why.append(f"ground_reach: grasp z {z:.2f} m below min_grasp_z_m 0.2 (a lower object needs a table)")
        if spec.hand != "right":
            why.append("ground_reach: the right hand only (pick_ground)")
        return I.FeasibilityReport(ok=not why, reachable=not why, reasons=why)


def _loop(w: World, brain_calls: list[dict[str, Any]], planner=None, generator=None):
    lcfg = LoopConfig()
    lcfg.pick.lift_sustain_interval_s = 0.0
    deps = LoopDeps(WorldPerceiver(w), WorldState(w), generator or FakeMotionGenerator(), WorldExecutor(w), WorldHands(w), FakeUserAsker(),
                    ScriptedBrain(brain_calls), grasp_planner=planner or planner_for())  # fmt: skip
    return TaskLoop(deps, tempfile.mkdtemp(), lcfg=lcfg), deps


def _rest(*tools: str) -> list[dict[str, Any]]:
    return [{"tool": t, "args": {}} for t in tools]


def test_pick_box_on_floor_search_locate_plan_walk_reach_grasp_lift() -> None:
    w = World()
    loop, deps = _loop(w, [{"tool": "plan_graph", "args": PLAN}, *_rest("locate"), EXPLORE, *_rest("grasp_plan", "walk", "ground_reach", "hand", "rise", "done")])
    out = asyncio.run(loop.run("pick up the box"))
    assert out.status == "done" and out.success, out.summary
    kinds = [(k, src) for k, src, _ in deps.executor.calls]
    assert kinds[0] == ("explore", "dreamcontrol")  # the search turn
    assert ("ground_reach", "dreamcontrol") in kinds and ("ground_reach", "ik_correction") in kinds and kinds[-1][0] == "rise"
    walks = [k for k in kinds if k[0] == "walk"]
    assert len(walks) >= 2  # turn to face it + translation leg(s) (the box was ~2 m away, legs <= walk.max_distance_m)
    assert w.held and w.box[2] > 0.5  # the box really rose with the hand in the fake world
    grasp = deps.hands.calls[-1]
    assert grasp.close_targets == {"thumb": 100, "index": 100, "middle": 100} and grasp.grasp_type == "top"
    verdicts = {(g["gate_id"], g["passed"]) for g in loop.gate_log.read()}
    assert {("grasp_planned", True), ("C3_contact", True), ("C4_closure", True), ("C5_lift", True), ("C2_pregrasp", True)} <= verdicts
    c5 = [g for g in loop.gate_log.read() if g["gate_id"] == "C5_lift"][-1]
    assert c5["measured"]["rise_m"] > 0.5 and c5["secondary"][0]["source"] == "head_rgbd_lift"


def test_missed_grasp_backs_off_replans_and_retries_with_a_change() -> None:
    w = World(reach_errors=[(0.0, 0.0, 0.015), (0.0, 0.0, 0.005)])  # 1.5 cm high: passes C2 (2 cm) but the fingers miss
    loop, deps = _loop(w, [{"tool": "plan_graph", "args": PLAN}, *_rest("locate"), EXPLORE, *_rest("grasp_plan", "walk", "ground_reach", "hand", "rise", "done")])
    out = asyncio.run(loop.run("pick up the box"))
    assert out.status == "done", out.summary
    log = loop.gate_log.read()
    c3 = [g for g in log if g["gate_id"] == "C3_contact"]
    assert [g["passed"] for g in c3] == [False, True] and c3[0]["failure_code"] in ("NO_CONTACT", "MISSING_CONTACTS")
    acts = [c.action for c in deps.hands.calls]
    assert acts == ["grasp", "open", "grasp"]  # back-off opened the hand
    reaches = [c for c in deps.generator.calls if c["tool"] == "generate" and c["spec"].kind == "ground_reach"]
    assert len(reaches) == 2 and reaches[1]["spec"].seed == 1
    assert reaches[1]["spec"].target_rb[2] == pytest.approx(reaches[0]["spec"].target_rb[2] - 0.01, abs=2e-3)  # R12: lowered 1 cm
    rises = [k for k, _, s in deps.executor.calls if k == "rise"]
    assert len(rises) == 2  # stand up empty after the miss, then the lift


def test_infeasible_grasp_is_never_forced_and_never_asked() -> None:
    w = World(box_xy=(1.5, 0.2))
    loop, deps = _loop(w, [{"tool": "plan_graph", "args": PLAN}, *_rest("locate"), EXPLORE, *_rest("grasp_plan"),
                           {"tool": "ground_reach", "args": {}}, {"tool": "reflect", "args": {"reason": "the box is wider than the hand opens"}}],
                       planner=planner_for(feasible=False))  # fmt: skip
    out = asyncio.run(loop.run("pick up the box"))
    assert out.status == "error" and out.strategies == 2      # no terminal 'infeasible': strategy 2 began, then the script ended
    assert not any(k == "ground_reach" for k, _, _ in deps.executor.calls) and not deps.hands.calls
    assert any(g["failure_code"] == "GRASP_INFEASIBLE" for g in loop.gate_log.read())
    assert deps.asker.questions == [] and all("ask_user" not in p.user for p in deps.brain.prompts)
    assert "GRASP_INFEASIBLE" in out.reflections[0] and "the box is wider than the hand opens" in out.reflections[0]


def test_c5_needs_the_camera_too_and_never_drops_a_held_box() -> None:
    from agentic_humanoids.taskloop.steps import Steps

    w = World(box_xy=(0.4, -0.15))
    lcfg = LoopConfig()
    lcfg.pick.lift_sustain_interval_s = 0.0
    hands = WorldHands(w)
    st = Steps(WorldPerceiver(w), WorldState(w), FakeMotionGenerator(), WorldExecutor(w), hands, lcfg=lcfg, grasp_planner=planner_for())
    st.pick_ref["box"] = asyncio.run(WorldPerceiver(w).locate_rb("box"))
    w.held, st.holding["right"] = True, True  # force on the fingers, but the box is still on the floor (e.g. snagged)
    w.palm = w.grasp_point_w()
    node = I.SubtaskNode(id="lift", tool="rise", gate="C5_lift")
    r = asyncio.run(st.eval_gate(None, "rise", node, "C5_lift", "box", None, "stood up", hand="right"))
    assert not r.ok and r.gate.overridden and r.gate.failure_code == "NOT_LIFTED"
    assert not hands.calls  # held: never opened at height by the loop


def test_static_check_pick_rules() -> None:
    g = TaskGraph.model_validate({"task": "t", "nodes": [
        {"id": "find", "tool": "locate", "inputs": {"object": "box"}, "gate": "C0_target_fresh"},
        {"id": "reach", "tool": "ground_reach", "inputs": {"object": "box"}, "gate": "C2_pregrasp"},
        {"id": "lift", "tool": "rise", "inputs": {"object": "box"}, "gate": "C5_lift"}]})  # fmt: skip
    codes = [i.code for i in static_check(g)]
    assert codes.count("GRASP_NOT_PLANNED") == 2 and "RISE_WITHOUT_GRASP" in codes
    assert static_check(TaskGraph.model_validate(PLAN)) == []


def test_pick_stance_and_lift_check_numbers() -> None:
    ok, want, d, (dx, dy) = pick_stance((1.9, 0.4, 0.045), "ground_reach", "right", LoopConfig())
    assert not ok and want == (0.35, -0.15) and (dx, dy) == (1.55, 0.55)
    b = TargetObs(phrase="box", point_rb=(0.4, -0.15, 0.0275), extents_m=(BOX,) * 3, confidence=0.6, frame_id="a", stamp=0)
    assert check_lift(b, b.model_copy(update={"point_rb": (0.4, -0.15, 0.06)}), 0.05).code == "NOT_LIFTED"


FULL = [{"tool": "plan_graph", "args": PLAN}, *_rest("locate"), EXPLORE, *_rest("grasp_plan", "walk", "ground_reach", "hand", "rise", "done")]


def test_floor_grasp_below_the_measured_reach_is_reported_before_any_walk() -> None:
    w = World()  # 5.5 cm box on the floor: the top grasp at 4.5 cm is below the ground reach's 0.20 m
    gen = ReachLimitsGenerator()
    loop, deps = _loop(w, list(FULL[:4]), generator=gen)
    out = asyncio.run(loop.run("pick up the box"))
    assert out.status == "error" and "script exhausted" in out.summary  # the loop itself did not stop: the script ended
    assert [k for k, _, _ in deps.executor.calls] == ["explore"]  # the search turn only: no walk, no reach, no hand
    assert not deps.hands.calls
    log = [g for g in loop.gate_log.read() if g["gate_id"] == "grasp_planned"]
    assert log and log[-1]["failure_code"] == "GRASP_UNREACHABLE" and "min_grasp_z_m" in log[-1]["deciding"]["note"]
    # both hands tried, each at its own pick stance, before the failure goes to Claude
    assert [g["measured"]["probe_rb"][:2] for g in log] == [[0.35, -0.15], [0.35, 0.15]]
    last = deps.brain.prompts[-1]
    assert "[GRASP_UNREACHABLE]" in last.user and "never force a reach" in last.user and "ask" not in last.user.split("[GRASP_UNREACHABLE]")[1][:400]
    assert last.allowed == ["grasp_plan", "plan_graph", "reflect"] and loop.must_replan is None and deps.asker.questions == []


class DuplicateDetections(WorldPerceiver):
    """The 2026-12-18 sim run's view: the box at 0.58, plus a second detection of the SAME box (its front face)."""

    async def locate_rb(self, phrase, method=None, depth_source=None, min_score=None):
        t = await super().locate_rb(phrase, method, depth_source, min_score)
        if isinstance(t, NotFound):
            return t
        p = t.point_rb
        face = [round(p[0] - 0.015, 4), p[1], p[2]]
        return t.model_copy(update={"confidence": 0.58, "second_score": 0.55, "n_candidates": 2, "evidence": {"candidates": [
            {"score": 0.58, "point_rb": list(p), "extents_m": [BOX] * 3}, {"score": 0.55, "point_rb": face, "extents_m": [0.02, BOX, BOX]}]}})  # fmt: skip


def test_replay_of_the_failed_run_duplicate_detection_and_c4_miss_recover_without_asking() -> None:
    """(g) the failed run's situation: the box detected twice at about 0.58 (old loop: "low confidence / ambiguous" ->
    ask_user x4 -> infeasible), then a grasp that fails C4. Now: one object (merged), authored recovery, zero questions."""
    w = World()
    w.weak = 1  # the first grasp touches the box but does not close on it
    loop, deps = _loop(w, list(FULL))
    deps.perceiver = loop.steps.d.perceiver = DuplicateDetections(w)
    out = asyncio.run(loop.run("pick up the box"))
    assert out.status == "done" and out.success and out.strategies == 1, out.steps
    assert deps.asker.questions == [] and out.questions == 0
    assert all("ask_user" not in p.allowed and "ask_user" not in p.user for p in deps.brain.prompts)
    log = loop.gate_log.read()
    c0 = [g for g in log if g["gate_id"] in ("C0_target_fresh", "explore_found") and g["passed"]]
    assert c0 and all(g["measured"]["merged_same_object"] == 1 and g["measured"]["second_score"] is None for g in c0)
    assert not [g for g in log if g["failure_code"] in ("AMBIGUOUS", "LOW_CONFIDENCE")]
    c4 = [(g["passed"], g["failure_code"]) for g in log if g["gate_id"] == "C4_closure"]
    assert c4 == [(False, "NO_CLOSURE_FORCE"), (True, None)]
    assert [c.action for c in deps.hands.calls] == ["grasp", "open", "grasp"]  # backed off, then a changed retry (R12)
    reaches = [c["spec"] for c in deps.generator.calls if c["tool"] == "generate" and c["spec"].kind == "ground_reach"]
    assert len(reaches) == 2 and reaches[1].seed == 1 and reaches[1].target_rb[2] < reaches[0].target_rb[2]
    text = "\n".join(out.steps)
    assert "gate explore_found PASS: score 0.58 >= min 0.15 (OWLv2 detector score, not a probability)" in text   # D2
    assert "recovery edge grip --any--> grasp (1/2): replay the main path from grasp to grip" in text
    assert w.held and w.box[2] > 0.5


def test_a_strategy_reset_while_crouched_opens_the_hand_and_stands_up_first() -> None:
    no_edge = {**PLAN, "nodes": [{**n, "recovery": []} if n["id"] == "grip" else n for n in PLAN["nodes"]]}
    head = [{"tool": "plan_graph", "args": no_edge}, *_rest("locate"), EXPLORE, *_rest("grasp_plan", "walk", "ground_reach", "hand")]
    reflect = {"tool": "reflect", "args": {"reason": "this top grasp does not work", "gate": "C4_closure", "next": "re-approach"}}
    # 1. the grasp missed and the robot is still crouched: the reset stands it up for the fresh look
    w = World()
    w.weak = 9  # every grasp touches but never closes
    loop, deps = _loop(w, [*head, reflect, {"tool": "plan_graph", "args": {**no_edge, "reason": "the same plan, other words"}}])
    loop.lcfg.pick.back_off_on_miss = False  # leave the robot crouched after the miss
    out = asyncio.run(loop.run("pick up the box"))
    assert out.strategies == 2 and out.status == "error"
    assert [c.action for c in deps.hands.calls] == ["grasp"]  # not holding: nothing to open
    assert [k for k, _, _ in deps.executor.calls][-1] == "rise" and not any(loop.steps.crouched.values())
    assert "IDENTICAL_STRATEGY" in deps.brain.prompts[-1].user  # the same plan again is not a new strategy
    assert "fresh_look locate OK" in deps.brain.prompts[-2].user and loop.steps.targets  # re-perceived from scratch
    # 2. crouched AND holding: the hand opens first (the box stays on its support), then the robot stands up
    w = World()
    loop, deps = _loop(w, [*head, reflect])
    out = asyncio.run(loop.run("pick up the box"))
    assert [c.action for c in deps.hands.calls] == ["grasp", "open"] and not any(loop.steps.holding.values())
    assert [k for k, _, _ in deps.executor.calls][-1] == "rise" and w.box[2] < 0.1  # never lifted, never dropped from height


def test_grasp_plan_switches_to_the_hand_the_ground_reach_can_use() -> None:
    from agentic_humanoids.taskloop.steps import Steps

    w = World(box_xy=(1.2, 0.3), support_z=0.30)  # box left of the robot on a 0.30 m table
    planner = planner_for(by_side=True)
    st = Steps(WorldPerceiver(w), WorldState(w), ReachLimitsGenerator(), WorldExecutor(w), WorldHands(w), grasp_planner=planner)
    r = asyncio.run(st.grasp_plan(None, I.SubtaskNode(id="g", tool="grasp_plan", gate="grasp_planned"), {"object": "box"}))
    assert r.ok and st.grasp["box"].hand == "right" and "left hand's ground reach is not feasible" in r.text
    # each hand: the plan on the view, then the plan of the box AT the pick stance (what the reach is probed with)
    assert [h for _, h in planner.calls] == [None, "left", "right", "right"]
    at_stance = planner.calls[1][0].point_rb
    assert at_stance[:2] == pytest.approx(LoopConfig().pick.stance_rb["ground_reach"]["left"], abs=1e-6)
    verdicts = [(g["passed"], g["failure_code"]) for g in st.gate_log.read() if g["gate_id"] == "grasp_planned"]
    assert verdicts == [(False, "GRASP_UNREACHABLE"), (True, None)]
    # a re-plan on a fresh view keeps the pinned hand even where the box would be on the left
    asyncio.run(st._fresh_plan(None, "walk", "w", "box"))
    assert planner.calls[-1][1] == "right"


def test_pick_box_on_a_low_table_with_the_reach_limits() -> None:
    w = World(support_z=0.30)
    planner = planner_for(by_side=True)
    loop, deps = _loop(w, list(FULL), planner=planner, generator=ReachLimitsGenerator())
    out = asyncio.run(loop.run("pick up the box"))
    assert out.status == "done" and out.success, out.summary
    reach = [c["spec"] for c in deps.generator.calls if c["tool"] == "generate" and c["spec"].kind == "ground_reach"][0]
    assert reach.hand == "right" and reach.target_rb[2] >= 0.20
    assert w.held and w.box[2] > 0.5
    c5 = [g for g in loop.gate_log.read() if g["gate_id"] == "C5_lift"][-1]
    assert c5["passed"] and c5["measured"]["rise_m"] > 0.05


def test_turn_in_place_is_an_explore_turn_and_rise_starts_from_the_measured_joints() -> None:
    w = World()
    loop, deps = _loop(w, list(FULL))
    asyncio.run(loop.run("pick up the box"))
    gens = [c["spec"] for c in deps.generator.calls if c["tool"] == "generate"]
    walk_turns = [s for s in gens if s.kind == "walk" and s.walk and s.walk.dyaw_deg]
    assert not walk_turns  # the planner walk backend refuses turns: a facing turn is a planner turn in place
    faces = [s for s in gens if s.kind == "explore" and s.explore.reason == "turn in place (walk)"]
    assert faces and abs(faces[0].explore.magnitude) > LoopConfig().pick.face_turn_deg
    rise = [s for s in gens if s.kind == "rise"][-1]
    if "start_q_mj" in I.DCMotionSpec.model_fields:  # the reach track's field: the stand-up starts where the robot is
        assert rise.start_q_mj is not None and len(rise.start_q_mj) == 29


# ---------------------------------------------------------------- the grasp / reach tracks' real interfaces
TIP = (0.1953, 0.0486, 0.028)  # the plan's pinch centre in the wrist frame (the reach track's side-pinch example)
SIDE_R = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]  # fingers forward, palm y to the right
PRESHAPE, SQUEEZE, FORCE_SET = [700, 700, 700, 700, 800, 0], [180, 180, 180, 180, 144, 0], [601] * 6
PINCH_DZ = 0.0015  # pinch height above the box centre (the plan's floor-clearance minimum)


def side_pinch_planner(expected=("thumb", "index", "middle")):
    """A plan shaped like the grasp track's ``GraspPlan`` for the floor box: a side pinch at the plan's minimum grasp
    height, register names ``pinky`` / ``thumb_bend`` / ``thumb_rot``, the wrist pose that puts the pinch centre on the
    grasp point, pre-shape / squeeze / force-set registers."""

    def plan(t: TargetObs, hand: str | None = None) -> Any:
        gp = (t.point_rb[0], t.point_rb[1], round(t.point_rb[2] + PINCH_DZ, 6))
        wrist = tuple(gp[i] - sum(SIDE_R[i][j] * TIP[j] for j in range(3)) for i in range(3))
        return N(feasible=True, reason="side pinch across 0.055 m", hand=hand or "right", grasp_type="pinch", approach="side",
                 grasp_point_rb=gp, palm_yaw_rad=-math.pi / 2, approach_yaw_rad=0.0, standoff_m=0.08, aperture_needed_m=0.055,
                 aperture_max_m=0.09, expected_contacts=list(expected), wrist_pos_rb=wrist, wrist_rot_rb=SIDE_R,
                 close_targets=dict(zip(("pinky", "ring", "middle", "index", "thumb_bend", "thumb_rot"), [400, 400, 400, 400, 520, 0])),
                 preshape_registers=PRESHAPE, squeeze_registers=SQUEEZE, force_set_registers=FORCE_SET,
                 checks={"grasp_z_min_m": gp[2]})  # fmt: skip

    return plan


class PinchWorld(World):
    """The world of a side pinch: ``palm`` is the palm CENTRE (what FK measures); the pinch centre is ``pinch_off``
    away from it (the planned wrist orientation x (tip - palm offset))."""

    pinch_off = (0.0, 0.0, 0.0)

    def grasp_point_w(self) -> list[float]:
        return [self.box[0], self.box[1], self.box[2] + PINCH_DZ]

    def pinch_w(self) -> list[float] | None:
        return None if self.palm is None else [a + b for a, b in zip(self.palm, self.to_w_vec(self.pinch_off))]

    def to_w_vec(self, v) -> list[float]:
        c, s = math.cos(self.ryaw), math.sin(self.ryaw)
        return [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]


class PinchExecutor(WorldExecutor):
    """A ground reach puts the spec's HAND POINT (``grasp_tip_m``) on the goal, like the reach track's generator: the
    palm centre then sits ``R (palm_offset - tip)`` away from it."""

    def __init__(self, w: PinchWorld, palm_off) -> None:
        super().__init__(w)
        self.palm_off = palm_off

    async def approve_and_stream(self, motion, summary, details=None, monitor=None) -> ExecutionResult:
        s, w = motion.spec, self.w
        tip, R = getattr(s, "grasp_tip_m", None), getattr(s, "wrist_rot_rb", None)
        if s.kind != "ground_reach" or tip is None or R is None:
            return await super().approve_and_stream(motion, summary, details, monitor)
        self.calls.append((s.kind, motion.source, summary))
        off = tuple(sum(R[i][j] * (self.palm_off[j] - tip[j]) for j in range(3)) for i in range(3))  # palm centre - pinch centre
        w.pinch_off = tuple(-x for x in off)
        if motion.source == "ik_correction":
            pinch = w.to_rb(w.grasp_point_w())
        else:
            e = w.reach_errors.pop(0) if w.reach_errors else (0.0, 0.0, 0.0)
            pinch = tuple(a + b for a, b in zip(s.goal_rb(), e))
        w.palm, w.crouched = w.to_w(tuple(a + b for a, b in zip(pinch, off))), True
        return ExecutionResult(motion_id=motion.motion_id, approved=True, streamed=True, completed=True, duration_s=1.0)


class PinchHands(WorldHands):
    async def approve_and_act(self, cmd, summary) -> ExecutionResult:
        w = self.w
        self.calls.append(cmd)
        w.weak_now = False
        if cmd.action in ("grasp", "close"):  # the fingers hold only when the PINCH centre is at the box's grasp point
            w.held = w.palm is not None and math.dist(w.pinch_w(), w.grasp_point_w()) <= w.grasp_tol_m
        else:
            w.held = False
        return ExecutionResult(motion_id=f"hand{len(self.calls)}", approved=True, streamed=True, completed=True)


@pytest.fixture
def reach_track_spec(monkeypatch):
    """``DCMotionSpec`` with the reach track's planned-grasp fields (``interfaces.py`` on wave9/fp-reach), until it merges."""
    from agentic_humanoids.taskloop import steps

    if "grasp_tip_m" in I.DCMotionSpec.model_fields:
        return I.DCMotionSpec

    class Spec(I.DCMotionSpec):
        palm_yaw_rad: float | None = None
        approach_yaw_rad: float | None = None
        approach: Literal["top", "side"] | None = None
        wrist_rot_rb: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None = None
        grasp_tip_m: tuple[float, float, float] | None = None
        start_q_mj: tuple[float, ...] | None = None

    monkeypatch.setattr(steps, "DCMotionSpec", Spec)
    return Spec


def _pinch_loop(w: PinchWorld, calls, planner=None):
    from agentic_humanoids.taskloop.perceive.kinematics import palm_offsets

    lcfg = LoopConfig()
    lcfg.pick.lift_sustain_interval_s = 0.0
    deps = LoopDeps(WorldPerceiver(w), WorldState(w), FakeMotionGenerator(), PinchExecutor(w, palm_offsets()["right"]), PinchHands(w),
                    FakeUserAsker(), ScriptedBrain(calls), grasp_planner=planner or side_pinch_planner())  # fmt: skip
    return TaskLoop(deps, tempfile.mkdtemp(), lcfg=lcfg), deps


def test_planned_side_pinch_preshape_pinch_point_palm_goal_and_squeeze(reach_track_spec) -> None:
    """The grasp / reach tracks' interfaces end to end: the hand pre-shapes before the reach, the reach is asked to put
    the plan's PINCH CENTRE (not the palm centre) on the grasp point with the planned wrist orientation, C2 compares the
    FK palm centre with where the palm must then be (5.7 cm from the grasp point), and the close is the measured one
    (contact stop, then the squeeze under the plan's force set)."""
    w = PinchWorld()
    loop, deps = _pinch_loop(w, list(FULL))
    out = asyncio.run(loop.run("pick up the box"))
    assert out.status == "done" and out.success, out.summary
    acts = [(c.action, c.registers, c.squeeze_registers) for c in deps.hands.calls]
    assert acts == [("open", PRESHAPE, None), ("grasp", None, SQUEEZE)]  # pre-shape before the reach, then the squeeze close
    grasp = deps.hands.calls[-1]
    assert grasp.force_set_registers == FORCE_SET and grasp.grasp_type == "pinch"
    assert set(grasp.close_targets) == {"little", "ring", "middle", "index", "thumb", "thumb_rotation"}  # planner names mapped
    kinds = [k for k, _, _ in deps.executor.calls]
    assert kinds.index("ground_reach") > 0 and deps.hands.calls[0].action == "open"
    reach = [c["spec"] for c in deps.generator.calls if c["tool"] == "generate" and c["spec"].kind == "ground_reach"][0]
    assert reach.grasp_tip_m == pytest.approx(TIP, abs=1e-5) and reach.wrist_rot_rb[1] == (0.0, -1.0, 0.0)
    assert reach.approach == "side" and reach.approach_yaw_rad == 0.0 and reach.standoff_m == 0.08
    c2 = [g for g in loop.gate_log.read() if g["gate_id"] == "C2_pregrasp"]
    assert [g["passed"] for g in c2] == [False, True]  # the scripted 4 cm error, then the IK correction
    assert c2[0]["measured"]["error_m"] == pytest.approx(0.04, abs=2e-3)  # the reach error, NOT 4 cm + the 5.7 cm pinch offset
    now = w.to_rb(w.grasp_point_w())
    gp = (now[0], now[1], BOX / 2 + PINCH_DZ)  # the grasp point at C2 time (the box was still on the floor)
    assert math.dist(c2[1]["measured"]["pregrasp_rb"], gp) == pytest.approx(0.057, abs=2e-3)  # the palm goal, not the grasp point
    assert w.held and w.box[2] > 0.5


def test_a_planned_grasp_without_the_pinch_point_fields_would_miss(reach_track_spec) -> None:
    """Why the hand point matters (replay of the defect): a reach that puts the palm centre on the grasp point leaves
    the pinch centre 5.7 cm away, and the fingers close on nothing: C3 fails honestly, the grasp is never assumed."""
    w = PinchWorld(reach_errors=[(0.0, 0.0, 0.0)] * 6)

    class PalmOnPoint(PinchExecutor):  # a generator that ignored grasp_tip_m: palm centre on the goal
        async def approve_and_stream(self, motion, summary, details=None, monitor=None) -> ExecutionResult:
            r = await super().approve_and_stream(motion, summary, details, monitor)
            if motion.spec.kind == "ground_reach":
                w.palm = w.to_w(motion.spec.goal_rb())
            return r

    loop, deps = _pinch_loop(w, [{"tool": "plan_graph", "args": PLAN}, *_rest("locate"), EXPLORE, *_rest("grasp_plan", "walk", "ground_reach")])
    deps.executor.__class__ = PalmOnPoint
    out = asyncio.run(loop.run("pick up the box"))
    assert out.status == "error" and "script exhausted" in out.summary  # the scripted Claude ends; the loop itself never gives up
    c2 = [g for g in loop.gate_log.read() if g["gate_id"] == "C2_pregrasp"]
    assert c2 and not c2[0]["passed"] and c2[0]["measured"]["error_m"] == pytest.approx(0.057, abs=3e-3)  # C2 sees the offset
    assert not w.held


def test_retry_after_a_miss_never_lowers_the_pinch_below_the_plans_minimum_height(reach_track_spec) -> None:
    w = PinchWorld(reach_errors=[(0.0, 0.0, 0.015), (0.0, 0.0, 0.004)])  # 1.5 cm high: passes C2, the fingers miss
    loop, deps = _pinch_loop(w, list(FULL))
    out = asyncio.run(loop.run("pick up the box"))
    assert out.status == "done", out.summary
    reaches = [c["spec"] for c in deps.generator.calls if c["tool"] == "generate" and c["spec"].kind == "ground_reach"]
    assert len(reaches) == 2 and reaches[1].seed == 1  # R12: the retry is a new seed on a fresh view ...
    assert reaches[1].target_rb[2] == pytest.approx(reaches[0].target_rb[2], abs=1e-6)  # ... not a hand pushed into the floor
    assert any("minimum grasp height" in t for t in loop.steps.tried.get("reach", []))
    assert [c.action for c in deps.hands.calls] == ["open", "grasp", "open", "open", "grasp"]  # pre-shape, miss, back off, pre-shape, hold


def test_c3_requires_every_planned_contact_under_the_planners_own_finger_names(reach_track_spec) -> None:
    w = PinchWorld()
    loop, deps = _pinch_loop(w, [{"tool": "plan_graph", "args": PLAN}, *_rest("locate"), EXPLORE, *_rest("grasp_plan", "walk", "ground_reach", "hand")],
                             planner=side_pinch_planner(expected=("thumb", "index", "middle", "pinky")))  # fmt: skip
    asyncio.run(loop.run("pick up the box"))
    c3 = [g for g in loop.gate_log.read() if g["gate_id"] == "C3_contact"][0]
    # the world loads middle / index / thumb only: the planner's "pinky" is the loop's "little" and is missing
    assert not c3["passed"] and c3["failure_code"] == "MISSING_CONTACTS" and c3["measured"]["missing_contacts"] == ["little"]


def test_inspire_actuator_preshape_and_measured_squeeze_close_on_the_fake_hand() -> None:
    from agentic_humanoids.real.gripper import FakeModbus
    from agentic_humanoids.taskloop.hands import InspireHandActuator, jaw_target, squeeze_after_contact

    fake = FakeModbus(block={2: 300, 3: 300, 4: 440})  # a rigid box under the middle finger, index and thumb
    act = InspireHandActuator(None, transport_factory=lambda side, addr: fake, squeeze_settle_s=0.0)
    pre = I.HandCommand(hand="right", action="open", registers=PRESHAPE)
    r = act._act(pre, jaw_target(pre))
    assert r["sent"] == PRESHAPE and fake.read(1486, 6) == PRESHAPE and "squeeze_sent" not in r
    close = I.HandCommand(hand="right", action="grasp", squeeze_registers=SQUEEZE, force_set_registers=FORCE_SET)
    r = act._act(close, jaw_target(close))
    assert r["contact_angles"] == {2: 300, 3: 300, 4: 440}  # the driver's contact stop: where the fingers met the box
    assert r["squeeze_sent"] == [0, 0, 120, 120, 296, 0] == squeeze_after_contact([0, 0, 300, 300, 440, 0], {2: 300, 3: 300, 4: 440}, SQUEEZE)
    assert fake.writes[-2:] == [(1498, FORCE_SET), (1486, [0, 0, 120, 120, 296, 0])]  # force set first, then the squeeze
    assert fake.read(1546, 6)[2:5] == [300, 300, 440]  # the box did not give way: the fingers stalled on it
    with pytest.raises(Exception):
        I.HandCommand(hand="right", action="grasp", squeeze_registers=[1, 2, 3])  # six registers or none
