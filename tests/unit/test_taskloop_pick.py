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
        if cmd.action in ("grasp", "close"):
            w.held = w.palm is not None and math.dist(w.palm, w.grasp_point_w()) <= w.grasp_tol_m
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


def test_infeasible_grasp_escalates_and_is_never_forced() -> None:
    w = World(box_xy=(1.5, 0.2))
    loop, deps = _loop(w, [{"tool": "plan_graph", "args": PLAN}, *_rest("locate"), EXPLORE, *_rest("grasp_plan"),
                           {"tool": "ground_reach", "args": {}}, {"tool": "report_infeasible", "args": {"reason": "box too big"}}],
                       planner=planner_for(feasible=False))  # fmt: skip
    out = asyncio.run(loop.run("pick up the box"))
    assert out.status == "infeasible"
    assert not any(k == "ground_reach" for k, _, _ in deps.executor.calls) and not deps.hands.calls
    assert any(g["failure_code"] == "GRASP_INFEASIBLE" for g in loop.gate_log.read())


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
    loop, deps = _loop(w, [*FULL[:4], {"tool": "report_infeasible", "args": {"reason": "below the reach: needs a table"}}],
                       generator=gen)  # fmt: skip
    out = asyncio.run(loop.run("pick up the box"))
    assert out.status == "infeasible"
    assert [k for k, _, _ in deps.executor.calls] == ["explore"]  # the search turn only: no walk, no reach, no hand
    assert not deps.hands.calls
    log = [g for g in loop.gate_log.read() if g["gate_id"] == "grasp_planned"]
    assert log and log[-1]["failure_code"] == "GRASP_UNREACHABLE" and "min_grasp_z_m" in log[-1]["deciding"]["note"]
    # both hands tried, each at its own pick stance, before giving up
    assert [g["measured"]["probe_rb"][:2] for g in log] == [[0.35, -0.15], [0.35, 0.15]]
    assert loop.forced is not None and set(loop.forced[0]) == {"ask_user", "report_infeasible"}


def test_grasp_plan_switches_to_the_hand_the_ground_reach_can_use() -> None:
    from agentic_humanoids.taskloop.steps import Steps

    w = World(box_xy=(1.2, 0.3), support_z=0.30)  # box left of the robot on a 0.30 m table
    planner = planner_for(by_side=True)
    st = Steps(WorldPerceiver(w), WorldState(w), ReachLimitsGenerator(), WorldExecutor(w), WorldHands(w), grasp_planner=planner)
    r = asyncio.run(st.grasp_plan(None, I.SubtaskNode(id="g", tool="grasp_plan", gate="grasp_planned"), {"object": "box"}))
    assert r.ok and st.grasp["box"].hand == "right" and "left hand's ground reach is not feasible" in r.text
    assert [h for _, h in planner.calls] == [None, "right"]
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
