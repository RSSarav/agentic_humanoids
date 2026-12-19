"""Plan panel (ui.plan_view reducer, GET /api/run/<run>/plan, static/plan.js helpers, taskloop.trace emitters). CPU only.

Run: .envs/sonic/bin/python -m pytest -q tests/unit/test_plan_view.py   (route tests need fastapi + httpx)

The fixture ``tests/fixtures/ui/taskloop_plan`` (events.jsonl + gate_verdicts.jsonl) is written by :func:`build_demo`
through the strict ``EventEmitter`` and ``GateLog``; ``test_fixture_regenerates`` keeps it in step. Replay it with
``python -m agentic_humanoids.ui --replay tests/fixtures/ui/taskloop_plan`` to see the panel.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from agentic_humanoids.common.events import EventEmitter, JsonlSink, MemorySink
from agentic_humanoids.taskloop.gates import GateLog, Vote, decide
from agentic_humanoids.taskloop.graph import RecoveryEdge, SubtaskNode, TaskGraph
from agentic_humanoids.taskloop.trace import emit_plan, emit_stage
from agentic_humanoids.ui.plan_view import reduce

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures" / "ui" / "taskloop_plan"
JS = ROOT / "src" / "agentic_humanoids" / "ui" / "static" / "plan.js"


class Clock:
    def __init__(self, t0: float = 1_765_400_000.0) -> None:
        self.t = t0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


def _graph_v1() -> TaskGraph:
    return TaskGraph(task="pick up the red cup", nodes=[
        SubtaskNode(id="find", tool="locate", inputs={"object": "red cup"}, gate="C0_target_fresh"),
        SubtaskNode(id="reach", tool="dc_motion", inputs={"text": "reach the red cup with the right hand", "kind": "reach",
                                                          "object": "red cup", "hand": "right"},
                    preconditions=["target_fresh"], gate="C2_pregrasp", recovery=[RecoveryEdge(on="C2_pregrasp", goto="find", max_times=2)]),
        SubtaskNode(id="grip", tool="hand", inputs={"hand": "right", "action": "grasp", "object": "red cup"}, gate="C4_closure"),
        SubtaskNode(id="end", tool="done", inputs={"summary": "holding the cup"}),
    ])  # fmt: skip


def _gate(log: GateLog | None, rows: list, clock: Clock, gate_id: str, node: str, attempt: int, passed: bool, source: str, kind: str,
          measured: dict, threshold: dict, code: str | None = None) -> None:  # fmt: skip
    g = decide(gate_id, node, attempt, Vote(source=source, sensor_kind=kind, passed=passed), measured=measured, threshold=threshold,
               failure_code=code).model_copy(update={"stamp": clock.t + 0.5})  # fmt: skip
    if log is not None:
        log.write(g, task="pick up the red cup")
    rows.append({**g.model_dump(mode="json"), "task": "pick up the red cup"})


def build_demo(run_dir: Path | None = None) -> tuple[list[dict], list[dict]]:
    """A typed-task run with every case the panel shows: explore after a not-found, a reach needing an IK correction,
    a replan to version 2 and an approval the user rejected. Writes ``run_dir`` when given; returns (events, gates)."""
    clock = Clock()
    sink = MemorySink() if run_dir is None else JsonlSink(run_dir)
    em = EventEmitter(sink, "taskloop_plan", clock=clock, strict=True)
    log = None if run_dir is None else GateLog(run_dir / "gate_verdicts.jsonl")
    if log is not None and log.path.exists():
        log.path.unlink()
    gates: list[dict] = []
    em.emit("session_state", state="running")
    em.emit("user_message", text="pick up the red cup")
    g1 = _graph_v1()
    with em.call_scope("c1_0"):
        em.emit("tool_call_start", call_id="c1_0", turn=1, skill="plan_graph", args=g1.model_dump(mode="json"), tool_kind="skill")
        emit_plan(em, g1)
        em.emit("tool_call_result", call_id="c1_0", turn=1, skill="plan_graph", status="ok", summary="graph v1 accepted", duration_s=0.01)
    # find: not found, then found after a step back
    with em.call_scope("c2_0"):
        em.emit("tool_call_start", call_id="c2_0", turn=2, skill="locate", args={"object": "red cup", "node_id": "find"}, tool_kind="perception")
        emit_stage(em, "find", 1, "locate", "running")
        emit_stage(em, "find", 1, "locate", "fail", numbers={"phrase": "red cup", "confidence": 0.2, "reason": "no detection above 0.35"})
        _gate(log, gates, clock, "C0_target_fresh", "find", 1, False, "head_rgbd_locate", "geometric", {"score": 0.2},
              {"min_confidence": 0.35}, "LOW_CONFIDENCE")  # fmt: skip
        em.emit("tool_call_result", call_id="c2_0", turn=2, skill="locate", status="failed", error_code="NOT_FOUND", summary="no red cup", duration_s=1.2)
    with em.call_scope("c3_0"):
        em.emit("tool_call_start", call_id="c3_0", turn=3, skill="explore", args={"object": "red cup", "node_id": "find"}, tool_kind="skill")
        emit_stage(em, "find", 2, "explore", "running", numbers={"kind": "back", "magnitude": 0.15})
        em.emit("approval_request", approval_id="a1", tool="explore", args={"move": "back 0.15 m"}, summary="step back 0.15 m to see the table",
                details={"moves_robot": True, "node_id": "find", "attempt": 2})  # fmt: skip
        em.emit("approval_result", approval_id="a1", decision="approved", by="user", wait_s=3.0)
        emit_stage(em, "find", 2, "explore", "ok", numbers={"kind": "back", "magnitude": 0.15, "found": True})
        emit_stage(em, "find", 2, "locate", "ok", numbers={"phrase": "red cup", "confidence": 0.91, "point_rb": [0.42, -0.1, 0.8]})
        _gate(log, gates, clock, "C0_target_fresh", "find", 2, True, "head_rgbd_locate", "geometric", {"score": 0.91}, {"min_confidence": 0.35})
        em.emit("tool_call_result", call_id="c3_0", turn=3, skill="explore", status="ok", summary="found after step back", duration_s=9.0)
    # reach: attempt 1 lands 61 mm off (HERO ik_correct), attempt 2 is the IK correction and passes
    with em.call_scope("c4_0"):
        em.emit("tool_call_start", call_id="c4_0", turn=4, skill="dc_motion", args={"text": "reach the red cup", "kind": "reach", "node_id": "reach"},
                tool_kind="skill")  # fmt: skip
        emit_stage(em, "reach", 1, "feasibility", "ok", numbers={"reachable": True, "stance": "inside band"})
        emit_stage(em, "reach", 1, "generate", "running", numbers={"source": "live"})
        emit_stage(em, "reach", 1, "generate", "ok", numbers={"source": "live", "candidates": 4, "gen_s": 41.0})
        emit_stage(em, "reach", 1, "export", "ok", numbers={"joint_limit_violations": 0, "peak_joint_speed_rad_s": 1.9, "max_joint_speed_rad_s": 4.0})
        em.emit("approval_request", approval_id="a2", tool="dc_motion", args={"kind": "reach"}, summary="reach the red cup",
                details={"moves_robot": True})  # fmt: skip
        em.emit("approval_result", approval_id="a2", decision="approved", by="user", wait_s=5.0)
        emit_stage(em, "reach", 1, "stream", "ok", numbers={"duration_s": 3.2})
        emit_stage(em, "reach", 1, "monitor", "ok", numbers={"monitor": "tilt", "value": 3.1, "threshold": 12.0})
        emit_stage(em, "reach", 1, "verify", "warn", numbers={"norm_m": 0.061, "decision": "ik_correct", "tol_m": 0.02, "shift_gain": 1.6})
        _gate(log, gates, clock, "C2_pregrasp", "reach", 1, False, "fk_palm_vs_reperceived_target", "geometric", {"error_m": 0.061},
              {"pass_m": 0.02}, "ERROR_IN_IK_WINDOW")  # fmt: skip
        em.emit("tool_call_result", call_id="c4_0", turn=4, skill="dc_motion", status="failed", error_code="ERROR_IN_IK_WINDOW",
                summary="palm 61 mm from the cup", duration_s=60.0)  # fmt: skip
    with em.call_scope("c5_0"):
        em.emit("tool_call_start", call_id="c5_0", turn=5, skill="ik_correct", args={"hand": "right", "object": "red cup", "node_id": "reach"},
                tool_kind="skill")  # fmt: skip
        emit_stage(em, "reach", 2, "ik", "ok", numbers={"shift_m": 0.061, "residual_m": 0.0004})
        emit_stage(em, "reach", 2, "export", "ok", numbers={"joint_limit_violations": 0})
        em.emit("approval_request", approval_id="a3", tool="ik_correct", args={"hand": "right"}, summary="IK correction 6.1 cm",
                details={"moves_robot": True})  # fmt: skip
        em.emit("approval_result", approval_id="a3", decision="approved", by="user", wait_s=2.0)
        emit_stage(em, "reach", 2, "stream", "ok", numbers={"duration_s": 1.5})
        emit_stage(em, "reach", 2, "verify", "ok", numbers={"norm_m": 0.012, "decision": "pass", "tol_m": 0.02})
        _gate(log, gates, clock, "C2_pregrasp", "reach", 2, True, "fk_palm_vs_reperceived_target", "geometric", {"error_m": 0.012}, {"pass_m": 0.02})
        em.emit("tool_call_result", call_id="c5_0", turn=5, skill="ik_correct", status="ok", summary="palm 12 mm from the cup", duration_s=20.0)
    # replan: pinch the handle instead (version 2)
    g2 = g1.revised([g1.nodes[0], g1.nodes[1], SubtaskNode(id="pinch", tool="hand", inputs={"hand": "right", "action": "grasp",
                     "grasp_type": "pinch", "object": "red cup"}, gate="C4_closure"), g1.nodes[3]], "pinch the handle: the cup is too wide")  # fmt: skip
    emit_plan(em, g2, reason="pinch the handle: the cup is too wide")
    with em.call_scope("c6_0"):
        em.emit("tool_call_start", call_id="c6_0", turn=6, skill="hand", args={"hand": "right", "action": "grasp", "node_id": "pinch"}, tool_kind="skill")
        emit_stage(em, "pinch", 1, "approval", "pending", approval_id="a4")
        em.emit("approval_request", approval_id="a4", tool="hand", args={"hand": "right", "action": "grasp"}, summary="pinch the handle",
                details={"moves_robot": True})  # fmt: skip
        em.emit("approval_result", approval_id="a4", decision="rejected", by="user", note="the hand is too close to the rim")
        em.emit("tool_call_result", call_id="c6_0", turn=6, skill="hand", status="rejected", error_code="REJECTED", summary="rejected by the user",
                duration_s=8.0)  # fmt: skip
    em.emit("task_complete", status="stopped", success=False, summary="the user rejected the grasp")
    return [e.model_dump(mode="json", by_alias=True) for e in getattr(sink, "events", [])] or \
        [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines()], gates  # fmt: skip


@pytest.fixture(scope="module")
def demo() -> dict:
    ev, gates = build_demo()
    return reduce(ev, gates)


def _step(v: dict, sid: str) -> dict:
    return next(s for s in v["steps"] if s["id"] == sid)


# ------------------------------------------------------------------------------------------------------ the reducer
def test_two_attempt_reach_with_ik_correction(demo):
    s = _step(demo, "reach")
    assert s["status"] == "ok" and [a["n"] for a in s["attempts"]] == [1, 2] and s["depends_on"] == ["find"]
    a1, a2 = s["attempts"]
    assert [t["key"] for t in a1["stages"]] == ["feasibility", "generate", "export", "approval", "stream", "monitor", "verify"]
    assert a1["status"] == "fail" and a1["failure_code"] == "ERROR_IN_IK_WINDOW"  # the C2 gate verdict decides the failure line
    assert a1["failure"].startswith("C2_pregrasp [ERROR_IN_IK_WINDOW]: error_m=0.061 vs pass_m=0.02")
    gen = a1["stages"][1]
    assert gen["gen"] == "new" and gen["sub"] == "new · 4 candidates · 41 s" and gen["uses"][0]["t"].startswith("NEW")
    ver = a1["stages"][-1]
    assert ver["hero"] == {"error_mm": 61.0, "decision": "ik_correct", "tol_mm": 20.0} and ver["gate"]["deciding"] == "fk_palm_vs_reperceived_target"
    assert ver["status"] == "fail"  # warn from the loop, failed by its gate
    assert a2["retry"] == {"after": "ERROR_IN_IK_WINDOW", "why": "ERROR_IN_IK_WINDOW", "changed": "IK correction 6.1 cm"}
    assert a2["status"] == "ok" and a2["stages"][-1]["sub"] == "palm error 12 mm · HERO pass" and a2["stages"][-1]["gate"]["passed"]
    assert {u["k"] for u in s["uses"]} >= {"dc", "sonic", "ours", "user", "perc"}


def test_explore_found_after_a_step_back(demo):
    s = _step(demo, "find")
    a1, a2 = s["attempts"]
    assert a1["status"] == "fail" and a1["failure_code"] == "LOW_CONFIDENCE"
    assert a2["why"] == "LOW_CONFIDENCE -> explore: step back 0.15 m"
    assert [t["key"] for t in a2["stages"]] == ["explore", "approval", "locate"]
    assert a2["stages"][0]["sub"] == "step back 0.15 m · found" and a2["stages"][1]["status"] == "ok"  # approval linked via details.node_id
    assert s["status"] == "ok" and a2["stages"][2]["gate"]["passed"]


def test_approval_rejected_stops_the_step(demo):
    s = _step(demo, "pinch")
    (a,) = s["attempts"]
    ap = a["stages"][0]
    assert ap["key"] == "approval" and ap["approval_id"] == "a4" and ap["status"] == "fail"
    assert ap["sub"] == "rejected by user: the hand is too close to the rim"
    assert a["status"] == "fail" and a["failure_code"] == "REJECTED" and s["status"] == "fail"
    assert demo["status"] == "fail" and demo["final"]["status"] == "stopped"


def test_replan_version_2(demo):
    assert demo["graph_version"] == 2 and [v["version"] for v in demo["versions"]] == [1, 2]
    assert demo["versions"][1]["reason"] == "pinch the handle: the cup is too wide"
    ids = [s["id"] for s in demo["steps"]]
    assert ids == ["find", "reach", "grip", "pinch", "end"]  # the new node goes after its predecessor in v2
    grip, pinch = _step(demo, "grip"), _step(demo, "pinch")
    assert grip["dropped"] and grip["status"] == "skip" and grip["in_versions"] == [1]
    assert not pinch["dropped"] and pinch["in_versions"] == [2] and _step(demo, "end")["depends_on"] == ["pinch"]


def test_harness_now_line_counters_and_gate_brief(demo):
    # the finished demo: the newest stage is the rejected approval of pinch; one explore move, one retry each for find /
    # reach, one replan (v2), every gate verdict counted; each gate on a stage carries its measured-vs-threshold line
    assert demo["now"]["step"] == "pinch" and demo["now"]["stage"] == "approval" and demo["now"]["status"] == "fail"
    c = demo["counts"]
    assert (c["explore"], c["retries"], c["replans"], c["refused"]) == (1, 2, 1, 0)
    assert c["gates_pass"] + c["gates_fail"] == sum(len(a["gates"]) for s in demo["steps"] for a in s["attempts"]) and c["gates_fail"] >= 2
    ver = _step(demo, "reach")["attempts"][0]["stages"][-1]
    assert ver["gate"]["brief"] == "error_m 0.061 vs pass_m 0.02"
    assert _step(demo, "find")["attempts"][0]["stages"][0]["gate"]["brief"] == "score 0.2 vs min_confidence 0.35"


def test_harness_now_follows_the_running_stage():
    ev, gates = build_demo()
    cut = next(i for i, e in enumerate(ev) if e["kind"] == "plan_stage" and e["stage"] == "explore" and e["status"] == "running")
    v = reduce(ev[: cut + 1], [g for g in gates if g["stamp"] < ev[cut]["t_wall"]])
    assert v["now"]["step"] == "find" and v["now"]["stage"] == "explore move" and v["now"]["status"] == "running"
    assert v["now"]["attempt"] == 2 and v["now"]["since"] == ev[cut]["t_wall"] and v["counts"]["explore"] == 1


def test_pending_approval_and_running_stage_stay_open():
    ev, gates = build_demo()
    cut = next(i for i, e in enumerate(ev) if e["kind"] == "approval_result" and e["approval_id"] == "a2")
    v = reduce(ev[:cut], [g for g in gates if g["node_id"] != "reach"])
    a = _step(v, "reach")["attempts"][0]
    assert a["status"] == "pending" and a["stages"][-1]["status"] == "pending" and a["stages"][-1]["approval_id"] == "a2"
    assert v["status"] == "running" and _step(v, "grip")["status"] == "pending"
    cut2 = next(i for i, e in enumerate(ev) if e["kind"] == "plan_stage" and e["stage"] == "generate" and e["status"] == "ok")
    a = _step(reduce(ev[:cut2]), "reach")["attempts"][0]
    assert a["status"] == "running" and a["stages"][-1]["key"] == "generate" and a["stages"][-1]["status"] == "running"


def test_monitor_breach_soft_stop():
    ev = [{"kind": "plan_stage", "seq": 0, "t_wall": 1.0, "node_id": "reach", "attempt": 1, "stage": "stream", "status": "running"},
          {"kind": "plan_stage", "seq": 1, "t_wall": 2.0, "node_id": "reach", "attempt": 1, "stage": "monitor", "status": "fail",
           "numbers": {"monitor": "tilt", "value": 15.2, "threshold": 12.0, "t_s": 1.4}},
          {"kind": "plan_stage", "seq": 2, "t_wall": 2.1, "node_id": "reach", "attempt": 1, "stage": "stream", "status": "skip",
           "sub": "soft stop"}]  # fmt: skip
    a = reduce(ev)["steps"][0]["attempts"][0]
    assert a["status"] == "fail" and a["failure_code"] == "MONITOR_TILT"
    assert a["failure"] == "monitors: tilt 15.2 > 12 · soft stop" and a["stages"][0]["status"] == "skip"


def test_unknown_and_malformed_events_are_ignored():
    ev, gates = build_demo()
    junk = [{"kind": "something_new", "seq": 999, "t_wall": 0.0}, {"kind": "plan_stage", "seq": 1000}, "not a dict", None,
            {"kind": "approval_result", "approval_id": "nobody"}, {"kind": "plan_graph", "graph": "not a graph"}]  # fmt: skip
    v = reduce(ev + junk, gates + [{"gate_id": "C1_stance"}, 7])
    assert v["ignored"] >= 7 and v["unattached"] == 1
    base = reduce(ev, gates)
    assert [s["id"] for s in v["steps"]] == [s["id"] for s in base["steps"]] and v["graph_version"] == 2
    assert reduce([], None)["steps"] == [] and reduce([], None)["status"] == "pending"


def test_gate_verdicts_only_view():
    _, gates = build_demo()
    v = reduce([], gates)
    assert v["task"] == "pick up the red cup" and [s["id"] for s in v["steps"]] == ["find", "reach"]
    find, reach = v["steps"]
    assert [a["status"] for a in find["attempts"]] == ["fail", "ok"] and find["attempts"][1]["why"] == "LOW_CONFIDENCE"
    assert [t["key"] for t in reach["attempts"][0]["stages"]] == ["verify"] and reach["status"] == "ok"
    assert reach["attempts"][0]["stages"][0]["sub"] == "C2_pregrasp FAIL · error_m 0.061" and reach["gate"] == "C2_pregrasp"


def test_tool_calls_and_step_feedback_without_stage_events():
    g = _graph_v1().model_dump(mode="json")
    ev = [{"kind": "tool_call_start", "seq": 0, "t_wall": 0.0, "call_id": "c1", "turn": 1, "skill": "plan_graph", "args": g, "tool_kind": "skill"},
          {"kind": "tool_call_result", "seq": 1, "t_wall": 0.1, "call_id": "c1", "turn": 1, "skill": "plan_graph", "status": "ok", "duration_s": 0.0},
          {"kind": "tool_call_start", "seq": 2, "t_wall": 1.0, "call_id": "c2", "turn": 2, "skill": "locate", "args": {"object": "red cup"},
           "tool_kind": "perception"},
          {"kind": "tool_call_result", "seq": 3, "t_wall": 2.0, "call_id": "c2", "turn": 2, "skill": "locate", "status": "failed",
           "error_code": "NOT_FOUND", "duration_s": 1.0, "data": {"feedback": {"node_id": "find", "tool": "locate", "ok": False,
                                                                                "text": "no red cup in view"}}},
          {"kind": "tool_call_start", "seq": 4, "t_wall": 3.0, "call_id": "c3", "turn": 3, "skill": "locate", "args": {"object": "red cup"},
           "tool_kind": "perception"},
          {"kind": "tool_call_result", "seq": 5, "t_wall": 4.0, "call_id": "c3", "turn": 3, "skill": "locate", "status": "ok", "duration_s": 1.0,
           "summary": "red cup at (0.42, -0.10, 0.80)"},
          {"kind": "tool_call_start", "seq": 6, "t_wall": 5.0, "call_id": "c4", "turn": 4, "skill": "dc_motion", "args": {"text": "reach", "kind": "reach"},
           "tool_kind": "skill"}]  # fmt: skip
    v = reduce(ev)
    assert v["graph_version"] == 1 and v["versions"][0]["source"] == "tool_call"
    find, reach = _step(v, "find"), _step(v, "reach")
    a1, a2 = find["attempts"]
    assert a1["stages"][0]["key"] == "locate" and a1["stages"][0]["sub"] == "no red cup in view" and a1["feedback"] == "no red cup in view"
    assert a1["failure_code"] == "NOT_FOUND" and a2["status"] == "ok" and a2["why"] == "NOT_FOUND"
    assert reach["attempts"][0]["status"] == "running" and reach["attempts"][0]["stages"][0]["key"] == "generate"
    assert v["status"] == "running"
    rej = {"kind": "tool_call_result", "seq": 7, "t_wall": 6.0, "call_id": "c4", "turn": 4, "skill": "dc_motion", "status": "rejected",
           "error_code": "FAILED", "summary": "the user rejected 'reach'", "duration_s": 1.0}  # fmt: skip
    a = _step(reduce(ev + [rej]), "reach")["attempts"][0]  # rejected at the card, with no approval events (a fake executor)
    assert a["status"] == "fail" and a["failure_code"] == "REJECTED" and a["failure"] == "the user rejected 'reach'"


def _tl_loop_run() -> tuple[list[dict], list[dict]]:
    """The exact event shapes ``taskloop.loop_events.LoopEvents`` (wave7/tl-loop) and ``real.approval.ApprovalGate`` emit:
    no plan_graph / plan_stage events; the graph in the plan_graph result's data, stages as ``skill_stage`` of each call
    (the loop's own IK correction inside the same dc_motion call), approval cards outside the call scope with
    ``details.node``, gate verdicts as ``detector_status`` and in the gate log."""
    em = EventEmitter(MemorySink(), "tl", clock=Clock(), strict=True)
    g = TaskGraph(task="touch the cup", nodes=[SubtaskNode(id="find", tool="locate", inputs={"object": "cup"}, gate="C0_target_fresh"),
                                               SubtaskNode(id="reach", tool="dc_motion", inputs={"text": "reach the cup", "kind": "reach",
                                                           "object": "cup", "hand": "right"}, gate="C2_pregrasp")])  # fmt: skip
    gates: list[dict] = []

    def gate(cid, gid, node, att, passed, measured, code=None):
        row = {**decide(gid, node, att, Vote(source="src_" + gid, sensor_kind="geometric", passed=passed), measured=measured,
                        failure_code=code).model_dump(mode="json"), "task": "touch the cup", "graph_version": 1}  # fmt: skip
        gates.append(row)
        with em.call_scope(cid):
            em.emit("detector_status", name=gid, subject=node, passed=passed, value={**measured, "deciding": "src_" + gid,
                    "failure_code": row["failure_code"], "attempt": att}, thresholds=None)  # fmt: skip

    def stage(cid, tool, st, status, summary, title="", numbers=None):
        with em.call_scope(cid):
            em.emit("skill_stage", skill=tool, stage=st, status=status, title=title or st, summary=summary, numbers=numbers or {})

    em.emit("session_state", state="running", detail="task loop")
    em.emit("tool_call_start", call_id="t0_plan_graph", turn=1, skill="plan_graph", args={"task": "touch the cup", "nodes": 2},
            tool_kind="state", catalogue_ref="taskloop:plan_graph")  # fmt: skip
    stage("t0_plan_graph", "plan_graph", "plan", "ok", "plan v1 accepted", "static check (R1)", {"nodes": 2, "version": 1})
    em.emit("tool_call_result", call_id="t0_plan_graph", turn=1, skill="plan_graph", status="ok", summary="plan v1 accepted",
            duration_s=0.0, data={"graph": g.model_dump(mode="json")})  # fmt: skip
    em.emit("tool_call_start", call_id="t1_locate", turn=2, skill="locate", args={"object": "cup"}, tool_kind="perception", attempt=1)
    stage("t1_locate", "locate", "perceive", "running", "head camera: locate 'cup'")
    stage("t1_locate", "locate", "localize", "ok", "'cup' at (0.42, -0.10, 0.80) m (robot_base), conf 0.91", numbers={"confidence": 0.91})
    gate("t1_locate", "C0_target_fresh", "find", 1, True, {"score": 0.91})
    em.emit("tool_call_result", call_id="t1_locate", turn=2, skill="locate", status="ok", summary="found", duration_s=1.0,
            data={"gate": "C0_target_fresh", "skipped": False})  # fmt: skip
    c = "t2_dc_motion"
    em.emit("tool_call_start", call_id=c, turn=3, skill="dc_motion", args={"text": "reach the cup", "kind": "reach", "object": "cup",
            "hand": "right"}, tool_kind="skill", attempt=1)  # fmt: skip
    stage(c, "dc_motion", "plan", "ok", "feasible: reachable, IK solvable, joint limits ok", "feasibility (before generating)")
    stage(c, "dc_motion", "generate", "running", "DreamControl: 'reach the cup'")
    stage(c, "dc_motion", "generate", "ok", "dreamcontrol 'reach the cup', 150 frames; export checks PASS", "DreamControl",
          {"frames": 150, "gen_s": 41.0, "joint_limit_violations": 0})  # fmt: skip
    for k, (aid, summ) in enumerate((("a1", "reach the cup"), ("a2", "IK correction of the right hand"))):
        if k:
            stage(c, "dc_motion", "refine", "running", "own IK at the Inspire palm point, goal shift (9.8, 0.0, 0.0) cm")
            stage(c, "dc_motion", "generate", "ok", "ik_correction 'reach the cup', 60 frames; export checks PASS", "IK correction", {"frames": 60})
        stage(c, "dc_motion", "execute", "running", f"approval card: {summ}", "approve + SONIC")
        em.emit("approval_request", approval_id=aid, tool="dc_motion", args={}, summary=summ, details={"moves_robot": True, "node": "reach"})
        em.emit("approval_result", approval_id=aid, decision="approved", by="user", wait_s=2.0)
        stage(c, "dc_motion", "execute", "ok", "played on the robot (3.0 s)")
        if k == 0:  # the verify round re-locates with _locate_once: no perceive / localize stages
            stage(c, "dc_motion", "verify", "failed", "palm ... vs target ...: error 6.1 cm (tol 2.0 cm) -> ik_correct",
                  "HERO error (FK palm vs re-perceived target)", {"error_cm": 6.1, "tol_cm": 2.0, "shift_x_cm": 9.76, "shift_y_cm": 0.0,
                                                                   "shift_z_cm": 0.0})  # fmt: skip
            gate(c, "C2_pregrasp", "reach", 1, False, {"error_m": 0.061, "decision": "ik_correct"}, "ERROR_IK_WINDOW")
        else:
            stage(c, "dc_motion", "verify", "ok", "palm ... vs target ...: error 1.2 cm (tol 2.0 cm) -> pass", "HERO error",
                  {"error_cm": 1.2, "tol_cm": 2.0})  # fmt: skip
            gate(c, "C2_pregrasp", "reach", 2, True, {"error_m": 0.012, "decision": "pass"})
    em.emit("tool_call_result", call_id=c, turn=3, skill="dc_motion", status="ok", summary="palm 1.2 cm from the pre-grasp point",
            duration_s=80.0, data={"gate": "C2_pregrasp", "skipped": False})  # fmt: skip
    em.emit("session_state", state="finished", detail="done: touched")
    em.emit("task_complete", status="done", stop_reason="done", success=True, summary="touched")
    return [e.model_dump(mode="json", by_alias=True) for e in em.sink.events], gates


def test_tl_loop_event_shapes_without_plan_events():
    ev, gates = _tl_loop_run()
    for v in (reduce(ev, gates), reduce(ev, [])):  # the gate log and its detector_status events: each verdict once
        assert v["task"] == "touch the cup" and v["graph_version"] == 1 and v["versions"][0]["source"] == "tool_call"
        assert v["status"] == "ok" and [s["id"] for s in v["steps"]] == ["find", "reach"]
        find, reach = v["steps"]
        assert find["status"] == "ok" and [t["key"] for t in find["attempts"][0]["stages"]] == ["locate"]
        assert find["attempts"][0]["stages"][0]["gate"]["gate_id"] == "C0_target_fresh"
        a1, a2 = reach["attempts"]
        assert [t["key"] for t in a1["stages"]] == ["feasibility", "generate", "stream", "approval", "verify"]
        assert a1["status"] == "fail" and a1["failure_code"] == "ERROR_IK_WINDOW" and len(a1["gates"]) == 1
        assert a1["stages"][-1]["hero"] == {"error_mm": 61.0, "decision": "ik_correct", "tol_mm": 20.0}
        assert [t["key"] for t in a2["stages"]] == ["ik", "stream", "approval", "verify"] and len(a2["gates"]) == 1
        assert a2["status"] == "ok" and a2["why"] == "ERROR_IK_WINDOW -> IK correction 9.8 cm"
        assert a2["stages"][2]["approval_id"] == "a2" and a1["stages"][3]["approval_id"] == "a1"
        assert sum(len(a["gates"]) for s in v["steps"] for a in s["attempts"]) == 3


class _TL:
    """tl-loop shaped events, one scenario at a time: ``LoopEvents`` (tool cards, ``skill_stage`` inside the call scope,
    ``detector_status`` + the gate-log row of each verdict through ``Steps._verdict``) and ``ApprovalGate`` cards outside
    the call scope (``details.node`` only for motions)."""

    def __init__(self, nodes: list[SubtaskNode]) -> None:
        self.em = EventEmitter(MemorySink(), "tl", clock=Clock(), strict=True)
        self.gates: list[dict] = []
        self.n = 0
        g = TaskGraph(task="t", nodes=nodes)
        self.em.emit("tool_call_start", call_id="t0_plan_graph", turn=1, skill="plan_graph", args={"task": "t", "nodes": len(nodes)},
                     tool_kind="state")  # fmt: skip
        self.em.emit("tool_call_result", call_id="t0_plan_graph", turn=1, skill="plan_graph", status="ok", summary="plan v1",
                     duration_s=0.0, data={"graph": g.model_dump(mode="json")})  # fmt: skip

    def start(self, tool: str, args: dict, attempt: int = 1) -> str:
        self.n += 1
        cid = f"t{self.n}_{tool}"
        self.em.emit("tool_call_start", call_id=cid, turn=self.n + 1, skill=tool, args=args, tool_kind="skill", attempt=attempt)
        return cid

    def stage(self, cid: str, tool: str, st: str, status: str, summary: str = "", title: str = "", numbers: dict | None = None) -> None:
        with self.em.call_scope(cid):
            self.em.emit("skill_stage", skill=tool, stage=st, status=status, title=title or st, summary=summary, numbers=numbers or {})

    def verdict(self, cid: str, gid: str, node: str, att: int, passed: bool, measured: dict | None = None, code: str | None = None,
                source: str = "task_loop", secondary: list | None = None, explanation: str = "") -> None:  # fmt: skip
        g = decide(gid, node, att, Vote(source=source, sensor_kind="geometric", passed=passed, note=explanation), secondary,
                   measured, {"tol_m": 0.02}, None if passed else code, explanation)  # fmt: skip
        self.gates.append({**g.model_dump(mode="json"), "task": "t", "graph_version": 1})
        with self.em.call_scope(cid):
            self.em.emit("detector_status", name=gid, subject=node, passed=g.passed, value={**(measured or {}), "deciding": source,
                         "failure_code": g.failure_code, "attempt": att}, thresholds={"tol_m": 0.02})  # fmt: skip

    def card(self, aid: str, tool: str, decision: str, details: dict | None = None, note: str | None = None) -> None:
        self.em.emit("approval_request", approval_id=aid, tool=tool, args={}, summary=tool, details=details or {})
        self.em.emit("approval_result", approval_id=aid, decision=decision, by="user", note=note, wait_s=1.0)

    def result(self, cid: str, tool: str, status: str, code: str | None = None) -> None:
        self.em.emit("tool_call_result", call_id=cid, turn=self.n + 1, skill=tool, status=status, error_code=code, summary=status,
                     duration_s=1.0)  # fmt: skip

    def events(self) -> list[dict]:
        return [e.model_dump(mode="json", by_alias=True) for e in self.em.sink.events]


_REACH = SubtaskNode(id="reach", tool="dc_motion", inputs={"text": "reach the cup", "kind": "reach", "object": "cup", "hand": "right"},
                     gate="C2_pregrasp")  # fmt: skip
_GRIP = SubtaskNode(id="grip", tool="hand", inputs={"hand": "right", "action": "grasp", "object": "cup"}, gate="C4_closure")
_REACH_ARGS = {"text": "reach the cup", "kind": "reach", "object": "cup", "hand": "right"}


def _keys(a: dict) -> list[str]:
    return [t["key"] for t in a["stages"]]


def test_tl_loop_rejected_reach_keeps_one_stream_stage():
    tl = _TL([_REACH])
    c = tl.start("dc_motion", _REACH_ARGS)
    tl.stage(c, "dc_motion", "plan", "ok", "feasible")
    tl.stage(c, "dc_motion", "generate", "running")
    tl.stage(c, "dc_motion", "generate", "ok", title="DreamControl", numbers={"frames": 150})
    tl.stage(c, "dc_motion", "execute", "running", "approval card: reach")
    tl.card("a1", "reach", "rejected", {"moves_robot": True, "node": "reach"}, note="too close")
    tl.stage(c, "dc_motion", "execute", "skipped", "rejected by the user: too close")
    tl.result(c, "dc_motion", "rejected", "FAILED")
    a = reduce(tl.events(), tl.gates)["steps"][0]["attempts"][0]
    assert _keys(a) == ["feasibility", "generate", "stream", "approval"]
    assert a["stages"][2]["status"] == "skip" and a["stages"][3]["status"] == "fail" and a["failure_code"] == "REJECTED"


def test_tl_loop_hand_gate_failure_keeps_one_hand_stage():
    tl = _TL([_GRIP])
    c = tl.start("hand", {"hand": "right", "action": "grasp"})
    tl.stage(c, "hand", "grasp", "running", "approval card: grasp the right hand")
    tl.card("a1", "hand", "approved", {"hand": "right", "action": "grasp"})  # NoStreamHandActuator: no node in the details
    tl.verdict(c, "C4_closure", "grip", 1, False, {"force_n": 0.4}, "NO_CLOSURE_FORCE", "hand_force")
    tl.stage(c, "hand", "grasp", "failed", "C4_closure failed")
    tl.result(c, "hand", "failed", "NO_CLOSURE_FORCE")
    a = reduce(tl.events(), tl.gates)["steps"][0]["attempts"][0]
    assert _keys(a) == ["hand", "approval"] and a["stages"][0]["status"] == "fail"
    assert a["stages"][0]["gate"]["gate_id"] == "C4_closure" and a["stages"][1]["approval_id"] == "a1" and len(a["gates"]) == 1


def test_tl_loop_ask_user_between_nodes_is_not_put_in_the_last_attempt():
    tl = _TL([_REACH])
    c = tl.start("dc_motion", _REACH_ARGS)
    tl.stage(c, "dc_motion", "plan", "failed", "not feasible")
    tl.verdict(c, "C2_pregrasp", "reach", 1, False, {"reachable": False}, "INFEASIBLE", "feasibility_check")
    tl.result(c, "dc_motion", "failed", "INFEASIBLE")
    q = tl.start("ask_user", {"question": "which cup?"})
    tl.card("q1", "ask_user", "approved", {"question": "which cup?"}, note="the red one")  # UiUserAsker: no node, no call scope
    tl.result(q, "ask_user", "ok")
    v = reduce(tl.events(), tl.gates)
    a = v["steps"][0]["attempts"][0]
    assert _keys(a) == ["feasibility"] and v["unattached"] == 2  # the question and its answer
    ask = SubtaskNode(id="ask", tool="ask_user", inputs={"question": "which cup?"})
    tl2 = _TL([ask])
    q = tl2.start("ask_user", {"question": "which cup?"})
    tl2.card("q1", "ask_user", "approved", {"question": "which cup?"}, note="the red one")
    tl2.result(q, "ask_user", "ok")
    a = reduce(tl2.events())["steps"][0]["attempts"][0]
    assert _keys(a) == ["ask"] and a["stages"][0]["status"] == "ok" and a["stages"][0]["approval_id"] == "q1"


def test_tl_loop_infeasible_and_export_refused_judge_their_own_stage():
    tl = _TL([_REACH])
    c = tl.start("dc_motion", _REACH_ARGS)
    tl.stage(c, "dc_motion", "plan", "failed", "not feasible: out of reach")
    tl.verdict(c, "C2_pregrasp", "reach", 1, False, {"reachable": False}, "INFEASIBLE", "feasibility_check")
    tl.result(c, "dc_motion", "failed", "INFEASIBLE")
    c = tl.start("dc_motion", _REACH_ARGS, attempt=2)
    tl.stage(c, "dc_motion", "plan", "ok", "feasible")
    tl.stage(c, "dc_motion", "generate", "running")
    tl.stage(c, "dc_motion", "generate", "failed", "export checks FAIL (refused)", "DreamControl", {"joint_limit_violations": 3})
    tl.verdict(c, "motion_done", "reach", 2, False, {"joint_limit_violations": 3}, "EXPORT_REFUSED", "adapter_export_checks")
    tl.result(c, "dc_motion", "failed", "EXPORT_REFUSED")
    c = tl.start("dc_motion", _REACH_ARGS, attempt=3)
    tl.verdict(c, "C2_pregrasp", "reach", 3, False, {}, "IDENTICAL_RETRY", "task_loop_limits")
    tl.result(c, "dc_motion", "failed", "IDENTICAL_RETRY")
    for v in (reduce(tl.events(), tl.gates), reduce(tl.events())):
        a1, a2, a3 = v["steps"][0]["attempts"]
        assert _keys(a1) == ["feasibility"] and a1["stages"][0]["gate"]["failure_code"] == "INFEASIBLE"
        assert _keys(a2) == ["feasibility", "generate"] and a2["stages"][1]["gate"]["failure_code"] == "EXPORT_REFUSED"
        assert _keys(a3) == ["gate"] and a3["stages"][0]["status"] == "fail" and a3["failure_code"] == "IDENTICAL_RETRY"
        assert [a["why"] for a in (a2, a3)] == ["INFEASIBLE", "EXPORT_REFUSED"]


def test_gate_log_detail_is_merged_into_the_detector_status_verdict():
    tl = _TL([_REACH])
    c = tl.start("dc_motion", _REACH_ARGS)
    tl.stage(c, "dc_motion", "verify", "ok", "error 1.2 cm -> pass", numbers={"error_cm": 1.2, "tol_cm": 2.0})
    tl.verdict(c, "C2_pregrasp", "reach", 1, True, {"error_m": 0.012}, source="fk_palm",
               secondary=[Vote(source="vlm_check", sensor_kind="vlm", passed=True)], explanation="palm inside the window")  # fmt: skip
    tl.result(c, "dc_motion", "ok")
    a = reduce(tl.events(), tl.gates)["steps"][0]["attempts"][0]
    g = a["stages"][0]["gate"]
    assert len(a["gates"]) == 1 and g["deciding"] == "fk_palm" and g["sensor_kind"] == "geometric"
    assert g["explanation"] == "palm inside the window" and g["secondary"] == ["vlm_check (vlm): pass"]


def test_superseded_attempt_stops_running_and_explore_retry_names_its_move():
    ev = [{"kind": "plan_stage", "seq": 0, "t_wall": 1.0, "node_id": "reach", "attempt": 1, "stage": "stream", "status": "running"},
          {"kind": "plan_stage", "seq": 1, "t_wall": 2.0, "node_id": "reach", "attempt": 2, "stage": "verify", "status": "ok"}]
    assert [a["status"] for a in reduce(ev)["steps"][0]["attempts"]] == ["skip", "ok"]
    tl = _TL([SubtaskNode(id="find", tool="explore", inputs={"object": "cup"}, gate="explore_found")])
    for n, found in ((1, False), (2, True)):
        c = tl.start("explore", {"object": "cup", "hypotheses": [{"where": "behind me", "reason": "x", "likelihood": 0.5}],
                                 "move": {"kind": "back", "magnitude": 0.15}}, attempt=n)  # fmt: skip
        tl.stage(c, "explore", "approach", "running", "best guess: behind me (x); move: back 0.15")
        tl.stage(c, "explore", "approach", "ok", "moved")
        tl.verdict(c, "explore_found", "find", n, found, {"score": 0.9 if found else 0.1}, None if found else "NOT_FOUND")
        tl.result(c, "explore", "ok" if found else "failed", None if found else "NOT_FOUND")
    a2 = reduce(tl.events(), tl.gates)["steps"][0]["attempts"][1]
    assert a2["why"] == "NOT_FOUND -> explore: step back 0.15 m"


def test_non_finite_and_malformed_gate_rows_never_break_the_view():
    import random

    ev, gates = build_demo()
    bad = dict(gates[0], measured={"score": float("nan")}, threshold={"min": float("inf")})
    v = reduce(ev, [bad, *gates[1:]])
    json.dumps(v, allow_nan=False)  # what the route's JSONResponse does
    rng = random.Random(7)
    junk = [None, 7, "x", [1, 2], {"a": [1]}, float("nan"), -1, True, {}]
    for _ in range(300):
        e2 = [dict(e) for e in ev]
        g2 = [dict(g) for g in gates]
        for rows in (e2, g2):
            r = rng.choice(rows)
            r[rng.choice(list(r))] = rng.choice(junk)
        json.dumps(reduce(e2, g2), allow_nan=False)


def test_emit_plan_never_raises_without_strict():
    em = EventEmitter(MemorySink(), "r", clock=Clock())
    assert emit_plan(em, {"task": "t", "nodes": [], "version": "x"}) is None and emit_plan(em, 3) is None and len(em.errors) == 2


def test_refused_plan_graph_call_shows_in_the_version_strip():
    ev = [{"kind": "tool_call_start", "seq": 0, "t_wall": 0.0, "call_id": "t0", "turn": 1, "skill": "plan_graph", "args": {"task": "t", "nodes": 3},
           "tool_kind": "state"},
          {"kind": "tool_call_result", "seq": 1, "t_wall": 0.1, "call_id": "t0", "turn": 1, "skill": "plan_graph", "status": "failed",
           "error_code": "PLAN_REFUSED", "summary": "plan REFUSED by the static check (1 issue(s)): UNKNOWN_TOOL n1", "duration_s": 0.0}]  # fmt: skip
    v = reduce(ev)
    assert v["versions"] == [{"version": 1, "reason": "PLAN_REFUSED", "n_steps": 3, "accepted": False, "source": "tool_call", "stamp": 0.1,
                              "issues": ["plan REFUSED by the static check (1 issue(s)): UNKNOWN_TOOL n1"]}]  # fmt: skip
    assert v["graph_version"] is None and v["steps"] == []


def test_fixture_regenerates(tmp_path):
    ev, gates = build_demo(tmp_path)

    def strip(rows):
        return [json.dumps(r, sort_keys=True) for r in rows]

    assert strip(json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()) == \
        strip(json.loads(x) for x in (FIX / "events.jsonl").read_text().splitlines())  # fmt: skip
    assert strip(json.loads(x) for x in (tmp_path / "gate_verdicts.jsonl").read_text().splitlines()) == \
        strip(json.loads(x) for x in (FIX / "gate_verdicts.jsonl").read_text().splitlines())  # fmt: skip


def test_events_are_schema_valid_against_the_golden():
    import jsonschema

    gold = json.loads((ROOT / "schemas" / "json" / "ui_events.json").read_text())
    v = jsonschema.Draft202012Validator(gold)
    for r in (json.loads(x) for x in (FIX / "events.jsonl").read_text().splitlines()):
        assert not list(v.iter_errors(r)), r["seq"]


# ------------------------------------------------------------------------------------------------------ the route
fastapi = pytest.importorskip("fastapi")


def _client(run: Path, live: bool = False):
    from fastapi.testclient import TestClient

    from agentic_humanoids.ui.config import load_ui_config
    from agentic_humanoids.ui.server import create_app

    return TestClient(create_app(run, load_ui_config(["replay.speed=0"]), live=live))


def test_plan_route_follows_a_live_run_as_it_grows(tmp_path):
    d = tmp_path / "taskloop_plan"
    d.mkdir()
    lines = (FIX / "events.jsonl").read_text().splitlines(keepends=True)
    cut = next(i for i, x in enumerate(lines) if json.loads(x).get("approval_id") == "a2")
    (d / "events.jsonl").write_text("".join(lines[:cut]))
    c = _client(d, live=True)
    v = c.get("/api/run/taskloop_plan/plan").json()
    assert v["steps"][1]["id"] == "reach" and v["steps"][1]["status"] == "running" and v["n_gate_verdicts"] == 0
    (d / "events.jsonl").write_text("".join(lines))
    shutil.copy(FIX / "gate_verdicts.jsonl", d / "gate_verdicts.jsonl")
    v = c.get("/api/run/taskloop_plan/plan").json()
    assert v["graph_version"] == 2 and v["n_gate_verdicts"] == 4 and v["final"]["status"] == "stopped"


def test_plan_route_serves_the_fixture_and_replays_until_a_seq():
    c = _client(FIX)
    r = c.get("/api/run/taskloop_plan/plan")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    v = r.json()
    ev, gates = build_demo()
    assert {k: x for k, x in v.items() if k not in ("run", "refresh_ms", "until_seq")} == json.loads(json.dumps(reduce(ev, gates)))
    assert v["run"] == "taskloop_plan" and v["refresh_ms"] == 400 and v["graph_version"] == 2
    seq = next(e["seq"] for e in ev if e["kind"] == "plan_graph" and e["version"] == 2) - 1
    early = c.get(f"/api/run/taskloop_plan/plan?until_seq={seq}").json()
    assert early["graph_version"] == 1 and _step(early, "reach")["status"] == "ok" and early["last_seq"] == seq
    assert c.get("/api/run/taskloop_plan/plan?until_seq=-1").status_code == 400
    other = c.get("/api/run/sort3_out_of_reach/plan").json()  # a sort run: no plan (the panel stays hidden)
    assert other["steps"] == [] and other["versions"] == []


def test_plan_route_refuses_path_traversal_and_unknown_runs(tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(FIX, runs / "taskloop_plan")
    (tmp_path / "secret").mkdir()
    (runs / "link_out").symlink_to(tmp_path / "secret")
    c = _client(runs / "taskloop_plan")
    for bad in ("..", "%2e%2e", ".hidden", "a%2Fb", "link_out", "x..y"):
        r = c.get(f"/api/run/{bad}/plan")
        assert r.status_code in (400, 404), (bad, r.status_code)
        assert "steps" not in r.json()
    assert c.get("/api/run/link_out/plan").status_code == 400  # symlink out of the runs folder
    assert c.get("/api/run/no_such_run/plan").status_code == 404


# ------------------------------------------------------------------------------------------------------ the page
def test_page_has_the_plan_panel():
    c = _client(FIX)
    html = c.get("/").text
    assert 'id="plan-panel"' in html and "/static/plan.js" in html
    assert c.get("/static/plan.js").status_code == 200


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_plan_js_helpers_in_node():
    v = reduce(*build_demo())
    code = (f"const H = require({json.dumps(str(JS))}); const v = {json.dumps(v)};"
            "const r = v.steps.find(s => s.id === 'reach');"
            "console.log(JSON.stringify({comp: H.planComponents(v), dc: H.planChipLabel(r.attempts[0].stages[1].uses[0]),"
            " line: H.planAttemptLine(r.attempts[1], false), folded: H.planAttemptLine(r.attempts[0], true),"
            " esc: H.planEsc('<b a=\"1\">'), kinds: H.PLAN_KINDS}))")  # fmt: skip
    out = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert out["comp"][:4] == ["agent", "perc", "dc", "sonic"] and out["dc"] == "DreamControl new"
    assert out["line"] == "attempt 2 · why: ERROR_IN_IK_WINDOW -> IK correction 6.1 cm"
    assert out["folded"].startswith("attempt 1 · C2_pregrasp [ERROR_IN_IK_WINDOW]")
    assert out["esc"] == "&lt;b a=&quot;1&quot;&gt;"
    from agentic_humanoids.ui.plan_view import PLAN_EVENT_KINDS

    assert set(out["kinds"]) == set(PLAN_EVENT_KINDS)  # the page refetches on exactly the kinds the reducer reads
