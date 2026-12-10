"""M7 UI events: schema, sinks, StateSampler and the emit points (agent loop, SkillToolEnv, API-2, pick runtime, video).

CPU only: the pure-Python sort (FakeSortExecutor) and the kinematic pick fake with a stub API-1 (synthetic clips).
Run: .envs/sonic/bin/python -m pytest -q tests/unit/test_ui_events.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentic_humanoids.agent.fake_sort import FakeSortExecutor
from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall
from agentic_humanoids.agent.llm.mock_loop import SortPolicyProvider
from agentic_humanoids.agent.loop import AgentLoop
from agentic_humanoids.agent.loop_config import load_loop_config
from agentic_humanoids.common.errors import AHError, make_error
from agentic_humanoids.common.events import (
    EventEmitter,
    FanoutSink,
    JsonlSink,
    MemorySink,
    StateSampler,
    check_invariants,
    read_events,
)
from agentic_humanoids.schemas import CanonicalMotion, Phase, save_npz
from agentic_humanoids.schemas.ui_events import EVENT_KINDS, parse_event, ui_events_json_schema

ROOT = Path(__file__).resolve().parents[2]


class Scripted:
    """Provider replaying a fixed list of (tool, args) calls; ``None`` = a reply without a tool call."""

    name, model = "scripted", "scripted-v1"

    def __init__(self, calls, text: str | None = "next step") -> None:
        self.calls, self.n, self.text = calls, 0, text

    def complete(self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None):
        c = self.calls[min(self.n, len(self.calls) - 1)]
        self.n += 1
        if c == "raise":
            raise AHError(make_error("SERVICE_UNAVAILABLE", "provider down", stage="agent"))
        return LLMResponse(text=self.text, tool_calls=[] if c is None else [ToolCall(name=c[0], arguments=c[1])])


# ----------------------------------------------------------------------------------------------------------- schema
def test_golden_matches_schema():
    gold = json.loads((ROOT / "schemas" / "json" / "ui_events.json").read_text())
    assert gold == json.loads(json.dumps(ui_events_json_schema(), sort_keys=True))
    assert set(gold["discriminator"]["mapping"]) == set(EVENT_KINDS)


def test_envelope_is_required_and_extra_keys_are_rejected():
    ok = {"kind": "user_message", "run_id": "r", "seq": 0, "t_wall": 1.0, "text": "hi"}
    assert parse_event(ok).call_id is None
    for bad in ({k: v for k, v in ok.items() if k != "seq"}, {**ok, "seq": -1}, {**ok, "extra": 1}, {**ok, "kind": "nope"}):
        with pytest.raises(Exception):
            parse_event(bad)


def test_emitter_drops_invalid_events_unless_strict():
    em = EventEmitter(MemorySink(), "r")
    assert em.emit("tool_call_start", skill="x") is None and len(em.errors) == 1 and em.seq == 0
    with pytest.raises(Exception):
        EventEmitter(MemorySink(), "r", strict=True).emit("tool_call_start", skill="x")


def test_fanout_survives_a_broken_sink(tmp_path):
    class Broken:
        def write(self, ev):
            raise OSError("disk full")

        def close(self):
            pass

    mem = MemorySink()
    em = EventEmitter(FanoutSink(Broken(), mem, JsonlSink(tmp_path)), "r")
    em.emit("user_message", text="a")
    assert len(mem.events) == 1 and em.sink.errors and len(read_events(tmp_path)) == 1


# ------------------------------------------------------------------------------------------- agent loop (pure fake)
def test_fake_sort_writes_valid_events_jsonl(tmp_path):
    em = EventEmitter.for_run(tmp_path / "run1", strict=True)
    env = FakeSortExecutor()
    res = AgentLoop(SortPolicyProvider(), events=em).run("sort the cubes into the buckets by colour", env)
    em.close()
    assert res.status == "done" and env.verdict()["n_sorted"] == 3
    lines = (tmp_path / "run1" / "events.jsonl").read_text().splitlines()
    evs = [parse_event(ln) for ln in lines]                       # every line validates against the schema
    assert check_invariants(evs) == []
    kinds = Counter(e.kind for e in evs)
    assert kinds["tool_call_start"] == kinds["tool_call_result"] == res.n_tool_calls == 7
    assert evs[0].kind == "session_state" and evs[1].kind == "user_message" and evs[1].text.startswith("sort")
    last = evs[-1]
    assert last.kind == "task_complete" and last.success is True and last.metrics["n_sorted"] == 3
    assert last.per_object == {"cube_red": "correct", "cube_green": "correct", "cube_blue": "correct"}
    assert evs[-2].kind == "session_state" and evs[-2].state == "finished"
    starts = [e for e in evs if e.kind == "tool_call_start"]
    assert [(s.skill, s.args.get("object_id"), s.tool_kind) for s in starts[:2]] == [
        ("pick_side_table", "cube_red", "skill"), ("place", "bucket_red", "skill")]
    assert starts[-1].skill == "done" and starts[-1].tool_kind == "terminal"
    p = next(e for e in evs if e.kind == "perception_result")
    assert p.source == "loop_start" and p.backend == "gt" and p.perceiver == "FakeSortExecutor" and p.n_objects == 6
    assert all(e.t_sim is None and e.video_frame is None for e in evs)   # no runtime bound


def test_retry_failure_and_errors_are_visible():
    env = FakeSortExecutor()
    calls = [("place", {"object_id": "bucket_red"}), ("place", {"object_id": "bucket_red"}),   # hand empty: fails twice
             ("pick_side_table", {"object_id": "cube_red"}), None, ("perceive", {}), ("done", {"summary": "gave up"})]
    em = EventEmitter(MemorySink(), "r", strict=True)
    res = AgentLoop(Scripted(calls), events=em).run("put red away", env)
    evs = em.sink.events
    assert res.status == "done" and check_invariants(evs) == []
    starts = [e for e in evs if e.kind == "tool_call_start"]
    assert [(s.skill, s.attempt, s.retry_of) for s in starts[:2]] == [("place", 1, None), ("place", 2, "c1_0")]
    results = {e.call_id: e for e in evs if e.kind == "tool_call_result"}
    assert results["c1_0"].status == "failed" and results["c1_0"].error_code and results["c2_0"].status == "failed"
    assert any(e.kind == "error" and e.recoverable for e in evs)                  # turn 3: no tool call
    assert [e.text for e in evs if e.kind == "agent_text"][0] == "next step"
    pr = [e for e in evs if e.kind == "perception_result"]
    assert [p.source for p in pr] == ["loop_start", "perceive"] and pr[1].call_id == "c5_0"  # inside the tool call
    assert evs[-1].kind == "task_complete" and evs[-1].success is False and evs[-1].summary == "gave up"


def test_provider_error_and_budget_end_with_task_complete():
    em = EventEmitter(MemorySink(), "r", strict=True)
    res = AgentLoop(Scripted(["raise"]), events=em).run("x", FakeSortExecutor())
    assert res.status == "provider_error"
    kinds = [e.kind for e in em.sink.events]
    assert kinds[-3:] == ["error", "session_state", "task_complete"] and em.sink.events[-2].state == "failed"
    em2 = EventEmitter(MemorySink(), "r", strict=True)
    cfg = load_loop_config(["calls_per_turn=1"])

    class Two(Scripted):
        def complete(self, *a, **k):
            return LLMResponse(tool_calls=[ToolCall(name="get_state", arguments={}), ToolCall(name="perceive", arguments={})])

    res2 = AgentLoop(Two([]), cfg=cfg, events=em2).run("x", FakeSortExecutor(), budget=cfg.budget.model_copy(update={"max_tool_calls": 4}))
    evs = em2.sink.events
    assert res2.status == "budget_exhausted" and check_invariants(evs) == []
    assert {e.status for e in evs if e.kind == "tool_call_result" and e.skill == "perceive"} == {"rejected"}


def test_perception_backend_without_info_is_unknown():
    class NoInfo(FakeSortExecutor):
        perception_info = None

    em = EventEmitter(MemorySink(), "r", strict=True)
    AgentLoop(Scripted([("done", {"summary": "x"})]), events=em).run("x", NoInfo())
    p = next(e for e in em.sink.events if e.kind == "perception_result")
    assert (p.backend, p.perceiver) == ("unknown", "NoInfo")


def test_tool_call_start_names_the_model_that_decided():
    """``model`` = the reply's ``LLMResponse.model``; None when the provider only echoed the request placeholder."""

    class Named(Scripted):
        def complete(self, *a, **k):
            return super().complete(*a, **k).model_copy(update={"model": "claude-x"})

    em = EventEmitter(MemorySink(), "r", strict=True)
    AgentLoop(Named([("done", {"summary": "x"})]), events=em).run("x", FakeSortExecutor())
    assert [e.model for e in em.sink.events if e.kind == "tool_call_start"] == ["claude-x"]
    em = EventEmitter(MemorySink(), "r", strict=True)
    AgentLoop(SortPolicyProvider(), events=em).run("sort", FakeSortExecutor())   # echoes request_model "loop-v1"
    assert {e.model for e in em.sink.events if e.kind == "tool_call_start"} == {None}


def test_recorded_cassette_replays_its_model(tmp_path):
    from agentic_humanoids.agent.llm.replay import RecordingProvider, ReplayProvider, read_cassette, write_cassette

    class Named(Scripted):
        def complete(self, *a, **k):
            r = super().complete(*a, **k)
            raw = {"tool_calls": [{"tool_name": c.name, **c.arguments} for c in r.tool_calls], "text": r.text}
            return r.model_copy(update={"model": "claude-x", "raw": raw})

    rec = RecordingProvider(Named([("done", {"summary": "x"})]))
    AgentLoop(rec).run("x", FakeSortExecutor())
    cas = tmp_path / "c.jsonl"
    write_cassette(cas, rec.records)
    assert {r["model"] for r in read_cassette(cas).values()} == {"claude-x"}
    em = EventEmitter(MemorySink(), "r", strict=True)
    rp = ReplayProvider(cassette=cas, mode="by_hash", model=load_loop_config().request_model)
    AgentLoop(rp, events=em).run("x", FakeSortExecutor())
    assert [e.model for e in em.sink.events if e.kind == "tool_call_start"] == ["claude-x"]


@pytest.mark.parametrize("with_events", [False, True])
def test_observer_payloads_unchanged(with_events):
    """The console observer sees exactly what it saw before M7: the golden was captured at the pre-M7 commit fbf580d
    (``git archive fbf580d src configs`` into a temp folder, then with ``AH_ROOT`` / ``PYTHONPATH`` pointing there:
    ``AgentLoop(SortPolicyProvider(), observer=lambda k, p: seen.append([k, p])).run("sort", FakeSortExecutor())``,
    ``seen`` dumped as JSON)."""
    seen = []
    em = EventEmitter(MemorySink(), "r", strict=True) if with_events else None
    AgentLoop(SortPolicyProvider(), observer=lambda k, p: seen.append([k, p]), events=em).run("sort", FakeSortExecutor())
    gold = json.loads((ROOT / "tests" / "fixtures" / "agent" / "loop_observer_pre_m7.json").read_text())
    assert json.loads(json.dumps(seen)) == gold


# ------------------------------------------------------------------- SkillToolEnv + API-2 on the kinematic pick fake
def _synth_clip(T: int = 120, c: int = 54, root=(0.0, 0.0)) -> CanonicalMotion:
    m = CanonicalMotion.standing(T)
    q = np.asarray(m.q, dtype=np.float64).copy()
    s = np.clip((np.arange(T) - 20) / (c - 20), 0, 1)
    s = 3 * s**2 - 2 * s**3
    q[:, 22], q[:, 25] = -1.1 * s, 0.4 * s
    rp = np.asarray(m.root_pos, dtype=np.float64).copy()
    rp[:, 0] += root[0]
    rp[:, 1] += root[1]
    rp[:, 2] = 0.778
    return m.copy(q=q.astype(np.float32), root_pos=rp.astype(np.float32), contact_frame=c, end_effector="right_rubber_hand",
                  phases=[Phase("hold", 0, 20), Phase("reach", 20, c), Phase("contact", c, c + 10), Phase("retract", c + 10, T)])  # fmt: skip


class StubApi1:
    def __init__(self, tmp: Path) -> None:
        self.tmp, self.n = tmp, 0

    def __call__(self, req: dict):
        self.n += 1
        fp = req["target"]["frame_pose_world"]["pos"]
        p = self.tmp / f"clip{self.n}.npz"
        save_npz(_synth_clip(root=(fp[0], fp[1])), p)
        return SimpleNamespace(state=SimpleNamespace(value="SUCCEEDED"), motion_path=str(p), error=None,
                               provenance=SimpleNamespace(extra={"source": "stub", "profile": "side_stand"}))  # fmt: skip


def _pick_rt(tmp_path):
    from agentic_humanoids.orchestrator.pick.config import PRE_PLACE_FIX, load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import target_of, task_scene

    # StubApi1's synthetic clips have no reach the side_palm transit can use (the place-fix default needs the pick
    # bank, see test_orchestrator_pick.py); these tests are about events, so they run the pre-place-fix side_back pick
    pcfg = load_pick_config(["grasp.ik.restarts=12", *PRE_PLACE_FIX])
    sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe", layout=0))
    tgt = target_of(pcfg, "t_sort_probe", 0)[0]
    o = sim.objects()[tgt]
    sim.reset(0, (float(o["pos"][0]) - pcfg.approach.standoff_x_m, 0.0, 0.0))  # at the pick stance (no walk bank)
    clips = tmp_path / "clips"
    clips.mkdir()
    return PickRuntime.from_config(sim, pcfg=pcfg, walk=False, api1=StubApi1(clips)), tgt


def _pick_place_cfg():
    return load_loop_config(["tools.skills=[pick_side_table,place,rotate_wrist]", "tools.extra_accepts={pick_side_table: [cube]}"])


def test_skill_tool_env_pick_place_events_and_state(tmp_path):
    from agentic_humanoids.orchestrator.agent_env import SkillToolEnv
    from agentic_humanoids.orchestrator.events import attach_events

    rt, tgt = _pick_rt(tmp_path)
    run = tmp_path / "ui" / "run2"
    em = EventEmitter.for_run(run, strict=True)
    sampler = StateSampler(run)
    attach_events(rt, em, sampler)
    env = SkillToolEnv(rt)
    calls = [("perceive", {}), ("pick_side_table", {"object_id": tgt}), ("place", {"object_id": "basket"}), ("done", {"summary": "ok"})]
    res = AgentLoop(Scripted(calls), cfg=_pick_place_cfg()).run(f"put {tgt} in the basket", env)
    em.close()
    sampler.close()
    assert res.status == "done", [(s.name, s.result.error_code, s.result.message) for s in res.steps]
    evs = read_events(run)
    assert check_invariants(evs) == []
    by = Counter(e.kind for e in evs)
    assert by["skill_start"] == by["skill_result"] == 2 and by["perception_result"] == 2
    # skill / detector events sit inside the agent's tool call (same call_id)
    pick_call = next(e.call_id for e in evs if e.kind == "tool_call_start" and e.skill == "pick_side_table")
    inner = [e for e in evs if e.call_id == pick_call and e.kind not in ("tool_call_start", "tool_call_result")]
    # pipeline stages (skill_stage): running markers while the pick runs, then the finished stages, before the verdicts
    running = [e.stage for e in inner if e.kind == "skill_stage" and e.status == "running"]
    final = [e.stage for e in inner if e.kind == "skill_stage" and e.status != "running"]
    assert running == ["generate", "track"] and {"plan", "generate", "refine", "track", "grasp"} <= set(final) and final[-1] == "verify"
    # the DreamControl stage turns ok as soon as API-1 returns (before SONIC starts), not only at the end of the call
    assert [(e.stage, e.status) for e in inner if e.kind == "skill_stage"][:3] == [("generate", "running"), ("generate", "ok"), ("track", "running")]
    kinds = [e.kind for e in inner]
    assert max(i for i, k in enumerate(kinds) if k == "skill_stage") < kinds.index("detector_status")
    # API-1 progress (generation_status: requested, then done) sits inside the call too, before the verdicts
    gen = [e for e in inner if e.kind == "generation_status"]
    assert [e.stage for e in gen] == ["requested", "done"], [e.stage for e in gen]
    assert max(i for i, k in enumerate(kinds) if k == "generation_status") < kinds.index("detector_status")
    inner = [e for e in inner if e.kind not in ("skill_stage", "generation_status")]
    assert [e.kind for e in inner] == ["skill_start", "detector_status", "skill_result"]
    sr = inner[-1]
    assert sr.skill == "pick_side_table" and sr.why["executor"] == "pick" and sr.why["motion_source"] == "stub"
    assert sr.why["profiles"]["api1"] == "side_stand" and sr.why["files"]["motion"].endswith(".npz")
    assert sr.grasp_mode.startswith("attach")
    det = inner[1]
    assert det.name == "pick" and det.subject == tgt and det.passed is (sr.status == "SUCCEEDED")
    assert det.thresholds and all(isinstance(v, (int, float, bool, str)) for v in det.thresholds.values())
    place_call = next(e.call_id for e in evs if e.kind == "tool_call_start" and e.skill == "place")
    place_det = [e.name for e in evs if e.kind == "detector_status" and e.call_id == place_call]
    # the place-fix path reports container_detector (+ basket_detector); the pre-place-fix path only basket_detector
    assert place_det in (["basket"], ["container", "basket"]), place_det
    p = [e for e in evs if e.kind == "perception_result"]
    assert {e.backend for e in p} == {"gt"} and {e.perceiver for e in p} == {"GTPickPerceiver"}
    assert [e.source for e in p] == ["perceive", "perceive"] and p[0].call_id is None and p[1].call_id == "c1_0"
    assert evs[-1].kind == "task_complete" and evs[-1].grasp_mode.startswith("attach")
    # t_sim is bound to the sim clock and never goes back
    ts = [e.t_sim for e in evs if e.t_sim is not None]
    assert ts == sorted(ts) and ts[-1] > 1.0
    # state.jsonl at events.state_hz (10 Hz) in sim time
    rows = [json.loads(x) for x in (run / "state.jsonl").read_text().splitlines()]
    t = [r["t_sim"] for r in rows]
    assert len(rows) >= 10 and all(0.099 <= b - a <= 0.101 for a, b in zip(t, t[1:])), t[:5]
    assert len(rows[0]["q"]) == 29 and len(rows[0]["root_quat_wxyz"]) == 4 and tgt in rows[0]["objects"]
    assert any(r["attached"] == tgt for r in rows)                        # the attachment grasp is visible in state


_WRITES: list[str] | None = None


def _audit(event, args):  # records every file opened for writing while _WRITES is a list (audit hooks cannot be removed)
    if _WRITES is None or event != "open" or not args or not isinstance(args[0], (str, bytes, Path)):
        return
    mode, flags = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else 0)
    import os

    w = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool((flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
    if w:
        _WRITES.append(os.fsdecode(args[0]))


@pytest.mark.slow
def test_without_a_sink_nothing_is_written(tmp_path, monkeypatch):
    """No emitter: a pick, a place and a wrist rotation through SkillToolEnv + API-2 open no file for writing anywhere
    (Python's ``open`` audit event, so writes under the repo root or runs/ count too), and no emitter / sampler code
    runs."""
    global _WRITES
    import sys

    from agentic_humanoids.common import events as ev_mod
    from agentic_humanoids.orchestrator.agent_env import SkillToolEnv

    monkeypatch.chdir(tmp_path)
    rt, tgt = _pick_rt(tmp_path)          # the stub API-1 writes its clips into tmp_path/clips (that is the stub, not M7)
    env = SkillToolEnv(rt)
    assert env.events is None and rt.sim.state_sampler is None
    for name in ("emit", "on_task_complete"):
        monkeypatch.setattr(ev_mod.EventEmitter, name, lambda *a, **k: pytest.fail("emitter used without a sink"))
    monkeypatch.setattr(ev_mod.StateSampler, "sample", lambda *a, **k: pytest.fail("state sampled without a sampler"))
    if not getattr(sys, "_ah_m7_audit", False):
        sys.addaudithook(_audit)
        sys._ah_m7_audit = True
    turn = {"side": "right", "axis": "roll", "angle_deg": 45}
    calls = [("perceive", {}), ("pick_side_table", {"object_id": tgt}), ("place", {"object_id": "basket"}),
             ("rotate_wrist", turn), ("done", {"summary": "ok"})]  # fmt: skip
    _WRITES = []
    try:
        res = AgentLoop(Scripted(calls), cfg=_pick_place_cfg()).run("x", env)
        writes = list(_WRITES)
    finally:
        _WRITES = None
    assert res.status == "done" and [s.name for s in res.steps][1:3] == ["pick_side_table", "place"] and rt.sim._step > 0
    clips = str(tmp_path / "clips")
    assert any(w.startswith(clips) for w in writes)                     # the hook sees writes (the stub's clips)
    assert [w for w in writes if not w.startswith(clips)] == []


def test_video_frame_is_stamped_from_the_runtime():
    from agentic_humanoids.orchestrator.events import attach_events

    sim = SimpleNamespace(_step=50, step_s=0.02, video_frame_index=lambda: 12)
    rt = SimpleNamespace(sim=sim, extra={})
    em = attach_events(rt, EventEmitter(MemorySink(), "r"))
    ev = em.emit("agent_text", turn=1, text="hello")
    assert (ev.t_sim, ev.video_frame) == (1.0, 12) and sim.ui_events is em


def test_video_start_stop_events(tmp_path):
    from agentic_humanoids.orchestrator.video import RunVideoMixin, make_video_session

    class Rt(RunVideoMixin):
        def _video_state(self):
            return {"root_pos": [0, 0, 0.78], "root_quat": [1, 0, 0, 0], "q": [0.0] * 29, "objects": {}}

    rt = Rt()
    rt.video = make_video_session(None, env={})
    rt.ui_events = EventEmitter(MemorySink(), "r", strict=True, video_frame=rt.video_frame_index)
    rt.start_video(tmp_path / "video")
    for k in range(6):
        rt._video_step(0.02 * (k + 1))
    e = rt.ui_events.emit("agent_text", turn=1, text="mid-run")
    assert e.video_frame == 3                                   # every_n_steps = 2: 3 frames captured after 6 steps
    start = rt.ui_events.sink.events[0]
    assert (start.kind, start.action, start.frames, start.fps) == ("video", "start", 0, rt.video.vc.fps)


def test_video_recorded_around_a_whole_loop_keeps_task_complete_last(tmp_path):
    """attach_events stops the run video just before task_complete, so its stop event comes first; the episode's
    later stop_video() (as IsaacPickRuntime.close() does) finds nothing recording, and late events are refused."""
    from agentic_humanoids.orchestrator.events import attach_events
    from agentic_humanoids.orchestrator.video import RunVideoMixin, make_video_session

    class Rt(RunVideoMixin):
        step_s, _step = 0.02, 0

        def _video_state(self):
            return {"root_pos": [0, 0, 0.78], "root_quat": [1, 0, 0, 0], "q": [0.0] * 29, "objects": {}}

    sim = Rt()
    sim.video = make_video_session(None, env={})
    stops = []

    def fake_stop(extra=None):  # no mp4 encoding in a unit test: the session's first stop returns a result, then None
        stops.append(extra)
        return None if len(stops) > 1 else {"mp4": {"world": "w.mp4"}, "fps": 25.0, "source": "mujoco_egl",
                                            "provenance": str(tmp_path / "video" / "provenance.json")}  # fmt: skip

    sim.video.stop = fake_stop
    em = attach_events(SimpleNamespace(sim=sim, extra={}), EventEmitter.for_run(tmp_path / "run"))
    sim.start_video(tmp_path / "video")
    for _ in range(4):
        sim._step += 1
        sim._video_step(sim._step * sim.step_s)
    res = AgentLoop(SortPolicyProvider(), events=em).run("sort the cubes", FakeSortExecutor())
    assert sim.stop_video() is None                                    # episode close(): already stopped, no event
    assert em.emit("user_message", text="late") is None and em.errors[-1].endswith("after task_complete")
    em.close()
    evs = read_events(tmp_path / "run")
    assert res.status == "done" and check_invariants(evs) == []
    assert [e.kind for e in evs[-3:]] == ["session_state", "video", "task_complete"]
    assert (evs[-2].action, evs[-2].frames, evs[-2].mp4) == ("stop", 2, {"world": "w.mp4"}) and len(stops) == 2


def test_execute_skill_always_closes_skill_start(monkeypatch):
    """A raising executor path (outside _execute_skill's own try) and a failing payload builder both still end in a
    skill_result; nothing escapes API-2."""
    from agentic_humanoids.orchestrator import events as oev
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.fakes import make_fake_runtime
    from agentic_humanoids.orchestrator.pick import execute as pick_exec
    from agentic_humanoids.schemas import SkillRequest

    def boom(*a, **k):
        raise RuntimeError("pick path crashed")

    monkeypatch.setattr(pick_exec, "execute_pick_skill", boom)
    rt = make_fake_runtime()
    em = rt.extra["events"] = EventEmitter(MemorySink(), "r")
    r = execute_skill(SkillRequest(skill_id="place", object_id="basket"), rt)
    evs = em.sink.events
    assert r.status.value == "ERROR" and "pick path crashed" in r.error.message
    assert [e.kind for e in evs] == ["skill_start", "skill_result"] and evs[1].status == "ERROR"
    assert evs[1].why["executor"] == "pick" and evs[1].request_id == evs[0].request_id

    monkeypatch.setattr(oev, "skill_result_fields", boom)
    r2 = execute_skill(SkillRequest(skill_id="make_sandwich", target={"position": [1, 0, 1]}), rt)
    last = em.sink.events[-1]
    assert r2.status.value == "ERROR" and (last.kind, last.status, last.why) == ("skill_result", "ERROR", {"executor": "press"})
    assert any(e.startswith("skill_result: fields: RuntimeError") for e in em.errors)


def test_state_sampler_restarts_after_a_sim_reset(tmp_path):
    s = StateSampler(tmp_path, hz=10.0, clock=lambda: 0.0)
    kw = dict(root_pos=[0, 0, 0.78], root_quat=[1, 0, 0, 0], q=[0.0] * 29)
    for t in (0.0, 0.1, 0.2, 5.0, 5.1):                 # episode 1 ends at 5.1 s
        if s.due(t):
            s.sample(t, **kw)
    for k in range(1, 16):                              # reset: sim time restarts at 0.02 s
        if s.due(0.02 * k):
            s.sample(0.02 * k, **kw)
    s.close()
    t = [json.loads(x)["t_sim"] for x in (tmp_path / "state.jsonl").read_text().splitlines()]
    assert t == [0.0, 0.1, 0.2, 5.0, 5.1, 0.02, 0.12, 0.22]


def test_run_dir_for_uses_the_configured_subdir():
    from agentic_humanoids.common.events import load_events_config, run_dir_for

    cfg = load_events_config(["events.runs_subdir=runs/ui_test"])
    assert run_dir_for("sort_7", cfg) == ROOT / "runs" / "ui_test" / "sort_7"
    with pytest.raises(ValueError):
        run_dir_for("../escape")


@pytest.mark.slow
def test_kinematic_fake_three_cube_sort_writes_valid_events(tmp_path, capsys):
    """Plan M7 acceptance on the kinematic pick fake: 3 x (pick_side_table, place) through SkillToolEnv + API-2 on
    t_sort_probe (3 cubes, one basket: the three-bucket sort scene is M5's, not on main yet) writes an events.jsonl
    that validates, with the invariants holding, whatever each skill's outcome."""
    from agentic_humanoids.orchestrator.agent_env import SkillToolEnv
    from agentic_humanoids.orchestrator.events import attach_events

    rt, tgt = _pick_rt(tmp_path)
    run = tmp_path / "ui" / "sort3"
    sampler = StateSampler(run)
    em = attach_events(rt, EventEmitter.for_run(run, strict=True), sampler)
    env = SkillToolEnv(rt)
    cubes = [tgt] + [c for c in ("cube_red", "cube_green", "cube_blue") if c != tgt]
    calls = [("perceive", {})]
    for c in cubes:
        calls += [("pick_side_table", {"object_id": c}), ("place", {"object_id": "basket"})]
    calls.append(("done", {"summary": "sorted"}))
    cfg = load_loop_config(["tools.skills=[pick_side_table,place,rotate_wrist]", "tools.extra_accepts={pick_side_table: [cube]}"])
    budget = cfg.budget.model_copy(update={"max_consecutive_failures": 10})
    res = AgentLoop(Scripted(calls), cfg=cfg).run("put every cube in the basket", env, budget=budget)
    em.close()
    sampler.close()
    evs = [parse_event(ln) for ln in (run / "events.jsonl").read_text().splitlines()]
    assert res.status == "done" and check_invariants(evs) == [] and evs[-1].kind == "task_complete"
    results = [e for e in evs if e.kind == "skill_result"]
    assert [e.skill for e in results] == ["pick_side_table", "place"] * 3
    assert all(e.why["executor"] == "pick" for e in results)
    assert sum(e.kind == "detector_status" for e in evs) >= 3
    outcome = [(e.skill, e.status, e.failure_mode, (e.message or "")[:60]) for e in results]
    with capsys.disabled():
        print("\nkinematic 3-cube sort outcomes:", outcome)            # measured; reported in the ticket notes
    assert outcome[0][1] == "SUCCEEDED"                                # the first cube is at the pick stance
