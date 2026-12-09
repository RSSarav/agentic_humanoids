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
    assert p.source == "loop_start" and p.backend == "FakeSortExecutor" and p.n_objects == 6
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


def test_observer_payloads_unchanged():
    seen = []
    AgentLoop(SortPolicyProvider(), observer=lambda k, p: seen.append(k)).run("sort", FakeSortExecutor())
    assert Counter(seen) == {"tool_call_start": 7, "tool_call_result": 7}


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
    assert [e.kind for e in inner] == ["skill_start", "detector_status", "skill_result"]
    sr = inner[-1]
    assert sr.skill == "pick_side_table" and sr.why["executor"] == "pick" and sr.why["motion_source"] == "stub"
    assert sr.grasp_mode.startswith("attach")
    det = inner[1]
    assert det.name == "pick" and det.subject == tgt and det.passed is (sr.status == "SUCCEEDED")
    place_det = [e for e in evs if e.kind == "detector_status" and e.name == "container"]
    assert len(place_det) == 1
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


def test_without_a_sink_nothing_is_written(tmp_path, monkeypatch):
    from agentic_humanoids.orchestrator.agent_env import SkillToolEnv

    monkeypatch.chdir(tmp_path)
    rt, tgt = _pick_rt(tmp_path)
    files = lambda: {p for p in tmp_path.rglob("*") if "clips" not in p.parts}  # noqa: E731 (stub API-1 clips aside)
    before = files()
    env = SkillToolEnv(rt)
    assert env.events is None and rt.sim.state_sampler is None
    turn = {"side": "right", "axis": "roll", "angle_deg": 45}      # API-2 + sim steps, without the slow pick IK
    res = AgentLoop(Scripted([("perceive", {}), ("rotate_wrist", turn), ("done", {"summary": "ok"})]), cfg=_pick_place_cfg()).run("x", env)
    assert res.status == "done" and res.steps[1].result.ok and rt.sim._step > 0
    assert files() == before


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
