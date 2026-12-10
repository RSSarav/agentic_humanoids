"""wave6: live DreamControl generation of the pick reach and the agent's ``motion_prompt``. CPU: kinematic fake runtime and a
stub API-1 that answers like the service (source, the text sampled, prompt_source); no GPU, no model.

Checks: the prompt flows ``SkillRequest.options.motion_prompt`` -> API-1 ``options.prompt``; a bank-only source does not send
it and says so; the explicit bank fallback is used only when configured and is recorded; an invalid prompt is refused before
any motion; provenance, the agent's tool result and the UI events (``skill_start`` / ``generation_status`` /
``skill_result``) carry the source and the text DreamControl got; the HTTP transport calls ``generate_motion``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentic_humanoids.common.errors import make_error
from agentic_humanoids.orchestrator.pick.config import PRE_PLACE_FIX as EARLIER, load_pick_config
from agentic_humanoids.orchestrator.pick.execute import PickRuntime, execute_pick_skill
from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
from agentic_humanoids.orchestrator.pick.scenes import target_of, task_scene
from agentic_humanoids.schemas import SkillRequest, save_npz
from tests.unit.test_orchestrator_pick import synth_clip

PROMPT = "a person stands in place, reaches out with the right hand and grabs the cup from the side"
CATALOGUE = "a person stands in place, grabs the cup from side and lifts up"


class ServiceStub:
    """``dict -> MotionResult-like`` answering like API-1: ``mode`` live -> source live (or ``fail_live``), bank_only ->
    source bank; ``provenance.prompt`` = the request prompt or the catalogue text. Records every request."""

    def __init__(self, tmp_path, fail_live: str | None = None) -> None:
        self.tmp, self.fail_live, self.calls = tmp_path, fail_live, []

    def __call__(self, req: dict):
        self.calls.append(req)
        opts = req.get("options") or {}
        mode = opts.get("mode", "live")
        if mode != "bank_only" and self.fail_live:
            err = make_error(self.fail_live, "service down", stage="generation", detail={"reason": "stub"})
            return SimpleNamespace(state=SimpleNamespace(value="FAILED"), motion_path=None, error=err,
                                   provenance=SimpleNamespace(prompt=None, extra={"source": "none"}), timings=None, job_id=None)
        fp = req["target"]["frame_pose_world"]["pos"]
        side = "left" if req["end_effector"].startswith("left") else "right"
        p = self.tmp / f"clip{len(self.calls)}.npz"
        save_npz(synth_clip(side, root=(fp[0], fp[1])), p)
        prompt = opts.get("prompt")
        src = "bank" if mode == "bank_only" else "live"
        prov = SimpleNamespace(prompt=prompt or CATALOGUE, extra={"source": src, "profile": "side_stand",
                                                                  "prompt_source": "request" if prompt else "skill"})
        return SimpleNamespace(state=SimpleNamespace(value="SUCCEEDED"), motion_path=str(p), error=None, provenance=prov,
                               timings=SimpleNamespace(total_s=12.5), job_id=f"job{len(self.calls)}")


def _setup(tmp_path, overrides=(), fail_live=None):
    pcfg = load_pick_config(["grasp.ik.restarts=12", *EARLIER, *overrides])
    rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, task_scene(pcfg, "t061", layout=0)), pcfg=pcfg, walk=False,
                                 api1=ServiceStub(tmp_path, fail_live))  # fmt: skip
    tgt = target_of(pcfg, "t061", 0)[0]
    o = rt.sim.objects()[tgt]
    rt.sim.reset(0, (float(o["pos"][0]) - pcfg.approach.standoff_x_m, 0.0, 0.0))
    return rt, tgt


def _req(rt, tgt, **opts):
    o = rt.sim.objects()[tgt]
    return SkillRequest(skill_id="pick_side_table", object_id=tgt, target={"position": list(o["pos"]), "frame": "world"}, seed=0,
                        request_id="call0_pick_side_table", options=opts)  # fmt: skip


LIVE = ["motion_source.mode=live", "motion_source.transport=http"]


def test_live_pick_sends_the_agents_text_and_records_it(tmp_path):
    rt, tgt = _setup(tmp_path, LIVE)
    res = execute_pick_skill(_req(rt, tgt, motion_prompt=f"  {PROMPT} "), rt)
    assert res.status.value == "SUCCEEDED", res.provenance.extra.get("failure_mode")
    sent = rt.api1.calls[0]["options"]
    assert sent["mode"] == "live" and sent["prompt"] == PROMPT
    assert rt.api1.calls[0]["num_candidates"] == rt.pcfg.motion_source.per_skill["pick_side_table"].num_candidates == 2
    assert rt.api1.calls[0]["timeout_s"] == rt.pcfg.motion_source.for_skill("pick_side_table").timeout_s  # server deadline
    a1 = res.provenance.extra["api1"]
    assert (a1["source"], a1["requested_mode"], a1["text"], a1["prompt_source"], a1["fallback"]) == ("live", "live", PROMPT, "request", None)
    assert a1["calls"][0]["prompt"] is True and a1["calls"][0]["server_total_s"] == 12.5 and a1["calls"][0]["s"] >= 0.0
    assert res.provenance.extra["motion_prompt"] == {"prompt": PROMPT, "applied": True, "reason": "live generation (motion_source.mode live)"}
    assert res.provenance.extra["motion_source"] == "API-1 http/live -> live (step-1 pick generation)"


def test_live_pick_without_a_prompt_uses_the_catalogue_text(tmp_path):
    rt, tgt = _setup(tmp_path, LIVE)
    res = execute_pick_skill(_req(rt, tgt), rt)
    assert res.status.value == "SUCCEEDED"
    assert "prompt" not in rt.api1.calls[0]["options"] and "motion_prompt" not in res.provenance.extra
    assert (res.provenance.extra["api1"]["text"], res.provenance.extra["api1"]["prompt_source"]) == (CATALOGUE, "skill")


def test_bank_only_does_not_send_the_prompt_and_says_so(tmp_path):
    rt, tgt = _setup(tmp_path)
    res = execute_pick_skill(_req(rt, tgt, motion_prompt=PROMPT), rt)
    assert res.status.value == "SUCCEEDED"
    assert rt.api1.calls[0]["options"]["mode"] == "bank_only" and "prompt" not in rt.api1.calls[0]["options"]
    rec = res.provenance.extra["motion_prompt"]
    assert rec["applied"] is False and rec["reason"].startswith("motion_source.mode is bank_only")
    assert res.provenance.extra["api1"]["source"] == "bank"


def test_fallback_none_fails_the_pick_without_touching_the_bank(tmp_path):
    rt, tgt = _setup(tmp_path, LIVE, fail_live="SERVICE_UNAVAILABLE")
    res = execute_pick_skill(_req(rt, tgt, motion_prompt=PROMPT), rt)
    assert res.status.value == "ERROR" and res.error.code.value == "SERVICE_UNAVAILABLE"
    assert res.provenance.extra["failure_mode"] == "generation"
    assert [c["options"]["mode"] for c in rt.api1.calls] == ["live"]
    assert res.provenance.extra["api1"]["fallback"] is None


def test_configured_bank_fallback_is_explicit(tmp_path):
    rt, tgt = _setup(tmp_path, [*LIVE, "motion_source.fallback=bank_only"], fail_live="TIMEOUT")
    res = execute_pick_skill(_req(rt, tgt, motion_prompt=PROMPT), rt)
    assert res.status.value == "SUCCEEDED"
    assert [(c["options"]["mode"], "prompt" in c["options"]) for c in rt.api1.calls] == [("live", True), ("bank_only", False)]
    ex = res.provenance.extra
    fb = ex["api1"]["fallback"]
    assert (fb["from_mode"], fb["to_mode"], fb["error"], fb["prompt_dropped"]) == ("live", "bank_only", "TIMEOUT", True)
    assert ex["api1"]["source"] == "bank" and ex["motion_source"].startswith("API-1 http/live -> bank (FALLBACK after TIMEOUT")
    assert ex["motion_prompt"]["applied"] is False and "source bank" in ex["motion_prompt"]["reason"]


def test_fallback_only_on_the_listed_errors(tmp_path):
    rt, tgt = _setup(tmp_path, [*LIVE, "motion_source.fallback=bank_only", "motion_source.fallback_on=[TIMEOUT]"],
                     fail_live="GENERATION_FAILED")  # fmt: skip
    res = execute_pick_skill(_req(rt, tgt), rt)
    assert res.status.value == "ERROR" and [c["options"]["mode"] for c in rt.api1.calls] == ["live"]


@pytest.mark.parametrize("bad, reason", [("x" * 201, "too_long"), (7, "not_a_string"), ("  ", "empty")])
def test_invalid_prompt_is_refused_before_any_motion(tmp_path, bad, reason):
    rt, tgt = _setup(tmp_path, LIVE)
    res = execute_pick_skill(_req(rt, tgt, motion_prompt=bad), rt)
    assert res.status.value == "ERROR" and res.error.code.value == "INVALID_REQUEST"
    assert res.error.detail["field"] == "options.motion_prompt" and res.error.detail["reason"] == reason
    assert rt.api1.calls == []


def test_events_and_tool_result_show_the_source_and_the_text(tmp_path):
    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.orchestrator.agent_env import SkillToolEnv

    rt, tgt = _setup(tmp_path, LIVE)
    em = EventEmitter(MemorySink(), "r1")
    env = SkillToolEnv(rt, events=em)
    out = env.run_skill("pick_side_table", tgt, {"motion_prompt": PROMPT})
    assert out.ok, out.message
    assert out.data["motion"] == {"source": "live", "text": PROMPT, "prompt_applied": True}
    assert env.calls[-1]["motion"]["requested_mode"] == "live" and env.calls[-1]["motion"]["calls"][0]["server_total_s"] == 12.5
    evs = em.sink.events
    start = next(e for e in evs if e.kind == "skill_start")
    assert start.options["motion_prompt"] == PROMPT
    gen = [e for e in evs if e.kind == "generation_status"]
    assert [g.stage for g in gen] == ["requested", "done"]
    assert (gen[0].mode, gen[0].text, gen[0].prompt_source) == ("live", PROMPT, "request")
    assert (gen[1].source, gen[1].text, gen[1].prompt_source, gen[1].request_id) == ("live", PROMPT, "request", "call0_pick_side_table")
    why = next(e for e in evs if e.kind == "skill_result").why
    assert (why["motion_source"], why["motion_mode"], why["motion_text"], why["motion_text_source"]) == ("live", "live", PROMPT, "request")
    assert why["motion_prompt"]["applied"] is True and "motion_fallback" not in why


def test_http_transport_calls_generate_motion(monkeypatch):
    import agentic_humanoids.motiongen.service.client as client_mod
    from agentic_humanoids.orchestrator.pick.execute import _api1_default

    seen = {}

    class FakeClient:
        def __init__(self, base_url=None):
            seen["url"] = base_url

        def generate_motion(self, req, *, timeout_s=None):
            seen["req"], seen["timeout_s"] = req, timeout_s
            return "result"

    monkeypatch.setattr(client_mod, "MotionGenClient", FakeClient)
    f = _api1_default(load_pick_config([*LIVE, "motion_source.url=http://127.0.0.1:8790", "motion_source.timeout_s=600"]))
    assert f({"skill_id": "pick_side_table"}) == "result"
    assert seen == {"url": "http://127.0.0.1:8790", "req": {"skill_id": "pick_side_table"}, "timeout_s": 600.0}
    pc = load_pick_config([*LIVE, "motion_source.per_skill.pick_side_table.timeout_s=2400"])  # per-skill deadline (wave6)
    _api1_default(pc, pc.motion_source.for_skill("pick_side_table"))({"skill_id": "pick_side_table"})
    assert seen["timeout_s"] == 2400.0 and pc.motion_source.for_skill("pick_side_table").num_candidates == 2


def test_agent_sort_offers_motion_prompt_only_with_live_generation():
    from agentic_humanoids.orchestrator.pick.sort import agent_motion_prompt

    assert agent_motion_prompt(load_pick_config()) is False
    assert agent_motion_prompt(load_pick_config(LIVE)) is True
    assert agent_motion_prompt(load_pick_config(["motion_source.mode=cache_first"])) is True
    assert agent_motion_prompt(load_pick_config(["sort.agent.motion_prompt=true"])) is True
    assert agent_motion_prompt(load_pick_config([*LIVE, "sort.agent.motion_prompt=false"])) is False
