"""Init's generation step (taskloop.motion.warm) and its place in the Init checks (real.init_check). No server, GPU or
robot: stand-in backends."""

from __future__ import annotations

import asyncio

from agentic_humanoids.taskloop.motion.backends import GenerationUnavailable
from agentic_humanoids.taskloop.motion.config import MotionTrackConfig, WarmupCfg
from agentic_humanoids.taskloop.motion.warm import warm_generation


class Client:
    def __init__(self, answer="job-1"):
        self.answer, self.requests = answer, []

    def submit(self, req):
        self.requests.append(req)
        return self.answer


class Backend:
    def __init__(self, client=None, fail=None):
        self.client, self.fail, self.notes = client or Client(), fail, []

    async def ensure(self):
        if self.fail:
            raise GenerationUnavailable(self.fail)


def test_unavailable_server_fails_the_check_with_the_cause(tmp_path):
    st, summary, _ = asyncio.run(warm_generation(backend=Backend(fail="local GPU 0 has 1.2 GB free < 4"), state_dir=tmp_path,
                                                 server_pid=lambda: 1))  # fmt: skip
    assert st == "failed" and "1.2 GB free" in summary


def test_warm_up_submits_one_reach_once_per_server_process(tmp_path):
    b = Backend()
    st, summary, n = asyncio.run(warm_generation(backend=b, state_dir=tmp_path, server_pid=lambda: 11))
    assert st == "ok" and "warm-up job job-1 submitted" in summary and "ready_s" in n
    req = b.client.requests[0]
    assert req.target is not None and req.options.get("mode") == "live"  # a live reach with a target
    st2, summary2, _ = asyncio.run(warm_generation(backend=b, state_dir=tmp_path, server_pid=lambda: 11))
    assert st2 == "ok" and "already warmed" in summary2 and len(b.client.requests) == 1
    asyncio.run(warm_generation(backend=b, state_dir=tmp_path, server_pid=lambda: 12))  # a restarted server: warm again
    assert len(b.client.requests) == 2


def test_refused_warm_up_request_fails_and_disabled_warm_up_only_ensures(tmp_path):
    class Refused:
        error = type("E", (), {"message": "unknown skill"})()

    st, summary, _ = asyncio.run(warm_generation(backend=Backend(Client(Refused())), state_dir=tmp_path, server_pid=lambda: 1))
    assert st == "failed" and "unknown skill" in summary
    b = Backend()
    st, summary, _ = asyncio.run(warm_generation(mc=MotionTrackConfig(warmup=WarmupCfg(enabled=False)), backend=b,
                                                 state_dir=tmp_path, server_pid=lambda: 1))  # fmt: skip
    assert st == "ok" and "warm-up off" in summary and b.client.requests == []


def test_init_runs_the_generation_check_and_reports_its_result(tmp_path):
    from agentic_humanoids.common.events import EventEmitter
    from agentic_humanoids.real.init_check import CHECKS, CheckSources, run_init
    from agentic_humanoids.real.robot_init import BringupContext

    async def no_cards():
        return []

    async def gen():
        return "ok", "API-1 ready (already running); warm-up job j submitted", {"ready_s": 0.1}

    ctx = BringupContext(EventEmitter.for_run(tmp_path, "init"), {}, tmp_path, dry_run=False)
    r = asyncio.run(run_init(ctx, None, CheckSources(lowstate_cards=no_cards, generation=gen)))
    steps = {s["step"]: s for s in r["steps"]}
    assert "generation" in [n for n, _ in CHECKS]
    assert steps["generation"]["status"] == "ok" and "warm-up job j" in steps["generation"]["summary"]
