"""Unit tests (CPU) for the API-3 state machine (078), retry policy (079) and reporting (080)."""

from __future__ import annotations

import json
import os
import random

import numpy as np
import pytest

from agentic_humanoids.common.errors import ErrorCode, make_error
from agentic_humanoids.orchestrator.reporting import RunWriter, load_run, redact
from agentic_humanoids.orchestrator.retry import decide, load_retry_policy, run_with_retry
from agentic_humanoids.orchestrator.state_machine import EDGES, STATES, TERMINAL, TRANSITIONS, CancelToken, FakeClock, StateMachine
from agentic_humanoids.common.errors import AHError
from agentic_humanoids.schemas import TaskResult


# ---- 078 state machine -----------------------------------------------------------------------------------------------
def _path_to(state: str) -> list[str]:
    """Shortest legal path OBSERVE -> state (BFS over TRANSITIONS)."""
    from collections import deque

    prev, q = {"OBSERVE": None}, deque(["OBSERVE"])
    while q:
        s = q.popleft()
        for t in TRANSITIONS[s]:
            if t not in prev:
                prev[t] = s
                q.append(t)
    out, s = [], state
    while s != "OBSERVE":
        out.append(s)
        s = prev[s]
    return out[::-1]


@pytest.mark.parametrize("edge", EDGES)
def test_every_defined_edge_is_reachable_and_logged(edge):
    a, b = edge
    sm = StateMachine(clock=FakeClock())
    for s in _path_to(a):
        sm.go(s)
    sm.go(b)
    assert sm.state == b and sm.log[-1]["from"] == a and sm.log[-1]["to"] == b


def test_transition_coverage_is_complete():
    assert set(TRANSITIONS) == set(STATES)
    assert all(not TRANSITIONS[t] for t in TERMINAL)
    assert len(EDGES) == sum(len(v) for v in TRANSITIONS.values())


def test_illegal_edge_raises_internal():
    sm = StateMachine(clock=FakeClock())
    with pytest.raises(AHError):
        sm.go("DONE")


def test_timeline_durations_sum_to_total():
    clk = FakeClock()
    sm = StateMachine(clock=clk)
    for s, dt in (("PERCEIVE", 0.3), ("DECIDE", 1.2), ("GROUND", 0.4), ("VALIDATE", 0.1), ("EXECUTE_SKILL", 0.05),
                  ("VERIFY", 9.0), ("DONE", 0.2)):  # fmt: skip
        clk.advance(dt)
        sm.go(s)
    assert abs(sum(sm.durations().values()) - sm.total_s()) <= 0.01 * sm.total_s()
    assert [e["to"] for e in sm.log][-1] == "DONE"


def test_cancel_aborts_and_timeout_errors():
    sm = StateMachine(clock=FakeClock(), cancel=CancelToken())
    sm.go("PERCEIVE")
    sm.cancel.cancel("stop")
    assert sm.check() and sm.state == "ABORTED"
    clk = FakeClock()
    sm2 = StateMachine(clock=clk, timeouts_s={"DECIDE": 2.0})
    sm2.go("PERCEIVE"); sm2.go("DECIDE")
    clk.advance(2.5)
    assert sm2.check() and sm2.state == "ERROR" and sm2.error.code.value == "TIMEOUT"


# ---- 079 retry policy -------------------------------------------------------------------------------------------------
EXPECTED = {
    "INVALID_REQUEST": 1, "UNKNOWN_SKILL": 1, "TARGET_UNREACHABLE": 1, "GENERATION_FAILED": 3, "NO_FEASIBLE_CANDIDATE": 3,
    "TIMEOUT": 2, "SERVICE_UNAVAILABLE": 3, "TRACKING_FAULT": 1, "ROBOT_FELL": 1, "SIM_ERROR": 1, "PERCEPTION_FAILED": 2,
    "AGENT_INVALID_OUTPUT": 2, "AMBIGUOUS_INSTRUCTION": 1, "INTERNAL": 1,
}


def test_every_error_code_has_a_policy_row():
    pol = load_retry_policy()
    assert pol.missing_codes() == []
    assert set(EXPECTED) == {c.value for c in ErrorCode}


@pytest.mark.parametrize("code", sorted(EXPECTED))
def test_fault_injection_per_row(code):
    pol = load_retry_policy()
    out = run_with_retry(lambda a: (None, make_error(ErrorCode(code), "injected")), pol, sleep=lambda s: None)
    assert out.attempts == EXPECTED[code]
    assert [e.detail["attempt"] for e in out.errors] == list(range(EXPECTED[code]))


def test_benchmark_mode_has_zero_retries():
    pol = load_retry_policy(["benchmark_mode=true"])
    for c in ErrorCode:
        out = run_with_retry(lambda a: (None, make_error(c, "x")), pol, sleep=lambda s: None)
        assert out.attempts == 1


def test_backoff_schedule_and_success_after_retry():
    pol = load_retry_policy()
    waits = []
    seq = iter([make_error(ErrorCode.SERVICE_UNAVAILABLE, "down"), make_error(ErrorCode.SERVICE_UNAVAILABLE, "down"), None])
    out = run_with_retry(lambda a: ("ok", next(seq)), pol, sleep=waits.append)
    assert out.ok and out.attempts == 3 and waits == [1.0, 2.0]


def test_property_no_policy_exceeds_its_bound():
    pol = load_retry_policy()
    rng = random.Random(0)
    codes = list(ErrorCode)
    for _ in range(60):
        seq = [rng.choice(codes) for _ in range(12)]
        it = iter(seq)
        out = run_with_retry(lambda a: (None, make_error(next(it), "x")), pol, sleep=lambda s: None)
        first = seq[0]
        bound = max(pol.row(e).max_attempts for e in seq[: out.attempts])
        assert out.attempts <= bound
        assert out.attempts <= 10
        assert decide(pol, out.errors[-1], out.attempts - 1)[0] is False or out.attempts == 10
        assert first is not None


# ---- 080 reporting -----------------------------------------------------------------------------------------------------
def test_run_dir_round_trip_redaction_and_manifest(tmp_path):
    w = RunWriter(tmp_path / "run")
    tr = TaskResult(instruction="press the button", status="SUCCEEDED")
    w.write_json("result.json", tr)
    w.append_jsonl("llm_transcript.jsonl", {"headers": {"Authorization": "Bearer sk-SECRET123456789"}, "api_key": "sk-abcdefghijkl"},
                   redact_secrets=True)  # fmt: skip
    w.write_arrays("telemetry.npz", {"t": np.arange(750) * 0.02, "q": np.zeros((750, 29), np.float32)})
    w.close(seeds={"request": 7}, config={"x": 1})
    b = load_run(tmp_path / "run")
    assert b.result == tr
    m = b.manifest
    assert {"git_sha", "submodule_shas", "config_hash", "seeds"} <= set(m) and set(m["submodule_shas"]) == {"DreamControl", "GR00T-WholeBodyControl"}
    txt = (tmp_path / "run" / "llm_transcript.jsonl").read_text()
    assert txt.count("sk-SECRET") == 0 and txt.count("sk-abcdefghijkl") == 0
    size = sum(f.stat().st_size for f in (tmp_path / "run").iterdir())
    assert size < 50e6


def test_missing_or_corrupt_run_raises_typed(tmp_path):
    with pytest.raises(AHError):
        load_run(tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "result.json").write_text("{not json")
    with pytest.raises(AHError):
        load_run(tmp_path)


def test_interrupted_manifest_write_leaves_no_partial_file(tmp_path, monkeypatch):
    w = RunWriter(tmp_path / "r")

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        w.close()
    assert not (tmp_path / "r" / "manifest.json").exists()
    assert not list((tmp_path / "r").glob("*.tmp"))


def test_redact_patterns():
    assert "sk-" not in redact('{"key": "sk-0123456789abcdef"}')
    assert "xyz123" not in redact("Authorization: Bearer xyz123")
    assert json.loads(redact('{"a": 1}')) == {"a": 1}
