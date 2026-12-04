"""Registered skill executors plug into API-2 and API-3 without editing either (orchestrator.skill_executors)."""

from __future__ import annotations

from agentic_humanoids.orchestrator.execute_instruction import (
    InstructionRuntime,
    execute_instruction,
)
from agentic_humanoids.orchestrator.execute_skill import execute_skill
from agentic_humanoids.orchestrator.fakes import make_fake_runtime
from agentic_humanoids.orchestrator.skill_executors import (
    register_skill_executor,
    unregister_skill_executor,
)
from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, SkillRequest


def _ok(calls):
    def run(req, runtime, *, run_dir=None):
        calls.append(req.skill_id)
        runtime.sim.hold(0.5, name=req.skill_id)
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=ExecutionStatus.SUCCEEDED)
    return run


def test_registered_skill_runs_and_its_validator_is_used():
    calls: list[str] = []
    register_skill_executor("carry_to", _ok(calls), validate=lambda req: None)
    try:
        assert execute_skill(SkillRequest(skill_id="carry_to"), make_fake_runtime()).status.value == "SUCCEEDED"
        assert calls == ["carry_to"]
    finally:
        unregister_skill_executor("carry_to")
    assert execute_skill(SkillRequest(skill_id="carry_to"), make_fake_runtime()).error.code.value == "UNKNOWN_SKILL"


def test_executor_exceptions_become_error_results():
    def boom(req, runtime, *, run_dir=None):
        raise RuntimeError("hand SDK not connected")
    register_skill_executor("hand_close", boom)
    try:
        r = execute_skill(SkillRequest(skill_id="hand_close"), make_fake_runtime())
        assert r.status.value == "ERROR" and "hand SDK not connected" in r.error.message
    finally:
        unregister_skill_executor("hand_close")


def test_api3_dispatches_a_planned_step_to_the_registered_executor():
    calls: list[str] = []
    register_skill_executor("play_motion", _ok(calls))  # override the built-in skill for this test
    try:
        orch = make_fake_runtime()
        orch.sim.place_button([0.47, -0.17, 0.97], 0.0)
        r = execute_instruction("Dance", None, InstructionRuntime.from_orchestrator(orch), {"case_id": "play_001"})
        assert r.status.value == "SUCCEEDED" and calls == ["play_motion"]
    finally:
        unregister_skill_executor("play_motion")
