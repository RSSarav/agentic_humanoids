"""Executor-kind registry of API-2 (plan M4, orchestrator.executors): skill id -> kind from the catalogue's
executor.kind (configs/skills.yaml, ticket G1); the register_skill_executor override layer wins over the kind; ids
without an executor keep the press-path errors (UNKNOWN_SKILL vs INVALID_REQUEST skill_not_executable)."""

from __future__ import annotations

import pytest

from agentic_humanoids.orchestrator.execute_skill import execute_skill, validate_request
from agentic_humanoids.orchestrator.executors import (
    ExecutorKind,
    ExecutorsConfig,
    executor_kinds,
    get_executor_kind,
    kind_for_skill,
    load_executors_config,
    mapped_skills,
    register_executor_kind,
)
from agentic_humanoids.orchestrator.fakes import make_fake_runtime
from agentic_humanoids.orchestrator.skill_executors import register_skill_executor, unregister_skill_executor
from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, SkillRequest


def _result(req, status=ExecutionStatus.SUCCEEDED, **metrics):
    return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=status, metrics=metrics)


def test_config_maps_every_builtin_skill_to_a_registered_kind():
    cfg = load_executors_config()
    assert {"press_button", "pick_side_table", "place", "walk_to", "play_motion", "return_to_ready", "free_motion"} <= set(mapped_skills(cfg))
    assert kind_for_skill("free_motion", cfg)[0].name == "free_motion"  # M3, from the catalogue entry (G1)
    for sid in mapped_skills(cfg):
        assert kind_for_skill(sid, cfg)[0].name in executor_kinds()
    assert kind_for_skill("place", cfg)[0].name == "engineered_place"
    assert kind_for_skill("pick_side_table", cfg) [1] == {"grasp": True}
    assert kind_for_skill("press_button", cfg)[1] == {}


def test_unknown_vs_not_executable_unchanged():
    tgt = {"position": [0.5, -0.2, 1.0]}
    assert validate_request(SkillRequest(skill_id="make_sandwich", target=tgt))[1].code.value == "UNKNOWN_SKILL"
    err = validate_request(SkillRequest(skill_id="reach", target=tgt))[1]
    assert err.code.value == "INVALID_REQUEST" and err.detail["reason"] == "skill_not_executable"
    r = execute_skill(SkillRequest(skill_id="make_sandwich", target=tgt), make_fake_runtime())
    assert r.status.value == "ERROR" and r.error.code.value == "UNKNOWN_SKILL"


def test_walk_kind_rejects_a_missing_target():
    _, err = validate_request(SkillRequest(skill_id="walk_to"))
    assert err is not None and err.code.value == "INVALID_REQUEST"


def test_a_new_kind_runs_a_mapped_skill_and_override_layer_wins():
    calls: list[str] = []
    kind = ExecutorKind("test_kind", needs_target=False, run=lambda req, rt, params, **kw: (calls.append(("kind", params)), _result(req))[1])
    register_executor_kind(kind, override=True)
    cfg = ExecutorsConfig.model_validate({"config_version": 1, "skills": {"carry_to": {"kind": "test_kind", "params": {"speed": 1}}}})
    assert kind_for_skill("carry_to", cfg)[1] == {"speed": 1}
    with pytest.raises(ValueError):
        register_executor_kind(kind)  # existing name without override=True
    # the override layer takes precedence over the kind of a mapped skill
    register_skill_executor("return_to_ready", lambda req, rt, *, run_dir=None: (calls.append(("override", None)), _result(req))[1])
    try:
        r = execute_skill(SkillRequest(skill_id="return_to_ready"), make_fake_runtime())
        assert r.status.value == "SUCCEEDED" and calls[-1] == ("override", None)
    finally:
        unregister_skill_executor("return_to_ready")


def test_a_mapped_skill_whose_kind_is_missing_is_a_config_error():
    cfg = ExecutorsConfig.model_validate({"config_version": 1, "skills": {"x": {"kind": "no_such_kind"}}})
    with pytest.raises(KeyError):
        kind_for_skill("x", cfg)


def test_kind_exceptions_become_error_results():
    def boom(req, rt, params, **kw):
        raise RuntimeError("kind exploded")
    old = get_executor_kind("ready")
    register_executor_kind(ExecutorKind("ready", False, run=boom), override=True)
    try:
        r = execute_skill(SkillRequest(skill_id="return_to_ready"), make_fake_runtime())
        assert r.status.value == "ERROR" and "kind exploded" in r.error.message
    finally:
        register_executor_kind(old, override=True)


def test_ready_runs_on_the_press_fake_and_errors_without_a_simulator():
    from types import SimpleNamespace

    r = execute_skill(SkillRequest(skill_id="return_to_ready"), make_fake_runtime())
    assert r.status.value == "SUCCEEDED" and r.metrics["ready_arm_err_rad"] is not None
    r = execute_skill(SkillRequest(skill_id="return_to_ready"), SimpleNamespace(sim=None, extra={}))
    assert r.status.value == "ERROR" and r.error.detail.get("reason") == "no_simulator"


def test_unregistered_kind_is_an_error_result_without_an_emitter():
    """API-2 never raises: a skill mapped to a kind that is not registered is an ERROR result whether or not a UI event
    emitter is attached (before, only the emitter wrapper caught the KeyError)."""
    from agentic_humanoids.orchestrator.executors import unregister_executor_kind

    old = get_executor_kind("ready")
    unregister_executor_kind("ready")
    try:
        r = execute_skill(SkillRequest(skill_id="return_to_ready"), make_fake_runtime())
        assert r.status.value == "ERROR" and "not registered" in r.error.message
    finally:
        register_executor_kind(old, override=True)


def test_dispatch_kind_is_the_catalogue_kind_for_every_skill():
    """G1: one source. Before G1 a second file mapped ids to kinds and five ids differed (pinned here then)."""
    from agentic_humanoids.skills.catalogue import load_catalogue

    cat, cfg = load_catalogue(), load_executors_config()
    for sid, spec in cat.skills.items():
        want = None if spec.executor is None else spec.executor.kind
        assert (cfg.skills[sid].kind if sid in cfg.skills else None) == want, sid
    assert kind_for_skill("rotate_wrist")[0].name == "mechanical" and kind_for_skill("shift_stance")[0].name == "walk_bank_step"


def test_rotate_wrist_and_shift_stance_kinds_validate_before_running():
    """The kinds check the request first, as the override layer did (an ERROR result, nothing runs)."""
    r = execute_skill(SkillRequest(skill_id="shift_stance"), make_fake_runtime())
    assert r.status.value == "ERROR" and r.error.detail["reason"] == "missing_argument"
    r = execute_skill(SkillRequest(skill_id="rotate_wrist", options={"side": "middle", "axis": "roll", "angle_deg": 1}), make_fake_runtime())
    assert r.status.value == "ERROR" and r.error.detail["reason"] == "bad_side"
