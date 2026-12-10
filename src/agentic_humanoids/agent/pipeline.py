"""Dry-run task pipeline used by the golden-fixture tests and the demo (no simulator, no GPU).

``run_task`` = agent decision -> validation -> per step: re-perceive, ground (object_id -> numeric target from the
scene graph), spy-executor call, symbolic effect update -> on a retryable failure ONE replan with a structured
:class:`FailureRecord`. It mirrors what the orchestrator (078/081) will do with real runtimes, so the fixtures'
``pipeline_expect`` can be asserted now. The executor is a fake that records calls and returns scripted outcomes.

Status mapping: clarification -> ``NEEDS_CLARIFICATION``; system-type errors (``AGENT_INVALID_OUTPUT``, ``TIMEOUT``,
``SERVICE_UNAVAILABLE``, ``INTERNAL``) -> ``ERROR``; task-type errors (``UNKNOWN_SKILL``, ``TARGET_UNREACHABLE``,
``PERCEPTION_FAILED``, ``INVALID_REQUEST``, step failures) -> ``TASK_FAILED``.

Example:
    >>> from agentic_humanoids.agent.fixtures import GoldenSet
    >>> gs = GoldenSet.load()
    >>> out = run_case(gs.get("direct_001"), gs)
    >>> (out.task_status.value, out.execute_calls, out.grounded_targets["button_1"])
    ('SUCCEEDED', ['press_button'], [1.6, 0.1, 1.2])
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from agentic_humanoids.agent.config import AgentConfig, load_agent_config
from agentic_humanoids.agent.driver import AgentDriver
from agentic_humanoids.agent.fixtures import GoldenCase, GoldenSet
from agentic_humanoids.agent.grounding import ground
from agentic_humanoids.agent.llm.replay import ReplayProvider
from agentic_humanoids.agent.models import AgentResult, AgentStatus, FailureRecord, RobotState
from agentic_humanoids.agent.predicates import SymbolicState, apply_effects
from agentic_humanoids.agent.scoring import matches
from agentic_humanoids.agent.semantics import AgentRegistry, load_agent_registry
from agentic_humanoids.agent.validation import Reachability
from agentic_humanoids.common.errors import ErrorCode, ErrorInfo, make_error, perception_failed
from agentic_humanoids.schemas import SceneGraph, SkillRequest, TaskStatus
from agentic_humanoids.schemas.base import AHModel

__all__ = ["FakeExecutor", "TaskOutcome", "run_task", "run_case", "check_case", "task_status_for"]

_SYSTEM_CODES = {
    ErrorCode.AGENT_INVALID_OUTPUT,
    ErrorCode.TIMEOUT,
    ErrorCode.SERVICE_UNAVAILABLE,
    ErrorCode.INTERNAL,
}


class FakeExecutor:
    """Spy executor: records every call, returns scripted outcomes.

    Outcome strings per step id (or ``p<k>:<step_id>`` for the k-th plan): ``ok`` | ``fail:<CODE>`` |
    ``fail:<CODE>:retryable`` | ``fail:<CODE>:nonretryable``.

    Example:
        >>> ex = FakeExecutor({"s1": "fail:NO_FEASIBLE_CANDIDATE:retryable"})
        >>> ex.outcome(0, "s1").code.value, ex.outcome(0, "s2")
        ('NO_FEASIBLE_CANDIDATE', None)
    """

    def __init__(
        self, outcomes: dict[str, str] | None = None, reperceive: dict[str, str] | None = None
    ):
        self.outcomes, self.reperceive = outcomes or {}, reperceive or {}
        self.calls: list[str] = []
        self.requests: list[SkillRequest] = []

    def outcome(self, plan_idx: int, step_id: str) -> ErrorInfo | None:
        """Scripted error for this step, or None for success."""
        spec = self.outcomes.get(f"p{plan_idx}:{step_id}", self.outcomes.get(step_id, "ok"))
        if spec == "ok":
            return None
        parts = spec.split(":")
        retry = {"retryable": True, "nonretryable": False}.get(parts[2]) if len(parts) > 2 else None
        return make_error(
            parts[1], f"scripted failure of {step_id}", stage="execute", retryable=retry
        )

    def execute(self, plan_idx: int, step_id: str, request: SkillRequest) -> ErrorInfo | None:
        """Record the call and return the scripted outcome."""
        self.calls.append(request.skill_id)
        self.requests.append(request)
        return self.outcome(plan_idx, step_id)


class TaskOutcome(AHModel):
    """Observable outcome of :func:`run_task` (what ``pipeline_expect`` is checked against).

    Example:
        >>> TaskOutcome(task_status="SUCCEEDED").execute_calls
        []
    """

    task_status: TaskStatus
    validate_: str = Field(default="n/a", alias="validate")
    agent_status: str | None = None
    error_codes: list[str] = Field(default_factory=list)
    execute_calls: list[str] = Field(default_factory=list)
    grounded_targets: dict[str, list[float]] = Field(default_factory=dict)
    grounded_motions: dict[str, str] = Field(
        default_factory=dict
    )  # step_id -> clip of every executed play_motion step
    assumptions: list[str] = Field(default_factory=list)
    replans_used: int = 0
    executable: bool | None = None
    plan_only: bool = False
    first: AgentResult | None = None
    results: list[AgentResult] = Field(default_factory=list)


def task_status_for(result: AgentResult) -> TaskStatus:
    """Map a non-PLAN agent result to the API-3 task status.

    Example:
        >>> from agentic_humanoids.common.errors import unknown_skill
        >>> task_status_for(AgentResult(status="ERROR", errors=[unknown_skill("x")])).value
        'TASK_FAILED'
    """
    if result.status is AgentStatus.CLARIFICATION:
        return TaskStatus.NEEDS_CLARIFICATION
    if result.errors and result.errors[0].code in _SYSTEM_CODES:
        return TaskStatus.ERROR
    return TaskStatus.TASK_FAILED


def _validate_label(r: AgentResult) -> str:
    if r.status is AgentStatus.PLAN:
        return "ok"
    if r.status is AgentStatus.INFEASIBLE or (
        r.status is AgentStatus.CLARIFICATION and r.plan is None
    ):
        return "n/a"
    return f"error:{r.error_code}"


def run_task(
    driver: AgentDriver,
    instruction: str,
    scene: SceneGraph,
    *,
    robot_state: RobotState | None = None,
    case_id: str | None = None,
    scene_id: str | None = None,
    followups: list[Any] | None = None,
    executor: FakeExecutor | None = None,
    scene_loader: Any = None,
    allow_plan_only: bool = False,
) -> TaskOutcome:
    """Run one task end to end against a fake executor (see module docstring).

    A plan containing a skill that cannot execute today (missing from ``skills.yaml`` such as ``place``, or
    ``unsupported``) is *plan-only*: it is validated and grounded but not executed (status ``ABORTED``,
    ``plan_only=True``) unless ``allow_plan_only`` is set (fixtures that only need the fake executor).

    Example:
        >>> from agentic_humanoids.agent.fixtures import GoldenSet
        >>> gs = GoldenSet.load(); c = gs.get("multi_replan_001")
        >>> o = run_case(c, gs)
        >>> (o.task_status.value, o.replans_used, o.execute_calls)
        ('SUCCEEDED', 1, ['press_button', 'press_button', 'press_button'])
    """
    ex = executor or FakeExecutor()
    followups = list(followups or [])
    state0 = robot_state or RobotState()
    state = SymbolicState(state0.posture, state0.holding)
    results: list[AgentResult] = []
    grounded: dict[str, list[float]] = {}
    motions: dict[str, str] = {}
    turn, replans = 0, 0
    cur_scene = scene
    res = driver.run(
        instruction, cur_scene, robot_state=state0, case_id=case_id, scene_id=scene_id, turn=turn
    )
    results.append(res)
    first = res
    plan_idx = 0

    def outcome(status: TaskStatus, errors: list[ErrorInfo]) -> TaskOutcome:
        assumptions: list[str] = []
        for r in results:
            assumptions += [a for a in r.assumptions if a not in assumptions]
        return TaskOutcome(
            task_status=status, validate=_validate_label(first), agent_status=first.status.value,
            error_codes=[e.code.value for e in errors], execute_calls=list(ex.calls),
            grounded_targets=grounded, grounded_motions=motions, assumptions=assumptions, replans_used=replans,
            executable=(first.validation or {}).get("non_executable_steps") == [] if first.status is AgentStatus.PLAN else None,
            first=first, results=results,
        )  # fmt: skip

    while True:
        if res.status is AgentStatus.CLARIFICATION:
            nxt = next((f for f in followups if f.kind == "user_reply"), None)
            if nxt is None:
                return outcome(TaskStatus.NEEDS_CLARIFICATION, res.errors)
            followups.remove(nxt)
            turn += 1
            res = driver.run(instruction, cur_scene, robot_state=RobotState(posture=state.posture, holding=state.holding),
                             case_id=case_id, scene_id=scene_id, turn=turn, user_reply=nxt.user_reply,
                             previous_question=res.clarification.question if res.clarification else None, replans_used=replans)  # fmt: skip
            results.append(res)
            continue
        if res.status is not AgentStatus.PLAN:
            return outcome(task_status_for(res), res.errors)

        if (res.validation or {}).get("non_executable_steps") and not allow_plan_only:
            for step in res.plan.steps:
                g = ground(step, cur_scene, {"pos": [0.0, 0.0, 0.0]}, held_object_id=None)
                if g.ok and g.request.target is not None:
                    grounded[step.object_id] = list(g.request.target.position)
            out = outcome(TaskStatus.ABORTED, [])
            out.plan_only = True
            return out

        failure: FailureRecord | None = None
        for step in res.plan.steps:
            if step.step_id in ex.reperceive and scene_loader is not None:
                cur_scene = scene_loader(ex.reperceive[step.step_id])
            if step.object_id is not None and step.object_id not in cur_scene.ids():
                err = perception_failed(f"{step.object_id} disappeared before {step.step_id}", stage="ground", detail={"cause": "object_not_in_scene_graph", "object_id": step.object_id})  # fmt: skip
                failure = FailureRecord(step_id=step.step_id, skill_id=step.skill_id, object_id=step.object_id, error_code=err.code, retryable=err.retryable, detail=err.detail)  # fmt: skip
                break
            g = ground(step, cur_scene, {"pos": [0.0, 0.0, 0.0]}, held_object_id=state.holding)
            if not g.ok:
                return outcome(TaskStatus.ERROR, [g.error])
            if g.request.target is not None:
                grounded[step.object_id] = list(g.request.target.position)
            else:  # object-less clip step (play_motion)
                motions[step.step_id] = g.request.options["clip"]
            err = ex.execute(plan_idx, step.step_id, g.request)
            if err is not None:
                failure = FailureRecord(step_id=step.step_id, skill_id=step.skill_id, object_id=step.object_id, error_code=err.code, retryable=err.retryable, detail=err.detail)  # fmt: skip
                break
            state = apply_effects(
                state, list(driver.registry.get(step.skill_id).effects), obj=step.object_id
            )
        if failure is None:
            return outcome(TaskStatus.SUCCEEDED, [])
        fu = next((f for f in followups if f.kind == "replan"), None)
        if fu is not None:
            followups.remove(fu)
        turn += 1
        res = driver.run(instruction, cur_scene, robot_state=RobotState(posture=state.posture, holding=state.holding),
                         case_id=case_id, scene_id=scene_id, turn=turn, failures=[failure], replans_used=replans)  # fmt: skip
        results.append(res)
        if res.errors and res.errors[0].detail.get("cause") in (
            "replan_budget_exhausted",
            "replan_not_retryable",
        ):
            return outcome(TaskStatus.TASK_FAILED, [make_error(failure.error_code, f"step {failure.step_id} failed: {failure.error_code.value}", stage="execute", detail=failure.detail)])  # fmt: skip
        replans += 1
        plan_idx += 1


def run_case(
    case: GoldenCase,
    gs: GoldenSet,
    *,
    cfg: AgentConfig | None = None,
    registry: AgentRegistry | None = None,
    reachability: Reachability | None = None,
    provider: Any = None,
) -> TaskOutcome:
    """Build a replay-backed driver for a golden case and run it through :func:`run_task`.

    The case's ``agent_overrides`` (a deployment's ``configs/agent/agent.yaml`` overrides) apply when no ``cfg`` is given.

    Example:
        >>> from agentic_humanoids.agent.fixtures import GoldenSet
        >>> gs = GoldenSet.load()
        >>> run_case(gs.get("amb_001"), gs).task_status.value
        'NEEDS_CLARIFICATION'
    """
    cfg = (cfg or load_agent_config(case.agent_overrides or None)).model_copy(
        update={
            "registry_profile": case.registry_profile,
            "ambiguity_policy": case.ambiguity_policy,
        }
    )
    reg = registry or load_agent_registry(case.registry_profile)
    driver = AgentDriver(
        provider or ReplayProvider(store=gs), registry=reg, cfg=cfg, reachability=reachability
    )
    fx = case.fake_executor
    ex = FakeExecutor(fx.get("outcomes"), fx.get("reperceive"))
    return run_task(
        driver, case.instruction, gs.scene(case), robot_state=case.robot_state, case_id=case.case_id,
        scene_id=case.scene_id, followups=case.followups, executor=ex, scene_loader=gs.scene,
        allow_plan_only=bool(fx.get("allow_plan_only", False)),
    )  # fmt: skip


def check_case(case: GoldenCase, out: TaskOutcome) -> list[str]:
    """Compare an outcome with ``pipeline_expect``; return human-readable mismatches (empty = pass).

    Example:
        >>> from agentic_humanoids.agent.fixtures import GoldenSet
        >>> gs = GoldenSet.load(); c = gs.get("direct_001")
        >>> check_case(c, run_case(c, gs))
        []
    """
    pe, bad = case.pipeline_expect, []

    def want(key: str, got: Any) -> None:
        if key in pe and pe[key] != got:
            bad.append(f"{key}: expected {pe[key]!r}, got {got!r}")

    want("validate", out.validate_)
    want("agent_status", out.agent_status)
    want("task_status", out.task_status.value)
    want("error_code", out.error_codes[0] if out.error_codes else None)
    want("execute_calls", out.execute_calls)
    want("replans_used", out.replans_used)
    want("executable", out.executable)
    want("plan_only", out.plan_only)
    want("repaired", out.first.repaired if out.first else None)
    if "grounded_motions" in pe and pe["grounded_motions"] != out.grounded_motions:
        bad.append(
            f"grounded_motions: expected {pe['grounded_motions']}, got {out.grounded_motions}"
        )
    if "grounded_targets" in pe:
        for oid, xyz in pe["grounded_targets"].items():
            got = out.grounded_targets.get(oid)
            if got is None or any(abs(a - b) > 1e-9 for a, b in zip(got, xyz, strict=True)):
                bad.append(f"grounded_targets[{oid}]: expected {xyz}, got {got}")
    if pe.get("assumptions_min", 0) > len(out.assumptions):
        bad.append(f"assumptions: expected >= {pe['assumptions_min']}, got {out.assumptions}")
    if out.first is not None:
        ok = matches(case.expected, out.first)
        if pe.get("matches_expected", True) != ok:
            bad.append(f"matches_expected: expected {pe.get('matches_expected', True)}, got {ok}")
    return bad
