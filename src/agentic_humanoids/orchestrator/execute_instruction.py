"""API-3: ``execute_instruction(instruction, observation, runtime, agent_cfg) -> TaskResult`` (issues 078-081).

Runs the :mod:`.state_machine` with injected components: a perceiver (scene graph; ``gt`` button perceiver from the
simulator by default, any ``perceive() -> SceneGraph`` backend plugs in), the agent (``AgentDriver`` + the provider named
by ``AgentCallConfig.provider``, built by ``agent.llm.registry.make_provider``; default ``replay``: pre-built tool-call
outputs, no live LLM), grounding (``agent.grounding.ground``: object id ->
numeric target from the scene graph, never from the LLM), API-2 as the executor, and the 079 retry policy. Never
raises; every outcome is a ``TaskResult`` whose ``provenance.extra`` states ``agent_source`` and the perception tier.

Status mapping: plan executed and every step SUCCEEDED -> SUCCEEDED; a step TASK_FAILED -> TASK_FAILED; clarification
-> NEEDS_CLARIFICATION; a fall / cancellation -> ABORTED; system errors (AGENT_INVALID_OUTPUT, TIMEOUT,
SERVICE_UNAVAILABLE, INTERNAL, SIM_ERROR) -> ERROR; task-type errors (UNKNOWN_SKILL, TARGET_UNREACHABLE,
PERCEPTION_FAILED, INVALID_REQUEST, NO_FEASIBLE_CANDIDATE, GENERATION_FAILED) -> TASK_FAILED.

Example (fake simulator, replayed golden case ``direct_002`` = "Press the button" -> press_button_stand(button_1)):
    >>> from agentic_humanoids.orchestrator.fakes import make_fake_runtime
    >>> orch = make_fake_runtime()
    >>> orch.sim.place_button([0.47, -0.17, 0.97], 0.0)
    >>> rt = InstructionRuntime.from_orchestrator(orch)
    >>> res = execute_instruction("Press the button", None, rt, {"case_id": "direct_002"})
    >>> res.status.value, [d.skill_id for d in res.decisions], res.provenance.extra["agent_source"]
    ('SUCCEEDED', ['press_button_stand'], 'replay (pre-built outputs)')
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict

from agentic_humanoids.common.errors import AHError, ErrorCode, ErrorInfo, from_exception, perception_failed
from agentic_humanoids.frames import quat_yaw
from agentic_humanoids.orchestrator.geometry import robot_base_pose, to_pelvis
from agentic_humanoids.orchestrator.reporting import RunWriter
from agentic_humanoids.orchestrator.retry import RetryPolicy, load_retry_policy, run_with_retry
from agentic_humanoids.orchestrator.state_machine import CancelToken, Clock, StateMachine
from agentic_humanoids.schemas import ExecutionResult, GroundedTarget, SceneGraph, SceneObject, SkillRequest, TaskResult, TaskStatus

__all__ = ["Perceiver", "GTButtonPerceiver", "AgentCallConfig", "InstructionRuntime", "execute_instruction", "task_status_for_code",
           "agent_source_label"]  # fmt: skip

AGENT_SOURCE = "replay (pre-built outputs)"
_SOURCE_LABELS = {"replay": AGENT_SOURCE, "mock": "mock (rule-based test double)"}
#: axis-aligned button box in robot_base when it faces the robot (perception's ``gt`` backend convention)
GT_BUTTON_EXTENTS = (0.015, 0.08, 0.08)
_SYSTEM = {ErrorCode.AGENT_INVALID_OUTPUT, ErrorCode.TIMEOUT, ErrorCode.SERVICE_UNAVAILABLE, ErrorCode.INTERNAL, ErrorCode.SIM_ERROR}
_ABORT = {ErrorCode.ROBOT_FELL, ErrorCode.TRACKING_FAULT}


def task_status_for_code(code: ErrorCode | str) -> TaskStatus:
    """TaskResult status for a terminal error code (see module docstring).

    Example:
        >>> task_status_for_code("TARGET_UNREACHABLE").value, task_status_for_code("TIMEOUT").value, task_status_for_code("ROBOT_FELL").value
        ('TASK_FAILED', 'ERROR', 'ABORTED')
    """
    c = ErrorCode(code)
    if c in _ABORT:
        return TaskStatus.ABORTED
    if c is ErrorCode.AMBIGUOUS_INSTRUCTION:
        return TaskStatus.NEEDS_CLARIFICATION
    return TaskStatus.ERROR if c in _SYSTEM else TaskStatus.TASK_FAILED


class Perceiver(Protocol):
    """Anything that returns the current scene graph (robot_base frame) and names its tier.

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
        >>> isinstance(GTButtonPerceiver(KinematicRuntime()).tier, str)
        True
    """

    tier: str

    def perceive(self) -> SceneGraph:
        """Capture + segment + lift -> SceneGraph.

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
            >>> GTButtonPerceiver(KinematicRuntime()).perceive().objects      # no button placed
            []
        """
        ...


class GTButtonPerceiver:
    """Privileged (``gt``) perceiver for the button scene: the simulator's button pose -> one ``button`` object.

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
        >>> sim = KinematicRuntime(); sim.place_button([1.6, 0.1, 1.2], 0.0)
        >>> g = GTButtonPerceiver(sim).perceive(); o = g.objects[0]
        >>> o.object_id, [round(v, 2) for v in o.centroid], o.normal
        ('button_1', [1.6, 0.1, 1.2], [-1.0, 0.0, 0.0])
    """

    tier = "gt (privileged simulator state)"

    def __init__(self, sim: Any, object_id: str = "button_1", color_name: str | None = "red") -> None:
        self.sim, self.object_id, self.color = sim, object_id, color_name

    def perceive(self) -> SceneGraph:
        """Scene graph (robot_base frame) with the placed button as ``button_1`` (empty graph when none is placed).

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
            >>> sim = KinematicRuntime(); sim.place_button([0.5, -0.2, 1.0], 0.0)
            >>> o = GTButtonPerceiver(sim).perceive().objects[0]; o.extents, round(o.distance_m, 3)
            ([0.015, 0.08, 0.08], 1.136)
        """
        p = self.sim.pelvis_pose()
        rb = robot_base_pose(p)
        objs = []
        if getattr(self.sim, "button", None) is not None:
            f, yaw = self.sim.button["face_world"], self.sim.button["yaw"]
            c = to_pelvis(rb, f)
            n_w = -np.array([np.cos(yaw), np.sin(yaw), 0.0])
            n = rb.inverse().apply(n_w) - rb.inverse().apply(np.zeros(3))
            objs.append(SceneObject(object_id=self.object_id, class_name="button", color_name=self.color,
                                    centroid=[round(float(v), 4) for v in c], extents=list(GT_BUTTON_EXTENTS),
                                    normal=[round(float(v), 4) + 0.0 for v in n], distance_m=float(np.linalg.norm(c)),
                                    bearing_deg=float(np.degrees(np.arctan2(c[1], c[0]))), reachable=None))  # fmt: skip
        return SceneGraph(stamp_s=float(getattr(self.sim, "_step", 0)) * 0.02, objects=objs,
                          robot={"pelvis_height": float(p.pos[2]), "heading_rad": float(quat_yaw(rb.quat))})  # fmt: skip


def agent_source_label(provider: str) -> str:
    """``provenance.extra["agent_source"]`` for a provider name: replay and mock say what they are, any other is live.

    Example:
        >>> agent_source_label("replay"), agent_source_label("anthropic")
        ('replay (pre-built outputs)', 'anthropic (live)')
    """
    return _SOURCE_LABELS.get(provider, f"{provider} (live)")


class AgentCallConfig(BaseModel):
    """How the agent is called. ``provider``: a name registered in ``agent.llm.registry`` (``replay``, ``mock``) or an
    import path ``"package.module:factory"``; ``provider_kwargs`` go to its factory. ``replay`` uses ``cassette`` /
    ``golden_dir`` and looks responses up by ``case_id``. ``overrides``: dotted ``configs/agent/agent.yaml`` overrides
    (e.g. ``motion_prompt_skills=[press_button_stand]``).

    Example:
        >>> AgentCallConfig(case_id="direct_001").provider
        'replay'
    """

    model_config = ConfigDict(extra="forbid")
    provider: str = "replay"
    provider_kwargs: dict[str, Any] = {}
    case_id: str | None = None
    scene_id: str | None = None
    cassette: str | None = None
    golden_dir: str | None = None
    perception_tier: str = "gt"
    overrides: list[str] = []


@dataclass
class InstructionRuntime:
    """Components of API-3 (all injectable; tests pass fakes).

    Attributes:
        perceiver: scene-graph source. executor: ``SkillRequest -> ExecutionResult`` (API-2). sim: for the robot pose.
        retry: 079 policy. timeouts_s: per-state budgets. clock / cancel: state-machine plumbing. runs_dir: run dirs.
        driver_factory: ``AgentCallConfig -> AgentDriver`` (default: replay provider over the golden store / cassette).
        config: configuration recorded in the manifest hash (orchestrator config; the retry policy is added).

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
        >>> sim = KinematicRuntime()
        >>> rt = InstructionRuntime(perceiver=GTButtonPerceiver(sim), executor=lambda req, k: None, sim=sim, timeouts_s={"DECIDE": 60.0})
        >>> rt.retry.benchmark_mode, rt.timeouts_s, rt.runs_dir is None
        (False, {'DECIDE': 60.0}, True)
    """

    perceiver: Perceiver
    executor: Callable[[SkillRequest, int], ExecutionResult]
    sim: Any
    retry: RetryPolicy = field(default_factory=load_retry_policy)
    timeouts_s: dict[str, float] = field(default_factory=dict)
    clock: Clock = field(default_factory=Clock)
    runs_dir: Path | None = None
    driver_factory: Callable[[AgentCallConfig], Any] | None = None
    config: Any = None

    @classmethod
    def from_orchestrator(cls, orch: Any, *, runs_dir: str | Path | None = None, retry: RetryPolicy | None = None,
                          condition: str | None = None, perceiver: Perceiver | None = None) -> InstructionRuntime:  # fmt: skip
        """Wire API-3 onto an API-2 :class:`~.execute_skill.OrchestratorRuntime` (``perceiver``, default the gt perceiver;
        execute_skill executor; per-state timeouts from ``configs/orchestrator.yaml`` ``state_timeouts_s``). Every skill runs in API-2's default
        condition (C3+S2) unless ``condition`` (or the config's ``condition``) names another one.

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import make_fake_runtime
            >>> rt = InstructionRuntime.from_orchestrator(make_fake_runtime())
            >>> rt.perceiver.tier, rt.timeouts_s["EXECUTE_SKILL"]
            ('gt (privileged simulator state)', 900.0)
        """
        from agentic_humanoids.orchestrator.execute_skill import execute_skill

        rd = Path(runs_dir) if runs_dir is not None else None

        def ex(req: SkillRequest, k: int) -> ExecutionResult:
            return execute_skill(req, orch, run_dir=None if rd is None else rd / f"step{k}_{req.skill_id}", condition=condition)

        return cls(perceiver=perceiver or GTButtonPerceiver(orch.sim), executor=ex, sim=orch.sim, retry=retry or load_retry_policy(), runs_dir=rd,
                   timeouts_s=dict(orch.cfg.state_timeouts_s), config=orch.cfg)  # fmt: skip


def _retry_request(req: SkillRequest, attempt: int) -> SkillRequest:
    """The request of retry ``attempt`` (0 = the request itself): a new seed, and without the agent's
    ``motion_prompt``, so a prompt the generator could not turn into a feasible reach is tried once and the retry
    regenerates from the skill's own text.

    Example:
        >>> r = _retry_request(SkillRequest(skill_id="press_button_stand", seed=3, options={"motion_prompt": "x", "a": 1}), 2)
        >>> r.seed, r.options
        (2003, {'a': 1})
    """
    if attempt == 0:
        return req
    opts = {k: v for k, v in (req.options or {}).items() if k != "motion_prompt"}
    return req.model_copy(update={"seed": (req.seed or 0) + 1000 * attempt, "options": opts})


def _default_driver(cfg: AgentCallConfig) -> Any:
    from agentic_humanoids.agent import AgentDriver
    from agentic_humanoids.agent.llm.registry import make_provider

    kw = dict(cfg.provider_kwargs)
    if cfg.provider == "replay":
        kw |= {"cassette": cfg.cassette, "golden_dir": cfg.golden_dir}
    try:
        prov = make_provider(cfg.provider, **kw)
    except Exception as e:  # noqa: BLE001 - unknown / broken provider -> structured error
        raise AHError(from_exception(e, stage="agent")) from e
    if cfg.overrides:
        from agentic_humanoids.agent.config import load_agent_config

        return AgentDriver(prov, cfg=load_agent_config(cfg.overrides))
    return AgentDriver(prov)


def execute_instruction(instruction: str, observation: SceneGraph | None, runtime: InstructionRuntime,
                        agent_cfg: AgentCallConfig | dict | None = None, *, cancel: CancelToken | None = None,
                        run_dir: str | Path | None = None, seed: int | None = 0) -> TaskResult:  # fmt: skip
    """Natural-language instruction -> perceive -> replayed agent -> ground -> API-2 per step -> TaskResult. Never raises.

    Args:
        instruction: user text. observation: a ready ``SceneGraph`` (skips PERCEIVE) or None (perceive now).
        runtime: :class:`InstructionRuntime`. agent_cfg: :class:`AgentCallConfig` (dict accepted).
        cancel: cancellation token. run_dir: where ``result.json`` / ``state_log.jsonl`` / transcripts go. seed: request seed.

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import make_fake_runtime
        >>> orch = make_fake_runtime(); orch.sim.place_button([0.47, -0.17, 0.97], 0.0)
        >>> tok = CancelToken(); tok.cancel("user stop")
        >>> execute_instruction("Press the button", None, InstructionRuntime.from_orchestrator(orch), {"case_id": "direct_002"},
        ...                     cancel=tok).status.value
        'ABORTED'
    """
    t_start = time.time()
    tim: dict[str, float] = {"perception_s": 0.0, "llm_s": 0.0, "generation_s": 0.0, "execution_s": 0.0}
    errors: list[ErrorInfo] = []
    extra: dict[str, Any] = {"agent_source": AGENT_SOURCE, "mode": "mock/replay-only"}
    writer: RunWriter | None = None
    try:
        cfg = agent_cfg if isinstance(agent_cfg, AgentCallConfig) else AgentCallConfig(**(agent_cfg or {}))
    except Exception as e:  # noqa: BLE001 - API boundary: a bad agent config is an INVALID_REQUEST result
        from agentic_humanoids.common.errors import invalid_request

        cfg = AgentCallConfig()
        errors.append(invalid_request(f"agent_cfg: {e}", stage="request"))
    extra |= {"perception_tier": getattr(runtime.perceiver, "tier", cfg.perception_tier), "case_id": cfg.case_id,
              "retry_benchmark_mode": runtime.retry.benchmark_mode}  # fmt: skip
    rd = Path(run_dir) if run_dir is not None else (runtime.runs_dir if runtime.runs_dir is not None else None)
    if rd is not None:
        try:
            writer = RunWriter(rd)
        except Exception as e:  # noqa: BLE001 - an unusable run dir must not break the API
            extra["notes"] = [f"run_dir not writable ({type(e).__name__}: {e}); nothing persisted"]
    log_cb = (lambda e: writer.append_jsonl("state_log.jsonl", e)) if writer is not None else None
    sm = StateMachine(clock=runtime.clock, timeouts_s=dict(runtime.timeouts_s), cancel=cancel or CancelToken(), on_transition=log_cb)

    def on_retry(attempt: int, err: ErrorInfo, wait_s: float) -> None:
        sm.note_retry(attempt, code=err.code.value, wait_s=wait_s)
    decisions: list = []
    grounded: list[GroundedTarget] = []
    steps: list[ExecutionResult] = []
    clarification: str | None = None
    agent_res = None
    driver = None
    status: TaskStatus | None = None

    def fail(err: ErrorInfo, *, to: str | None = None) -> TaskStatus:
        errors.append(err)
        st = task_status_for_code(err.code)
        tgt = to or ("ABORTED" if st is TaskStatus.ABORTED else "ERROR")
        if not sm.terminal:
            sm.go(tgt, code=err.code.value)
        return st

    try:
        if errors:  # invalid agent_cfg
            status = fail(errors.pop())
            raise _Stop()
        if sm.check():
            raise _Stop()
        pose = robot_base_pose(runtime.sim.pelvis_pose())
        fpw = {"pos": pose.pos.tolist(), "quat_wxyz": pose.quat.tolist()}
        sm.go("PERCEIVE")
        # ---- PERCEIVE (079: PERCEPTION_FAILED -> recapture once after a settle) ---------------------------------------
        t0 = time.time()
        if observation is not None:
            scene = observation
            extra["perception_tier"] = "given observation"
        else:
            def perceive(attempt: int):
                try:
                    g = runtime.perceiver.perceive()
                except Exception as e:  # noqa: BLE001
                    return None, perception_failed(f"perception raised {type(e).__name__}: {e}", stage="perception")
                if not g.objects:
                    return None, perception_failed("no objects perceived", stage="perception")
                return g, None
            out = run_with_retry(perceive, runtime.retry, sleep=lambda s: runtime.sim.hold(s, name="perception_settle"), on_retry=on_retry)
            errors += out.errors if out.ok else out.errors[:-1]  # failed attempts (the final one is added by fail())
            if not out.ok:
                tim["perception_s"] = time.time() - t0
                status = fail(out.error)
                raise _Stop()
            scene = out.value
        tim["perception_s"] = time.time() - t0
        if writer is not None:
            writer.write_json("scene_graph.json", scene)
            writer.write_arrays("observation.npz", observation_arrays(scene, runtime.perceiver if observation is None else None))
        if sm.check():
            raise _Stop()
        sm.go("DECIDE")
        # ---- DECIDE (replayed agent; AGENT_INVALID_OUTPUT -> ask again once) ------------------------------------------
        t0 = time.time()
        driver = (runtime.driver_factory or _default_driver)(cfg)
        pname = str(getattr(getattr(driver, "provider", None), "name", cfg.provider))
        extra |= {"agent_source": agent_source_label(pname), "mode": "mock/replay-only" if pname in _SOURCE_LABELS else "live"}

        def decide(attempt: int):
            r = driver.run(instruction, scene, case_id=cfg.case_id, scene_id=cfg.scene_id, turn=attempt)
            if r.status.value in ("PLAN", "CLARIFICATION"):
                return r, None
            return r, (r.errors[0] if r.errors else from_exception(RuntimeError(f"agent status {r.status.value}"), stage="agent"))
        out = run_with_retry(decide, runtime.retry, sleep=lambda s: None, on_retry=on_retry)
        tim["llm_s"] = time.time() - t0
        agent_res = out.value
        if agent_res is not None:
            decisions = list(agent_res.decisions)
            extra["assumptions"] = list(agent_res.assumptions)
        errors += out.errors if out.ok else out.errors[:-1]  # failed attempts (the final one is added by fail())
        if not out.ok:
            status = fail(out.error)
            raise _Stop()
        if agent_res.status.value == "CLARIFICATION":
            clarification = agent_res.clarification.question if agent_res.clarification else "Which one?"
            errors += list(agent_res.errors)
            sm.go("NEEDS_CLARIFICATION", code="AMBIGUOUS_INSTRUCTION")
            status = TaskStatus.NEEDS_CLARIFICATION
            raise _Stop()
        if (agent_res.validation or {}).get("non_executable_steps"):
            extra["plan_only"] = True
            sm.go("ABORTED", code="PLAN_ONLY")
            status = TaskStatus.ABORTED
            raise _Stop()
        # ---- per step: GROUND -> VALIDATE -> EXECUTE_SKILL -> VERIFY ----------------------------------------------------
        from agentic_humanoids.agent.grounding import ground
        from agentic_humanoids.orchestrator.execute_skill import validate_request

        sm.go("GROUND")
        for k, step in enumerate(agent_res.plan.steps):
            if k > 0:
                sm.go("GROUND")
            if sm.check():
                raise _Stop()
            g = ground(step, scene, fpw, perception_tier=cfg.perception_tier, seed=seed)
            if not g.ok:
                status = fail(g.error)
                raise _Stop()
            if g.request.target is not None:  # named-clip skills (play_motion) carry a clip, not a target
                grounded.append(GroundedTarget(object_id=step.object_id, target=g.request.target))
            sm.go("VALIDATE")
            _, verr = validate_request(g.request)
            if verr is not None:
                status = fail(verr)
                raise _Stop()
            sm.go("EXECUTE_SKILL")

            step_attempts: list[ExecutionResult] = []

            def run_step(attempt: int, req=g.request, k=k, acc=step_attempts):
                r = _retry_request(req, attempt)
                res = runtime.executor(r, k)
                acc.append(res)
                return res, (res.error if res.status.value in ("ERROR", "ABORTED") else None)
            out = run_with_retry(run_step, runtime.retry, sleep=lambda s: time.sleep(min(s, 4.0)), on_retry=on_retry)
            errors += out.errors if out.ok else out.errors[:-1]  # failed attempts (the final one is added by fail())
            res = out.value
            steps.extend(step_attempts)
            for s_ in step_attempts:  # this step's attempts only (earlier steps were added already)
                if s_ is None:
                    continue
                tim["generation_s"] += float(s_.timings.generation_s or 0.0)
                tim["execution_s"] += float(s_.timings.execution_s or 0.0)
            if sm.check():
                raise _Stop()
            if not out.ok:
                status = fail(out.error)
                raise _Stop()
            sm.go("VERIFY")
            if res.status.value != "SUCCEEDED":
                sm.go("DONE", code="TASK_FAILED")
                status = TaskStatus.TASK_FAILED
                raise _Stop()
        sm.go("DONE")
        status = TaskStatus.SUCCEEDED
    except _Stop:
        pass
    except AHError as e:
        status = fail(e.info)
    except Exception as e:  # noqa: BLE001 - API boundary
        status = fail(from_exception(e, stage="orchestrator"))
    if sm.state == "ABORTED" and status is None:
        status = TaskStatus.ABORTED
    if sm.state == "ERROR" and sm.error is not None and not errors:
        errors.append(sm.error)
        status = TaskStatus.ERROR
    status = status or TaskStatus.ERROR
    if status is TaskStatus.ERROR and not errors:
        errors.append(from_exception(RuntimeError("terminated without a result"), stage="orchestrator"))
    if status is TaskStatus.NEEDS_CLARIFICATION and not clarification:
        clarification = "Please clarify the instruction."
    tim["total_s"] = time.time() - t_start
    extra["state_log"] = sm.log
    extra["state_durations"] = sm.durations()
    if cancel is not None and cancel.cancelled:
        extra["cancel_reason"] = cancel.reason
    from agentic_humanoids.schemas import Provenance, Timings

    res_t = TaskResult(instruction=instruction, decisions=decisions, grounded_targets=grounded, step_results=steps, status=status,
                       clarification=clarification, timings=Timings(**tim), errors=errors,
                       provenance=Provenance(provider=str(getattr(getattr(driver, "provider", None), "name", cfg.provider)), seed=seed,
                                             extra=extra))  # fmt: skip
    if writer is not None:
        try:
            for c in getattr(getattr(driver, "provider", None), "calls", []) or []:
                writer.append_jsonl("llm_transcript.jsonl", c, redact_secrets=True)
            writer.write_json("result.json", res_t)
            conf = {"orchestrator": _dump(runtime.config), "retry": _dump(runtime.retry), "agent": cfg.model_dump(mode="json"),
                    "state_timeouts_s": dict(runtime.timeouts_s)}  # fmt: skip
            writer.close(seeds={"request": seed}, config=conf, extra={"api": "API-3", "agent_source": extra["agent_source"],
                                                                      "perception_tier": extra.get("perception_tier")})  # fmt: skip
        except Exception:  # noqa: BLE001
            pass
    return res_t


def _dump(obj: Any) -> Any:
    return obj.model_dump(mode="json") if isinstance(obj, BaseModel) else obj


def observation_arrays(scene: SceneGraph, perceiver: Any = None) -> dict[str, np.ndarray]:
    """Arrays for ``observation.npz`` (issue 080): the perceived objects as numbers, plus the camera frame (``rgb``,
    ``depth``) when the perceiver kept one (live camera). A ``gt`` perceiver has no sensor frame.

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
        >>> sim = KinematicRuntime(); sim.place_button([0.5, -0.2, 1.0], 0.0)
        >>> a = observation_arrays(GTButtonPerceiver(sim).perceive()); a["centroid"].shape, a["object_id"].tolist()
        ((1, 3), ['button_1'])
    """
    objs = list(scene.objects)
    out: dict[str, np.ndarray] = {
        "object_id": np.asarray([o.object_id for o in objs], dtype=str),
        "centroid": np.asarray([o.centroid for o in objs], dtype=np.float64).reshape(-1, 3),
        "normal": np.asarray([o.normal if o.normal is not None else [np.nan] * 3 for o in objs], dtype=np.float64).reshape(-1, 3),
        "extents": np.asarray([o.extents if o.extents is not None else [np.nan] * 3 for o in objs], dtype=np.float64).reshape(-1, 3),
        "stamp_s": np.asarray(float(scene.stamp_s or 0.0)),
    }
    fr = getattr(perceiver, "last_frame", None)
    for key in ("rgb", "depth"):
        v = getattr(fr, key, None) if fr is not None and not isinstance(fr, dict) else (fr or {}).get(key)
        if v is not None:
            out[key] = np.asarray(v)
    return out


class _Stop(Exception):
    """Internal: leave the step loop (terminal state already set)."""
