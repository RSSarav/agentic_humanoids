"""API-2: ``execute_skill(SkillRequest, runtime) -> ExecutionResult`` (issue 060.2; in-process, synchronous, never raises).

Pipeline for the button skills (``press_button`` = walk up then press, ``press_button_stand`` = press in place):

1. validate the request (registry, target, executable skill)          -> ``INVALID_REQUEST`` / ``UNKNOWN_SKILL``
2. resolve the target (``world`` | ``robot_base`` | ``pelvis``) and the press direction (``-approach_normal``, else the
   robot heading at request time); place the button there if the scene has none (sim benchmark)
3. ``press_button`` only: approach loop (issue 140) measure -> walk prefix -> measure, until the button is in reach
4. hold while "generation" runs, measure the pelvis, plan the reach in that frame (issue 139: clip from the source
   = API-1 / bank, target-correcting arm IK, predicted-contact gate)        -> ``TARGET_UNREACHABLE`` / ``NO_FEASIBLE_CANDIDATE``
   a plan that misses the contact gate by at most ``approach.corrective.margin_m`` takes a short corrective step
   toward the standoff and re-plans (walk-up skill, closed loop, at most ``max_retries``; :func:`_corrective_step`)
5. reach lead-in (``execution.reach_leadin``, closed loop, after an approach / corrective walk unless
   ``execution.reach_leadin_after=always``): ``whole_body`` (default) = a pre-pose segment blends every
   joint + pelvis height/tilt from the measured state to the reach clip's frame 0 and holds it
   (:func:`_reach_body_prepose`), then the pelvis is re-measured and the same clip re-fitted there
   (``regrounding.late_reground``, :meth:`~.regrounding.ReGrounder.replan`): the approach to the pre-press point and the
   stroke use the post-lead-in pelvis; ``arms`` = the arm-fix-only lead-in (:func:`_reach_arm_lead_in`)
6. execute on SONIC with the in-loop detector (+ drift warp, issue 152, when enabled)  -> ``ROBOT_FELL`` (ABORTED);
   the reach starts at the measured state (all joints + pelvis tilt for ``whole_body``, the arms for ``arms``), or at
   the last tracked reference with ``execution.lead_in_from: reference`` (continuous reference at every hand-off;
   default ``measured``); ``execution.reach_arm_blend_fit: pad`` keeps the arm lead-in at ``reach_arm_blend_s`` when
   the clip's pre-reach hold is shorter (default ``cut``)
7. metrics + error decomposition, run directory (issue 080 layout), ``ExecutionResult``

Dispatch (plan M4): ``register_skill_executor`` overrides first, then the executor kind of the skill id
(the catalogue ``executor.kind`` of ``configs/skills.yaml``, :mod:`~.executors`: picks / place / walk / named clips / return_to_ready / rotate_wrist / shift_stance), then
the press path below (every id the map does not list: aliases and the UNKNOWN_SKILL / not-executable errors unchanged).

Status: SUCCEEDED = executed + detector success; TASK_FAILED = executed, no success; ABORTED = robot fell / tracking
fault; ERROR = could not execute. ``closed_loop=False`` reproduces the open-loop behaviour (060.1 / C1, C1b): no
measurement after the request, one approach chosen from the request pose, reach planned for the nominal pelvis
(``drift_warp`` / ``servo`` are ignored and the provenance says so).

Conditions (``provenance.extra.condition``, see :func:`~.config.condition_label`): the API default is **C3+S2**
(re-ground on the simulator pelvis + arm IK + online arm servo during the pre-press hold; user decision). Any named
condition (C1, C1b, C2, C3, C3+S2, C3p, C3p+S2, C3+152, C4, C5, C5+S2; ``conditions:`` in the config) is selected by
``execute_skill(..., condition=)``, ``req.options["condition"]`` or the config's ``condition`` field
(:func:`resolve_condition`); the label of what actually ran must equal the requested name, else ``INVALID_REQUEST``
(``condition_mismatch``). Switch-level control still works (``servo.enabled=false`` -> C3, ``drift_warp.enabled=true``
-> C2, ``regrounding.motion_source=ik`` -> C5). Only one online correction runs: enabling the warp turns the servo off
(recorded in ``provenance.extra.notes``).

Experiment switches (``SkillRequest.options``; eval's runner): ``condition``; ``motion_source`` (``auto``, ``bank``,
``api1``, ``ik`` = C5, issue 147; ``fresh`` / ``cache`` only with ``regrounding.motion_source_aliases=legacy``);
``candidate_index`` (E2 / 151: plan and execute exactly that candidate of ``req.num_candidates`` (API-1 clips: the one
whose ``api1_candidate.index`` matches), per-candidate ``score_s1``/``score_s2``/``cand_feasible`` in the metrics);
``eval_target_robot_base`` (the TRUE target in the request frame; the button is placed there and
``ee_err_true_mm_at_contact`` is measured against it) and ``target_noise`` ``{sigma_m, axis: iso|x|y|z|depth, seed}``
(E4 / 095: target-layer noise injected into what the robot plans for); ``target_source`` (``request`` | ``perception``:
the planned target comes from ``OrchestratorRuntime.target_perceiver``). C3p uses ``OrchestratorRuntime.perception_pose``
(:func:`~.live_perception.make_c3p_runtime` wires perception's pelvis estimator). ``motion_prompt`` (set by
``agent.grounding`` from the plan step): the agent's text for the DreamControl sampler, sent to a live API-1 source as
``options.prompt`` (:func:`~.sources.with_motion_prompt`); ``extra["motion_prompt"]`` records whether it was applied.

Reach (issue 139 + ``reach:`` config): targets outside the 037 reachable set (``button_reachability`` from the request
stance, or from the standoff for the walk-up skill) are answered ``TARGET_UNREACHABLE`` with ``reason: out_of_workspace``
before anything moves; reachable targets the bank + 25 cm IK radius cannot reach escalate to the 0.30 m radius, then
to API-1 (``provenance.extra.escalation``).

Example (pure numpy fake runtime; the real one is ``IsaacButtonRuntime``):
    >>> from agentic_humanoids.orchestrator.fakes import make_fake_runtime
    >>> rt = make_fake_runtime()
    >>> req = SkillRequest(skill_id="press_button_stand", target={"position": [0.47, -0.17, 0.97], "frame": "robot_base",
    ...                    "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}, seed=0)
    >>> res = execute_skill(req, rt)
    >>> res.status.value, res.metrics["success"], res.error is None
    ('SUCCEEDED', True, True)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from agentic_humanoids.common.errors import (
    AHError, ErrorInfo, from_exception, invalid_request, robot_fell, target_unreachable, timeout_error, tracking_fault, unknown_skill,
)  # fmt: skip
from agentic_humanoids.frames import Pose, quat_from_yaw, quat_yaw
from agentic_humanoids.orchestrator.approach import WalkBank, corrective_step_decision, plan_approach, standoff_state, walk_bank_for
from agentic_humanoids.orchestrator.config import (
    AMBIGUOUS_MOTION_SOURCES, MOTION_SOURCE_ALIASES, OrchestratorConfig, apply_condition, condition_label, load_orchestrator_config,
)  # fmt: skip
from agentic_humanoids.orchestrator.drift_warp import ArmServo, DriftWarper
from agentic_humanoids.orchestrator.geometry import robot_base_pose, yaw_of_dir
from agentic_humanoids.orchestrator.left_hand import press_hand, side_standoff
from agentic_humanoids.orchestrator.metrics import press_metrics
from agentic_humanoids.orchestrator.motion_ops import (
    ARM_IDX, blend_arms_from, blend_body_from, body_leadin_motion, handover_gap, reanchor, reference_lead_steps,
    reference_root_pos,
)  # fmt: skip
from agentic_humanoids.orchestrator.pick import PICK_SKILLS  # noqa: F401 - re-exported
from agentic_humanoids.orchestrator.play_motion import PLAY_MOTION_SKILL  # noqa: F401 - re-exported
from agentic_humanoids.orchestrator.walk import WALK_SKILLS  # noqa: F401 - re-exported
from agentic_humanoids.orchestrator.regrounding import (
    MotionSource, PoseProvider, ReachPlan, ReGrounder, nominal_pelvis, workspace_verdict,
)  # fmt: skip
from agentic_humanoids.orchestrator.reporting import RunWriter
from agentic_humanoids.orchestrator.runtime import SimRuntime
from agentic_humanoids.schemas import CanonicalMotion, ExecutionResult, ExecutionStatus, Provenance, SkillRequest, Timings

__all__ = ["OrchestratorRuntime", "execute_skill", "EXECUTABLE_SKILLS", "validate_request", "resolve_target", "effective_config",
           "resolve_condition", "inject_target_noise", "executor_path"]

#: skills API-2 can execute now -> whether an approach (walk) is allowed
EXECUTABLE_SKILLS = {"press_button": True, "press_button_stand": False}


@dataclass
class OrchestratorRuntime:
    """What API-2 needs: the simulator, the clip source (API-1 client / bank), the walk bank and the config.

    Attributes:
        sim: a :class:`~.runtime.SimRuntime` (``IsaacButtonRuntime`` or the kinematic fake).
        cfg: orchestrator config. press_source: reach clip provider. walk_bank: approach clips (None = no walking).
        perception_pose: pelvis estimator for ``pose_source=perception`` (C3p). runs_dir: where run dirs go (None = none).
        api1_source: API-1 clip source (reach escalation, ``motion_source=api1``). ik_source: IK-only reach (C5; built
        lazily when None). target_perceiver: ``perceive() -> SceneGraph`` for ``options["target_source"]="perception"``.

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime, synthetic_press_clip
        >>> from agentic_humanoids.orchestrator.regrounding import ListSource
        >>> rt = OrchestratorRuntime(sim=KinematicRuntime(), cfg=load_orchestrator_config(), press_source=ListSource([synthetic_press_clip()]))
        >>> rt.press_source.name, rt.walk_bank is None, rt.runs_dir is None
        ('list', True, True)
    """

    sim: SimRuntime
    cfg: OrchestratorConfig
    press_source: MotionSource
    walk_bank: WalkBank | None = None
    perception_pose: PoseProvider | None = None
    runs_dir: Path | None = None
    registry: Any = None
    extra: dict[str, Any] = field(default_factory=dict)
    api1_source: Any = None
    ik_source: Any = None
    target_perceiver: Any = None

    @classmethod
    def from_config(cls, cfg: OrchestratorConfig | None = None, *, sim: SimRuntime | None = None, tracker_overrides: dict | None = None,
                    api1_client: Any = None, runs_dir: str | Path | None = None) -> OrchestratorRuntime:  # fmt: skip
        """Factory: Isaac runtime (unless ``sim`` given), DC stand bank source, API-1 source (``api1:`` config; ``api1_client``
        overrides its transport), IK-only source (standing pose = first bank clip's first frame), walk bank.

        Example (CPU with the kinematic fake; without ``sim`` it launches Isaac on the visible GPU):
            >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
            >>> rt = OrchestratorRuntime.from_config(sim=KinematicRuntime())
            >>> rt.press_source.name, rt.api1_source.name, rt.ik_source.name, rt.sim.__class__.__name__, rt.runs_dir.name
            ('bank', 'api1', 'ik', 'KinematicRuntime', 'api2')
        """
        from agentic_humanoids.orchestrator.ik_reach import IkReachSource
        from agentic_humanoids.orchestrator.motion_bank import MotionBank
        from agentic_humanoids.orchestrator.regrounding import BankSource
        from agentic_humanoids.orchestrator.sources import make_api1_source

        cfg = cfg or load_orchestrator_config()
        mb = MotionBank(cfg.path(cfg.banks.press_stand))
        bank = BankSource(mb)
        stand_q, root_z = np.zeros(29), 0.778
        if len(mb):
            m0 = mb.load(mb.entries[0])
            stand_q, root_z = np.asarray(m0.q[0], dtype=np.float64), float(m0.root_pos[0, 2])
        walk = WalkBank(cfg.path(cfg.banks.walk_approach), cache=cfg.path(cfg.runs_dir) / "bank" / "walk_index.json")
        if sim is None:
            from agentic_humanoids.orchestrator.isaac_runtime import IsaacButtonRuntime

            sim = IsaacButtonRuntime(cfg, tracker_overrides=tracker_overrides)
        rd = Path(runs_dir) if runs_dir is not None else cfg.path(cfg.runs_dir) / "api2"
        return cls(sim=sim, cfg=cfg, press_source=bank, walk_bank=walk, runs_dir=rd, api1_source=make_api1_source(cfg, api1_client),
                   ik_source=IkReachSource(cfg, stand_q, root_z))  # fmt: skip


def validate_request(req: SkillRequest, registry: Any = None) -> tuple[str | None, ErrorInfo | None]:
    """Resolve the skill (aliases via the 030 registry) and check the target. Returns ``(skill_id, error)``.

    Example:
        >>> validate_request(SkillRequest(skill_id="press_button_stand", target={"position": [1, 0, 1]}))
        ('press_button_stand', None)
        >>> validate_request(SkillRequest(skill_id="make_sandwich", target={"position": [1, 0, 1]}))[1].code.value
        'UNKNOWN_SKILL'
        >>> validate_request(SkillRequest(skill_id="press_button"))[1].code.value
        'INVALID_REQUEST'
    """
    from agentic_humanoids.orchestrator.executors import kind_for_skill
    from agentic_humanoids.orchestrator.skill_executors import get_skill_executor

    ext = get_skill_executor(req.skill_id)
    if ext is not None:  # a registered executor (orchestrator.skill_executors) owns its validation
        e = ext.validate(req) if ext.validate is not None else None
        return (None, e) if e is not None else (req.skill_id, None)
    kp = kind_for_skill(req.skill_id)  # executor kind (catalogue configs/skills.yaml executor.kind; plan M4, G1)
    if kp is not None:
        kind, params = kp
        return kind.validate(req, params, registry) if kind.validate is not None else (req.skill_id, None)
    return _validate_press(req, registry)


def _validate_press(req: SkillRequest, registry: Any = None) -> tuple[str | None, ErrorInfo | None]:
    """Press-path validation: registry aliases, executable press skills, a finite target (UNKNOWN_SKILL for ids the
    registry does not know, INVALID_REQUEST ``skill_not_executable`` for known ones API-2 cannot run).

    Example:
        >>> _validate_press(SkillRequest(skill_id="reach", target={"position": [1, 0, 1]}))[1].detail["reason"]
        'skill_not_executable'
    """
    sid = req.skill_id
    try:
        from agentic_humanoids.motiongen.registry import load_registry

        reg = registry or load_registry()
        sid = reg.get(req.skill_id).skill_id
    except AHError as e:
        if e.code.value == "UNKNOWN_SKILL":
            return None, unknown_skill(f"unknown skill {req.skill_id!r}", stage="request")
    except Exception:  # noqa: BLE001 - registry unavailable: fall back to the executable list
        pass
    if sid not in EXECUTABLE_SKILLS:
        if sid in ("press button",):  # pragma: no cover - alias safety
            sid = "press_button"
        else:
            return None, (invalid_request(f"skill {sid!r} is not executable by API-2 yet (executable: {sorted(EXECUTABLE_SKILLS)})",
                                          stage="request", detail={"reason": "skill_not_executable"})
                          if sid in _known_skills() else unknown_skill(f"unknown skill {req.skill_id!r}", stage="request"))  # fmt: skip
    if req.target is None:
        return None, invalid_request("press skills need a target", stage="request", detail={"reason": "missing_target"})
    if not np.all(np.isfinite(np.asarray(req.target.position, dtype=float))):
        return None, invalid_request("target is not finite", stage="request")
    return sid, None


def _known_skills() -> set[str]:
    try:
        from agentic_humanoids.motiongen.registry import load_registry

        return {s.skill_id for s in load_registry().list(include_experimental=True)} | {"kick_ball", "sit", "pick_top_table"}
    except Exception:  # noqa: BLE001
        return set(EXECUTABLE_SKILLS)


def resolve_target(req: SkillRequest, pelvis_now: Pose) -> tuple[np.ndarray, np.ndarray]:
    """World button face + unit press direction (into the surface) for a request.

    ``frame_pose_world`` of the target is used when given; ``robot_base``/``pelvis`` without it use the pose now.
    Press direction = ``-approach_normal`` (outward surface normal, rotated like the target) projected to horizontal,
    else the robot heading.

    Example:
        >>> r = SkillRequest(skill_id="press_button_stand", target={"position": [0.5, 0, 1.0], "frame": "robot_base",
        ...                  "frame_pose_world": {"pos": [1, 0, 0], "quat_wxyz": [1, 0, 0, 0]}, "approach_normal": [-1, 0, 0]})
        >>> f, d = resolve_target(r, Pose([1, 0, 0.78])); f.tolist(), d.tolist()
        ([1.5, 0.0, 1.0], [1.0, 0.0, 0.0])
    """
    t = req.target
    rb = robot_base_pose(pelvis_now)
    if t.frame == "world":
        frame = Pose()
    elif t.frame_pose_world is not None:
        frame = t.frame_pose_world.to_pose()
    else:
        frame = rb if t.frame == "robot_base" else pelvis_now
    face = frame.apply(np.asarray(t.position, dtype=np.float64))
    if t.approach_normal is not None:
        n = frame.apply(np.asarray(t.approach_normal, dtype=np.float64)) - frame.apply(np.zeros(3))
        d = -np.array([n[0], n[1], 0.0])
    else:
        yaw = float(quat_yaw(rb.quat))
        d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    nd = np.linalg.norm(d)
    if nd < 1e-9:
        yaw = float(quat_yaw(rb.quat))
        d, nd = np.array([np.cos(yaw), np.sin(yaw), 0.0]), 1.0
    return face, d / nd + 0.0  # + 0.0 drops negative zeros


def _result(req: SkillRequest, status: ExecutionStatus, *, error: ErrorInfo | None = None, metrics: dict | None = None,
            timings: dict | None = None, run_dir: Path | None = None, extra: dict | None = None, skill_id: str | None = None,
            motion_path: str | None = None, telemetry_path: str | None = None) -> ExecutionResult:  # fmt: skip
    base = {k: None for k in ("success", "mpjpe_l_mm", "mpjpe_g_mm", "ee_err_world_mm_at_contact", "ee_err_pelvis_mm",
                              "min_ee_target_dist_mm", "fell", "duration_s")}  # fmt: skip
    base |= {k: v for k, v in (metrics or {}).items() if isinstance(v, (int, float, bool)) or v is None}
    return ExecutionResult(
        request_id=req.request_id, skill_id=skill_id or req.skill_id, status=status, metrics=base, error=error,
        timings=Timings(**(timings or {})), run_dir=_rel(run_dir), motion_path=_rel(motion_path),
        telemetry_path=_rel(telemetry_path), provenance=Provenance(skill_id=skill_id or req.skill_id, seed=req.seed, extra=extra or {}),
    )  # fmt: skip


def execute_skill(req: SkillRequest, runtime: OrchestratorRuntime, *, closed_loop: bool | None = None,
                  run_dir: str | Path | None = None, condition: str | None = None) -> ExecutionResult:  # fmt: skip
    """Execute one skill request in simulation (see module docstring). Never raises.

    Args:
        req: the request (``closed_loop`` field is the default when the keyword is None).
        runtime: :class:`OrchestratorRuntime`. run_dir: explicit run directory (default ``runtime.runs_dir/<request_id>``).
        condition: named condition (overrides ``req.options["condition"]`` and the config's ``condition``).

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import make_fake_runtime
        >>> bad = SkillRequest(skill_id="make_sandwich", target={"position": [1, 0, 1]})
        >>> r = execute_skill(bad, make_fake_runtime()); r.status.value, r.error.code.value
        ('ERROR', 'UNKNOWN_SKILL')

    UI events (M7): when the runtime carries an emitter (``runtime.extra["events"]``, see
    ``orchestrator.events.attach_events``) the call emits ``skill_start``, its pipeline stages (``skill_stage``,
    :mod:`agentic_humanoids.orchestrator.stages`), one ``detector_status`` per detector result and ``skill_result`` (always, also when the executor raised: then an ERROR result; ``why.executor`` is the
    :func:`executor_path` that ran). Building an event never raises out of API-2: a failure is counted in the
    emitter's ``errors``. Without an emitter nothing extra happens.

        >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
        >>> rt = make_fake_runtime(); rt.extra["events"] = EventEmitter(MemorySink(), "r1")
        >>> _ = execute_skill(bad, rt); [(e.kind, e.status if e.kind == "skill_result" else e.skill) for e in rt.extra["events"].sink.events]
        [('skill_start', 'make_sandwich'), ('skill_stage', 'make_sandwich'), ('skill_result', 'ERROR')]
    """
    from agentic_humanoids.common.events import emitter_of

    em = emitter_of(runtime)
    path = executor_path(req.skill_id)
    if em is None:
        t0 = time.time()
        try:  # never raise, with or without an emitter (e.g. a skill mapped to an unregistered executor kind)
            return _execute_skill(req, runtime, path, closed_loop=closed_loop, run_dir=run_dir, condition=condition)
        except Exception as e:  # noqa: BLE001 - API boundary
            return _result(req, ExecutionStatus.ERROR, error=from_exception(e, stage="execute_skill"),
                           timings={"total_s": time.time() - t0})  # fmt: skip
    ev0 = _guarded_emit(em, "skill_start", lambda: {
        "request_id": req.request_id, "skill": req.skill_id, "object_id": req.object_id, "options": dict(req.options or {}),
        "target": None if req.target is None else req.target.model_dump(mode="json", exclude_none=True)})  # fmt: skip
    t0 = time.time()
    res: ExecutionResult | None = None
    try:
        res = _execute_skill(req, runtime, path, closed_loop=closed_loop, run_dir=run_dir, condition=condition)
    except Exception as e:  # noqa: BLE001 - API boundary: never raise (the pick / walk / play_motion paths may)
        res = _result(req, ExecutionStatus.ERROR, error=from_exception(e, stage="execute_skill"),
                      timings={"total_s": time.time() - t0})  # fmt: skip
    finally:
        _emit_skill_end(em, req, res, path, time.time() - t0, runtime, t_start=getattr(ev0, "t_sim", None))
    return res


def _guarded_emit(em: Any, kind: str, fields: Callable[[], dict[str, Any]]) -> Any:
    """``em.emit(kind, **fields())`` (the event, or None); a failure while building the fields is counted on the
    emitter, never raised."""
    try:
        f = fields()
    except Exception as e:  # noqa: BLE001 - UI events must not break API-2
        if len(em.errors) < em.cfg.max_errors_kept:
            em.errors.append(f"{kind}: fields: {type(e).__name__}: {e}")
        return None
    return em.emit(kind, **f)


def _emit_skill_end(em: Any, req: SkillRequest, res: ExecutionResult | None, path: str, duration_s: float,
                    runtime: Any = None, t_start: float | None = None) -> None:  # fmt: skip
    """The call's pipeline stages (``skill_stage``, :mod:`agentic_humanoids.orchestrator.stages`; telemetry rows
    after ``t_start``, the sim time of the call's ``skill_start``), then
    ``detector_status`` per detector and the closing ``skill_result`` (a minimal one when the full payload cannot
    be built, so every ``skill_start`` has its ``skill_result``)."""
    from agentic_humanoids.orchestrator.events import _sim_of, detector_events, skill_result_fields
    from agentic_humanoids.orchestrator.stages import close_running, emit_stages, result_stages

    if res is not None:
        try:
            final = result_stages(res, _sim_of(runtime) if runtime is not None else None, em.cfg.stage_series_max, t_start=t_start)
            # a running marker no final stage replaced (the call raised / returned early): close it as failed
            final += close_running(em, req.request_id, final, res.status.value, None if res.error is None else res.error.code.value)
            emit_stages(em, final)
        except Exception as e:  # noqa: BLE001 - UI events must not break API-2
            if len(em.errors) < em.cfg.max_errors_kept:
                em.errors.append(f"skill_stage: fields: {type(e).__name__}: {e}")
    if res is not None:
        try:
            dets = detector_events(res, req.object_id)
        except Exception as e:  # noqa: BLE001 - UI events must not break API-2
            dets = []
            if len(em.errors) < em.cfg.max_errors_kept:
                em.errors.append(f"detector_status: fields: {type(e).__name__}: {e}")
        for d in dets:
            em.emit("detector_status", **d)
    ev = None if res is None else _guarded_emit(em, "skill_result", lambda: skill_result_fields(res, duration_s, executor=path))
    if ev is None:
        status = "ERROR" if res is None else res.status.value
        em.emit("skill_result", request_id=req.request_id, skill=req.skill_id, status=status,
                duration_s=round(max(0.0, duration_s), 4), why={"executor": path},
                message="skill_result payload could not be built (see the emitter's errors)")  # fmt: skip


#: executor kind (catalogue ``executor.kind``) -> ``why.executor`` label; ``generated_reach`` is ``pick`` with
#: ``params.grasp`` and ``press`` without; a kind outside this table is labelled with its own name
_KIND_PATHS = {"engineered_place": "pick", "walk": "walk", "named_clip": "play_motion", "ready": "ready"}


def executor_path(skill_id: str) -> str:
    """The API-2 executor path :func:`execute_skill` takes for ``skill_id``, read from the same layers the dispatch
    uses (so the ``why.executor`` of a ``skill_result`` event is the path that ran): ``skill_executors:<id>`` (a
    registered executor), else the skill's catalogue executor kind (``configs/skills.yaml``, plan M4 / G1):
    ``pick`` (grasp picks and place), ``walk``, ``play_motion``, ``ready`` (return_to_ready), ``mechanical``
    (rotate_wrist), ``walk_bank_step`` (shift_stance), ``press``; ids without an executor take the ``press`` path
    (registry reach / press, which also rejects unknown skills).

    Example:
        >>> executor_path("place"), executor_path("walk_to"), executor_path("press_button_stand"), executor_path("nope")
        ('pick', 'walk', 'press', 'press')
        >>> executor_path("pick_ground"), executor_path("play_motion"), executor_path("return_to_ready")
        ('pick', 'play_motion', 'ready')
        >>> executor_path("rotate_wrist"), executor_path("reach"), executor_path("sit")
        ('mechanical', 'press', 'press')
    """
    from agentic_humanoids.orchestrator.executors import kind_for_skill
    from agentic_humanoids.orchestrator.skill_executors import get_skill_executor

    if get_skill_executor(skill_id) is not None:
        return f"skill_executors:{skill_id}"
    try:
        kp = kind_for_skill(skill_id)
    except KeyError:  # mapped to an unregistered kind: a config error, raised (and reported) by the dispatch
        return "unregistered_kind"
    if kp is None:
        return "press"
    kind, params = kp
    if kind.name == "generated_reach":
        return "pick" if params.get("grasp") else "press"
    return _KIND_PATHS.get(kind.name, kind.name)


def _execute_skill(req: SkillRequest, runtime: OrchestratorRuntime, path: str, *, closed_loop: bool | None = None,
                   run_dir: str | Path | None = None, condition: str | None = None) -> ExecutionResult:  # fmt: skip
    from agentic_humanoids.orchestrator.skill_executors import get_skill_executor

    if path.startswith("skill_executors:"):  # a registered executor (orchestrator.skill_executors); never raises across the API
        ext = get_skill_executor(req.skill_id)
        _, err = validate_request(req)
        if err is not None:
            return _result(req, ExecutionStatus.ERROR, error=err)
        try:
            return ext.run(req, runtime, run_dir=run_dir)
        except Exception as e:  # noqa: BLE001
            return _result(req, ExecutionStatus.ERROR, error=from_exception(e, stage="execute_skill"))
    from agentic_humanoids.orchestrator.executors import kind_for_skill

    kp = kind_for_skill(req.skill_id)  # executor kind (catalogue configs/skills.yaml executor.kind; plan M4, G1)
    if kp is not None:
        kind, params = kp
        try:  # a kind never raises across the API
            return kind.run(req, runtime, params, run_dir=run_dir, closed_loop=closed_loop, condition=condition)
        except Exception as e:  # noqa: BLE001
            return _result(req, ExecutionStatus.ERROR, error=from_exception(e, stage="execute_skill"))
    return _execute_press(req, runtime, closed_loop=closed_loop, run_dir=run_dir, condition=condition)


def _execute_press(req: SkillRequest, runtime: OrchestratorRuntime, *, closed_loop: bool | None = None,
                   run_dir: str | Path | None = None, condition: str | None = None) -> ExecutionResult:  # fmt: skip
    """Press path (kind ``generated_reach`` without grasp, and every id without a catalogue executor). Never raises.

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import make_fake_runtime
        >>> _execute_press(SkillRequest(skill_id="make_sandwich", target={"position": [1, 0, 1]}), make_fake_runtime()).error.code.value
        'UNKNOWN_SKILL'
    """
    t0 = time.time()
    timings: dict[str, float] = {}
    extra: dict[str, Any] = {}
    rd: Path | None = None
    writer: RunWriter | None = None
    try:
        rd = Path(run_dir) if run_dir is not None else (runtime.runs_dir / req.request_id if runtime.runs_dir is not None else None)
        if rd is not None:
            try:
                writer = RunWriter(rd)
            except Exception as e:  # noqa: BLE001 - an unusable run dir must not break the API
                extra["notes"] = [f"run_dir not writable ({type(e).__name__}: {e}); nothing persisted"]
                rd, writer = None, None
        sid, err = validate_request(req, runtime.registry)
        if err is not None:
            res = _result(req, ExecutionStatus.ERROR, error=err, timings={"total_s": time.time() - t0}, run_dir=rd, extra=extra)
            return _finish(res, writer, runtime, req)
        cfg, closed, label, notes, err = resolve_condition(runtime.cfg, req, sid, closed_loop, condition)
        if err is not None:
            res = _result(req, ExecutionStatus.ERROR, error=err, skill_id=sid, run_dir=rd, timings={"total_s": time.time() - t0}, extra=extra)
            return _finish(res, writer, runtime, req)
        if runtime.perception_pose is None and cfg.regrounding.pose_source == "perception":
            res = _result(req, ExecutionStatus.ERROR, skill_id=sid, run_dir=rd, timings={"total_s": time.time() - t0}, extra=extra,
                          error=invalid_request("pose_source=perception needs OrchestratorRuntime.perception_pose (no estimator wired)",
                                                stage="request", detail={"reason": "no_perception_pose"}))  # fmt: skip
            return _finish(res, writer, runtime, req)
        extra |= {"closed_loop": closed, "condition": label, "condition_requested": _requested_condition(runtime.cfg, req, condition),
                  "motion_source_requested": cfg.regrounding.motion_source,
                  "pose_source": cfg.regrounding.pose_source, "ik_postpass": cfg.regrounding.ik_postpass, "servo": cfg.servo.enabled,
                  "drift_warp": cfg.drift_warp.mode if cfg.drift_warp.enabled else "off",
                  "generation_hold_s": cfg.regrounding.generation_hold_s, "grasp_mode": "n/a (press)",
                  "notes": extra.get("notes", []) + notes}  # fmt: skip
        res = _run_press(req, sid, runtime, cfg, closed, timings, extra, writer)
        res.timings.total_s = time.time() - t0
        return _finish(res, writer, runtime, req, cfg)
    except AHError as e:
        res = _result(req, ExecutionStatus.ERROR, error=e.info, timings=timings | {"total_s": time.time() - t0}, run_dir=rd, extra=extra)
    except Exception as e:  # noqa: BLE001 - API boundary: never raise
        res = _result(req, ExecutionStatus.ERROR, error=from_exception(e, stage="orchestrator"),
                      timings=timings | {"total_s": time.time() - t0}, run_dir=rd, extra=extra)  # fmt: skip
    res.timings.total_s = time.time() - t0
    return _finish(res, writer, runtime, req)


def _requested_condition(cfg: OrchestratorConfig, req: SkillRequest, condition: str | None) -> str | None:
    c = condition or (req.options or {}).get("condition") or cfg.condition
    return None if c is None else str(c)


def resolve_condition(cfg: OrchestratorConfig, req: SkillRequest, sid: str, closed_loop: bool | None = None,
                      condition: str | None = None) -> tuple[OrchestratorConfig | None, bool, str | None, list[str], ErrorInfo | None]:  # fmt: skip
    """Effective per-run config: named condition (keyword > ``req.options["condition"]`` > ``cfg.condition``) or the
    switches as configured, then ``options["motion_source"]``, then :func:`effective_config`.

    Returns ``(cfg, closed_loop, label, notes, error)``; ``error`` = INVALID_REQUEST for an unknown condition / motion
    source, or when the label of what would run differs from the requested condition (``condition_mismatch``).

    Example:
        >>> cfg = load_orchestrator_config()
        >>> r = SkillRequest(skill_id="press_button_stand", target={"position": [0.47, -0.2, 1.0]})
        >>> resolve_condition(cfg, r, "press_button_stand")[2]                      # API default
        'C3+S2'
        >>> c, closed, label, notes, err = resolve_condition(cfg, r, "press_button_stand", condition="C3"); label, c.servo.enabled
        ('C3', False)
        >>> r2 = SkillRequest(skill_id="press_button_stand", target={"position": [0.47, -0.2, 1.0]}, options={"condition": "C5", "motion_source": "ik"})
        >>> resolve_condition(cfg, r2, "press_button_stand")[2]
        'C5'
        >>> resolve_condition(cfg, r, "press_button_stand", condition="C1")[4].detail["reason"]     # C1 is walk-up
        'condition_mismatch'
    """
    notes: list[str] = []
    name = _requested_condition(cfg, req, condition)
    closed = req.closed_loop if closed_loop is None else bool(closed_loop)
    base = cfg
    if name:
        try:
            base, closed_c = apply_condition(cfg, name)
        except KeyError as e:
            return None, closed, None, notes, invalid_request(str(e).strip("'\""), stage="request",
                                                              detail={"reason": "unknown_condition", "condition": name})  # fmt: skip
        if closed_c != closed and (closed_loop is not None or not req.closed_loop):
            notes.append(f"closed_loop={closed} overridden by condition {name} (closed_loop={closed_c})")
        closed = closed_c
    ms = (req.options or {}).get("motion_source")
    if ms is not None and str(ms) in AMBIGUOUS_MOTION_SOURCES and base.regrounding.motion_source_aliases == "strict":
        return None, closed, None, notes, invalid_request(
            f"motion_source {ms!r} is ambiguous (eval's 'fresh' = newly generated, API-2's legacy 'fresh' = the bank-first chain); "
            "send auto | bank | api1 | ik (regrounding.motion_source_aliases=legacy restores the old mapping)", stage="request",
            detail={"reason": "ambiguous_motion_source", "motion_source": str(ms)})
    if ms is not None:
        m = MOTION_SOURCE_ALIASES.get(str(ms))
        if m is None:
            return None, closed, None, notes, invalid_request(f"unknown motion_source {ms!r} (known: {sorted(MOTION_SOURCE_ALIASES)})",
                                                              stage="request", detail={"reason": "unknown_motion_source"})  # fmt: skip
        if m != base.regrounding.motion_source:
            base = base.model_copy(deep=True)
            base.regrounding.motion_source = m  # type: ignore[assignment]
    eff, n2 = effective_config(base, closed)
    notes += n2
    label = condition_label(eff, closed, EXECUTABLE_SKILLS.get(sid, False) and eff.approach.enabled)
    if name and label != name:
        return None, closed, label, notes, invalid_request(
            f"requested condition {name} but the effective switches give {label} (skill {sid})", stage="request",
            detail={"reason": "condition_mismatch", "requested": name, "effective": label})
    return eff, closed, label, notes, None


def inject_target_noise(position, spec: dict[str, Any]) -> tuple[list[float], dict[str, Any]]:
    """Target-layer noise (E4 / issue 095) on a request position (its own frame; ``x`` = forward = depth).

    ``spec``: ``sigma_m`` (std per axis), ``axis`` (``iso`` | ``x`` | ``y`` | ``z`` | ``depth`` (= ``x``)), ``seed``
    (``numpy.random.default_rng(seed)``; the caller pairs seeds across arms). Returns ``(noisy, record)``.

    Example:
        >>> noisy, rec = inject_target_noise([0.47, -0.2, 1.0], {"sigma_m": 0.02, "axis": "depth", "seed": 3})
        >>> rec["axis"], noisy[1:] == [-0.2, 1.0], round(abs(noisy[0] - 0.47), 4) == round(abs(rec["delta"][0]), 4)
        ('depth', True, True)
        >>> inject_target_noise([0.47, -0.2, 1.0], {"sigma_m": 0.0})[0]
        [0.47, -0.2, 1.0]
    """
    p = np.asarray(position, dtype=np.float64).reshape(3)
    sigma = float(spec.get("sigma_m", 0.0))
    axis = str(spec.get("axis", "iso"))
    if axis not in ("iso", "x", "y", "z", "depth"):
        raise AHError(invalid_request(f"target_noise.axis must be iso|x|y|z|depth, got {axis!r}", stage="request",
                                      detail={"reason": "bad_target_noise"}))  # fmt: skip
    rng = np.random.default_rng(int(spec.get("seed", 0)))
    draw = rng.normal(0.0, 1.0, 3)
    mask = np.ones(3) if axis == "iso" else np.eye(3)[{"x": 0, "depth": 0, "y": 1, "z": 2}[axis]]
    delta = sigma * draw * mask
    noisy = [float(x) for x in (p + delta)]
    return noisy, {"layer": "target", "sigma_m": sigma, "axis": axis, "seed": int(spec.get("seed", 0)),
                   "true_value": [float(x) for x in p], "noisy_value": noisy, "delta": [round(float(x), 6) + 0.0 for x in delta]}  # fmt: skip


def _with_position(req: SkillRequest, position) -> SkillRequest:
    return req.model_copy(update={"target": req.target.model_copy(update={"position": [float(x) for x in position]})})


def _perceived_face(runtime: OrchestratorRuntime, rb_req: Pose, face_req: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """``target_source=perception``: the button the perceiver reports nearest the request target (world face)."""
    per = runtime.target_perceiver
    if per is None:
        raise AHError(invalid_request("target_source=perception needs OrchestratorRuntime.target_perceiver", stage="request",
                                      detail={"reason": "no_target_perceiver"}))  # fmt: skip
    t0 = time.time()
    g = per.perceive() if hasattr(per, "perceive") else per()
    from agentic_humanoids.common.events import emitter_of

    em = emitter_of(runtime)
    if em is not None:  # UI event (M7): which backend answered the skill's target query
        from agentic_humanoids.orchestrator.events import perception_fields

        dt = time.time() - t0
        _guarded_emit(em, "perception_result", lambda: perception_fields(per, g, "skill_target", dt))
    objs = [o for o in getattr(g, "objects", []) if getattr(o, "class_name", "") == "button"] or list(getattr(g, "objects", []))
    if not objs:
        from agentic_humanoids.common.errors import make_error

        raise AHError(make_error("PERCEPTION_FAILED", "perception returned no button", stage="perception"))
    world = [rb_req.apply(np.asarray(o.centroid, dtype=np.float64)) for o in objs]
    i = int(np.argmin([np.linalg.norm(w - face_req) for w in world]))
    return world[i], {"object_id": getattr(objs[i], "object_id", None), "tier": getattr(per, "tier", None),
                      "perceived_world": [round(float(x), 5) for x in world[i]],
                      "error_vs_request_mm": round(1000.0 * float(np.linalg.norm(world[i] - face_req)), 2)}  # fmt: skip


def effective_config(cfg: OrchestratorConfig, closed: bool) -> tuple[OrchestratorConfig, list[str]]:
    """Per-run copy of ``cfg`` with the condition rules applied, plus notes on every switch that was overridden.

    Open loop ignores the servo and the warp; the warp (152) turns the servo off; C2 (warp without re-grounding)
    plans at the nominal pelvis.

    Example:
        >>> c, n = effective_config(load_orchestrator_config(["servo.enabled=true", "drift_warp.enabled=true"]), True)
        >>> c.servo.enabled, c.regrounding.pose_source, n
        (False, 'nominal', ['servo disabled: drift_warp is enabled (one online correction at a time)'])
        >>> effective_config(load_orchestrator_config(["drift_warp.enabled=true", "servo.enabled=false"]), False)[1]
        ['drift_warp ignored: closed_loop=False (no feedback at all)']
    """
    c = cfg.model_copy(deep=True)
    notes: list[str] = []
    if not closed:
        c.regrounding.pose_source = "nominal"
        if c.drift_warp.enabled:
            notes.append("drift_warp ignored: closed_loop=False (no feedback at all)")
        if c.servo.enabled:
            notes.append("servo ignored: closed_loop=False (no feedback at all)")
        c.drift_warp.enabled = c.servo.enabled = False
        return c, notes
    if c.drift_warp.enabled:
        if c.servo.enabled:
            notes.append("servo disabled: drift_warp is enabled (one online correction at a time)")
            c.servo.enabled = False
        if not c.drift_warp.regrounding:  # C2: the warp replaces re-grounding
            c.regrounding.pose_source = "nominal"
    return c, notes


def _finish(res: ExecutionResult, writer: RunWriter | None, runtime: OrchestratorRuntime, req: SkillRequest,
            cfg: OrchestratorConfig | None = None) -> ExecutionResult:  # fmt: skip
    if writer is not None:
        try:
            writer.write_json("result.json", res)
            writer.close(seeds={"request": req.seed}, config=cfg or runtime.cfg,
                         extra={"api": "API-2", "request": req.model_dump(mode="json"), "condition": res.provenance.extra.get("condition")})
        except Exception:  # noqa: BLE001 - persisting must not break the API
            pass
    return res


def _fell(seg) -> ErrorInfo:
    g = (seg.info or {}).get("guard") or {}
    if g.get("code") == "TRACKING_FAULT":
        return tracking_fault(f"tracking guard {g.get('guard')} tripped during {seg.name}", stage="tracking", detail=g)
    if g.get("code") == "TIMEOUT":
        return timeout_error(f"tracking time budget exceeded during {seg.name}", stage="tracking", detail=g)
    return robot_fell("SONIC terminated (fall / tracking guard) during " + seg.name, stage="tracking", detail=g)


def _run_press(req: SkillRequest, sid: str, runtime: OrchestratorRuntime, cfg: OrchestratorConfig, closed: bool,
               timings: dict, extra: dict, writer: RunWriter | None) -> ExecutionResult:  # fmt: skip
    sim = runtime.sim
    t_exec = 0.0
    opts = req.options or {}
    p_req = sim.pelvis_pose()
    rb_req = robot_base_pose(p_req)
    # ---- targets: TRUE (button placement, ee_err_true) vs PLANNED (what the robot believes: noise / perception) --------
    true_pos = opts.get("eval_target_robot_base")
    req_plan = req
    if opts.get("target_noise"):
        noisy, rec = inject_target_noise(req.target.position, dict(opts["target_noise"]))
        extra["target_noise"] = rec
        req_plan = _with_position(req, noisy)
        true_pos = req.target.position if true_pos is None else true_pos
    face_true, d = resolve_target(_with_position(req, true_pos) if true_pos is not None else req, p_req)
    face, _ = resolve_target(req_plan, p_req)
    yaw = yaw_of_dir(d)
    if req.options.get("place_button", getattr(sim, "button", None) is None):
        sim.place_button(face_true, yaw)
    if str(opts.get("target_source", "request")) == "perception":
        face, extra["perceived_target"] = _perceived_face(runtime, rb_req, face)
    extra["true_target"] = {"face_world": [round(float(x), 5) for x in face_true],
                            "source": "eval_target_robot_base" if opts.get("eval_target_robot_base") is not None else "request",
                            "planned_face_world": [round(float(x), 5) for x in face],
                            "planned_minus_true_mm": round(1000.0 * float(np.linalg.norm(face - face_true)), 2)}  # fmt: skip
    ts = 1.0 / float(req.slow_down_factor)
    ts_walk = ts if cfg.execution.slow_down_walk else 1.0  # walk clips keep the speed the approach gains were measured at
    if ts != 1.0:
        extra["slow_down"] = {"reach": float(req.slow_down_factor), "walk": round(1.0 / ts_walk, 3)}
    rd = None if writer is None else writer.dir
    c2 = cfg.drift_warp.enabled and not cfg.drift_warp.regrounding
    measure = closed and not c2  # re-measure the pelvis between segments (C3*); C1/C1b/C2 plan once from the request pose

    def aborted(seg, metrics: dict | None = None) -> ExecutionResult:
        return _result(req, ExecutionStatus.ABORTED, error=_fell(seg), metrics={"fell": True} | (metrics or {}), run_dir=rd,
                       timings=timings | {"execution_s": t_exec}, extra=extra, skill_id=sid)  # fmt: skip

    # ---- 037 workspace (issue 037 / 139): out-of-workspace targets are reported, never executed ---------------------
    walk_up = EXECUTABLE_SKILLS[sid] and cfg.approach.enabled and runtime.walk_bank is not None
    # pressing hand, once per request (pre-freeze round: left hand for buttons on the robot's left, mirrored clips)
    hand_info = press_hand(cfg, bool(walk_up), face, d, p_req)
    hand = hand_info["side"]
    extra["press_hand"] = hand_info
    if walk_up:  # the stance the approach aims for: button at approach.standoff_xy (y mirrored for the left hand), facing the wall
        sx, sy = side_standoff(cfg, hand)
        des = face[:2] - np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ np.array([sx, sy])
        stance = Pose([float(des[0]), float(des[1]), 0.0], quat_from_yaw(float(yaw)))
    else:
        stance = rb_req
    ws = workspace_verdict(face, d, stance, cfg, arm=hand if cfg.press.allow_left_mirror else "auto")
    extra["workspace"] = ws | {"stance": "standoff" if walk_up else "request", "checked": cfg.reach.workspace_check}
    if cfg.reach.workspace_check and not ws["reachable"]:
        return _result(req, ExecutionStatus.ERROR, skill_id=sid, run_dir=rd, timings=timings | {"execution_s": 0.0}, extra=extra,
                       metrics={"fell": False},
                       error=target_unreachable(f"target outside the 037 reachable set ({ws['reason']}, margin {ws['margin_m']} m) "
                                                f"from the {'standoff' if walk_up else 'request'} stance", stage="request",
                                                detail={"reason": "out_of_workspace", "workspace": ws}))  # fmt: skip

    # ---- approach (140) -------------------------------------------------------------------------------------
    rb_plan, approach_log = rb_req, []
    gain = 1.0  # measured / commanded walk distance (SONIC walks short); first walk assumes 1.0
    if EXECUTABLE_SKILLS[sid] and cfg.approach.enabled and runtime.walk_bank is not None:
        iters = cfg.approach.max_iterations if measure else 1
        prev = None
        for it in range(iters):
            p_now = sim.pelvis_pose() if measure else p_req
            if prev is not None and measure:
                moved = float(np.linalg.norm((robot_base_pose(prev[0]).inverse() @ robot_base_pose(p_now)).pos[:2]))
                gain = moved / max(prev[1], 1e-6)
                approach_log[-1]["moved_m"] = round(moved, 4)
            st = standoff_state(p_now, face, yaw, cfg, side=hand)
            m, info = plan_approach(walk_bank_for(runtime.walk_bank, hand, cfg), st, cfg, gain=gain, iteration=it)
            approach_log.append({"iteration": it, **st.to_dict(), **info})
            if m is None:
                break
            prev = (p_now, float(np.linalg.norm(info.get("commanded_xy", [0.0, 0.0]))))
            if not measure:  # open loop / C2: the reach is planned where the approach *should* end
                dx, dy, dyaw = st.displacement
                rb_plan = rb_req @ Pose([dx, dy, 0.0], quat_from_yaw(float(dyaw)))
                m = reanchor(m, rb_req)
            t1 = time.time()
            seg = sim.execute(m, name=f"approach{it}", align=measure, time_scale=ts_walk)
            t_exec += time.time() - t1
            approach_log[-1]["segment"] = seg.to_dict()
            if writer is not None:
                writer.write_motion(f"motion_approach{it}.npz", m)
            if not seg.terminated:
                t1 = time.time()
                seg = sim.hold(cfg.regrounding.settle_s, name=f"settle{it}")
                t_exec += time.time() - t1
            if seg.terminated:
                if writer is not None:
                    writer.write_json("approach.json", approach_log)
                extra["approach"] = approach_log
                return aborted(seg)
        if approach_log:  # stop pose after the last walk vs the intended standoff (logged in every condition)
            p_end = sim.pelvis_pose()
            if prev is not None:
                approach_log[-1]["moved_m"] = round(float(np.linalg.norm((robot_base_pose(prev[0]).inverse()
                                                                          @ robot_base_pose(p_end)).pos[:2])), 4)  # fmt: skip
            fin = standoff_state(p_end, face, yaw, cfg, side=hand)
            resid = fin.displacement
            approach_log.append({"iteration": "final", **fin.to_dict(), "standoff_residual_m": round(float(np.linalg.norm(resid[:2])), 4),
                                 "standoff_residual_yaw_rad": round(float(resid[2]), 4),
                                 "used_for_control": measure})  # fmt: skip
            extra["approach_final"] = {"in_reach": fin.in_reach, "standoff_residual_m": approach_log[-1]["standoff_residual_m"],
                                       "standoff_residual_yaw_rad": approach_log[-1]["standoff_residual_yaw_rad"]}  # fmt: skip
        if writer is not None and approach_log:
            writer.write_json("approach.json", approach_log)
    extra["approach_iterations"] = sum(1 for a in approach_log if a.get("walk"))
    # ---- generation wait + re-grounded plan (139) ---------------------------------------------------------------
    t1 = time.time()
    hold = sim.hold(cfg.regrounding.generation_hold_s, name="generation_hold")
    t_exec += time.time() - t1
    extra["generation_hold"] = {"hold_s": cfg.regrounding.generation_hold_s, "fell": bool(hold.terminated)}
    if hold.terminated:
        return aborted(hold)
    source, fallbacks, src_err = _select_source(runtime, cfg)
    if src_err is not None:
        return _result(req, ExecutionStatus.ERROR, error=src_err, skill_id=sid, run_dir=rd, timings=timings | {"execution_s": t_exec},
                       extra=extra, metrics={"fell": False})  # fmt: skip
    from agentic_humanoids.orchestrator.sources import with_motion_prompt

    source, fallbacks, prompt_rec = with_motion_prompt(source, fallbacks, opts.get("motion_prompt"))
    if prompt_rec is not None:  # the agent's text for the DreamControl sampler (agent.grounding -> API-1 options.prompt)
        extra["motion_prompt"] = prompt_rec
    ci = opts.get("candidate_index")
    candidate = None if ci is None else (int(ci), int(req.num_candidates))
    rg = ReGrounder(cfg, source, gt_pose=sim.pelvis_pose, perception_pose=runtime.perception_pose)
    t1 = time.time()
    plan: ReachPlan = rg.plan(face, d, rb_plan, seed=req.seed, fallbacks=fallbacks, candidate=candidate, side=hand)
    timings["generation_s"] = time.time() - t1
    # ---- corrective steps (bp_12 case) + whole-body lead-in + late re-grounding (reach lead-in fix) -----------------
    walked = extra["approach_iterations"] > 0
    whole = measure and cfg.execution.reach_leadin == "whole_body" and (walked or cfg.execution.reach_leadin_after == "always")
    walk_ok = bool(walk_up and measure)
    corrective: list[dict[str, Any]] = []
    extra["reach_leadin"] = ("arms (open loop: no measurement)" if not measure else "whole_body" if whole else
                             "arms (no walk before the reach)" if cfg.execution.reach_leadin == "whole_body" else "arms")  # fmt: skip
    leadin_done, pre_motion = False, None
    passes: list[dict[str, Any]] = []  # one entry per pre-pose (a corrective step re-runs it; the last one stays in extra)
    while True:
        if not plan.ok:
            dec = corrective_step_decision(plan, len(corrective), cfg, walk_allowed=walk_ok)
            extra["corrective_decision"] = dec
            if not dec["step"]:
                break
            t1 = time.time()
            entry, seg = _corrective_step(sim, runtime, cfg, face, yaw, gain, len(corrective), ts_walk, writer, side=hand)
            t_exec += time.time() - t1
            corrective.append(entry | {"decision": dec})
            extra["corrective_steps"] = corrective
            if seg is not None and seg.terminated:
                return aborted(seg)
            if not entry.get("walk"):
                break
            if measure and cfg.execution.reach_leadin == "whole_body" and not whole:  # the corrective walk ends pitched too
                whole, extra["reach_leadin"] = True, "whole_body"
            t1 = time.time()
            plan = rg.plan(face, d, rb_plan, seed=req.seed, fallbacks=fallbacks, candidate=candidate, side=hand)
            timings["generation_s"] = timings.get("generation_s", 0.0) + time.time() - t1
            leadin_done = False
            continue
        if measure and not whole and cfg.execution.reach_leadin == "whole_body":  # hand-over from any pose SONIC holds
            origin = _lead_origin(sim, cfg)
            if origin is not None and "q" in origin and "root_quat" in origin:
                gap0 = handover_gap(plan.motion, origin["q"], cfg.execution.reach_arm_blend_s, cfg.execution.lead_in_s,
                                    cfg.execution.reach_leadin_gap_speed_rad_s)  # fmt: skip
                extra["reach_leadin_gap"] = gap0
                if gap0["needed"]:
                    whole, extra["reach_leadin"] = True, "whole_body (pose far from the clip's first frame)"
        if whole and not leadin_done:
            t1 = time.time()
            seg, extra["reach_body_leadin"], pre_motion = _reach_body_prepose(sim, plan.motion, cfg, ts, d)
            t_exec += time.time() - t1
            leadin_done = True
            passes.append({"after_corrective_steps": len(corrective), "reach_body_leadin": extra["reach_body_leadin"]})
            if seg is not None and seg.terminated:
                return aborted(seg)
            if seg is not None and cfg.regrounding.late_reground:
                t1 = time.time()
                new = rg.replan(plan, face, d, rb_plan, seed=req.seed, fallbacks=fallbacks, candidate=candidate)
                dt = time.time() - t1
                timings["generation_s"] = timings.get("generation_s", 0.0) + dt  # planner wall time (sim paused)
                extra["late_reground"] = _late_reground_log(plan, new, d) | {"plan_s": round(dt, 3)}
                passes[-1]["late_reground"] = extra["late_reground"]
                if writer is not None:
                    writer.write_json("plan_initial.json", plan.report())
                plan = new
                continue
        break
    extra["corrective_steps"] = corrective
    if len(passes) > 1:
        extra["reach_leadin_passes"] = passes
    if whole and "late_reground" not in extra:
        extra["late_reground"] = {"enabled": bool(cfg.regrounding.late_reground), "replanned": False}
    extra["escalation"] = plan.escalation
    cand_met: dict[str, Any] = {}
    if plan.candidate is not None:
        extra["candidate"] = plan.candidate
        cand_met = {k: plan.candidate.get(k) for k in ("candidate_index", "num_candidates", "cand_feasible", "score_s1", "score_s2")}
    last = getattr(runtime.perception_pose, "last", None) if cfg.regrounding.pose_source == "perception" else None
    if last is not None:  # C3p: which landmark / how many points the perceived pelvis came from
        extra["perception_pose"] = last.to_dict() if hasattr(last, "to_dict") else str(last)
        if getattr(runtime.perception_pose, "last_tries", None) is not None:  # frames grabbed for the last estimate
            extra["perception_pose_tries"] = int(runtime.perception_pose.last_tries)
    if hasattr(runtime.press_source, "served_by"):
        extra["source_served_by"] = runtime.press_source.served_by
        extra["source_errors"] = getattr(runtime.press_source, "errors", [])
    if writer is not None:
        writer.write_json("plan.json", plan.report())
    extra["motion_source"] = plan.source
    extra["gate_rejections"] = sum(1 for t in plan.tried if t.get("error") == "TARGET_UNREACHABLE")
    if not plan.ok:
        return _result(req, ExecutionStatus.ERROR, error=plan.error, metrics={"predicted_error_mm": _mm(plan.predicted_error_m),
                       "fell": False, "corrective_steps": len(corrective)} | cand_met, run_dir=rd,
                       timings=timings | {"execution_s": t_exec}, extra=extra | {"plan": plan.report()}, skill_id=sid)  # fmt: skip
    motion = plan.motion
    if not measure:
        motion = reanchor(motion, rb_plan)
    lead_s = cfg.execution.lead_in_s
    gap = _frame0_gap(pre_motion, motion) if whole else None
    if gap is not None and gap["continuous"]:  # the pre-pose ended on this clip's frame 0: continue the reference as is
        lead_s, extra["reach_arm_lead_in"] = 0.0, {"applied": False, "mode": "reference_continuous", **gap}
    elif whole:
        motion, extra["reach_arm_lead_in"] = _reach_body_lead_in(sim, motion, cfg)
        if gap is not None:
            extra["reach_arm_lead_in"] |= gap
    else:
        motion, extra["reach_arm_lead_in"] = _reach_arm_lead_in(sim, motion, cfg)
    warper = None
    n_lead = int(round(lead_s / sim.step_s))  # tracker lead-in (measured state)
    if _tracked_reference(sim, cfg) is not None:  # the runtime prepends whole clip frames instead (motion_ops.handoff_reference)
        n_lead = reference_lead_steps(lead_s, motion.fps, ts, step_hz=1.0 / sim.step_s)
    if cfg.servo.enabled and motion.provenance.get("press_stroke"):  # S2: also absorbs drift at the pre-press point
        stepped = walked or any(e.get("walk") for e in corrective)
        guard = bool(measure and cfg.servo.clearance_guard and cfg.press.clearance_m > 0
                     and (stepped or cfg.servo.clearance_guard_after == "always"))  # executed clearance (reach lead-in fix)
        warper = ArmServo(cfg, motion, plan.tip_local, plan.side, plan.target_world, n_lead=n_lead, time_scale=ts,
                          face_world=np.asarray(face, dtype=np.float64), press_dir_world=np.asarray(d, dtype=np.float64), guard=guard)
    elif cfg.drift_warp.enabled:  # 152 (C2 / C3+152)
        warper = DriftWarper(cfg, motion, plan.pelvis_pose, plan.tip_local, plan.side, plan.target_world,
                             plan.predicted_contact_world, n_lead=n_lead, time_scale=ts)  # fmt: skip
    elif cfg.servo.enabled:
        extra["notes"] = extra.get("notes", []) + ["servo enabled but the clip has no press stroke (ik_postpass off): not run"]
    extra["online_correction"] = type(warper).__name__ if warper is not None else "none"
    t1 = time.time()
    seg = sim.execute(motion, name="reach", align=measure, time_scale=ts, on_step=warper, lead_in_s=lead_s)
    t_exec += time.time() - t1
    timings["execution_s"] = t_exec
    det = sim.detector_result()
    arr = sim.recorder.arrays()
    if isinstance(warper, ArmServo) and warper.guard and seg.contact_step is not None and motion.contact_frame is not None:
        # guard retreats add hot-swaps (each delays the clip by drift_warp.lead_in_s): 'at contact' uses the actual step
        extra["contact_step_planned"] = seg.contact_step
        seg.contact_step = seg.start_step + warper.frame_step(int(motion.contact_frame))
    elif (isinstance(warper, ArmServo) and warper.stroke_summary()["swaps"] and warper.contact_k is not None
          and seg.contact_step is not None):  # stroke-follow swaps delay the contact frame too (fix 3)
        extra["contact_step_planned"] = seg.contact_step
        seg.contact_step = seg.start_step + int(warper.contact_k)
    dwell_steps = int(round(cfg.press.dwell_s / sim.step_s / ts))
    k = _press_step(arr, seg, plan, dwell_steps, sim.step_s, cfg.regrounding.contact_window_s)
    met = press_metrics(arr, contact_step=k, target_world=plan.target_world, face_world=face, press_dir=d,
                        plan_pelvis=plan.pelvis_pose, target_pelvis=plan.target_pelvis, side=plan.side, start_step=seg.start_step,
                        plan_frame=cfg.regrounding.plan_frame)  # fmt: skip
    met |= {"success": bool(det.get("success")), "max_travel_mm": _mm(det.get("max_depression_m")), "fell": bool(seg.terminated),
            "predicted_error_mm": _mm(plan.predicted_error_m), "pre_ik_error_mm": _mm(plan.pre_ik_error_m),
            "duration_s": float(len(arr.get("step", [])) * sim.step_s), "approach_iterations": extra["approach_iterations"],
            "warp_swaps": seg.swaps, "tracking_err_mm": _tracking_err_mm(sim, arr, k, plan), "corrective_steps": len(corrective)}  # fmt: skip
    met |= _mpjpe(sim) | cand_met | _true_target_err(arr, k, plan.side, face_true, d, cfg.press.penetration_m)
    if isinstance(warper, ArmServo):
        extra["clearance_guard"] = warper.guard_summary()
        if warper.guard:
            extra["clearance_guard_log"] = warper.guard_log
        extra["stroke_follow"] = warper.stroke_summary()
        if warper.stroke_log:
            extra["stroke_follow_log"] = warper.stroke_log
    extra |= {"detector": {k_: v for k_, v in det.items()}, "segment": seg.to_dict(), "online_correction_log": getattr(warper, "log", []),
              "error_split_mm": {"generation": met.get("predicted_error_mm"), "tracking": met.get("tracking_err_mm"),
                                 "drift": met.get("drift_mm"), "world": met.get("ee_err_world_mm_at_contact")}}  # fmt: skip
    tel_path = mot_path = None
    if writer is not None:
        mot_path = str(writer.write_motion("motion_reach.npz", motion))
        try:
            tel_path = sim.save_telemetry(str(writer.dir / "telemetry.npz"))
            if tel_path is not None:
                writer.register(Path(tel_path).name)
        except Exception:  # noqa: BLE001
            tel_path = None
    if seg.terminated:
        return _result(req, ExecutionStatus.ABORTED, error=_fell(seg), metrics=met, run_dir=rd, timings=timings, extra=extra,
                       skill_id=sid, motion_path=mot_path, telemetry_path=tel_path)  # fmt: skip
    st = ExecutionStatus.SUCCEEDED if met["success"] else ExecutionStatus.TASK_FAILED
    return _result(req, st, metrics=met, run_dir=rd, timings=timings, extra=extra, skill_id=sid, motion_path=mot_path, telemetry_path=tel_path)


def _tracked_reference(sim: Any, cfg: OrchestratorConfig) -> dict[str, Any] | None:
    """The reference frame SONIC tracked at the last control step (``sim.reference_frame()``) when the lead-ins start
    there (``execution.lead_in_from: reference``); None in ``measured`` mode, for a runtime without reference frames and
    before the first step after a reset (the runtimes then use their measured-state lead-in as well).

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
        >>> sim = KinematicRuntime(); cfg = load_orchestrator_config(["execution.lead_in_from=reference"])
        >>> _tracked_reference(sim, cfg) is None                    # no step since the reset
        True
        >>> _ = sim.hold(0.1); _tracked_reference(sim, cfg)["q"].shape, _tracked_reference(sim, load_orchestrator_config())
        ((29,), None)
    """
    if cfg.execution.lead_in_from != "reference" or not hasattr(sim, "reference_frame"):
        return None
    return sim.reference_frame()


def _lead_origin(sim: Any, cfg: OrchestratorConfig) -> dict[str, Any] | None:
    """State the reach lead-ins start from: the last *measured* recorder row (``execution.lead_in_from: measured``, M4
    behaviour) or, with ``reference``, the reference frame SONIC tracked at the last control step
    (:func:`_tracked_reference`): its joints, pelvis height (without ``execution.ground_fix_m``, which the tracker adds
    again, :func:`~.motion_ops.reference_root_pos`) and pelvis roll/pitch, with xy and yaw kept measured (the lead-in
    segments that start here are re-grounded), marked ``lead_from: reference``. Falls back to the measured row when the
    runtime has no reference frame (yet).

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
        >>> bias = np.zeros(29); bias[9] = 0.18                    # SONIC stands with the right knee 0.18 rad off the hold pose
        >>> sim = KinematicRuntime(q_bias=bias); _ = sim.execute(CanonicalMotion.standing(5), name="stand", lead_in_s=0.0)
        >>> [round(float(_lead_origin(sim, load_orchestrator_config([f"execution.lead_in_from={s}"]))["q"][9]), 2)
        ...  for s in ("measured", "reference")]
        [0.18, 0.0]
    """
    last = sim.recorder.last() if getattr(sim, "recorder", None) is not None else None
    ref = _tracked_reference(sim, cfg)
    if last is None or ref is None:
        return last
    from agentic_humanoids.frames import quat_mul

    out = dict(last) | {"q": np.asarray(ref["q"], dtype=np.float64), "lead_from": "reference"}
    if last.get("root_pos") is not None:
        z = float(reference_root_pos(ref, cfg.execution.ground_fix_m)[2])
        out["root_pos"] = np.array([*np.asarray(last["root_pos"], dtype=np.float64)[:2], z])
    if last.get("root_quat") is not None:  # measured yaw x the reference's roll/pitch (its yaw removed)
        rq, fq = np.asarray(last["root_quat"], dtype=np.float64), np.asarray(ref["root_quat"], dtype=np.float64)
        out["root_quat"] = quat_mul(quat_from_yaw(float(quat_yaw(rq)) - float(quat_yaw(fq))), fq)
    return out


def _reach_arm_lead_in(sim: Any, motion: CanonicalMotion, cfg: OrchestratorConfig) -> tuple[CanonicalMotion, dict[str, Any]]:
    """Start the reach's arms at the last *measured* arm joints (:func:`~.motion_ops.blend_arms_from` over
    ``execution.reach_arm_blend_s``; 0 = off, the pre-fix behaviour where only the tracker's 0.5 s lead-in closed the gap).
    ``execution.lead_in_from: reference`` starts them at the last tracked reference's arms instead (:func:`_lead_origin`),
    ``execution.reach_arm_blend_fit: pad`` keeps the full blend when the clip's pre-reach hold is shorter.

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime, synthetic_press_clip
        >>> bias = np.zeros(29); bias[22] = 0.3                     # measured right shoulder pitch 0.3 rad off the reference
        >>> sim = KinematicRuntime(q_bias=bias); _ = sim.execute(CanonicalMotion.standing(5), name="stand", lead_in_s=0.0)
        >>> m, info = _reach_arm_lead_in(sim, synthetic_press_clip(), load_orchestrator_config())
        >>> info["applied"], info["frames"], round(float(m.q[0, 22] - synthetic_press_clip().q[0, 22]), 2)
        (True, 10, 0.3)
        >>> m, info = _reach_arm_lead_in(sim, synthetic_press_clip(), load_orchestrator_config(["execution.reach_arm_blend_fit=pad"]))
        >>> info["frames"], info["pad_frames"], m.contact_frame - synthetic_press_clip().contact_frame       # 10 hold frames + 10
        (20, 10, 10)
    """
    bs = cfg.execution.reach_arm_blend_s
    last = _lead_origin(sim, cfg)
    if bs <= 0 or last is None or "q" not in last:
        return motion, {"applied": False, "blend_s": bs}
    q_now = np.asarray(last["q"], dtype=np.float64)[ARM_IDX]
    out = blend_arms_from(motion, q_now, bs, fit=cfg.execution.reach_arm_blend_fit)
    info = out.provenance.get("arm_lead_in") if out is not motion else None
    src = {"from": "reference"} if last.get("lead_from") == "reference" else {}
    return out, {"applied": info is not None, "blend_s": bs, **(info or {}), **src}


def _reach_body_lead_in(sim: Any, motion: CanonicalMotion, cfg: OrchestratorConfig) -> tuple[CanonicalMotion, dict[str, Any]]:
    """Whole-body counterpart of :func:`_reach_arm_lead_in` (``execution.reach_leadin=whole_body``): the reach starts at
    the last *measured* state, all 29 joints + pelvis height and tilt (:func:`~.motion_ops.blend_body_from` over
    ``execution.reach_arm_blend_s``, inside the clip's pre-reach hold); at the last tracked reference with
    ``execution.lead_in_from: reference`` (:func:`_lead_origin`).

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime, synthetic_press_clip
        >>> bias = np.zeros(29); bias[3] = 0.1; bias[22] = 0.3                  # measured knee and shoulder off the reference
        >>> sim = KinematicRuntime(q_bias=bias); _ = sim.execute(CanonicalMotion.standing(5), name="stand", lead_in_s=0.0)
        >>> m, info = _reach_body_lead_in(sim, synthetic_press_clip(), load_orchestrator_config())
        >>> info["applied"], info["mode"], [round(float(m.q[0, j] - synthetic_press_clip().q[0, j]), 2) for j in (3, 22)]
        (True, 'whole_body', [0.1, 0.3])
    """
    bs = cfg.execution.reach_arm_blend_s
    last = _lead_origin(sim, cfg)  # measured state, or the last tracked reference (execution.lead_in_from)
    if bs <= 0 or last is None or "q" not in last:
        return motion, {"applied": False, "blend_s": bs, "mode": "whole_body"}
    rq, rp = last.get("root_quat"), last.get("root_pos")
    out = blend_body_from(motion, np.asarray(last["q"], dtype=np.float64), None if rq is None else np.asarray(rq, dtype=np.float64),
                          None if rp is None else float(np.asarray(rp)[2]), bs)  # fmt: skip
    info = out.provenance.get("body_lead_in") if out is not motion else None
    src = {"from": "reference"} if last.get("lead_from") == "reference" else {}
    return out, {"applied": info is not None, "blend_s": bs, "mode": "whole_body", **(info or {}), **src}


def _frame0_gap(pre: CanonicalMotion | None, motion: CanonicalMotion, tol_rad: float = 1e-3, tol_m: float = 1e-3,
                tol_deg: float = 0.05) -> dict[str, Any] | None:  # fmt: skip
    """How far the reach clip's frame 0 is from the pre-pose segment's last frame (joints, pelvis height, tilt);
    ``continuous`` when within tolerance: the reach then runs with no tracker lead-in and no extra blend, so the
    reference SONIC follows is continuous across the hand-over (re-starting it from the *measured* state re-commanded
    SONIC's standing tracking error, ~1 deg pitch, and swung the pelvis ~15 mm: first fix run).

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import synthetic_press_clip
        >>> m = synthetic_press_clip(); pre = body_leadin_motion(m, m.q[0], m.root_pos[0], m.root_quat[0])
        >>> _frame0_gap(pre, m)["continuous"], _frame0_gap(None, m)
        (True, None)
    """
    if pre is None:
        return None
    from agentic_humanoids.orchestrator.motion_ops import pelvis_pitch_deg

    dq = float(np.abs(np.asarray(pre.q[-1], dtype=np.float64) - np.asarray(motion.q[0], dtype=np.float64)).max())
    dz = abs(float(pre.root_pos[-1, 2]) - float(motion.root_pos[0, 2]))
    dt = abs(pelvis_pitch_deg(pre.root_quat[-1]) - pelvis_pitch_deg(motion.root_quat[0]))
    return {"continuous": bool(dq <= tol_rad and dz <= tol_m and dt <= tol_deg), "frame0_gap_rad": round(dq, 5),
            "frame0_gap_z_m": round(dz, 5), "frame0_gap_pitch_deg": round(dt, 4)}  # fmt: skip


def _reach_body_prepose(sim: Any, motion: CanonicalMotion, cfg: OrchestratorConfig, time_scale: float,
                        press_dir) -> tuple[Any, dict[str, Any], CanonicalMotion | None]:  # fmt: skip
    """Pre-pose segment of the whole-body reach lead-in: measured state -> ``motion`` frame 0 (every joint, pelvis
    height + tilt) over ``execution.reach_body_blend_s``, then ``execution.reach_leadin_settle_s`` holding it
    (:func:`~.motion_ops.body_leadin_motion`), executed as segment ``reach_leadin`` (no tracker lead-in: frame 0 *is*
    the measured state; with ``execution.lead_in_from: reference`` the last tracked reference, :func:`_lead_origin`).
    Returns ``(segment or None, log, pre-pose motion or None)``; the log has the pelvis displacement
    along the press direction and the pelvis speed at the end (the late re-plan is made after it).

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime, synthetic_press_clip
        >>> sim = KinematicRuntime(); _ = sim.hold(0.2)
        >>> seg, log, pre = _reach_body_prepose(sim, synthetic_press_clip(), load_orchestrator_config(), 1.0, [1, 0, 0])
        >>> seg.name, seg.n_lead_in, log["applied"], log["prepose"]["settle_s"], pre.num_frames
        ('reach_leadin', 0, True, 1.0, 41)
    """
    last = _lead_origin(sim, cfg)  # measured state, or the last tracked reference (execution.lead_in_from)
    if last is None or "q" not in last or "root_quat" not in last:
        return None, {"applied": False, "reason": "no measured state"}, None
    ec = cfg.execution
    p0 = sim.pelvis_pose()
    pre = body_leadin_motion(motion, np.asarray(last["q"], dtype=np.float64), np.asarray(last["root_pos"], dtype=np.float64),
                             np.asarray(last["root_quat"], dtype=np.float64), ec.reach_body_blend_s, ec.reach_leadin_settle_s)  # fmt: skip
    seg = sim.execute(pre, name="reach_leadin", align=True, time_scale=time_scale, lead_in_s=0.0, extra_hold_s=0.0)
    p1 = sim.pelvis_pose()
    dv = np.asarray(press_dir, dtype=np.float64)
    arr = sim.recorder.arrays() if getattr(sim, "recorder", None) is not None else {}
    speed = None
    if arr and "root_pos" in arr and len(arr["root_pos"]) > 10:
        rp = np.asarray(arr["root_pos"], dtype=np.float64)
        speed = round(1000.0 * float(np.linalg.norm(rp[-1, :2] - rp[-11, :2])) / (10 * sim.step_s), 1)
    return seg, {"applied": True, "segment": seg.to_dict(), "prepose": pre.provenance.get("body_leadin", {}),
                 "pelvis_press_mm": round(1000.0 * float((p1.pos - p0.pos) @ dv), 1) + 0.0,
                 "pelvis_shift_mm": round(1000.0 * float(np.linalg.norm((p1.pos - p0.pos)[:2])), 1),
                 "pelvis_speed_end_mm_s": speed}, pre  # fmt: skip


def _late_reground_log(old: ReachPlan, new: ReachPlan, press_dir) -> dict[str, Any]:
    """What the late re-plan changed: pelvis shift since the first plan (total / along the press direction / height,
    yaw) and both predicted errors.

    Example:
        >>> from agentic_humanoids.orchestrator.regrounding import ReachPlan
        >>> a = ReachPlan(None, "right", Pose([0, 0, 0.77]), np.zeros(3), np.zeros(3), np.array([1.0, 0, 0]))
        >>> b = ReachPlan(None, "right", Pose([0.03, 0, 0.775]), np.zeros(3), np.zeros(3), np.array([1.0, 0, 0]))
        >>> g = _late_reground_log(a, b, [1, 0, 0]); g["pelvis_shift_press_mm"], g["pelvis_dz_mm"], g["replanned"]
        (30.0, 5.0, True)
    """
    dv = np.asarray(press_dir, dtype=np.float64)
    dp = np.asarray(new.pelvis_pose.pos, dtype=np.float64) - np.asarray(old.pelvis_pose.pos, dtype=np.float64)
    dyaw = float(quat_yaw(new.pelvis_pose.quat) - quat_yaw(old.pelvis_pose.quat))
    refit = getattr(new, "refit", None) or {}
    return {"enabled": True, "replanned": True, "refit_ok": bool(refit.get("ok", False)),
            "pelvis_shift_mm": round(1000.0 * float(np.linalg.norm(dp[:2])), 1), "pelvis_shift_press_mm": round(1000.0 * float(dp @ dv), 1) + 0.0,
            "pelvis_dz_mm": round(1000.0 * float(dp[2]), 1) + 0.0, "dyaw_rad": round((dyaw + np.pi) % (2 * np.pi) - np.pi, 4) + 0.0,
            "initial_source": old.source, "source": new.source, "initial_predicted_error_mm": _mm(old.predicted_error_m),
            "predicted_error_mm": _mm(new.predicted_error_m), "ok": bool(new.ok)}  # fmt: skip


def _corrective_step(sim: Any, runtime: OrchestratorRuntime, cfg: OrchestratorConfig, face: np.ndarray, yaw: float, gain: float,
                     k: int, time_scale: float, writer: RunWriter | None, *, side: str = "right") -> tuple[dict[str, Any], Any]:  # fmt: skip
    """One short corrective step toward the standoff (:func:`~.approach.plan_approach` with ``force=True``,
    ``min_frac`` / ``max_walk_m`` from ``approach.corrective``), then ``corrective.settle_s`` standing. Returns
    ``(log entry, last segment or None)``; ``entry["walk"]`` is False when no step was possible (residual below
    ``min_step_m``, no matching clip).

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import StraightWalkBank, make_fake_runtime
        >>> rt = make_fake_runtime(); rt.walk_bank = StraightWalkBank()
        >>> e, seg = _corrective_step(rt.sim, rt, rt.cfg, np.array([0.58, -0.2, 1.0]), 0.0, 1.0, 0, 1.0, None)
        >>> e["walk"], e["commanded_xy"], round(e["moved_m"], 2), seg.name
        (True, [0.13, 0.0], 0.13, 'corrective_settle0')
    """
    cc = cfg.approach.corrective
    p0 = sim.pelvis_pose()
    st = standoff_state(p0, face, yaw, cfg, side=side)
    dist = float(np.linalg.norm(st.displacement[:2]))
    entry: dict[str, Any] = {"attempt": k, **st.to_dict()}
    if dist < cc.min_step_m:
        return entry | {"walk": False, "reason": "residual_below_min_step", "distance_m": round(dist, 4)}, None
    m, info = plan_approach(walk_bank_for(runtime.walk_bank, side, cfg), st, cfg, gain=gain, iteration=k + 100, force=True,
                            min_frac=cc.min_frac, max_walk_m=cc.max_step_m, stop_by=cc.stop_by)  # fmt: skip
    entry |= info
    if m is None:
        return entry | {"walk": False}, None
    feet0 = _measured_feet(sim)
    seg = sim.execute(m, name=f"corrective{k}", align=True, time_scale=time_scale)
    entry["segment"] = seg.to_dict()
    if writer is not None:
        writer.write_motion(f"motion_corrective{k}.npz", m)
    if seg.terminated:
        return entry, seg
    seg = sim.hold(cc.settle_s, name=f"corrective_settle{k}")
    p1 = sim.pelvis_pose()
    fin = standoff_state(p1, face, yaw, cfg, side=side)
    entry |= {"moved_m": round(float(np.linalg.norm((robot_base_pose(p0).inverse() @ robot_base_pose(p1)).pos[:2])), 4),
              "after": fin.to_dict()}  # fmt: skip
    feet1 = _measured_feet(sim)
    if feet0 is not None and feet1 is not None:  # measured foot displacement (FK of the measured state), start frame
        df = robot_base_pose(p0).inverse().rotate(feet1 - feet0)
        entry["feet_moved_xy"] = [round(float(x), 4) + 0.0 for x in df[:2]]
        entry["feet_moved_m"] = round(float(np.linalg.norm(df[:2])), 4)
    return entry, seg


def _measured_feet(sim: Any) -> np.ndarray | None:
    """Ankle midpoint (world) of the robot state now (``sim.robot_state()``, else the last recorded state; None without
    either)."""
    last = None
    try:
        last = sim.robot_state() if hasattr(sim, "robot_state") else None
    except Exception:  # noqa: BLE001 - diagnostics only
        last = None
    if not last and getattr(sim, "recorder", None) is not None:
        last = sim.recorder.last()
    if not last or "q" not in last or "root_pos" not in last or "root_quat" not in last:
        return None
    from agentic_humanoids.orchestrator.approach import feet_midpoint

    return feet_midpoint(last["q"], last["root_pos"], last["root_quat"])


def _select_source(runtime: OrchestratorRuntime, cfg: OrchestratorConfig) -> tuple[Any, dict[str, Any] | None, ErrorInfo | None]:
    """Primary clip source + escalation sources for ``regrounding.motion_source`` (auto / bank / api1 / ik); with
    ``press.allow_left_mirror`` every source is wrapped in :class:`~.left_hand.MirroredSource` (left-hand clips =
    the right-handed source's clips for the mirrored target, mirrored back).

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import make_fake_runtime
        >>> rt = make_fake_runtime()
        >>> src, fb, err = _select_source(rt, rt.cfg); type(src).__name__, src.name, err is None
        ('MirroredSource', 'list', True)
        >>> type(_select_source(rt, load_orchestrator_config(["press.allow_left_mirror=false"]))[0]).__name__
        'ListSource'
    """
    src, fb, err = _select_source_raw(runtime, cfg)
    if err is not None or not cfg.press.allow_left_mirror:
        return src, fb, err
    from agentic_humanoids.orchestrator.left_hand import MirroredSource

    wrap = lambda s: None if s is None else (s if isinstance(s, MirroredSource) else MirroredSource(s))  # noqa: E731
    return wrap(src), (None if fb is None else {k: wrap(v) for k, v in fb.items()}), None


def _select_source_raw(runtime: OrchestratorRuntime, cfg: OrchestratorConfig) -> tuple[Any, dict[str, Any] | None, ErrorInfo | None]:
    """Primary clip source + escalation sources for ``regrounding.motion_source`` (auto / bank / api1 / ik)."""
    ms = cfg.regrounding.motion_source
    if ms == "ik":
        if runtime.ik_source is None:
            from agentic_humanoids.orchestrator.ik_reach import IkReachSource

            runtime.ik_source = IkReachSource(cfg)
        runtime.ik_source.cfg = cfg  # per-run config (press standoff, ik_reach timings)
        return runtime.ik_source, None, None
    if ms == "api1":
        if runtime.api1_source is None:
            return None, None, invalid_request("motion_source=api1 but no API-1 source is configured (api1.enabled)", stage="request",
                                               detail={"reason": "no_api1_source"})  # fmt: skip
        return runtime.api1_source, None, None
    return runtime.press_source, ({"api1": runtime.api1_source} if ms == "auto" else None), None


def _true_target_err(arr: dict, k: int | None, side: str, face_true: np.ndarray, d: np.ndarray, pen: float) -> dict[str, float | None]:
    """Hand tip at the contact step vs the TRUE commanded contact point (true face + penetration): total / depth / lateral."""
    if k is None or not arr or "hand_tip" not in arr or not len(arr["hand_tip"]):
        return {"ee_err_true_mm_at_contact": None}
    tip = np.asarray(arr["hand_tip"][int(min(k, len(arr["hand_tip"]) - 1)), 1 if side == "right" else 0], dtype=np.float64)
    e = tip - (np.asarray(face_true, dtype=np.float64) + pen * d)
    dep = float(e @ d)
    return {"ee_err_true_mm_at_contact": round(1000.0 * float(np.linalg.norm(e)), 2), "depth_err_true_mm": round(1000.0 * dep, 2) + 0.0,
            "lateral_err_true_mm": round(1000.0 * float(np.linalg.norm(e - dep * d)), 2)}  # fmt: skip


def _tracking_err_mm(sim: Any, arr: dict, k: int | None, plan: ReachPlan) -> float | None:
    """SONIC arm tracking error at step ``k``: hand tip from the measured joints vs from the reference joints
    (pelvis frame, forward kinematics; no root, no drift). None when the reference joints are unavailable."""
    if k is None or not arr or "q" not in arr or plan.tip_local is None:
        return None
    q_ref = arr.get("q_ref")
    if q_ref is None:
        try:
            rq = np.asarray(sim.tracker_telemetry()["ref_q"], dtype=np.float64)
            off = len(rq) - len(arr["q"])
            if off < 0:
                return None
            q_ref = rq[off:]
        except Exception:  # noqa: BLE001 - runtimes without tracker telemetry
            return None
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    ch = ArmChain(plan.side, tuple(np.asarray(plan.tip_local, dtype=float).tolist()))
    a = ch.tip_pos(np.asarray(arr["q"][k : k + 1], dtype=np.float64))[0]
    b = ch.tip_pos(np.asarray(q_ref[k : k + 1], dtype=np.float64))[0]
    return round(1000.0 * float(np.linalg.norm(a - b)), 2)


def _rel(p) -> str | None:
    """Repo-relative path string when under the repo root (results stay host-independent), else ``str(p)``.

    Lexical comparison first, so a path inside a code snapshot (``AH_ROOT`` = the snapshot, whose ``runs/`` is a symlink
    to the shared outputs) stays ``runs/...``; then the resolved paths. A lexical match that climbs out with ``..`` does
    not count.

    Example:
        >>> from agentic_humanoids.orchestrator.config import repo_root
        >>> _rel(repo_root() / "runs" / "x" / "telemetry.npz"), _rel("/elsewhere/t.npz"), _rel(None)
        ('runs/x/telemetry.npz', '/elsewhere/t.npz', None)
    """
    if p is None:
        return None
    from agentic_humanoids.orchestrator.config import repo_root

    q, root = Path(p), repo_root()
    for a, b in ((q, root), (q.resolve(), root.resolve())):
        try:
            r = a.relative_to(b)
        except ValueError:
            continue
        if ".." not in r.parts:
            return str(r)
    return str(q)


def _mm(x) -> float | None:
    return None if x is None or not np.isfinite(x) else round(1000.0 * float(x), 2)


def _press_step(arr: dict, seg, plan: ReachPlan, dwell_steps: int, step_s: float, window_s: float = 0.3) -> int | None:
    """Step used as 'at contact': closest tip-to-target within [planned contact, +dwell +window_s] (SONIC lags ~0.15 s)."""
    if seg.contact_step is None or not arr or "hand_tip" not in arr:
        return seg.contact_step
    hi = 1 if plan.side == "right" else 0
    lo = max(seg.contact_step - 5, seg.start_step)
    up = min(seg.contact_step + dwell_steps + int(round(window_s / step_s)), len(arr["hand_tip"]) - 1)
    if up <= lo:
        return seg.contact_step
    dist = np.linalg.norm(np.asarray(arr["hand_tip"][lo : up + 1, hi]) - plan.target_world, axis=1)
    return int(lo + int(np.argmin(dist)))


def _mpjpe(sim: Any) -> dict[str, float | None]:
    try:
        from agentic_humanoids.tracking.telemetry import mpjpe_g, mpjpe_l

        tel = sim.tracker_telemetry()
        return {"mpjpe_l_mm": round(float(mpjpe_l(tel)), 2), "mpjpe_g_mm": round(float(mpjpe_g(tel)), 2)}
    except Exception:  # noqa: BLE001 - fakes have no tracker telemetry
        return {"mpjpe_l_mm": None, "mpjpe_g_mm": None}


_ = nominal_pelvis
