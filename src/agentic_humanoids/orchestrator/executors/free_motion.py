"""``free_motion`` through API-2 (M3): a whole-body motion generated from a short text, tracked by SONIC open loop.

Request: ``SkillRequest(skill_id="free_motion", options={"text": "a person waves with the right hand"})`` (no target,
no object; the agent's loop tool ``free_motion(text)`` sends exactly this). Steps:

1. check the text (non-empty, at most the ``maxLength`` of ``configs/skill_semantics.yaml`` ``free_motion.arguments.text``,
   the one limit the agent's tool schema and this skill share);
2. API-1 (DC-SONIC: DreamControl generates): ``MotionRequest(skill_id="free_motion", text=..., seed=req.seed,
   num_candidates=K, options={"mode", "pelvis_pose_world": <measured pelvis>})`` through the configured client
   (``configs/orchestrator_free_motion.yaml`` ``api1``: the HTTP service by default, or an injected client in
   ``runtime.extra["free_motion_api1"]``). A generation failure is ``ERROR`` with API-1's error;
3. SONIC tracks the selected ``CanonicalMotion`` from the current pose (``align=True``: re-anchored to the measured
   pelvis, a ``lead_in_s`` blend, ``extra_hold_s`` of the last frame), without a reset, so state (a held object) carries
   over;
4. ``fall_guard``: success = the reference finished and SONIC never terminated; a fall is ``ABORTED`` + ``ROBOT_FELL``.

Metrics: ``success``, ``fell``, ``duration_s`` (reference length), ``steps``, ``mpjpe_l_mm`` (root-relative MPJPE of
this segment, SONIC's ``eval/all/mpjpe_l`` definition, lead-in excluded) and ``mpjpe_g_mm`` (None on runtimes without
tracker telemetry). ``provenance.extra`` carries the text, the API-1 request id / selected candidate / provenance and
``prompt_fidelity: "not measured"``. Never raises.

Example (kinematic fake runtime + API-1 in-process with the CPU ``FakeGenerator``, no GPU):
    >>> import tempfile
    >>> from agentic_humanoids.orchestrator.fakes import make_fake_runtime
    >>> rt = make_fake_runtime(); rt.extra["free_motion_api1"] = FakeApi1Client(out_dir=tempfile.mkdtemp())
    >>> r = execute_free_motion(SkillRequest(skill_id="free_motion", options={"text": "a person bows"}, seed=0), rt)
    >>> r.status.value, r.metrics["success"], r.metrics["fell"], r.metrics["duration_s"]
    ('SUCCEEDED', True, False, 9.75)
"""

from __future__ import annotations

import functools
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.common.config import ConfigModel, load_config
from agentic_humanoids.common.errors import ErrorInfo, from_exception, invalid_request, robot_fell
from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, SkillRequest
from agentic_humanoids.schemas.api import JobState, MotionRequest, Provenance, Timings

__all__ = ["FREE_MOTION_SKILL", "FreeMotionConfig", "load_free_motion_config", "text_max_chars", "validate_free_motion",
           "make_api1_client", "FakeApi1Client", "execute_free_motion", "register_free_motion"]

FREE_MOTION_SKILL = "free_motion"


class Api1Cfg(BaseModel):
    """API-1 transport of free_motion (see ``configs/orchestrator_free_motion.yaml``).

    Example:
        >>> Api1Cfg().transport, Api1Cfg().num_candidates
        ('http', 4)
    """

    model_config = ConfigDict(extra="forbid")
    transport: Literal["http", "library"] = "http"
    url: str | None = None
    timeout_s: float = Field(900.0, gt=0)
    num_candidates: int = Field(4, ge=1, le=32)
    mode: Literal["live", "cache_first"] = "live"


class ExecCfg(BaseModel):
    """Tracking timings (sim seconds).

    Example:
        >>> ExecCfg().lead_in_s
        1.0
    """

    model_config = ConfigDict(extra="forbid")
    lead_in_s: float = Field(1.0, ge=0)
    extra_hold_s: float = Field(1.0, ge=0)
    max_extra_s: float = Field(10.0, ge=0)


class ValidationCfg(BaseModel):
    """Isaac validation matrix of ``scripts/orchestrator/free_motion_run.py`` (not read by the skill).

    Example:
        >>> ValidationCfg().seeds, ValidationCfg().video_seeds
        ([0, 1, 2], [0])
    """

    model_config = ConfigDict(extra="forbid")
    task: str = "t_sort_probe"
    layout: int = 0
    spawn_xy_yaw: tuple[float, float, float] = (-1.2, 0.0, 0.0)
    settle_s: float = Field(1.0, ge=0)
    prompts: list[str] = Field(default_factory=lambda: ["a person waves with the right hand"])
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    video_seeds: list[int] = Field(default_factory=lambda: [0])
    agent_instruction: str = "Wave with your right hand."
    agent_seed: int = 0
    agent_loop_set: list[str] = Field(default_factory=list)


class FreeMotionConfig(ConfigModel):
    """``configs/orchestrator_free_motion.yaml``.

    Example:
        >>> FreeMotionConfig(config_version=1).execution.max_extra_s
        10.0
        >>> len(load_free_motion_config().validation.prompts)
        5
    """

    api1: Api1Cfg = Field(default_factory=Api1Cfg)
    execution: ExecCfg = Field(default_factory=ExecCfg)
    validation: ValidationCfg = Field(default_factory=ValidationCfg)


def load_free_motion_config(overrides: list[str] | None = None) -> FreeMotionConfig:
    """Load ``configs/orchestrator_free_motion.yaml`` (optionally with ``a.b=v`` overrides).

    Example:
        >>> c = load_free_motion_config(); c.api1.transport, c.api1.mode
        ('http', 'live')
        >>> load_free_motion_config(["api1.num_candidates=2"]).api1.num_candidates
        2
    """
    return load_config("orchestrator_free_motion", overrides, model=FreeMotionConfig)


@functools.lru_cache(maxsize=1)
def text_max_chars() -> int:
    """Longest text a request may carry: ``maxLength`` of ``free_motion.arguments.text`` in
    ``configs/skill_semantics.yaml`` (the agent tool schema and this skill share it).

    Example:
        >>> text_max_chars()
        120
    """
    from agentic_humanoids.agent.semantics import load_agent_registry

    return int(load_agent_registry("all_skills").get(FREE_MOTION_SKILL).arguments["text"]["maxLength"])


def _text(req: SkillRequest) -> str | None:
    t = (req.options or {}).get("text")
    return t.strip() if isinstance(t, str) else None


def validate_free_motion(req: SkillRequest) -> ErrorInfo | None:
    """``None`` for a valid request, else ``INVALID_REQUEST`` (``missing_text`` | ``text_too_long`` |
    ``target_not_accepted``).

    Example:
        >>> validate_free_motion(SkillRequest(skill_id="free_motion", options={"text": "a person bows"})) is None
        True
        >>> validate_free_motion(SkillRequest(skill_id="free_motion")).detail["reason"]
        'missing_text'
        >>> validate_free_motion(SkillRequest(skill_id="free_motion", options={"text": "x" * 121})).detail["reason"]
        'text_too_long'
        >>> validate_free_motion(SkillRequest(skill_id="free_motion", options={"text": "a"},
        ...                                   target={"position": [1, 0, 1]})).detail["reason"]
        'target_not_accepted'
    """
    t = _text(req)
    if not t:
        return invalid_request('free_motion needs options["text"] (the motion in plain English)', stage="request",
                               detail={"reason": "missing_text"})  # fmt: skip
    mx = text_max_chars()
    if len(t) > mx:
        return invalid_request(f"free_motion text has {len(t)} characters (max {mx})", stage="request",
                               detail={"reason": "text_too_long", "max_chars": mx})  # fmt: skip
    if req.target is not None or req.object_id is not None:
        return invalid_request("free_motion is target-free: no target or object", stage="request",
                               detail={"reason": "target_not_accepted"})  # fmt: skip
    return None


def make_api1_client(cfg: FreeMotionConfig) -> Any:
    """The configured API-1 client: ``MotionGenClient`` (``http``) or the in-process ``LibraryApi1Client``.

    Example:
        >>> type(make_api1_client(load_free_motion_config(["api1.transport=library"]))).__name__
        'LibraryApi1Client'
    """
    if cfg.api1.transport == "http":
        from agentic_humanoids.motiongen.service.client import MotionGenClient

        return MotionGenClient(base_url=cfg.api1.url, timeout_s=cfg.api1.timeout_s)
    from agentic_humanoids.orchestrator.sources import LibraryApi1Client

    return LibraryApi1Client()


class FakeApi1Client:
    """CPU API-1 client for tests and doctests: the real library ``generate_motion`` with the ``FakeGenerator`` in
    place of DreamControl (so the whole API-1 post-processing runs; nothing is sampled).

    Example:
        >>> import tempfile
        >>> r = FakeApi1Client(out_dir=tempfile.mkdtemp()).generate_motion(
        ...     MotionRequest(skill_id="free_motion", text="a person bows", num_candidates=2))
        >>> r.state.value, r.selected_index is not None
        ('SUCCEEDED', True)
    """

    def __init__(self, out_dir: str | Path | None = None) -> None:
        self.out_dir = None if out_dir is None else str(out_dir)
        self.requests: list[MotionRequest] = []

    def generate_motion(self, req: MotionRequest | dict, timeout_s: float | None = None) -> Any:
        """Run one request through the library with the fake generator (``timeout_s`` ignored).

        Example: see the class docstring.
        """
        from agentic_humanoids.motiongen.api import LoadedModels, generate_motion
        from agentic_humanoids.motiongen.generators.fake import FakeGenerator

        req = req if isinstance(req, MotionRequest) else MotionRequest.model_validate(req)
        if self.out_dir is not None:
            req = req.model_copy(update={"options": {**(req.options or {}), "out_dir": self.out_dir}})
        self.requests.append(req)
        return generate_motion(req, models=LoadedModels(engine=None, generators={"dreamcontrol": FakeGenerator()}))


def _client(runtime: Any, cfg: FreeMotionConfig) -> Any:
    ex = getattr(runtime, "extra", None)
    c = ex.get("free_motion_api1") if isinstance(ex, dict) else None
    return c if c is not None else make_api1_client(cfg)


def _result(req: SkillRequest, status: ExecutionStatus, *, metrics: dict | None = None, error: ErrorInfo | None = None,
            timings: dict | None = None, extra: dict | None = None, motion_path: str | None = None) -> ExecutionResult:  # fmt: skip
    base: dict[str, Any] = {"success": None, "fell": None, "duration_s": None, "steps": None, "mpjpe_l_mm": None,
                            "mpjpe_g_mm": None}  # fmt: skip
    base |= metrics or {}
    return ExecutionResult(request_id=req.request_id, skill_id=FREE_MOTION_SKILL, status=status, metrics=base, error=error,
                           motion_path=motion_path, timings=Timings(**(timings or {})),
                           provenance=Provenance(skill_id=FREE_MOTION_SKILL, seed=req.seed, prompt=_text(req),
                                                 extra=extra or {}))  # fmt: skip


def _segment_mpjpe(sim: Any) -> dict[str, float | None]:
    """Root-relative / global MPJPE (mm) of the latest tracked segment (None without tracker telemetry)."""
    try:
        import numpy as np

        from agentic_humanoids.tracking.telemetry import mpjpe_g, mpjpe_l

        tel = sim.tracker_telemetry()
        sid = int(np.asarray(tel["segment_id"]).max())
        out = {"mpjpe_l_mm": float(mpjpe_l(tel, seg=sid)), "mpjpe_g_mm": float(mpjpe_g(tel, seg=sid))}
        return {k: (round(v, 2) if np.isfinite(v) else None) for k, v in out.items()}
    except Exception:  # noqa: BLE001 - fakes have no tracker telemetry
        return {"mpjpe_l_mm": None, "mpjpe_g_mm": None}


def execute_free_motion(req: SkillRequest, runtime: Any, *, run_dir: Any = None, cfg: FreeMotionConfig | None = None,
                        client: Any = None) -> ExecutionResult:  # fmt: skip
    """Generate a motion from ``options["text"]`` (API-1) and track it once (see module docstring). Never raises.

    Example (the kinematic fake falls after 1 s: ABORTED, ROBOT_FELL):
        >>> import tempfile
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime, make_fake_runtime
        >>> rt = make_fake_runtime(); rt.sim = KinematicRuntime(fall_after_s=1.0)
        >>> r = execute_free_motion(SkillRequest(skill_id="free_motion", options={"text": "a person bows"}), rt,
        ...                         client=FakeApi1Client(out_dir=tempfile.mkdtemp()))
        >>> r.status.value, r.metrics["fell"], r.error.code.value
        ('ABORTED', True, 'ROBOT_FELL')
    """
    t0 = time.time()
    extra: dict[str, Any] = {"text": _text(req), "prompt_fidelity": "not measured", "detector": "fall_guard",
                             "open_loop": True, "motion_source": "api1 (DreamControl text-only)"}  # fmt: skip
    try:
        err = validate_free_motion(req)
        if err is not None:
            return _result(req, ExecutionStatus.ERROR, error=err, extra=extra, timings={"total_s": time.time() - t0})
        cfg = cfg or load_free_motion_config()
        client = client if client is not None else _client(runtime, cfg)
        sim = runtime.sim
        st = sim.robot_state()
        mreq = MotionRequest(request_id=req.request_id, skill_id=FREE_MOTION_SKILL, text=_text(req),
                             seed=int(req.seed or 0), num_candidates=cfg.api1.num_candidates,
                             slow_down_factor=req.slow_down_factor,
                             options={"mode": cfg.api1.mode,
                                      "pelvis_pose_world": {"pos": [float(v) for v in st["root_pos"]],
                                                            "quat_wxyz": [float(v) for v in st["root_quat"]]}})  # fmt: skip
        tg = time.time()
        mres = client.generate_motion(mreq, timeout_s=cfg.api1.timeout_s)
        gen_s = time.time() - tg
        extra["api1"] = {"request_id": mres.request_id, "state": mres.state.value, "selected_index": mres.selected_index,
                         "n_candidates": len(mres.candidates), "n_valid": sum(c.valid for c in mres.candidates),
                         "transport": type(client).__name__, "generation_s": round(gen_s, 3),
                         "provenance": mres.provenance.model_dump(mode="json", include={"seed", "model_shas", "git_sha",
                                                                                         "config_hash"})}  # fmt: skip
        if mres.state is not JobState.SUCCEEDED:
            return _result(req, ExecutionStatus.ERROR, error=mres.error, extra=extra,
                           timings={"generation_s": gen_s, "total_s": time.time() - t0})  # fmt: skip
        from agentic_humanoids.motiongen.service.client import local_motion_path
        from agentic_humanoids.schemas import load_npz

        motion = load_npz(local_motion_path(mres))
        dur = round(len(motion.q) / float(motion.fps), 3)
        ex = cfg.execution
        t1 = time.time()
        seg = sim.execute(motion, name=f"{FREE_MOTION_SKILL}:{req.request_id}", align=True, lead_in_s=ex.lead_in_s,
                          extra_hold_s=ex.extra_hold_s, max_s=dur + ex.lead_in_s + ex.extra_hold_s + ex.max_extra_s)
        timings = {"generation_s": gen_s, "execution_s": time.time() - t1, "total_s": time.time() - t0}
        extra["segment"] = seg.to_dict()
        metrics = {"success": bool(seg.ref_done and not seg.terminated), "fell": bool(seg.terminated),
                   "duration_s": dur, "steps": int(seg.steps), **_segment_mpjpe(sim)}
        if run_dir is not None:
            import json

            rd = Path(run_dir)
            rd.mkdir(parents=True, exist_ok=True)
            (rd / "result.json").write_text(json.dumps({"metrics": metrics, "extra": extra}, indent=1, default=str))
        if seg.terminated:
            return _result(req, ExecutionStatus.ABORTED, metrics=metrics, timings=timings, extra=extra,
                           motion_path=mres.motion_path,
                           error=robot_fell("robot fell during free_motion", stage="execute",
                                            detail=(seg.info or {}).get("guard") or {}))  # fmt: skip
        status = ExecutionStatus.SUCCEEDED if metrics["success"] else ExecutionStatus.TASK_FAILED
        return _result(req, status, metrics=metrics, timings=timings, extra=extra, motion_path=mres.motion_path)
    except Exception as e:  # noqa: BLE001 - API boundary: structured error, never raise
        return _result(req, ExecutionStatus.ERROR, error=from_exception(e, stage="orchestrator.free_motion"), extra=extra,
                       timings={"total_s": time.time() - t0})  # fmt: skip


def register_free_motion() -> None:
    """Register ``free_motion`` with API-2 (:mod:`agentic_humanoids.orchestrator.skill_executors`).

    Example:
        >>> from agentic_humanoids.orchestrator.skill_executors import registered_skills
        >>> register_free_motion(); "free_motion" in registered_skills()
        True
    """
    from agentic_humanoids.orchestrator.skill_executors import register_skill_executor

    register_skill_executor(FREE_MOTION_SKILL,
                            lambda req, runtime, *, run_dir=None: execute_free_motion(req, runtime, run_dir=run_dir),
                            validate_free_motion)  # fmt: skip
