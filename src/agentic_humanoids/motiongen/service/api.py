"""Service-grade API-1 call: ``generate_motion(MotionRequest) -> MotionResult`` with 048 validation, deadlines and
cooperative cancellation, wrapping WS-motiongen's 047.1 library ``motiongen.api.generate_motion``.

What this layer adds on top of the library (which does registry -> frames -> reachability -> sample -> retarget -> refine
-> import -> mirror -> IK -> validate -> rank -> save):

* 048 request validation with field paths (:mod:`.validation`), before any model work;
* a per-request deadline (``request.timeout_s`` or ``api.default_timeout_s``) and a cancel flag, checked at the stage
  boundaries ``start``, ``generate:start``, ``sample:start``, ``sample:end``, ``retarget:start``, ``refine:start`` (batched
  stand refine) or ``refine:<i>`` (per-candidate refine; both via ``ButtonEngine.run(stage_hook=...)``), ``generate:end``,
  ``finish`` -> TIMED_OUT (TIMEOUT) / CANCELLED;
* a catch-all: any exception escaping the library becomes ``INTERNAL``; a SUCCEEDED result whose ``motion_path`` does not
  exist becomes ``INTERNAL``; nothing is raised across the boundary;
* job fields (``job_id``, ``timings.queue_s``) and ``provenance.extra.service`` (backend, wall time, hook stages).

:func:`preflight` runs the library's own target resolution and 037 reachability gate (milliseconds) so the HTTP service
can refuse a request synchronously at POST.

Example (CPU, fake engine; the library's real post-processing runs):
    >>> import tempfile
    >>> models = load_models("fake")
    >>> req = {"request_id": "doc1", "skill_id": "press_button_stand", "seed": 0, "num_candidates": 2,
    ...        "target": {"position": [0.3, -0.2, 0.8], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}
    >>> res = generate_motion(req, models=models, out_dir=tempfile.mkdtemp())
    >>> res.state.value, len(res.candidates), res.motion_path.endswith("doc1/motion.npz")
    ('SUCCEEDED', 2, True)
    >>> far = {**req, "skill_id": "press_button", "target": {**req["target"], "position": [3.0, 0, 1.2]}}
    >>> generate_motion(far, models=models).error.code.value
    'TARGET_UNREACHABLE'
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from agentic_humanoids.common.errors import AHError, ErrorInfo, generation_failed, internal_error, target_unreachable
from agentic_humanoids.common.logging import get_logger, log_event
from agentic_humanoids.schemas.api import JobState, MotionRequest, MotionResult

from .backends import make_backend
from .config import ServiceConfig, load_service_config, repo_path
from .errors import CancelToken, StageAbort, failed_result
from .validation import check_request, parse_request, resolve_skill, skill_variant

__all__ = ["LoadedModels", "load_models", "generate_motion", "default_models", "preflight", "normalize_error"]

_LOG = get_logger("motiongen.service")


@dataclass
class LoadedModels:
    """A loaded backend (``real``: OmniControl + JAX retargeter behind the 047.1 library), reused across calls.

    Example:
        >>> lm = load_models("fake"); lm.kind, sorted(lm.load_timings)
        ('fake', ['load_s'])
    """

    backend: Any
    kind: str
    load_timings: dict[str, float] = field(default_factory=dict)


def load_models(backend: str = "real", *, warmup: bool = False, backend_obj: Any = None,
                deterministic: bool = False) -> LoadedModels:  # fmt: skip
    """Load the generator once (``real``: ~40 s in trajgen on one GPU; ``fake``: CPU, well under a second).

    Example (GPU)::

        models = load_models("real")     # LoadedModels(kind='real', load_timings={'sampler_load_s': 22.0, ...})
    """
    be = backend_obj if backend_obj is not None else make_backend(backend, deterministic=deterministic)
    timings = be.load(warmup=warmup)
    return LoadedModels(be, getattr(be, "kind", backend), dict(timings))


_DEFAULT: LoadedModels | None = None


def default_models() -> LoadedModels:
    """Process-wide ``real`` models (loaded on first use).

    Example (GPU)::

        default_models() is default_models()     # True
    """
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = load_models("real")
    return _DEFAULT


def preflight(req: MotionRequest) -> ErrorInfo | None:
    """The library's frame resolution + 037 reachability gate, without models (ms); ``None`` when it may proceed.

    Library or map problems return ``None`` (the job itself then reports them); never raises.

    Example:
        >>> req = MotionRequest(skill_id="press_button_stand", target={"position": [0.4, -0.15, 1.6],
        ...                     "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}})
        >>> e = preflight(req); e.code.value, e.detail["reason"]
        ('TARGET_UNREACHABLE', 'out_of_reach')
        >>> preflight(req.model_copy(update={"target": req.target.model_copy(update={"position": [0.3, -0.15, 1.0]})}))
    """
    try:
        from agentic_humanoids.motiongen import api as lib
        from agentic_humanoids.motiongen.config import load_config

        variant = skill_variant(resolve_skill(req.skill_id))
        mcfg = load_config(None)
        if not mcfg.get("generation", {}).get("check_reachability", True):
            return None
        reach = lib.request_reachability(req, mcfg)      # button or pick (038/039/040) gate; resolves options.variant
        variant = reach.get("variant", variant)
        rt = lib.resolve_target(req)
    except AHError as exc:
        return exc.info
    except Exception as exc:  # noqa: BLE001 - the library is authoritative; let the job report it
        log_event(_LOG, "warning", "preflight skipped", error=f"{type(exc).__name__}: {exc}"[:300])
        return None
    if reach.get("reachable", True):
        return None
    return target_unreachable(
        f"target {[round(float(v), 3) for v in rt.target_rb]} (robot_base) is outside the {rt.side} arm workspace "
        f"({reach.get('reason')})", stage="reachability",
        detail={"reason": reach.get("reason"), "margin_m": reach.get("margin_m"), "arm": rt.side, "variant": variant,
                **({"profile": reach["profile"]} if reach.get("profile") else {})},
    )  # fmt: skip


_GEN_STAGES = ("generate:start", "sample:start", "sample:end", "retarget", "refine")


def normalize_error(info: ErrorInfo, last_stage: str | None) -> ErrorInfo:
    """048 mapping on top of the library's error: add ``detail.substage`` (last boundary passed; ``post`` = import / IK /
    validate / rank / save), map an exception raised *inside* sampling / retarget / refine to ``GENERATION_FAILED`` (the
    library maps a ``ValueError`` there to INVALID_REQUEST) and "0 of 0 candidates" to ``GENERATION_FAILED``.

    Example:
        >>> from agentic_humanoids.common.errors import invalid_request
        >>> e = normalize_error(invalid_request("ValueError: bad shape", stage="generate"), "retarget")
        >>> e.code.value, e.detail["substage"], e.detail["library_code"], e.retryable
        ('GENERATION_FAILED', 'retarget', 'INVALID_REQUEST', True)
    """
    detail = {**info.detail}
    detail.setdefault("substage", last_stage)
    if info.code.value == "NO_FEASIBLE_CANDIDATE" and detail.get("reasons") == {}:
        return generation_failed("the generator returned no candidates", stage="generation",
                                 detail={**detail, "library_code": info.code.value})  # fmt: skip
    inside = last_stage is not None and last_stage.startswith(_GEN_STAGES)
    if inside and info.stage == "generate" and info.code.value in ("INVALID_REQUEST", "INTERNAL"):
        return generation_failed(info.message, stage="generation", detail={**detail, "library_code": info.code.value})
    return info.model_copy(update={"detail": detail})


def _finalize(res: MotionResult, job_id: str | None, queue_s: float | None, extra: dict[str, Any],
              last_stage: str | None = None) -> MotionResult:  # fmt: skip
    upd: dict[str, Any] = {}
    if res.error is not None:
        upd["error"] = normalize_error(res.error, last_stage)
    if job_id is not None:
        upd["job_id"] = job_id
    if queue_s is not None:
        upd["timings"] = res.timings.model_copy(update={"queue_s": queue_s})
    upd["provenance"] = res.provenance.model_copy(update={"extra": {**res.provenance.extra, "service": extra}})
    return res.model_copy(update=upd)


def generate_motion(
    req: MotionRequest | dict[str, Any] | str | bytes,
    *,
    models: LoadedModels | None = None,
    cancel: CancelToken | None = None,
    cfg: ServiceConfig | None = None,
    out_dir: str | os.PathLike | None = None,
    job_id: str | None = None,
    queue_s: float | None = None,
    remote: bool = False,
) -> MotionResult:
    """API-1 with validation, deadline and cancellation (see module docs); never raises.

    Args:
        req: ``MotionRequest`` or its dict / JSON. Library ``options``: ``mode`` (live|cache_first|bank_only),
            ``sampling`` (``SamplingParams`` fields, e.g. ``{"respacing": "ddim50"}``), ``ik_postpass``,
            ``save_candidates``, ``robot_base_pose_world`` / ``pelvis_pose_world`` (world/camera targets), ``out_dir``.
        models: loaded backend (default: the process-wide real one, loaded on first use).
        cancel: cancel/deadline token (default: ``req.timeout_s`` or ``api.default_timeout_s`` from now).
        out_dir: parent folder of ``<request_id>/motion.npz`` (overrides ``options.out_dir``).
        job_id, queue_s: set by the job service. remote: request came over HTTP (``options.out_dir`` refused).

    Returns:
        ``MotionResult`` from the library (SUCCEEDED: ``motion_path`` repo-relative, ``candidates``, ``selected_index``,
        ``timings``, ``provenance``), or FAILED / TIMED_OUT / CANCELLED with ``error``.

    Example (CPU fake engine; with ``models=load_models("real")`` in trajgen on a GPU the call is the same):
        >>> import tempfile
        >>> req = {"request_id": "ex1", "skill_id": "press_button_stand", "num_candidates": 2,
        ...        "target": {"position": [0.3, -0.2, 0.8], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}
        >>> res = generate_motion(req, models=load_models("fake"), out_dir=tempfile.mkdtemp())
        >>> res.state.value, res.motion_path.endswith("ex1/motion.npz"), res.provenance.extra["service"]["stages"][-3:]
        ('SUCCEEDED', True, ['refine:start', 'generate:end', 'finish'])
        >>> generate_motion({**req, "num_candidates": 0}, models=load_models("fake")).error.detail["errors"][0]["loc"]
        'num_candidates'
    """
    t0 = time.monotonic()
    cfg = cfg or load_service_config()
    parsed = parse_request(req)
    if isinstance(parsed, ErrorInfo):
        rid = req.get("request_id") if isinstance(req, dict) else None
        return failed_result(str(rid)[:64] if isinstance(rid, str) and rid else "unknown", parsed, job_id=job_id)
    r: MotionRequest = parsed
    bad = check_request(r, cfg=cfg, backend=models.kind if models else "real", remote=remote)
    if bad is not None:
        log_event(_LOG, "info", "api1 request refused", request_id=r.request_id, error=bad.model_dump(mode="json"))
        return failed_result(r.request_id, bad, job_id=job_id)
    token = cancel or CancelToken(timeout_s=r.timeout_s or cfg.api.default_timeout_s)
    stages: list[str] = []

    def hook(stage: str) -> None:
        stages.append(stage)
        token.check(stage)

    extra: dict[str, Any] = {"backend": None, "stages": stages}
    try:
        hook("start")
        if models is None:
            models = default_models()
        extra["backend"] = models.kind
        if out_dir is not None:
            r = r.model_copy(update={"options": {**r.options, "out_dir": str(out_dir)}})
        res = models.backend.generate(r, hook)
        last = token.last_stage
        if not isinstance(res, MotionResult):
            raise TypeError(f"backend returned {type(res).__name__}, not MotionResult")
        hook("finish")
        if res.state is JobState.SUCCEEDED and not (res.motion_path and repo_path(res.motion_path).exists()):
            raise FileNotFoundError(f"SUCCEEDED without a motion file: {res.motion_path}")
    except StageAbort as ab:
        log_event(_LOG, "warning", "api1 request stopped", request_id=r.request_id, state=ab.state.value, stage=token.last_stage)
        out = failed_result(r.request_id, ab.info, state=ab.state, job_id=job_id)
        return _finalize(out, job_id, queue_s, {**extra, "wall_s": time.monotonic() - t0})
    except Exception as exc:  # noqa: BLE001 - catch-all INTERNAL (048): nothing crosses the boundary
        info = internal_error(f"{type(exc).__name__}: {str(exc)[:300]}", stage="generation",
                              detail={"substage": token.last_stage})  # fmt: skip
        log_event(_LOG, "error", "api1 internal error", request_id=r.request_id, error=info.model_dump(mode="json"))
        return _finalize(failed_result(r.request_id, info, job_id=job_id), job_id, queue_s,
                         {**extra, "wall_s": time.monotonic() - t0})  # fmt: skip
    extra["wall_s"] = time.monotonic() - t0
    lvl = "info" if res.state is JobState.SUCCEEDED else "warning"
    log_event(_LOG, lvl, "api1 request done", request_id=r.request_id, state=res.state.value,
              error=None if res.error is None else res.error.model_dump(mode="json"), wall_s=extra["wall_s"])  # fmt: skip
    return _finalize(res, job_id, queue_s, extra, "post" if last == "generate:end" else last)
