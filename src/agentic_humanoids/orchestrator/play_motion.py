"""``play_motion`` through API-2 (issue 155): play one named SONIC example clip open loop and report whether it finished
without a fall.

The clip name comes from ``SkillRequest.options["clip"]`` (one of
:func:`agentic_humanoids.tracking.example_clips.list_example_clips`). There is no target and therefore no closed-loop
re-grounding: the runtime is reset (``req.seed``), the clip is aligned to the measured pelvis and tracked once with the
configured lead-in and final hold (``configs/orchestrator_play_motion.yaml``). Success = the reference finished and SONIC
never terminated. Metrics: ``success``, ``fell``, ``duration_s`` (clip length), ``steps``. Never raises.

Example (kinematic fake runtime, no GPU):
    >>> from agentic_humanoids.orchestrator.fakes import make_fake_runtime
    >>> from agentic_humanoids.schemas import SkillRequest
    >>> r = execute_play_motion(SkillRequest(skill_id="play_motion", options={"clip": "neutral_kick_R_001__A543"}, seed=0),
    ...                         make_fake_runtime())
    >>> r.status.value, r.metrics["success"], r.metrics["fell"], r.metrics["duration_s"]
    ('SUCCEEDED', True, False, 3.3)
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_humanoids.common.errors import ErrorInfo, from_exception, invalid_request, robot_fell
from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, SkillRequest
from agentic_humanoids.schemas.api import Provenance, Timings

__all__ = ["PLAY_MOTION_SKILL", "PlayMotionConfig", "load_play_motion_config", "validate_play_motion", "execute_play_motion"]

PLAY_MOTION_SKILL = "play_motion"


def _repo_root() -> Path:
    env = os.environ.get("AH_ROOT")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class PlayMotionConfig:
    """Timing knobs for ``play_motion`` (sim seconds); defaults live in ``configs/orchestrator_play_motion.yaml``.

    Example:
        >>> PlayMotionConfig(1.0, 1.0, 10.0).max_extra_s
        10.0
    """

    lead_in_s: float
    extra_hold_s: float
    max_extra_s: float


def load_play_motion_config() -> PlayMotionConfig:
    """Load ``configs/orchestrator_play_motion.yaml``.

    Example:
        >>> load_play_motion_config()
        PlayMotionConfig(lead_in_s=1.0, extra_hold_s=1.0, max_extra_s=10.0)
    """
    import yaml

    raw = yaml.safe_load((_repo_root() / "configs" / "orchestrator_play_motion.yaml").read_text())
    return PlayMotionConfig(**{k: float(raw[k]) for k in ("lead_in_s", "extra_hold_s", "max_extra_s")})


def validate_play_motion(req: SkillRequest) -> ErrorInfo | None:
    """``None`` when ``options["clip"]`` names a known example clip, else an ``INVALID_REQUEST`` error.

    Example:
        >>> validate_play_motion(SkillRequest(skill_id="play_motion", options={"clip": "squat_001__A359"})) is None
        True
        >>> validate_play_motion(SkillRequest(skill_id="play_motion")).detail["reason"]
        'missing_clip'
        >>> validate_play_motion(SkillRequest(skill_id="play_motion", options={"clip": "moonwalk"})).detail["reason"]
        'unknown_clip'
    """
    from agentic_humanoids.tracking.example_clips import list_example_clips

    clip = (req.options or {}).get("clip")
    if not clip:
        return invalid_request('play_motion needs options["clip"]', stage="request", detail={"reason": "missing_clip"})
    known = list_example_clips()
    if clip not in known:
        return invalid_request(f"unknown clip {clip!r}", stage="request", detail={"reason": "unknown_clip", "known": known})
    return None


def _result(req: SkillRequest, status: ExecutionStatus, *, metrics: dict | None = None, error: ErrorInfo | None = None,
            timings: dict | None = None, extra: dict | None = None) -> ExecutionResult:  # fmt: skip
    base: dict[str, Any] = {"success": None, "fell": None, "duration_s": None}
    base |= metrics or {}
    return ExecutionResult(request_id=req.request_id, skill_id=PLAY_MOTION_SKILL, status=status, metrics=base, error=error,
                           timings=Timings(**(timings or {})), provenance=Provenance(skill_id=PLAY_MOTION_SKILL, seed=req.seed,
                                                                                     extra=extra or {}))  # fmt: skip


def execute_play_motion(req: SkillRequest, runtime: Any, cfg: PlayMotionConfig | None = None) -> ExecutionResult:
    """Reset ``runtime.sim``, play ``options["clip"]`` once, report success / fall (see module docstring). Never raises.

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime, make_fake_runtime
        >>> rt = make_fake_runtime(); rt.sim = KinematicRuntime(fall_after_s=1.0)
        >>> r = execute_play_motion(SkillRequest(skill_id="play_motion", options={"clip": "squat_001__A359"}), rt)
        >>> r.status.value, r.metrics["fell"], r.error.code.value
        ('ABORTED', True, 'ROBOT_FELL')
    """
    t0 = time.time()
    try:
        err = validate_play_motion(req)
        if err is not None:
            return _result(req, ExecutionStatus.ERROR, error=err, timings={"total_s": time.time() - t0})
        from agentic_humanoids.tracking.example_clips import load_example_clip

        cfg = cfg or load_play_motion_config()
        clip = str(req.options["clip"])
        motion = load_example_clip(clip)
        dur = round(len(motion.q) / motion.fps, 3)
        sim = runtime.sim
        sim.reset(int(req.seed or 0))
        t1 = time.time()
        seg = sim.execute(motion, name=f"play_motion:{clip}", align=True, lead_in_s=cfg.lead_in_s,
                          extra_hold_s=cfg.extra_hold_s, max_s=dur + cfg.lead_in_s + cfg.extra_hold_s + cfg.max_extra_s)
        timings = {"execution_s": time.time() - t1, "total_s": time.time() - t0}
        extra = {"clip": clip, "motion_source": "sonic_example_clip", "open_loop": True, "segment": seg.to_dict()}
        metrics = {"success": bool(seg.ref_done and not seg.terminated), "fell": bool(seg.terminated),
                   "duration_s": dur, "steps": int(seg.steps)}
        if seg.terminated:
            return _result(req, ExecutionStatus.ABORTED, metrics=metrics, timings=timings, extra=extra,
                           error=robot_fell(f"robot fell during play_motion {clip}", stage="execute",
                                            detail=(seg.info or {}).get("guard") or {}))
        status = ExecutionStatus.SUCCEEDED if metrics["success"] else ExecutionStatus.TASK_FAILED
        return _result(req, status, metrics=metrics, timings=timings, extra=extra)
    except Exception as e:  # noqa: BLE001 - API boundary: structured error, never raise
        return _result(req, ExecutionStatus.ERROR, error=from_exception(e, stage="orchestrator.play_motion"),
                       timings={"total_s": time.time() - t0})
