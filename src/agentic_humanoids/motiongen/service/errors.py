"""API-1 error mapping, cooperative cancellation and deadlines (issue 048).

Rules (no new codes; the ``ErrorCode`` enum is owned by issue 125):

* pydantic validation -> ``INVALID_REQUEST`` with field paths in ``detail.errors[].loc``;
* skill not in the registry -> ``UNKNOWN_SKILL``; pre-flight reachability negative -> ``TARGET_UNREACHABLE``;
* an exception inside sampling / retarget / refine / import -> ``GENERATION_FAILED`` (``detail.substage``);
* every candidate rejected -> ``NO_FEASIBLE_CANDIDATE`` (per-candidate reasons in ``detail.candidates``);
* deadline exceeded -> ``TIMEOUT`` (state ``TIMED_OUT``); client cannot connect -> ``SERVICE_UNAVAILABLE``;
* anything else -> ``INTERNAL`` (the server survives it).

``retryable`` defaults come from ``RETRYABLE_DEFAULTS`` (True only for GENERATION_FAILED, NO_FEASIBLE_CANDIDATE, TIMEOUT
and SERVICE_UNAVAILABLE). Nothing is raised across the API boundary: callers get a ``MotionResult``.

Example:
    >>> tok = CancelToken(deadline_s=0.0)          # already expired
    >>> try:
    ...     tok.check("sample")
    ... except StageAbort as a:
    ...     a.state.value, a.info.code.value, a.info.detail["substage"]
    ('TIMED_OUT', 'TIMEOUT', 'sample')
"""

from __future__ import annotations

import threading
import time
from typing import Any

from pydantic import ValidationError

from agentic_humanoids.common.errors import (
    AHError,
    ErrorCode,
    ErrorInfo,
    generation_failed,
    internal_error,
    invalid_request,
    timeout_error,
)
from agentic_humanoids.schemas.api import JobState, MotionResult, Provenance, Timings

__all__ = [
    "API1_CODES",
    "GENERATION_SUBSTAGES",
    "StageAbort",
    "CancelToken",
    "validation_error_info",
    "stage_error",
    "failed_result",
    "http_status_for",
]

#: the codes API-1 can return (048 + the client-side SERVICE_UNAVAILABLE and the catch-all INTERNAL)
API1_CODES = (
    ErrorCode.INVALID_REQUEST,
    ErrorCode.UNKNOWN_SKILL,
    ErrorCode.TARGET_UNREACHABLE,
    ErrorCode.GENERATION_FAILED,
    ErrorCode.NO_FEASIBLE_CANDIDATE,
    ErrorCode.TIMEOUT,
    ErrorCode.SERVICE_UNAVAILABLE,
    ErrorCode.INTERNAL,
)
#: substages whose exceptions mean the generator itself failed (-> GENERATION_FAILED)
GENERATION_SUBSTAGES = ("load", "sample", "retarget", "refine", "generate", "import", "ik_postpass")


class StageAbort(BaseException):
    """Raised by :meth:`CancelToken.check` at a stage boundary when the job was cancelled or its deadline passed.

    Derives from ``BaseException`` so that ``except Exception`` blocks inside the generator (e.g. the per-candidate
    refine loop) cannot swallow it.

    Example:
        >>> StageAbort(JobState.CANCELLED, None).state.value
        'CANCELLED'
    """

    def __init__(self, state: JobState, info: ErrorInfo | None):
        super().__init__(state.value)
        self.state = state
        self.info = info


class CancelToken:
    """Cooperative cancel flag + absolute deadline (``time.monotonic()`` seconds), checked between stages.

    Args:
        deadline_s: absolute monotonic deadline, or ``None`` for no deadline.
        timeout_s: alternative to ``deadline_s``: seconds from now.

    Example:
        >>> t = CancelToken(timeout_s=60)
        >>> t.check("sample"); t.last_stage                 # no exception: not cancelled, not late
        'sample'
        >>> t.cancel("user"); t.cancelled
        True
    """

    def __init__(self, deadline_s: float | None = None, *, timeout_s: float | None = None):
        if deadline_s is None and timeout_s is not None:
            deadline_s = time.monotonic() + float(timeout_s)
        self.deadline_s = deadline_s
        self.started_s = time.monotonic()
        self._event = threading.Event()
        self.reason: str | None = None
        self.last_stage: str | None = None

    @property
    def cancelled(self) -> bool:
        """True once :meth:`cancel` was called.

        Example:
            >>> t = CancelToken(); t.cancelled
            False
        """
        return self._event.is_set()

    def cancel(self, reason: str = "cancelled") -> None:
        """Request a stop at the next stage boundary (``reason`` 'timeout' makes the abort a TIMEOUT). The first reason wins.

        Example:
            >>> t = CancelToken(); t.cancel("timeout"); t.cancel("user"); t.reason
            'timeout'
        """
        if not self._event.is_set():
            self.reason = reason
            self._event.set()

    def remaining_s(self) -> float | None:
        """Seconds until the deadline (negative when late), ``None`` without a deadline.

        Example:
            >>> CancelToken().remaining_s() is None
            True
        """
        return None if self.deadline_s is None else self.deadline_s - time.monotonic()

    def expired(self) -> bool:
        """True when a deadline exists and has passed.

        Example:
            >>> CancelToken(deadline_s=0.0).expired()
            True
        """
        r = self.remaining_s()
        return r is not None and r <= 0

    def check(self, stage: str) -> None:
        """Raise :class:`StageAbort` if cancelled (``CANCELLED``) or late (``TIMED_OUT`` + TIMEOUT); else record the stage.

        Example:
            >>> t = CancelToken(timeout_s=60); t.check("sample:start"); t.cancel()
            >>> try:
            ...     t.check("retarget:start")
            ... except StageAbort as ab:
            ...     print(ab.state.value, t.last_stage)
            CANCELLED retarget:start
            >>> try:
            ...     CancelToken(deadline_s=0.0).check("refine:1")
            ... except StageAbort as ab:
            ...     print(ab.state.value, ab.info.code.value, ab.info.detail["substage"])
            TIMED_OUT TIMEOUT refine:1
        """
        self.last_stage = stage
        if self.cancelled and self.reason != "timeout":
            raise StageAbort(JobState.CANCELLED, None)
        if self.expired() or (self.cancelled and self.reason == "timeout"):
            raise StageAbort(JobState.TIMED_OUT, self.timeout_info(stage))

    def timeout_info(self, stage: str | None) -> ErrorInfo:
        """The TIMEOUT error for this token at ``stage``.

        Example:
            >>> CancelToken(timeout_s=1).timeout_info("retarget").detail["substage"]
            'retarget'
        """
        elapsed = time.monotonic() - self.started_s
        budget = None if self.deadline_s is None else self.deadline_s - self.started_s
        return timeout_error(
            f"deadline exceeded at stage '{stage}' after {elapsed:.1f} s",
            stage="generation",
            detail={"substage": stage, "elapsed_s": round(elapsed, 3),
                    "timeout_s": None if budget is None else round(budget, 3)},
        )  # fmt: skip


def validation_error_info(exc: ValidationError, prefix: str = "") -> ErrorInfo:
    """Map a pydantic ``ValidationError`` to ``INVALID_REQUEST`` with dotted field paths.

    Example:
        >>> from agentic_humanoids.schemas.api import MotionRequest
        >>> try:
        ...     MotionRequest(skill_id="press_button", target={"position": [0, 0, 1]}, num_candidates=33)
        ... except ValidationError as e:
        ...     info = validation_error_info(e)
        >>> info.code.value, info.detail["errors"][0]["loc"]
        ('INVALID_REQUEST', 'num_candidates')
    """
    errs = [
        {"loc": ".".join(str(x) for x in (prefix, *e["loc"]) if x != ""), "msg": e["msg"], "type": e["type"]}
        for e in exc.errors()
    ]  # fmt: skip
    first = errs[0] if errs else {"loc": "", "msg": "invalid"}
    return invalid_request(
        f"invalid request: {first['loc'] or '<root>'}: {first['msg']}",
        stage="request",
        detail={"errors": errs[:20], "n_errors": len(errs)},
    )


def stage_error(exc: BaseException, substage: str) -> ErrorInfo:
    """Map an exception raised inside ``substage`` to an ``ErrorInfo`` (never raises).

    ``AHError`` keeps its code; generator substages map to ``GENERATION_FAILED``; others to ``INTERNAL``.

    Example:
        >>> stage_error(RuntimeError("CUDA OOM"), "sample").code.value
        'GENERATION_FAILED'
        >>> stage_error(KeyError("x"), "save").code.value
        'INTERNAL'
        >>> stage_error(AHError(invalid_request("bad")), "preflight").code.value
        'INVALID_REQUEST'
    """
    detail: dict[str, Any] = {"substage": substage, "exception": type(exc).__name__}
    if isinstance(exc, AHError):
        info = exc.info
        merged = {**detail, **info.detail}
        return info.model_copy(update={"detail": merged, "stage": info.stage or substage})
    msg = f"{type(exc).__name__}: {str(exc)[:300]}"
    if isinstance(exc, TimeoutError):
        return timeout_error(msg, stage="generation", detail=detail)
    if substage in GENERATION_SUBSTAGES:
        return generation_failed(f"{substage} failed: {msg}", stage="generation", detail=detail)
    return internal_error(f"{substage} failed: {msg}", stage="generation", detail=detail)


def failed_result(
    request_id: str,
    info: ErrorInfo | None,
    *,
    state: JobState = JobState.FAILED,
    job_id: str | None = None,
    timings: Timings | None = None,
    provenance: Provenance | None = None,
    candidates: list | None = None,
) -> MotionResult:
    """Build a non-successful ``MotionResult`` (FAILED / TIMED_OUT need ``info``; CANCELLED may pass ``None``).

    Example:
        >>> r = failed_result("r1", invalid_request("bad frame", stage="request"))
        >>> r.state.value, r.error.code.value, r.motion_path is None
        ('FAILED', 'INVALID_REQUEST', True)
    """
    return MotionResult(
        request_id=request_id or "unknown",
        job_id=job_id,
        state=state,
        error=info,
        timings=timings or Timings(),
        provenance=provenance or Provenance(),
        candidates=candidates or [],
    )


#: HTTP status of a synchronous refusal at POST time (047.2)
_HTTP = {
    ErrorCode.INVALID_REQUEST: 422,
    ErrorCode.UNKNOWN_SKILL: 422,
    ErrorCode.TARGET_UNREACHABLE: 422,
    ErrorCode.SERVICE_UNAVAILABLE: 503,
    ErrorCode.TIMEOUT: 504,
}


def http_status_for(info: ErrorInfo) -> int:
    """HTTP status code for an error returned synchronously by the service.

    Example:
        >>> http_status_for(invalid_request("x")), http_status_for(internal_error("y"))
        (422, 500)
    """
    return _HTTP.get(info.code, 500)
