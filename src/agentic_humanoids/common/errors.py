"""Canonical error taxonomy (issue 125).

One :class:`ErrorCode` enum (14 codes, mirrors ADR-10) and one :class:`ErrorInfo` model are used by every
module. Errors cross module/process boundaries as ``ErrorInfo`` (JSON), never as bare exceptions. Inside a
process, :class:`AHError` carries an ``ErrorInfo`` and round-trips it.

Example:
    >>> from agentic_humanoids.common.errors import target_unreachable, AHError
    >>> e = target_unreachable("button 2.4 m away", stage="request", detail={"dist_m": 2.4})
    >>> e.code.value, e.retryable
    ('TARGET_UNREACHABLE', False)
    >>> AHError(e).info == e
    True
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "ErrorCode",
    "ErrorInfo",
    "AHError",
    "STAGES",
    "RETRYABLE_DEFAULTS",
    "make_error",
    "invalid_request",
    "unknown_skill",
    "target_unreachable",
    "generation_failed",
    "no_feasible_candidate",
    "timeout_error",
    "service_unavailable",
    "tracking_fault",
    "robot_fell",
    "sim_error",
    "perception_failed",
    "agent_invalid_output",
    "ambiguous_instruction",
    "internal_error",
    "from_exception",
]


class ErrorCode(str, Enum):
    """The 14 canonical error codes (never renumbered; adding one requires updating ADR-10).

    Uses ``str, Enum`` (not ``StrEnum``) so it works in py3.10 and py3.11.

    Example:
        >>> ErrorCode("TIMEOUT") is ErrorCode.TIMEOUT
        True
        >>> len(list(ErrorCode))
        14
    """

    INVALID_REQUEST = "INVALID_REQUEST"
    UNKNOWN_SKILL = "UNKNOWN_SKILL"
    TARGET_UNREACHABLE = "TARGET_UNREACHABLE"
    GENERATION_FAILED = "GENERATION_FAILED"
    NO_FEASIBLE_CANDIDATE = "NO_FEASIBLE_CANDIDATE"
    TIMEOUT = "TIMEOUT"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    TRACKING_FAULT = "TRACKING_FAULT"
    ROBOT_FELL = "ROBOT_FELL"
    SIM_ERROR = "SIM_ERROR"
    PERCEPTION_FAILED = "PERCEPTION_FAILED"
    AGENT_INVALID_OUTPUT = "AGENT_INVALID_OUTPUT"
    AMBIGUOUS_INSTRUCTION = "AMBIGUOUS_INSTRUCTION"
    INTERNAL = "INTERNAL"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


#: Valid values for ``ErrorInfo.stage`` (informational; ``None`` allowed).
STAGES = (
    "request",
    "generation",
    "adapter",
    "tracking",
    "sim",
    "perception",
    "agent",
    "orchestrator",
)

#: Default ``retryable`` flag per code (issue 125).
RETRYABLE_DEFAULTS: dict[ErrorCode, bool] = {
    ErrorCode.INVALID_REQUEST: False,
    ErrorCode.UNKNOWN_SKILL: False,
    ErrorCode.TARGET_UNREACHABLE: False,
    ErrorCode.GENERATION_FAILED: True,
    ErrorCode.NO_FEASIBLE_CANDIDATE: True,
    ErrorCode.TIMEOUT: True,
    ErrorCode.SERVICE_UNAVAILABLE: True,
    ErrorCode.TRACKING_FAULT: False,
    ErrorCode.ROBOT_FELL: False,
    ErrorCode.SIM_ERROR: False,
    ErrorCode.PERCEPTION_FAILED: True,
    ErrorCode.AGENT_INVALID_OUTPUT: True,
    ErrorCode.AMBIGUOUS_INSTRUCTION: False,
    ErrorCode.INTERNAL: False,
}


class ErrorInfo(BaseModel):
    """Structured, JSON-serializable error carried across module boundaries.

    Fields: ``code`` (:class:`ErrorCode`), ``message`` (human readable), ``detail`` (free-form JSON-able dict),
    ``retryable`` (whether an identical retry may succeed), ``stage`` (which pipeline stage; optional).

    Example:
        >>> info = ErrorInfo(code=ErrorCode.TIMEOUT, message="no reply in 60 s")
        >>> info.retryable        # default taken from RETRYABLE_DEFAULTS
        True
        >>> ErrorInfo.model_validate_json(info.model_dump_json()) == info
        True
    """

    model_config = ConfigDict(extra="forbid")

    code: ErrorCode
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)
    retryable: bool | None = None
    stage: str | None = None

    def model_post_init(self, __context: Any) -> None:
        """Fill ``retryable`` from :data:`RETRYABLE_DEFAULTS` when not given."""
        if self.retryable is None:
            self.retryable = RETRYABLE_DEFAULTS[self.code]


class AHError(Exception):
    """Exception wrapper around an :class:`ErrorInfo` (for use *inside* a process).

    Example:
        >>> try:
        ...     raise AHError(invalid_request("slow_down_factor must be in [1, 3]"))
        ... except AHError as exc:
        ...     exc.info.code.value
        'INVALID_REQUEST'
    """

    def __init__(self, info: ErrorInfo):
        super().__init__(f"{info.code.value}: {info.message}")
        self.info = info

    @property
    def code(self) -> ErrorCode:
        """The wrapped error code."""
        return self.info.code

    def to_json(self) -> str:
        """Serialize the wrapped ``ErrorInfo`` to JSON."""
        return self.info.model_dump_json()

    @classmethod
    def from_json(cls, s: str) -> AHError:
        """Inverse of :meth:`to_json`.

        Example:
            >>> e = AHError(internal_error("boom"))
            >>> AHError.from_json(e.to_json()).info == e.info
            True
        """
        return cls(ErrorInfo.model_validate_json(s))


def make_error(
    code: ErrorCode | str,
    message: str,
    *,
    stage: str | None = None,
    detail: dict[str, Any] | None = None,
    retryable: bool | None = None,
) -> ErrorInfo:
    """Build an :class:`ErrorInfo`.

    Example:
        >>> make_error("SIM_ERROR", "isaac crashed", stage="sim").retryable
        False
    """
    return ErrorInfo(
        code=ErrorCode(code), message=message, stage=stage, detail=detail or {}, retryable=retryable
    )


def _ctor(code: ErrorCode, doc_name: str):
    def ctor(
        message: str,
        *,
        stage: str | None = None,
        detail: dict[str, Any] | None = None,
        retryable: bool | None = None,
    ) -> ErrorInfo:
        return make_error(code, message, stage=stage, detail=detail, retryable=retryable)

    ctor.__name__ = doc_name
    ctor.__qualname__ = doc_name
    ctor.__doc__ = (
        f"Build an ``ErrorInfo`` with code ``{code.value}``.\n\n"
        f"Example:\n    >>> {doc_name}('why').code.value\n    '{code.value}'\n"
    )
    return ctor


invalid_request = _ctor(ErrorCode.INVALID_REQUEST, "invalid_request")
unknown_skill = _ctor(ErrorCode.UNKNOWN_SKILL, "unknown_skill")
target_unreachable = _ctor(ErrorCode.TARGET_UNREACHABLE, "target_unreachable")
generation_failed = _ctor(ErrorCode.GENERATION_FAILED, "generation_failed")
no_feasible_candidate = _ctor(ErrorCode.NO_FEASIBLE_CANDIDATE, "no_feasible_candidate")
timeout_error = _ctor(ErrorCode.TIMEOUT, "timeout_error")
service_unavailable = _ctor(ErrorCode.SERVICE_UNAVAILABLE, "service_unavailable")
tracking_fault = _ctor(ErrorCode.TRACKING_FAULT, "tracking_fault")
robot_fell = _ctor(ErrorCode.ROBOT_FELL, "robot_fell")
sim_error = _ctor(ErrorCode.SIM_ERROR, "sim_error")
perception_failed = _ctor(ErrorCode.PERCEPTION_FAILED, "perception_failed")
agent_invalid_output = _ctor(ErrorCode.AGENT_INVALID_OUTPUT, "agent_invalid_output")
ambiguous_instruction = _ctor(ErrorCode.AMBIGUOUS_INSTRUCTION, "ambiguous_instruction")
internal_error = _ctor(ErrorCode.INTERNAL, "internal_error")


def from_exception(exc: BaseException, *, stage: str | None = None) -> ErrorInfo:
    """Convert any exception to an ``ErrorInfo`` (``AHError`` passes through; ``TimeoutError`` ->
    TIMEOUT; ``ValueError`` -> INVALID_REQUEST; others -> INTERNAL).

    Example:
        >>> from_exception(TimeoutError("slow")).code.value
        'TIMEOUT'
        >>> from_exception(KeyError("x")).code.value
        'INTERNAL'
    """
    if isinstance(exc, AHError):
        return exc.info
    if isinstance(exc, TimeoutError):
        return timeout_error(str(exc) or "timeout", stage=stage)
    if isinstance(exc, ValueError):
        return invalid_request(str(exc), stage=stage)
    return internal_error(f"{type(exc).__name__}: {exc}", stage=stage)
