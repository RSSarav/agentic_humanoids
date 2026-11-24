"""Failure handling & retry policy (issue 079): one explicit, bounded, recorded rule per ``ErrorCode``.

``RetryPolicy`` is loaded from ``configs/orchestrator_retry.yaml``; ``run_with_retry`` wraps one stage call: it calls
``fn(attempt)`` (``attempt`` = 0, 1, ...; a regenerating caller derives a new seed from it), classifies the returned
error and decides whether to try again. Every attempt's error is recorded with its index (``detail.attempt``) so the
final ``TaskResult.errors`` shows the retries; ``benchmark_mode`` disables retries entirely.

Example:
    >>> from agentic_humanoids.common.errors import timeout_error
    >>> pol = load_retry_policy()
    >>> calls = []
    >>> def fn(attempt):
    ...     calls.append(attempt)
    ...     return ("ok", None) if attempt == 1 else (None, timeout_error("generation slow"))
    >>> out = run_with_retry(fn, pol, sleep=lambda s: None)
    >>> out.value, out.attempts, [e.detail["attempt"] for e in out.errors]
    ('ok', 2, [0])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.common.config import ConfigModel, load_config
from agentic_humanoids.common.errors import ErrorCode, ErrorInfo

__all__ = ["PolicyRow", "RetryPolicy", "RetryOutcome", "load_retry_policy", "run_with_retry", "decide"]

Action = Literal["retry", "recapture", "repair", "backoff", "abort", "terminal", "clarify"]
_RETRYING = ("retry", "recapture", "repair", "backoff")


class PolicyRow(BaseModel):
    """One policy row.

    Example:
        >>> PolicyRow(action="retry", max_attempts=3).max_attempts
        3
    """

    model_config = ConfigDict(extra="forbid")
    action: Action
    max_attempts: int = Field(1, ge=1, le=10)
    regenerate: bool = False
    backoff_s: list[float] = Field(default_factory=list)


class RetryPolicy(ConfigModel):
    """The policy table (``configs/orchestrator_retry.yaml``).

    Example:
        >>> load_retry_policy().row(ErrorCode.ROBOT_FELL).action
        'abort'
    """

    benchmark_mode: bool = False
    policies: dict[str, PolicyRow] = {}

    def row(self, code: ErrorCode | str) -> PolicyRow:
        """Row for a code (missing rows are treated as ``terminal``).

        Example:
            >>> RetryPolicy(config_version=1).row("TIMEOUT").action
            'terminal'
        """
        return self.policies.get(ErrorCode(code).value, PolicyRow(action="terminal"))

    def missing_codes(self) -> list[str]:
        """Canonical codes without a row (must be empty; guards enum drift).

        Example:
            >>> load_retry_policy().missing_codes()
            []
        """
        return [c.value for c in ErrorCode if c.value not in self.policies]


def load_retry_policy(overrides: list[str] | None = None) -> RetryPolicy:
    """Load the policy table.

    Example:
        >>> load_retry_policy(["benchmark_mode=true"]).benchmark_mode
        True
    """
    return load_config("orchestrator_retry", overrides, model=RetryPolicy)  # type: ignore[return-value]


def decide(policy: RetryPolicy, err: ErrorInfo, attempt: int) -> tuple[bool, float]:
    """``(try_again, wait_s)`` after ``err`` on attempt index ``attempt`` (0-based).

    Example:
        >>> from agentic_humanoids.common.errors import service_unavailable
        >>> decide(load_retry_policy(), service_unavailable("down"), 0)
        (True, 1.0)
        >>> decide(load_retry_policy(), service_unavailable("down"), 2)
        (False, 0.0)
    """
    row = policy.row(err.code)
    if policy.benchmark_mode or row.action not in _RETRYING or attempt + 1 >= row.max_attempts:
        return False, 0.0
    wait = row.backoff_s[min(attempt, len(row.backoff_s) - 1)] if row.backoff_s else 0.0
    return True, float(wait)


@dataclass
class RetryOutcome:
    """Result of :func:`run_with_retry`.

    Attributes:
        value: last successful value (None if all attempts failed). error: final error (None on success).
        attempts: attempts made. errors: every attempt's error, ``detail.attempt`` set. waited_s: total backoff.

    Example:
        >>> o = RetryOutcome(value="clip", attempts=2); o.ok, o.attempts, o.errors
        (True, 2, [])
    """

    value: Any = None
    error: ErrorInfo | None = None
    attempts: int = 0
    errors: list[ErrorInfo] = field(default_factory=list)
    waited_s: float = 0.0

    @property
    def ok(self) -> bool:
        """True on success.

        Example:
            >>> RetryOutcome(value=1).ok
            True
        """
        return self.error is None


def _with_attempt(err: ErrorInfo, attempt: int) -> ErrorInfo:
    d = dict(err.detail or {})
    d["attempt"] = attempt
    return err.model_copy(update={"detail": d})


def run_with_retry(fn: Callable[[int], tuple[Any, ErrorInfo | None]], policy: RetryPolicy, *,
                   sleep: Callable[[float], None] | None = None, max_total: int = 10,
                   on_retry: Callable[[int, ErrorInfo, float], None] | None = None) -> RetryOutcome:  # fmt: skip
    """Call ``fn(attempt) -> (value, error)`` until success or the policy says stop (bounded by the row and ``max_total``).

    ``on_retry(next_attempt, error, wait_s)`` is called before every retry (e.g. to log the attempt in the state log).

    Example:
        >>> from agentic_humanoids.common.errors import robot_fell, timeout_error
        >>> run_with_retry(lambda a: (None, robot_fell("down")), load_retry_policy()).attempts      # abort: no retry
        1
        >>> seen = []
        >>> _ = run_with_retry(lambda a: (None, timeout_error("slow")), load_retry_policy(), on_retry=lambda k, e, w: seen.append((k, e.code.value)))
        >>> seen
        [(1, 'TIMEOUT')]
    """
    import time

    sleep = sleep or time.sleep
    out = RetryOutcome()
    for attempt in range(max_total):
        value, err = fn(attempt)
        out.attempts = attempt + 1
        if err is None:
            out.value, out.error = value, None
            return out
        err = _with_attempt(err, attempt)
        out.errors.append(err)
        out.error, out.value = err, value
        again, wait = decide(policy, err, attempt)
        if not again:
            return out
        if on_retry is not None:
            on_retry(attempt + 1, err, wait)
        if wait > 0:
            sleep(wait)
            out.waited_s += wait
    return out
