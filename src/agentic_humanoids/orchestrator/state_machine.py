"""Orchestration state machine for API-3 (issue 078): explicit, data-driven, logged, with per-state timeouts,
a cancellation token and injected components (perceiver, agent, grounder, executor, clock).

```
OBSERVE -> PERCEIVE -> DECIDE -> GROUND -> VALIDATE -> EXECUTE_SKILL -> VERIFY -> DONE
                          |         |         |              |            |
                          +--> NEEDS_CLARIFICATION / ABORTED / ERROR (any state: TIMEOUT -> ERROR, cancel -> ABORTED)
```
``VERIFY`` loops back to ``GROUND`` while plan steps remain. ``TRANSITIONS`` is the single source of truth (tests
enumerate every edge). Each transition is appended to ``log`` as ``{from, to, t, dt, attempt, code}``; a retry inside a
state is logged by :meth:`StateMachine.note_retry` as ``{from: S, to: S, event: "retry", attempt: k, code, wait_s, dt: 0}``.

Example:
    >>> sorted(TRANSITIONS["DECIDE"])
    ['ABORTED', 'ERROR', 'GROUND', 'NEEDS_CLARIFICATION']
    >>> sm = StateMachine(clock=FakeClock())
    >>> sm.go("PERCEIVE"); sm.go("DECIDE"); sm.state, [e["to"] for e in sm.log]
    ('DECIDE', ['PERCEIVE', 'DECIDE'])
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from agentic_humanoids.common.errors import AHError, internal_error, timeout_error

__all__ = ["STATES", "TERMINAL", "TRANSITIONS", "StateMachine", "CancelToken", "FakeClock", "Clock", "EDGES"]

STATES = ("OBSERVE", "PERCEIVE", "DECIDE", "GROUND", "VALIDATE", "EXECUTE_SKILL", "VERIFY", "DONE",
          "NEEDS_CLARIFICATION", "ABORTED", "ERROR")  # fmt: skip
TERMINAL = ("DONE", "NEEDS_CLARIFICATION", "ABORTED", "ERROR")
_FAIL = ("ABORTED", "ERROR")
TRANSITIONS: dict[str, tuple[str, ...]] = {
    "OBSERVE": ("PERCEIVE",) + _FAIL,
    "PERCEIVE": ("DECIDE",) + _FAIL,
    "DECIDE": ("GROUND", "NEEDS_CLARIFICATION") + _FAIL,
    "GROUND": ("VALIDATE",) + _FAIL,
    "VALIDATE": ("EXECUTE_SKILL",) + _FAIL,
    "EXECUTE_SKILL": ("VERIFY",) + _FAIL,
    "VERIFY": ("DONE", "GROUND") + _FAIL,
    "DONE": (),
    "NEEDS_CLARIFICATION": (),
    "ABORTED": (),
    "ERROR": (),
}
#: every defined edge (for transition-coverage tests)
EDGES = [(a, b) for a, bs in TRANSITIONS.items() for b in bs]


class Clock:
    """Wall clock (``time.monotonic``).

    Example:
        >>> c = Clock(); c.now() <= c.now()
        True
    """

    def now(self) -> float:
        """Seconds.

        Example:
            >>> Clock().now() > 0
            True
        """
        return time.monotonic()


class FakeClock(Clock):
    """Manually advanced clock for tests.

    Example:
        >>> c = FakeClock(); c.advance(2.0); c.now()
        2.0
    """

    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def now(self) -> float:
        """Current fake time (seconds).

        Example:
            >>> FakeClock(2.5).now()
            2.5
        """
        return self.t

    def advance(self, dt: float) -> None:
        """Move time forward by ``dt`` seconds.

        Example:
            >>> c = FakeClock(1.0); c.advance(0.5); c.now()
            1.5
        """
        self.t += dt


@dataclass
class CancelToken:
    """Cooperative cancellation (checked at every transition).

    Example:
        >>> t = CancelToken(); t.cancel("user"); t.cancelled, t.reason
        (True, 'user')
    """

    cancelled: bool = False
    reason: str = ""

    def cancel(self, reason: str = "cancelled") -> None:
        """Request cancellation.

        Example:
            >>> t = CancelToken(); t.cancel(); t.cancelled, t.reason
            (True, 'cancelled')
        """
        self.cancelled, self.reason = True, reason


@dataclass
class StateMachine:
    """Transition bookkeeping: legal-edge check, timestamps, per-state durations, timeouts, cancellation.

    Args:
        clock: time source. timeouts_s: per-state budget (seconds; missing = no limit). cancel: token.
        on_transition: optional callback ``(entry)`` (e.g. a ``RunWriter.append_jsonl``).

    Example:
        >>> sm = StateMachine(clock=FakeClock(), timeouts_s={"PERCEIVE": 1.0})
        >>> sm.go("PERCEIVE"); sm.clock.advance(2.0); sm.check(), sm.state
        (True, 'ERROR')
    """

    clock: Clock = field(default_factory=Clock)
    timeouts_s: dict[str, float] = field(default_factory=dict)
    cancel: CancelToken = field(default_factory=CancelToken)
    on_transition: Callable[[dict[str, Any]], None] | None = None
    state: str = "OBSERVE"
    log: list[dict[str, Any]] = field(default_factory=list)
    error: Any = None

    def __post_init__(self) -> None:
        self.t0 = self.clock.now()
        self._entered = self.t0

    @property
    def terminal(self) -> bool:
        """True in DONE / NEEDS_CLARIFICATION / ABORTED / ERROR.

        Example:
            >>> StateMachine(clock=FakeClock()).terminal
            False
        """
        return self.state in TERMINAL

    def go(self, to: str, *, attempt: int = 0, code: str | None = None) -> None:
        """Transition (raises ``AHError(INTERNAL)`` on an undefined edge).

        Example:
            >>> sm = StateMachine(clock=FakeClock())
            >>> try:
            ...     sm.go("EXECUTE_SKILL")
            ... except AHError as e:
            ...     e.code.value
            'INTERNAL'
        """
        if to not in TRANSITIONS.get(self.state, ()):
            raise AHError(internal_error(f"illegal transition {self.state} -> {to}", stage="orchestrator"))
        now = self.clock.now()
        entry = {"from": self.state, "to": to, "t": round(now - self.t0, 6), "dt": round(now - self._entered, 6),
                 "attempt": attempt, "code": code}  # fmt: skip
        self.log.append(entry)
        if self.on_transition is not None:
            self.on_transition(entry)
        self.state, self._entered = to, now

    def note_retry(self, attempt: int, *, code: str | None = None, wait_s: float = 0.0) -> None:
        """Log retry ``attempt`` (1, 2, ...) of the current state (issue 079: attempt counter in the transition log).

        Example:
            >>> sm = StateMachine(clock=FakeClock()); sm.go("PERCEIVE"); sm.note_retry(1, code="PERCEPTION_FAILED", wait_s=0.5)
            >>> e = sm.log[-1]; e["event"], e["from"], e["to"], e["attempt"], e["code"]
            ('retry', 'PERCEIVE', 'PERCEIVE', 1, 'PERCEPTION_FAILED')
            >>> sm.durations()
            {'OBSERVE': 0.0}
        """
        now = self.clock.now()
        entry = {"from": self.state, "to": self.state, "t": round(now - self.t0, 6), "dt": 0.0, "attempt": int(attempt),
                 "code": code, "event": "retry", "wait_s": round(float(wait_s), 6)}  # fmt: skip
        self.log.append(entry)
        if self.on_transition is not None:
            self.on_transition(entry)

    def check(self) -> bool:
        """Apply cancellation / the current state's timeout; returns True if the machine moved to a terminal state.

        Example:
            >>> sm = StateMachine(clock=FakeClock()); sm.cancel.cancel(); sm.check(), sm.state
            (True, 'ABORTED')
        """
        if self.terminal:
            return True
        if self.cancel.cancelled:
            self.go("ABORTED", code="CANCELLED")
            return True
        lim = self.timeouts_s.get(self.state)
        if lim is not None and self.clock.now() - self._entered > lim:
            self.error = timeout_error(f"state {self.state} exceeded {lim:.1f} s", stage="orchestrator")
            self.go("ERROR", code="TIMEOUT")
            return True
        return False

    def durations(self) -> dict[str, float]:
        """Seconds spent per state (sum over visits).

        Example:
            >>> sm = StateMachine(clock=FakeClock()); sm.clock.advance(1.5); sm.go("PERCEIVE"); sm.durations()
            {'OBSERVE': 1.5}
        """
        out: dict[str, float] = {}
        for e in self.log:
            if e.get("event") == "retry":
                continue
            out[e["from"]] = round(out.get(e["from"], 0.0) + e["dt"], 6)
        return out

    def total_s(self) -> float:
        """Seconds since construction.

        Example:
            >>> StateMachine(clock=FakeClock()).total_s()
            0.0
        """
        return self.clock.now() - self.t0
