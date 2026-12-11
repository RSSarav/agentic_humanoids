"""Gate verdicts, failure explanations, the retry guard and the gate log.

* R11 verifier rule (:func:`decide`): the cheapest correct sensor decides each gate (hand force / finger angles decide
  contact and grasp; geometry / FK decide position); visual / VLM judgements are secondary votes only, and a
  proprioceptive / tactile / geometric FAIL overrides any visual or VLM success.
* R6 REFLECT (:class:`FailureExplanation`): a failure goes to Claude as gate, measured value, threshold, what was
  already tried and the likely cause, not as a bare flag.
* R12 retry must change something (:class:`RetryGuard`): an identical retry is refused (fingerprint diff), per-gate
  caps, N identical failure codes on one gate -> escalate, a wall-clock budget per task. R2 BT / GaP split: the guard
  lets authored local recovery run without Claude until a gate budget is spent.
* R13 (:class:`GateLog`): every verdict with its measured values and thresholds, one JSON line each, for calibration.

Example:
    >>> g = decide("C4_closure", "grip", 1, Vote(source="inspire_finger_force", sensor_kind="tactile", passed=False, value=0.4),
    ...            [Vote(source="claude_image", sensor_kind="vlm", passed=True)], measured={"force_n": 0.4},
    ...            threshold={"min_force_n": 1.5}, failure_code="NO_CLOSURE_FORCE")
    >>> g.passed, g.overridden
    (False, False)
    >>> g2 = decide("C2_pregrasp", "reach", 1, Vote(source="claude_image", sensor_kind="vlm", passed=True),
    ...             [Vote(source="fk_palm_vs_reperceived_target", sensor_kind="geometric", passed=False, value=0.06)])
    >>> g2.passed, g2.overridden, g2.failure_code
    (False, True, 'PRIMARY_SENSOR_FAIL')
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import Field

from agentic_humanoids.schemas.base import AHModel
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.vocab import PRIMARY_SENSOR_KINDS, SensorKind

__all__ = ["Vote", "GateResult", "decide", "FailureExplanation", "RetryDecision", "RetryGuard", "GateLog", "StepFeedback",
           "summarize_history"]  # fmt: skip


class Vote(AHModel):
    """One verifier's verdict on a gate (deciding or secondary).

    Example:
        >>> Vote(source="inspire_finger_force", sensor_kind="tactile", passed=True, value=2.1).primary
        True
    """

    source: str
    sensor_kind: SensorKind
    passed: bool | None  # None: abstained / could not judge
    value: Any = None
    note: str = ""

    @property
    def primary(self) -> bool:
        """Proprioceptive / tactile / geometric (its FAIL overrides visual / VLM success).

        Example: see the class docstring.
        """
        return self.sensor_kind in PRIMARY_SENSOR_KINDS


class GateResult(AHModel):
    """A gate verdict (R6 / R11 / R13): which sensor decided, measured values vs thresholds, secondary votes.

    Example: see the module docstring.
    """

    gate_id: str
    node_id: str
    attempt: int = Field(ge=1)
    deciding: Vote
    secondary: list[Vote] = Field(default_factory=list)
    measured: dict[str, Any] = Field(default_factory=dict)
    threshold: dict[str, Any] = Field(default_factory=dict)
    passed: bool
    overridden: bool = False  # the deciding vote passed but a primary secondary vote failed (R11)
    failure_code: str | None = None
    explanation: str = ""
    stamp: float = Field(default_factory=time.time)


def decide(gate_id: str, node_id: str, attempt: int, deciding: Vote, secondary: list[Vote] | None = None,
           measured: dict[str, Any] | None = None, threshold: dict[str, Any] | None = None,
           failure_code: str | None = None, explanation: str = "") -> GateResult:  # fmt: skip
    """Apply the verifier rule (R11): the deciding vote decides, except that any primary (proprioceptive / tactile /
    geometric) FAIL among the votes overrides a pass; an abstaining deciding vote is a fail.

    Example: see the module docstring.
    """
    sec = list(secondary or [])
    primary_fail = [v for v in sec if v.primary and v.passed is False]
    passed = bool(deciding.passed) and not primary_fail
    overridden = bool(deciding.passed) and bool(primary_fail)
    code = None if passed else (failure_code or ("PRIMARY_SENSOR_FAIL" if overridden else "GATE_FAILED"))
    if overridden and not explanation:
        explanation = f"{deciding.source} said pass, overridden by {', '.join(v.source for v in primary_fail)} (R11)"
    return GateResult(gate_id=gate_id, node_id=node_id, attempt=attempt, deciding=deciding, secondary=sec,
                      measured=dict(measured or {}), threshold=dict(threshold or {}), passed=passed,
                      overridden=overridden, failure_code=code, explanation=explanation)  # fmt: skip


class FailureExplanation(AHModel):
    """R6 REFLECT: the structured failure Claude receives (short text via :meth:`to_text`).

    Example:
        >>> f = FailureExplanation(gate_id="C2_pregrasp", failure_code="ERROR_ABOVE_WINDOW", measured={"error_m": 0.18},
        ...                        threshold={"abort_m": 0.15}, tried=["ik_correct x1"], likely_cause="stance too far")
        >>> f.to_text()
        'FAIL C2_pregrasp [ERROR_ABOVE_WINDOW]: error_m=0.18 vs abort_m=0.15; tried: ik_correct x1; likely: stance too far'
    """

    gate_id: str
    failure_code: str
    measured: dict[str, Any] = Field(default_factory=dict)
    threshold: dict[str, Any] = Field(default_factory=dict)
    tried: list[str] = Field(default_factory=list)
    likely_cause: str = ""
    suggestion: str = ""

    @classmethod
    def from_gate(cls, g: GateResult, tried: list[str], likely_cause: str = "", suggestion: str = "") -> FailureExplanation:
        """From a failed :class:`GateResult`.

        Example:
            >>> g = decide("C0_target_fresh", "find", 2, Vote(source="head_rgbd_locate", sensor_kind="geometric", passed=False),
            ...            measured={"score": 0.2}, threshold={"min_confidence": 0.35}, failure_code="LOW_CONFIDENCE")
            >>> FailureExplanation.from_gate(g, ["detect", "colour"]).to_text()
            'FAIL C0_target_fresh [LOW_CONFIDENCE]: score=0.2 vs min_confidence=0.35; tried: detect, colour'
        """
        return cls(gate_id=g.gate_id, failure_code=g.failure_code or "GATE_FAILED", measured=g.measured, threshold=g.threshold,
                   tried=tried, likely_cause=likely_cause or g.explanation, suggestion=suggestion)  # fmt: skip

    def to_text(self, max_chars: int = 400) -> str:
        """One line for Claude, at most ``max_chars``.

        Example: see the class docstring.
        """
        m = ", ".join(f"{k}={v}" for k, v in self.measured.items())
        t = ", ".join(f"{k}={v}" for k, v in self.threshold.items())
        s = f"FAIL {self.gate_id} [{self.failure_code}]: {m}{' vs ' + t if t else ''}"
        if self.tried:
            s += f"; tried: {', '.join(self.tried)}"
        if self.likely_cause:
            s += f"; likely: {self.likely_cause}"
        if self.suggestion:
            s += f"; next: {self.suggestion}"
        return s[:max_chars]


class RetryDecision(AHModel):
    """:meth:`RetryGuard.check`'s answer: may this attempt run; if not, why; consult Claude / the user?

    Example:
        >>> RetryDecision(allowed=False, reason="identical retry", escalate=False, attempt=2).allowed
        False
    """

    allowed: bool
    reason: str = ""
    escalate: bool = False  # True: hand to Claude (gate budget spent) or the user (identical failures / budget)
    attempt: int = 1


class RetryGuard:
    """R12 retry rules for one task (thresholds from ``retries``).

    ``check(node, gate, fingerprint)`` before an attempt; ``record(...)`` after its gate verdict. Refused: a request
    whose fingerprint equals a failed one on the same node + gate (identical retry), more than ``max_tries_per_gate``
    attempts, past the wall clock. Escalate: ``identical_failures_escalate`` failure codes in a row on one gate, the
    budget spent, the wall clock. ``replan()`` counts Claude-level plan revisions against ``max_replans``.

    Example:
        >>> t = [0.0]; g = RetryGuard(TaskloopConfig(), clock=lambda: t[0])
        >>> g.check("reach", "C2_pregrasp", "aaa").allowed
        True
        >>> g.record("reach", "C2_pregrasp", "aaa", passed=False, failure_code="ERR")
        >>> d = g.check("reach", "C2_pregrasp", "aaa"); d.allowed, d.reason
        (False, 'identical retry: nothing changed since the failed attempt aaa (R12)')
        >>> g.record("reach", "C2_pregrasp", "bbb", passed=False, failure_code="ERR")
        >>> g.record("reach", "C2_pregrasp", "ccc", passed=False, failure_code="ERR")
        >>> d = g.check("reach", "C2_pregrasp", "ddd"); d.allowed, d.escalate
        (False, True)
        >>> t[0] = 1e4; g.check("other", "C0_target_fresh", "x").reason
        'wall-clock budget 900 s spent (10000 s)'
    """

    def __init__(self, cfg: TaskloopConfig, clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg, self.clock = cfg.retries, clock
        self.t0 = clock()
        self.attempts: dict[tuple[str, str], int] = {}
        self.failed: dict[tuple[str, str], set[str]] = {}
        self.codes: dict[tuple[str, str], list[str]] = {}
        self.replans = 0

    def elapsed_s(self) -> float:
        """Seconds since the task started.

        Example: see the class docstring.
        """
        return self.clock() - self.t0

    def check(self, node_id: str, gate_id: str, fingerprint: str) -> RetryDecision:
        """May the next attempt (with this request ``fingerprint``) run?

        Example: see the class docstring.
        """
        k = (node_id, gate_id)
        n = self.attempts.get(k, 0) + 1
        if self.elapsed_s() > self.cfg.wall_clock_s:
            return RetryDecision(allowed=False, escalate=True, attempt=n,
                                 reason=f"wall-clock budget {self.cfg.wall_clock_s:g} s spent ({self.elapsed_s():.0f} s)")
        codes = self.codes.get(k, [])
        m = self.cfg.identical_failures_escalate
        if len(codes) >= m and len(set(codes[-m:])) == 1:
            return RetryDecision(allowed=False, escalate=True, attempt=n, reason=f"{m} identical failures {codes[-1]} on {gate_id}")
        if n > self.cfg.max_tries_per_gate:
            return RetryDecision(allowed=False, escalate=True, attempt=n,
                                 reason=f"{gate_id} budget spent: {n - 1} of {self.cfg.max_tries_per_gate} tries")
        if fingerprint in self.failed.get(k, set()):
            return RetryDecision(allowed=False, attempt=n, reason=f"identical retry: nothing changed since the failed attempt {fingerprint} (R12)")
        return RetryDecision(allowed=True, attempt=n)

    def record(self, node_id: str, gate_id: str, fingerprint: str, passed: bool, failure_code: str | None = None) -> None:
        """Record an attempt's verdict.

        Example: see the class docstring.
        """
        k = (node_id, gate_id)
        self.attempts[k] = self.attempts.get(k, 0) + 1
        if passed:
            self.codes[k] = []
        else:
            self.failed.setdefault(k, set()).add(fingerprint)
            self.codes.setdefault(k, []).append(failure_code or "GATE_FAILED")

    def replan(self) -> bool:
        """Count one plan revision; False once ``max_replans`` is spent.

        Example:
            >>> g = RetryGuard(TaskloopConfig()); [g.replan() for _ in range(4)]
            [True, True, True, False]
        """
        self.replans += 1
        return self.replans <= self.cfg.max_replans


class GateLog:
    """R13: append every gate verdict (measured values + thresholds) to ``<run>/<logging.gate_log>`` as JSON lines.

    Example:
        >>> import tempfile
        >>> log = GateLog(Path(tempfile.mkdtemp()) / "gate_verdicts.jsonl")
        >>> log.write(decide("C3_contact", "grip", 1, Vote(source="inspire_finger_force", sensor_kind="tactile", passed=True)),
        ...           task="pick cup")
        >>> json.loads(log.path.read_text())["gate_id"], len(log.read())
        ('C3_contact', 1)
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def write(self, result: GateResult, **extra: Any) -> None:
        """Append one verdict (``extra``: task, graph version, motion id, ...). Non-finite numbers (NaN / Inf, e.g. a
        missing Inspire force channel) are written as ``null`` so every line is strict JSON.

        Example:
            >>> import tempfile
            >>> log = GateLog(Path(tempfile.mkdtemp()) / "g.jsonl")
            >>> log.write(decide("C3_contact", "grip", 1, Vote(source="f", sensor_kind="tactile", passed=False),
            ...                  measured={"force_n": float("nan"), "max": float("inf")}))
            >>> json.loads(log.path.read_text(), parse_constant=lambda c: 1 / 0)["measured"]
            {'force_n': None, 'max': None}
        """
        from agentic_humanoids.common.events import jsonable

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(jsonable({**result.model_dump(mode="json"), **extra}), default=str, allow_nan=False) + "\n")

    def read(self) -> list[dict[str, Any]]:
        """All verdicts so far.

        Example: see the class docstring.
        """
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]


class StepFeedback(AHModel):
    """R3 Inner Monologue: after every step Claude gets object / scene state and success / fail as SHORT text.

    Example:
        >>> StepFeedback(node_id="reach", tool="dc_motion", ok=True, text="palm 1.4 cm from the cup",
        ...              scene={"red cup": "(0.42, -0.10, 0.80) conf 0.91"}).to_text()
        'reach dc_motion OK: palm 1.4 cm from the cup | red cup: (0.42, -0.10, 0.80) conf 0.91'
    """

    node_id: str
    tool: str
    ok: bool
    text: str
    scene: dict[str, str] = Field(default_factory=dict)
    failure: FailureExplanation | None = None

    def to_text(self, max_chars: int = 400) -> str:
        """One line, at most ``max_chars`` (``context.step_text_max_chars``).

        Example: see the class docstring.
        """
        s = f"{self.node_id} {self.tool} {'OK' if self.ok else 'FAIL'}: {self.text}"
        if self.failure is not None:
            s += f" | {self.failure.to_text(max_chars)}"
        if self.scene:
            s += " | " + "; ".join(f"{k}: {v}" for k, v in self.scene.items())
        return s[:max_chars]


def summarize_history(steps: list[StepFeedback], cfg: TaskloopConfig) -> str:
    """R10 bounded context: the newest steps in full, older ones folded into a count line, within
    ``context.max_history_chars``.

    Example:
        >>> from agentic_humanoids.taskloop.config import ContextCfg
        >>> cfg = TaskloopConfig(context=ContextCfg(max_history_chars=200))
        >>> s = [StepFeedback(node_id=f"n{i}", tool="locate", ok=i % 2 == 0, text="x" * 40) for i in range(6)]
        >>> out = summarize_history(s, cfg); out.splitlines()[0], len(out) <= 200
        ('[4 earlier steps: 2 ok, 2 failed]', True)
    """
    c = cfg.context
    lines = [x.to_text(c.step_text_max_chars) for x in steps]
    kept: list[str] = []
    total = 0
    for ln in reversed(lines):
        if total + len(ln) + 1 > c.max_history_chars - 60:
            break
        kept.append(ln)
        total += len(ln) + 1
    kept.reverse()
    dropped = steps[: len(steps) - len(kept)]
    if dropped:
        ok = sum(1 for x in dropped if x.ok)
        kept.insert(0, f"[{len(dropped)} earlier steps: {ok} ok, {len(dropped) - ok} failed]")
    return "\n".join(kept)
