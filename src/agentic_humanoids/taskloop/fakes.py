"""Scripted fakes of every task-loop Protocol, for tests and dry runs: nothing touches a robot, a camera, a GPU or
an LLM. Each fake records its calls in ``calls`` and answers from a script you pass in.

Example:
    >>> import asyncio
    >>> from agentic_humanoids.taskloop.interfaces import DCMotionSpec, TargetObs
    >>> p = FakePerceiver(script={"cup": [None, TargetObs(phrase="cup", point_rb=(0.4, 0, 0.8), confidence=0.9,
    ...                                                       frame_id="f2", stamp=0.0)]})
    >>> asyncio.run(p.locate_rb("cup")).kind, asyncio.run(p.locate_rb("cup")).kind
    ('not_found', 'target')
    >>> gen, ex = FakeMotionGenerator(), FakeExecutor(answers=[True])
    >>> m = asyncio.run(gen.generate(DCMotionSpec(text="stand tall", kind="posture")))
    >>> r = asyncio.run(ex.approve_and_stream(m, "stand tall")); r.approved, r.completed, ex.calls[0]["moves_robot"]
    (True, True, True)
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.taskloop.interfaces import (DCMotionSpec, ExecutionResult, ExploreStep, ExportChecks, FeasibilityReport,
                                                   GeneratedMotion, Hand, HandCommand, LocationHypothesis, MonitorBreach,
                                                   NotFound, RobotStateObs, TargetObs, Vec3)  # fmt: skip

__all__ = ["FakePerceiver", "FakeStateReader", "FakeMotionGenerator", "FakeExecutor", "FakeHandActuator", "FakeMonitor",
           "FakeUserAsker"]  # fmt: skip


class FakePerceiver:
    """``script[phrase]``: results returned in order (``None`` = :class:`NotFound`); the last one repeats.

    Example: see the module docstring.
    """

    def __init__(self, script: dict[str, list[TargetObs | None]] | None = None,
                 hypotheses: list[LocationHypothesis] | None = None) -> None:  # fmt: skip
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self._hyp = list(hypotheses or [])
        self.calls: list[dict[str, Any]] = []

    async def locate_rb(self, phrase: str, method: str | None = None, depth_source: str | None = None,
                        min_score: float | None = None) -> TargetObs | NotFound:  # fmt: skip
        self.calls.append({"tool": "locate_rb", "phrase": phrase, "method": method, "depth_source": depth_source, "min_score": min_score})
        seq = self.script.get(phrase) or [None]
        r = seq.pop(0) if len(seq) > 1 else seq[0]
        return r if r is not None else NotFound(phrase=phrase, reason="fake: not in view", tried=[method or "detect"])

    async def hypotheses(self, phrase: str, history: list[ExploreStep]) -> list[LocationHypothesis]:
        self.calls.append({"tool": "hypotheses", "phrase": phrase, "n_history": len(history)})
        return list(self._hyp)

    async def visual_diff(self, before_frame_id: str | None, after_frame_id: str) -> str:
        self.calls.append({"tool": "visual_diff", "before": before_frame_id, "after": after_frame_id})
        return f"fake diff {before_frame_id} -> {after_frame_id}: view changed"


class FakeStateReader:
    """Returns ``states`` in order (the last repeats); default: zero pose, palms in front of the shoulders.

    Example:
        >>> import asyncio
        >>> asyncio.run(FakeStateReader().read()).palm("right")
        (0.3, -0.2, 0.9)
    """

    def __init__(self, states: list[RobotStateObs] | None = None) -> None:
        self.states = list(states or [RobotStateObs(stamp=0.0, q=[0.0] * 29, palm_rb={"left": (0.3, 0.2, 0.9), "right": (0.3, -0.2, 0.9)})])
        self.calls = 0

    async def read(self) -> RobotStateObs:
        self.calls += 1
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]


class FakeMotionGenerator:
    """Writes no file: returns a :class:`GeneratedMotion` with ``checks_ok`` export checks; ``feasible`` scripts R7.

    Example:
        >>> import asyncio
        >>> g = FakeMotionGenerator(checks_ok=False)
        >>> asyncio.run(g.ik_correct((0.03, 0, 0), "right")).source, g.calls[-1]["error_rb"]
        ('ik_correction', (0.03, 0, 0))
    """

    def __init__(self, checks_ok: bool = True, feasible: bool = True, fps: float = 50.0, n_frames: int = 100) -> None:
        self.checks_ok, self.feasible, self.fps, self.n_frames = checks_ok, feasible, fps, n_frames
        self.calls: list[dict[str, Any]] = []

    def _motion(self, spec: DCMotionSpec, source: str) -> GeneratedMotion:
        mid = f"m{len(self.calls)}"
        checks = ExportChecks(ok=self.checks_ok, messages=[] if self.checks_ok else ["fake: joint limit"],
                              joint_limit_violations=0 if self.checks_ok else 1)  # fmt: skip
        return GeneratedMotion(motion_id=mid, spec=spec, source=source, npz_path=f"fake/{mid}.npz", fps=self.fps,  # type: ignore[arg-type]
                               n_frames=self.n_frames, checks=checks, host="fake")  # fmt: skip

    async def feasibility(self, spec: DCMotionSpec, state: RobotStateObs | None = None) -> FeasibilityReport:
        self.calls.append({"tool": "feasibility", "spec": spec})
        return FeasibilityReport(ok=self.feasible, reachable=self.feasible, reasons=[] if self.feasible else ["fake: out of reach"])

    async def generate(self, spec: DCMotionSpec) -> GeneratedMotion:
        self.calls.append({"tool": "generate", "spec": spec})
        return self._motion(spec, "dreamcontrol")

    async def ik_correct(self, error_rb: Vec3, hand: Hand, base: GeneratedMotion | None = None,
                         state: RobotStateObs | None = None) -> GeneratedMotion:  # fmt: skip
        self.calls.append({"tool": "ik_correct", "error_rb": error_rb, "hand": hand})
        spec = base.spec if base is not None else DCMotionSpec(text="ik correction", kind="reach", hand=hand)
        return self._motion(spec, "ik_correction")


class FakeExecutor:
    """Approval answers in order (default approve); a motion with failed export checks is refused without a card;
    ``breach`` makes the stream stop on a monitor breach.

    Example: see the module docstring.
    """

    def __init__(self, answers: list[bool] | None = None, breach: MonitorBreach | None = None) -> None:
        self.answers, self.breach = list(answers or []), breach
        self.calls: list[dict[str, Any]] = []
        self.soft_stops: list[str] = []

    async def approve_and_stream(self, motion: GeneratedMotion, summary: str, details: dict[str, Any] | None = None,
                                 monitor: Any = None) -> ExecutionResult:  # fmt: skip
        if not motion.ok:
            self.calls.append({"motion_id": motion.motion_id, "summary": summary, "moves_robot": True, "card": False})
            return ExecutionResult(motion_id=motion.motion_id, approved=False, stop="export_refused",
                                   note="; ".join(motion.checks.messages))  # fmt: skip
        self.calls.append({"motion_id": motion.motion_id, "summary": summary, "moves_robot": True, "card": True, "details": details})
        ok = self.answers.pop(0) if self.answers else True
        if not ok:
            return ExecutionResult(motion_id=motion.motion_id, approved=False, stop="rejected", note="fake: rejected")
        if self.breach is not None:
            self.soft_stops.append(self.breach.monitor)
            return ExecutionResult(motion_id=motion.motion_id, approved=True, streamed=True, stop="monitor", breach=self.breach)
        return ExecutionResult(motion_id=motion.motion_id, approved=True, streamed=True, completed=True, duration_s=motion.duration_s)

    async def soft_stop(self, reason: str) -> None:
        self.soft_stops.append(reason)


class FakeHandActuator:
    """Approves every hand action unless ``answers`` says otherwise.

    Example:
        >>> import asyncio
        >>> asyncio.run(FakeHandActuator(answers=[False]).approve_and_act(HandCommand(hand="left", action="open"), "open")).stop
        'rejected'
    """

    def __init__(self, answers: list[bool] | None = None) -> None:
        self.answers = list(answers or [])
        self.calls: list[HandCommand] = []

    async def approve_and_act(self, cmd: HandCommand, summary: str) -> ExecutionResult:
        self.calls.append(cmd)
        ok = self.answers.pop(0) if self.answers else True
        mid = f"hand{len(self.calls)}"
        if not ok:
            return ExecutionResult(motion_id=mid, approved=False, stop="rejected")
        return ExecutionResult(motion_id=mid, approved=True, streamed=True, completed=True)


class FakeMonitor:
    """Returns ``breaches`` from :meth:`poll` in order (``None`` entries = all clear), then None.

    Example:
        >>> import asyncio
        >>> m = FakeMonitor([None, MonitorBreach(monitor="tilt", value=14.0, threshold=12.0, t_s=0.8)])
        >>> asyncio.run(m.poll()), asyncio.run(m.poll()).monitor, asyncio.run(m.poll())
        (None, 'tilt', None)
    """

    def __init__(self, breaches: list[MonitorBreach | None] | None = None) -> None:
        self.breaches = list(breaches or [])
        self.started: list[str] = []
        self.stopped = 0

    async def start(self, motion: GeneratedMotion, expect_contact: bool = False) -> None:
        self.started.append(motion.motion_id)

    async def poll(self) -> MonitorBreach | None:
        return self.breaches.pop(0) if self.breaches else None

    async def stop(self) -> None:
        self.stopped += 1


class FakeUserAsker:
    """Answers in order (default None = no answer).

    Example:
        >>> import asyncio
        >>> asyncio.run(FakeUserAsker(["the left one"]).ask("Which cup?", ["left", "right"]))
        'the left one'
    """

    def __init__(self, answers: list[str | None] | None = None) -> None:
        self.answers = list(answers or [])
        self.questions: list[str] = []

    async def ask(self, question: str, options: list[str] | None = None, evidence: dict[str, Any] | None = None) -> str | None:
        self.questions.append(question)
        return self.answers.pop(0) if self.answers else None
