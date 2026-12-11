"""Wiring of the task loop into the live UI run (``scripts/real/ui_run.py``): which implementation of each Protocol a
run gets, the user-question card, and the no-stream executor of dry runs.

* :class:`UiUserAsker` (R9 KnowNo, ``ask_user``): a question card through the run's ``real.approval.ApprovalGate``
  (the page's approval card: the answer is typed in the note box, Approve sends it, Reject = no answer). The card is
  always shown (``always=True``), whatever the approval mode.
* :class:`NoStreamExecutor` / :class:`NoStreamHandActuator`: every motion / hand action still gets its always-asked
  approval card, but nothing is sent to the robot (dry runs, and real runs without ``--execute stream``).
* :func:`build_deps`: perception / state / generation / monitor from the tracks' live classes (``taskloop.stubs``
  until each track replaces its class), executor + hands = the live SONIC / Inspire classes only when streaming,
  Claude = :class:`~agentic_humanoids.taskloop.brain.ClaudeBrain` (``configs/llm.yaml``). Each live class gets the
  keyword arguments of :meth:`WiringContext.kwargs`.

Example:
    >>> import asyncio, tempfile, threading, time
    >>> from pathlib import Path
    >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
    >>> from agentic_humanoids.real.approval import ApprovalGate, write_answer
    >>> run = Path(tempfile.mkdtemp()); s = MemorySink()
    >>> g = ApprovalGate(EventEmitter(s, "r"), run, default_on=False, poll_s=0.01, ui_url="")
    >>> threading.Timer(0.05, lambda: write_answer(run, "a0", "approved", "the left one")).start()
    >>> asyncio.run(UiUserAsker(g).ask("Which bottle?", ["left", "right"]))
    'the left one'
    >>> s.events[0].kind, s.events[0].tool
    ('approval_request', 'ask_user')
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_humanoids.taskloop.brain import ClaudeBrain
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.interfaces import ExecutionResult, GeneratedMotion, HandCommand
from agentic_humanoids.taskloop.loop import LoopDeps

__all__ = ["UiUserAsker", "NoStreamExecutor", "NoStreamHandActuator", "WiringContext", "live_components", "make_brain", "build_deps"]


class UiUserAsker:
    """``UserAsker`` on the page's approval card (see the module docstring).

    Example: see the module docstring.
    """

    def __init__(self, approval: Any) -> None:
        self.approval = approval
        self.questions: list[str] = []

    async def ask(self, question: str, options: list[str] | None = None, evidence: dict[str, Any] | None = None) -> str | None:
        self.questions.append(question)
        details = {"question": question, "options": ", ".join(options) if options else None,
                   "evidence": (evidence or {}).get("evidence") if evidence else None,
                   "how to answer": "type the answer in the note box, then Approve (Reject = no answer). Nothing moves."}  # fmt: skip
        ok, note = await self.approval.ask_async("ask_user", {"question": question}, f"Claude asks: {question}", details, always=True)
        if not ok:
            return None
        return (note or "").strip() or ("yes" if not options else None)


class NoStreamExecutor:
    """``Executor`` that asks the always-shown approval card and streams nothing (``reason`` says why).

    Example:
        >>> import asyncio, tempfile, threading
        >>> from pathlib import Path
        >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
        >>> from agentic_humanoids.real.approval import ApprovalGate, write_answer
        >>> from agentic_humanoids.taskloop.interfaces import DCMotionSpec, ExportChecks
        >>> run = Path(tempfile.mkdtemp()); g = ApprovalGate(EventEmitter(MemorySink(), "r"), run, poll_s=0.01, ui_url="")
        >>> m = GeneratedMotion(motion_id="m1", spec=DCMotionSpec(text="step back"), npz_path="x.npz", fps=50, n_frames=50,
        ...                     checks=ExportChecks(ok=True))
        >>> threading.Timer(0.05, lambda: write_answer(run, "a0", "approved")).start()
        >>> r = asyncio.run(NoStreamExecutor(g, "dry run").approve_and_stream(m, "step back", {"moves_robot": True}))
        >>> r.approved, r.streamed, r.completed, r.note
        (True, False, True, 'dry run: approved, nothing streamed')
    """

    def __init__(self, approval: Any, reason: str = "dry run") -> None:
        self.approval, self.reason = approval, reason
        self.soft_stops: list[str] = []

    async def approve_and_stream(self, motion: GeneratedMotion, summary: str, details: dict[str, Any] | None = None,
                                 monitor: Any = None) -> ExecutionResult:  # fmt: skip
        if not motion.ok:
            return ExecutionResult(motion_id=motion.motion_id, approved=False, stop="export_refused", note="; ".join(motion.checks.messages))
        d = {**(details or {}), "moves_robot": True, "execution": f"{self.reason}: approving streams nothing to the robot"}
        ok, note = await self.approval.ask_async(motion.spec.kind if motion.source == "dreamcontrol" else "ik_correct",
                                                 {"motion_id": motion.motion_id}, f"({self.reason}) {summary}", d, always=True)  # fmt: skip
        if not ok:
            return ExecutionResult(motion_id=motion.motion_id, approved=False, stop="rejected", note=note)
        return ExecutionResult(motion_id=motion.motion_id, approved=True, streamed=False, completed=True,
                               note=f"{self.reason}: approved, nothing streamed", duration_s=motion.duration_s)  # fmt: skip

    async def soft_stop(self, reason: str) -> None:
        self.soft_stops.append(reason)


class NoStreamHandActuator:
    """``HandActuator`` with the always-shown card and no hand command (see :class:`NoStreamExecutor`).

    Example: see :class:`NoStreamExecutor` (same card, ``tool`` = ``hand``).
    """

    def __init__(self, approval: Any, reason: str = "dry run") -> None:
        self.approval, self.reason = approval, reason

    async def approve_and_act(self, cmd: HandCommand, summary: str) -> ExecutionResult:
        ok, note = await self.approval.ask_async("hand", cmd.model_dump(mode="json"), f"({self.reason}) {summary}",
                                                 {"moves_robot": True, "execution": f"{self.reason}: nothing sent to the hand"},
                                                 always=True)  # fmt: skip
        mid = f"hand_{cmd.hand}_{cmd.action}"
        if not ok:
            return ExecutionResult(motion_id=mid, approved=False, stop="rejected", note=note)
        return ExecutionResult(motion_id=mid, approved=True, completed=True, note=f"{self.reason}: nothing sent")


@dataclass
class WiringContext:
    """What a run gives the task loop's components. ``stream``: True only for a real run with ``--execute stream``.

    Example:
        >>> sorted(WiringContext(em=None, approval=None, run_dir=Path("."), stream=False).kwargs())
        ['approval', 'cfg', 'dry_run', 'em', 'hosts', 'link', 'run_dir']
    """

    em: Any
    approval: Any
    run_dir: Path
    stream: bool
    dry_run: bool = True
    hosts: dict[str, str] = field(default_factory=dict)
    link: Any = None
    cfg: TaskloopConfig = field(default_factory=TaskloopConfig)

    def kwargs(self) -> dict[str, Any]:
        """Keyword arguments every live class gets (the stubs accept ``**deps``).

        Example: see the class docstring.
        """
        return {"cfg": self.cfg, "em": self.em, "approval": self.approval, "run_dir": self.run_dir, "hosts": self.hosts,
                "link": self.link, "dry_run": self.dry_run}  # fmt: skip


def live_components(w: WiringContext) -> dict[str, Any]:
    """Perceiver, StateReader, MotionGenerator, Monitor: the tracks' live classes (``taskloop.stubs`` names).

    Example:
        >>> sorted(live_components(WiringContext(em=None, approval=None, run_dir=Path("."), stream=False)))
        ['generator', 'monitor', 'perceiver', 'state']
    """
    from agentic_humanoids.taskloop import stubs

    kw = w.kwargs()
    return {"perceiver": stubs.LivePerceiver(**kw), "state": stubs.LowstateReader(**kw),
            "generator": stubs.DreamControlGenerator(**kw), "monitor": stubs.SonicMonitor(**kw) if w.stream else None}  # fmt: skip


def make_brain() -> ClaudeBrain:
    """Claude through ``configs/llm.yaml`` (built on its first turn).

    Example:
        >>> make_brain().name
        'llm'
    """
    return ClaudeBrain()


def build_deps(w: WiringContext) -> LoopDeps:
    """All of a run's components (see the module docstring).

    Example:
        >>> d = build_deps(WiringContext(em=None, approval=None, run_dir=Path("."), stream=False))
        >>> type(d.executor).__name__, type(d.asker).__name__
        ('NoStreamExecutor', 'UiUserAsker')
    """
    from agentic_humanoids.taskloop import stubs

    c = live_components(w)
    if w.stream:
        kw = w.kwargs()
        executor, hands = stubs.SonicExecutor(**kw), stubs.InspireHandActuator(**kw)
    else:
        why = "dry run" if w.dry_run else "not streaming (--execute is not stream)"
        executor, hands = NoStreamExecutor(w.approval, why), NoStreamHandActuator(w.approval, why)
    return LoopDeps(perceiver=c["perceiver"], state=c["state"], generator=c["generator"], executor=executor, hands=hands,
                    asker=UiUserAsker(w.approval), brain=make_brain(), monitor=c["monitor"])  # fmt: skip
