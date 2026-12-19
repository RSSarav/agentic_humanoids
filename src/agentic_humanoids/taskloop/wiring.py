"""Wiring of the task loop into the live UI run (``scripts/real/ui_run.py``): which implementation of each Protocol a
run gets, the user-question card, and the no-stream executor of dry runs.

* :class:`UiUserAsker` (``ask_user``; used only when ``autonomy.ask_user`` is switched on, the default loop never
  asks): a question card through the run's ``real.approval.ApprovalGate`` (the page's approval card: the answer is
  typed in the note box, Approve sends it, Reject = no answer). The card is always shown (``always=True``), whatever
  the approval mode, and a sim run's auto-approve never answers it (``needs_answer=True``: an approval is not an
  answer; it waits for a person).
* :class:`NoStreamExecutor` / :class:`NoStreamHandActuator`: every motion / hand action still gets its always-asked
  approval card, but nothing is sent to the robot (dry runs, and real runs without ``--execute stream``).
* :func:`build_deps`: the live classes of the tracks:
  - perception ``perceive.LivePerceiver`` on the run's perception service (the UI server's models on the live head
    camera; a dry run's recorded / synthetic frame), with ``perceive.ClaudeHypothesisRanker`` for the first look;
  - state ``perceive.LowstateReader`` on ``real.lowstate_stream`` (``robot_io.lowstate: stream``, read-only, about
    25 Hz) or one ssh capture per read (``capture``), plus the Inspire hand sensors; a dry run reads a fixed standing
    state (labelled so);
  - generation ``motion.DreamControlGenerator`` (live DreamControl, own IK, export checks) with one
    ``motion.export.PoseTracker`` shared with the executor;
  - executor ``motion.SonicExecutor`` (always-asked card, then SONIC) with the state reader, so every streamed motion
    is monitored (``motion.SonicMonitor``), only when streaming; else :class:`NoStreamExecutor`;
  - hands ``taskloop.hands.InspireHandActuator`` only when streaming AND ``robot_io.hands_command`` (on by default;
    mapping confirmed 2026-12-07); else :class:`NoStreamHandActuator` with the reason on its card;
  - LiDAR ``taskloop.lidar.LidarCorridor`` (head MID-360, receive-only, posed with the state reader) on real runs
    with ``robot_io.lidar``: the ``lidar`` tool + a walk's measured displacement; None in a dry run;
  - Claude = :class:`~agentic_humanoids.taskloop.brain.ClaudeBrain` (``configs/llm.yaml``).
  Long-lived parts (the lowstate stream) are closed by :func:`aclose` at the run's end.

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

import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_humanoids.taskloop.brain import ClaudeBrain
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.interfaces import ExecutionResult, GeneratedMotion, HandCommand
from agentic_humanoids.taskloop.loop import LoopDeps

__all__ = ["UiUserAsker", "NoStreamExecutor", "NoStreamHandActuator", "WiringContext", "state_sources", "live_components", "make_brain",
           "build_deps", "aclose"]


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
        ok, note = await self.approval.ask_async("ask_user", {"question": question}, f"Claude asks: {question}", details, always=True,
                                                 needs_answer=True)  # fmt: skip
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
    perception: Any = None  # the run's perception service (real.ask HttpPerception / LocalPerception)
    loop_cfg: Any = None  # taskloop.loop_config.LoopConfig (loaded when None)
    closers: list[Any] = field(default_factory=list)  # async callables run by aclose()

    def kwargs(self) -> dict[str, Any]:
        """Keyword arguments every live class gets (the stubs accept ``**deps``).

        Example: see the class docstring.
        """
        return {"cfg": self.cfg, "em": self.em, "approval": self.approval, "run_dir": self.run_dir, "hosts": self.hosts,
                "link": self.link, "dry_run": self.dry_run}  # fmt: skip


def _loop_cfg(w: WiringContext) -> Any:
    if w.loop_cfg is None:
        from agentic_humanoids.taskloop.loop_config import load_loop_config

        w.loop_cfg = load_loop_config()
    return w.loop_cfg


#: the dry-run state: the controller's standing pose, upright (no robot is read)
def _standing_state() -> dict[str, Any]:
    from agentic_humanoids.taskloop.motion.export import PoseTracker

    q = list(PoseTracker.controller_default().held.q)
    return {"q": q, "dq": [0.0] * len(q), "imu_rpy": [0.0, 0.0, 0.0], "source": "dry run: standing pose, nothing read"}


def state_sources(w: WiringContext) -> tuple[Any, Any, str]:
    """``(lowstate source, hands source | None, description)`` for a run (module docstring).

    Example:
        >>> src, hands, how = state_sources(WiringContext(em=None, approval=None, run_dir=Path("."), stream=False))
        >>> len(src()["q"]), hands, how
        (29, None, 'dry run: standing pose, nothing read')
    """
    io = _loop_cfg(w).robot_io
    if w.dry_run or w.link is None:
        return _standing_state, None, "dry run: standing pose, nothing read"
    hands = None
    if io.hand_sensors:
        from agentic_humanoids.perception.sensors import SensorSuite
        from agentic_humanoids.perception.sensors.real import inspire_hands, real_sensor_context
        from agentic_humanoids.taskloop.hands import gripper_cfg
        from agentic_humanoids.taskloop.perceive.state import hands_from_suite

        # the profile's AH_HAND_LEFT / AH_HAND_RIGHT, as the hand actuator (a sim profile's hands are on 127.0.0.1)
        hand_io = inspire_hands(gripper_cfg(dict(w.hosts) or None))
        hands = hands_from_suite(SensorSuite(real_sensor_context(None, hands=hand_io, camera_stream=False)))
    if io.lowstate == "stream":
        from agentic_humanoids.real.lowstate_stream import LowstateStream, stream_command

        cmd = stream_command(w.hosts, io.stream_hz)
        if cmd is None:
            raise RuntimeError("robot_io.lowstate=stream needs AH_ROBOT_DIR, AH_ROBOT_SIM_PY and AH_ROBOT_IFACE in configs/real/hosts.env")
        st = LowstateStream(w.link, cmd, max_age_s=io.stream_max_age_s, first_sample_timeout_s=io.first_sample_timeout_s)
        w.closers.append(st.aclose)
        return st.read, hands, f"rt/lowstate stream ({io.stream_hz:g} Hz, read-only)"
    from agentic_humanoids.common.runs import repo_root
    from agentic_humanoids.taskloop.perceive.state import capture_lowstate_source

    return capture_lowstate_source(repo_root() / "runs/real", env=dict(w.hosts) or None), hands, "rt/lowstate ssh capture per read"


def live_components(w: WiringContext, backend: Any = None) -> dict[str, Any]:
    """Perceiver, StateReader, MotionGenerator, Monitor and the shared pose tracker of a run (module docstring).

    Example:
        >>> from agentic_humanoids.taskloop.motion.backends import InprocBackend
        >>> c = live_components(WiringContext(em=None, approval=None, run_dir=Path("."), stream=False), backend=InprocBackend())
        >>> sorted(c), type(c["perceiver"]).__name__, c["monitor"], c["lidar"]
        (['generator', 'lidar', 'monitor', 'perceiver', 'state', 'state_how', 'tracker'], 'LivePerceiver', None, None)
    """
    from agentic_humanoids.taskloop.motion.export import PoseTracker
    from agentic_humanoids.taskloop.motion.generator import DreamControlGenerator
    from agentic_humanoids.taskloop.motion.monitor import SonicMonitor
    from agentic_humanoids.taskloop.perceive.hypotheses import ClaudeHypothesisRanker
    from agentic_humanoids.taskloop.perceive.locate import LivePerceiver
    from agentic_humanoids.taskloop.perceive.state import LowstateReader

    lowstate, hands, how = state_sources(w)
    state = LowstateReader(lowstate, hands, source=how)
    from agentic_humanoids.taskloop.perceive.config import load_perceive_config
    from agentic_humanoids.taskloop.perceive.vlm_locate import ClaudeBoxLocator

    pcfg = load_perceive_config()  # configs/taskloop_perceive.yaml (incl. vlm_locate: scores, timeout, grid)
    ranker = vlm = None
    with contextlib.suppress(Exception):  # no LLM configured: no hypotheses, no Claude box (doubt then needs another viewpoint)
        ranker = ClaudeHypothesisRanker.from_settings()
    if ranker is not None:  # the same LLM backend draws the VLM-fallback box (locate method=claude)
        vlm = ClaudeBoxLocator(ranker.backend, pcfg.vlm_locate)
    perceiver = LivePerceiver(w.perception, state, w.cfg, pcfg=pcfg, ranker=ranker, run_dir=w.run_dir, vlm=vlm)
    tracker = PoseTracker.controller_default()
    generator = DreamControlGenerator(w.cfg, tracker=tracker, hosts=dict(w.hosts) or None, out_dir=w.run_dir / "motions",
                                      run_tag=None, **({"backend": backend} if backend is not None else {}))  # fmt: skip
    monitor = SonicMonitor(state, w.cfg) if w.stream else None
    lidar = None
    sim = (w.hosts or {}).get("AH_ROBOT_KIND") == "sim"  # the sim robot has no LiDAR: no lidar tool
    if not w.dry_run and not sim and w.link is not None and _loop_cfg(w).robot_io.lidar:  # receive-only; a read failure is a failed tool result
        from agentic_humanoids.taskloop.lidar import LidarCorridor

        lidar = LidarCorridor(hosts=dict(w.hosts) or None, state=state)
    return {"perceiver": perceiver, "state": state, "state_how": how, "generator": generator, "monitor": monitor, "tracker": tracker,
            "lidar": lidar}  # fmt: skip


def make_brain(cfg: TaskloopConfig | None = None) -> ClaudeBrain:
    """Claude through ``configs/llm.yaml`` (built on its first turn); ``cfg`` decides the system prompt
    (``autonomy.ask_user``: off = the prompt never mentions asking).

    Example:
        >>> make_brain().name, "ask_user" in make_brain().system
        ('llm', False)
    """
    return ClaudeBrain(cfg=cfg)


def build_deps(w: WiringContext, backend: Any = None) -> LoopDeps:
    """All of a run's components (see the module docstring). ``backend``: an API-1 backend override (tests).

    Example:
        >>> from agentic_humanoids.taskloop.motion.backends import InprocBackend
        >>> d = build_deps(WiringContext(em=None, approval=None, run_dir=Path("."), stream=False), backend=InprocBackend())
        >>> type(d.executor).__name__, type(d.hands).__name__, type(d.asker).__name__, type(d.perceiver).__name__
        ('NoStreamExecutor', 'NoStreamHandActuator', 'UiUserAsker', 'LivePerceiver')
    """
    c = live_components(w, backend)
    if w.stream:
        from agentic_humanoids.taskloop.motion.executor import SonicExecutor

        executor = SonicExecutor(w.link, w.approval, tracker=c["tracker"], hosts=dict(w.hosts) or None, cfg=w.cfg, reader=c["state"])
        if _loop_cfg(w).robot_io.hands_command:
            from agentic_humanoids.taskloop.hands import InspireHandActuator

            hands: Any = InspireHandActuator(w.approval, dict(w.hosts) or None, squeeze_settle_s=_loop_cfg(w).pick.squeeze_settle_s)
        else:
            hands = NoStreamHandActuator(w.approval, "hand commands off (robot_io.hands_command: false in configs/taskloop_loop.yaml)")
    else:
        why = "dry run" if w.dry_run else "not streaming (--execute is not stream)"
        executor, hands = NoStreamExecutor(w.approval, why), NoStreamHandActuator(w.approval, why)
    return LoopDeps(perceiver=c["perceiver"], state=c["state"], generator=c["generator"], executor=executor, hands=hands,
                    asker=UiUserAsker(w.approval), brain=make_brain(w.cfg), monitor=c["monitor"], lidar=c.get("lidar"))  # fmt: skip


async def aclose(w: WiringContext) -> None:
    """Close the run's long-lived parts (the lowstate stream); never raises.

    Example:
        >>> import asyncio
        >>> asyncio.run(aclose(WiringContext(em=None, approval=None, run_dir=Path("."), stream=False)))
    """
    while w.closers:
        fn = w.closers.pop()
        with contextlib.suppress(Exception):
            await fn()
