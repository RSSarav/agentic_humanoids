"""Stub implementations of the task-loop Protocols, to be filled in by the parallel tracks. Each raises
``NotImplementedError`` naming what it must reuse, so a half-wired loop fails loudly, never silently.

Reuse only general pieces (never the old press pipeline ``real/plan.py`` / ``real/executor.py`` / ``plan_task.py`` /
the ``dc_real_v1`` bank / ``g1_task.sh plan|go|run`` / HSV box detection):

* :class:`LivePerceiver` -> ``real.ask.Primitives`` (library perception entries: detect / segment / deproject / locate)
  on fresh head-camera frames (``real.head_camera``, frames older than ``stale_s`` refused), points in ``robot_base``.
* :class:`LowstateReader` -> the sensors registry (``library/sensors.yaml``: lowstate joints / IMU, Inspire force /
  angles) over the run's ``RobotLink``; palm points by FK + ``palm_centre_m`` of ``configs/real/inspire_hand_model.yaml``.
* :class:`DreamControlGenerator` -> motiongen API-1 live generation (host ``generation.host``: local trajgen env by
  default, or ssh to the ``generation.ssh`` hosts.env keys), ``motiongen/ik`` PyRoki for ``ik_correct`` (end-effector
  the Inspire palm point, hand mass ``wrist_extra_mass_kg``), adapter export + hard joint-limit / speed checks.
* :class:`SonicExecutor` / :class:`SonicMonitor` -> ``real.approval.ApprovalGate.ask_async`` with
  ``details["moves_robot"] = True`` (always asked), then the robot-side SONIC transport (``stream_motion.py --manager``,
  ``sonic_planner.py``; how ``scripts/real/g1_task.sh`` copies / streams) over ``RobotLink``, logged by ``run_log``;
  soft stop = ``real.robot_init.soft_stop`` (controller Ctrl-C path).

Example:
    >>> import asyncio
    >>> asyncio.run(LivePerceiver().locate_rb("cup"))
    Traceback (most recent call last):
    ...
    NotImplementedError: LivePerceiver.locate_rb: track perception (real.ask.Primitives on fresh head-camera frames)
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.taskloop.interfaces import (DCMotionSpec, ExecutionResult, ExploreStep, FeasibilityReport, GeneratedMotion,
                                                   Hand, HandCommand, LocationHypothesis, MonitorBreach, NotFound, RobotStateObs,
                                                   TargetObs, Vec3)  # fmt: skip

__all__ = ["LivePerceiver", "LowstateReader", "DreamControlGenerator", "SonicExecutor", "InspireHandActuator", "SonicMonitor",
           "UiUserAsker"]  # fmt: skip


def _todo(where: str, what: str) -> NotImplementedError:
    return NotImplementedError(f"{where}: {what}")


class LivePerceiver:
    """Perceiver stub (see the module docstring).

    Example: see the module docstring.
    """

    def __init__(self, **deps: Any) -> None:
        self.deps = deps

    async def locate_rb(self, phrase: str, method: str | None = None, depth_source: str | None = None,
                        min_score: float | None = None) -> TargetObs | NotFound:  # fmt: skip
        raise _todo("LivePerceiver.locate_rb", "track perception (real.ask.Primitives on fresh head-camera frames)")

    async def hypotheses(self, phrase: str, history: list[ExploreStep]) -> list[LocationHypothesis]:
        raise _todo("LivePerceiver.hypotheses", "track perception (Claude ranks likely locations from the head view)")

    async def visual_diff(self, before_frame_id: str | None, after_frame_id: str) -> str:
        raise _todo("LivePerceiver.visual_diff", "track perception (text diff of two frames' detections)")


class LowstateReader:
    """StateReader stub.

    Example:
        >>> import asyncio
        >>> asyncio.run(LowstateReader().read())
        Traceback (most recent call last):
        ...
        NotImplementedError: LowstateReader.read: track robot I/O (sensors registry over RobotLink + FK palm points)
    """

    def __init__(self, **deps: Any) -> None:
        self.deps = deps

    async def read(self) -> RobotStateObs:
        raise _todo("LowstateReader.read", "track robot I/O (sensors registry over RobotLink + FK palm points)")


class DreamControlGenerator:
    """MotionGenerator stub.

    Example:
        >>> import asyncio
        >>> asyncio.run(DreamControlGenerator().generate(DCMotionSpec(text="stand tall", kind="posture")))
        Traceback (most recent call last):
        ...
        NotImplementedError: DreamControlGenerator.generate: track motion (API-1 live DreamControl + adapter export checks)
    """

    def __init__(self, **deps: Any) -> None:
        self.deps = deps

    async def feasibility(self, spec: DCMotionSpec, state: RobotStateObs | None = None) -> FeasibilityReport:
        raise _todo("DreamControlGenerator.feasibility", "track motion (reachability / IK / joint limits before generating)")

    async def generate(self, spec: DCMotionSpec) -> GeneratedMotion:
        raise _todo("DreamControlGenerator.generate", "track motion (API-1 live DreamControl + adapter export checks)")

    async def ik_correct(self, error_rb: Vec3, hand: Hand, base: GeneratedMotion | None = None,
                         state: RobotStateObs | None = None) -> GeneratedMotion:  # fmt: skip
        raise _todo("DreamControlGenerator.ik_correct", "track motion (motiongen/ik PyRoki, Inspire palm end-effector)")


class SonicExecutor:
    """Executor stub.

    Example:
        >>> import asyncio
        >>> asyncio.run(SonicExecutor().soft_stop("test"))
        Traceback (most recent call last):
        ...
        NotImplementedError: SonicExecutor.soft_stop: track robot I/O (real.robot_init.soft_stop over RobotLink)
    """

    def __init__(self, **deps: Any) -> None:
        self.deps = deps

    async def approve_and_stream(self, motion: GeneratedMotion, summary: str, details: dict[str, Any] | None = None,
                                 monitor: Any = None) -> ExecutionResult:  # fmt: skip
        raise _todo("SonicExecutor.approve_and_stream", "track robot I/O (ApprovalGate.ask_async moves_robot=True, then SONIC stream)")

    async def soft_stop(self, reason: str) -> None:
        raise _todo("SonicExecutor.soft_stop", "track robot I/O (real.robot_init.soft_stop over RobotLink)")


class InspireHandActuator:
    """HandActuator stub.

    Example:
        >>> import asyncio
        >>> asyncio.run(InspireHandActuator().approve_and_act(HandCommand(hand="left", action="open"), "open"))
        Traceback (most recent call last):
        ...
        NotImplementedError: InspireHandActuator.approve_and_act: track robot I/O (approval card, then the Inspire hand command)
    """

    def __init__(self, **deps: Any) -> None:
        self.deps = deps

    async def approve_and_act(self, cmd: HandCommand, summary: str) -> ExecutionResult:
        raise _todo("InspireHandActuator.approve_and_act", "track robot I/O (approval card, then the Inspire hand command)")


class SonicMonitor:
    """Monitor stub.

    Example:
        >>> import asyncio
        >>> asyncio.run(SonicMonitor().poll())
        Traceback (most recent call last):
        ...
        NotImplementedError: SonicMonitor.poll: track robot I/O (IMU tilt, hand force, tracking error vs reference)
    """

    def __init__(self, **deps: Any) -> None:
        self.deps = deps

    async def start(self, motion: GeneratedMotion, expect_contact: bool = False) -> None:
        raise _todo("SonicMonitor.start", "track robot I/O (lowstate stream over RobotLink)")

    async def poll(self) -> MonitorBreach | None:
        raise _todo("SonicMonitor.poll", "track robot I/O (IMU tilt, hand force, tracking error vs reference)")

    async def stop(self) -> None:
        raise _todo("SonicMonitor.stop", "track robot I/O")


class UiUserAsker:
    """UserAsker stub.

    Example:
        >>> import asyncio
        >>> asyncio.run(UiUserAsker().ask("which cup?"))
        Traceback (most recent call last):
        ...
        NotImplementedError: UiUserAsker.ask: track loop/UI (question card in the live UI, long-poll answer)
    """

    def __init__(self, **deps: Any) -> None:
        self.deps = deps

    async def ask(self, question: str, options: list[str] | None = None, evidence: dict[str, Any] | None = None) -> str | None:
        raise _todo("UiUserAsker.ask", "track loop/UI (question card in the live UI, long-poll answer)")
