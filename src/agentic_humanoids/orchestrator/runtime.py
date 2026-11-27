"""Runtime protocol the orchestrator drives (``SimRuntime``) + the per-step recorder and segment result.

``execute_skill`` only talks to this protocol, so unit tests use :class:`~agentic_humanoids.orchestrator.fakes.KinematicRuntime`
(pure numpy) and real runs use :class:`~agentic_humanoids.orchestrator.isaac_runtime.IsaacButtonRuntime`
(SONIC + Isaac Lab + button wall, sonic env, one GPU).

Example:
    >>> rec = StepRecorder()
    >>> rec.append(time_s=0.02, segment=0, root_pos=np.zeros(3), root_quat=np.array([1.0, 0, 0, 0]), q=np.zeros(29),
    ...            button_travel=0.0, hand_tip=np.zeros((2, 3)), pressed=False)
    >>> rec.arrays()["root_pos"].shape
    (1, 3)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

from agentic_humanoids.frames import Pose
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["SegmentResult", "StepRecorder", "SimRuntime", "OnStep"]

#: per-step callback: (runtime, step_index_in_segment, state) -> optional replacement motion (hot-swap)
OnStep = Callable[[Any, int, dict], "CanonicalMotion | None"]


@dataclass
class SegmentResult:
    """Outcome of one executed reference segment.

    Attributes:
        name: segment label. steps: control steps run. start_step: global step index of the first one.
        terminated: SONIC termination (fall). ref_done: reference finished. contact_step: global step at the
        clip's contact frame (None if no contact frame). n_lead_in: tracker lead-in steps. swaps: hot-swaps done.
        wall_s: wall-clock seconds.

    Example:
        >>> r = SegmentResult("reach", steps=120, start_step=50, contact_step=110); r.terminated, r.contact_step - r.start_step
        (False, 60)
    """

    name: str
    steps: int = 0
    start_step: int = 0
    terminated: bool = False
    ref_done: bool = False
    contact_step: int | None = None
    n_lead_in: int = 0
    swaps: int = 0
    wall_s: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON view.

        Example:
            >>> SegmentResult("reach", steps=3).to_dict()["steps"]
            3
        """
        return {k: getattr(self, k) for k in ("name", "steps", "start_step", "terminated", "ref_done", "contact_step",
                                              "n_lead_in", "swaps", "wall_s", "info")}  # fmt: skip


class StepRecorder:
    """Append-only per-step arrays (orchestrator view; the tracker keeps its own telemetry).

    Example:
        >>> r = StepRecorder(); len(r)
        0
    """

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._rows)

    def append(self, **row: Any) -> None:
        """Add one row (same keys every call).

        Example:
            >>> r = StepRecorder(); r.append(a=1.0); len(r)
            1
        """
        self._rows.append(row)

    def arrays(self) -> dict[str, np.ndarray]:
        """Stack rows into arrays (empty dict if no rows).

        Example:
            >>> r = StepRecorder(); r.append(a=1.0); r.append(a=2.0); r.arrays()["a"].tolist()
            [1.0, 2.0]
        """
        if not self._rows:
            return {}
        return {k: np.asarray([r[k] for r in self._rows]) for k in self._rows[0]}

    def last(self) -> dict[str, Any] | None:
        """Most recent row.

        Example:
            >>> StepRecorder().last() is None
            True
        """
        return self._rows[-1] if self._rows else None


class SimRuntime(Protocol):
    """What API-2 needs from a simulator (button scene).

    Attributes: ``recorder`` (StepRecorder), ``step_s`` (control period, 0.02), ``detector_result()`` (dict),
    ``button`` (dict ``face_world, yaw`` or None). Optional: ``tracker_telemetry()`` (dict with ``ref_q``) for the
    tracking term of the error split; ``reference_frame()`` (``q``, ``root_pos``, ``root_quat`` of the reference tracked
    at the last step, or None) for ``execution.lead_in_from: reference`` (without it the lead-ins start at the measured
    state). Implementations: ``fakes.KinematicRuntime`` (CPU), ``isaac_runtime.IsaacButtonRuntime``.
    The method examples below use the CPU fake (``from agentic_humanoids.orchestrator.fakes import KinematicRuntime``).

    Example:
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
        >>> sim = KinematicRuntime(); sim.step_s, len(sim.recorder)
        (0.02, 0)
    """

    recorder: StepRecorder
    step_s: float

    def reset(self, seed: int, spawn_xy_yaw: tuple[float, float, float] | None = None) -> dict:
        """Reset the robot to the standing pose; returns the state dict.

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
            >>> sorted(KinematicRuntime().reset(0))[:2]
            ['q', 'root_pos']
        """
        ...

    def pelvis_pose(self) -> Pose:
        """Ground-truth pelvis pose (world).

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
            >>> KinematicRuntime().pelvis_pose().pos.tolist()
            [0.0, 0.0, 0.778]
        """
        ...

    def place_button(self, face_world, yaw: float) -> None:
        """Put the button cap rest face at ``face_world`` facing the robot (press direction yaw).

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
            >>> sim = KinematicRuntime(); sim.place_button([0.5, -0.2, 1.0], 0.0); sim.button["face_world"].tolist()
            [0.5, -0.2, 1.0]
        """
        ...

    def hold(self, seconds: float, name: str = "hold") -> SegmentResult:
        """Stand still (track a static pose) for ``seconds`` of sim time.

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
            >>> r = KinematicRuntime().hold(1.0); r.steps, r.terminated
            (50, False)
        """
        ...

    def execute(self, motion: CanonicalMotion, *, name: str, align: bool = True, time_scale: float = 1.0,
                lead_in_s: float | None = None, on_step: OnStep | None = None, max_s: float = 40.0,
                extra_hold_s: float = 1.0) -> SegmentResult:  # fmt: skip
        """Track ``motion`` (hot-swap) until it finished (+extra hold), the robot fell or ``max_s``.

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime, synthetic_press_clip
            >>> r = KinematicRuntime().execute(synthetic_press_clip(), name="reach"); r.ref_done, r.contact_step
            (True, 100)
        """
        ...

    def detector_result(self) -> dict:
        """Button detector summary since the last reset/place.

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
            >>> KinematicRuntime().detector_result()["success"]
            False
        """
        ...

    def save_telemetry(self, path: str) -> str | None:
        """Write telemetry (npz); returns the path (None when nothing was recorded).

        Example:
            >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
            >>> KinematicRuntime().save_telemetry("unused.npz") is None
            True
        """
        ...
