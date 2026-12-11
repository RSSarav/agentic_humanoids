"""R8 DoReMi / Code-as-Monitor runtime monitors while SONIC plays a motion: ``SonicMonitor`` (the task loop's
:class:`~agentic_humanoids.taskloop.interfaces.Monitor`).

Each :meth:`SonicMonitor.poll` reads one proprioceptive snapshot from the run's
:class:`~agentic_humanoids.taskloop.interfaces.StateReader` (``rt/lowstate`` joints / IMU, Inspire force) and checks,
with the thresholds of ``configs/taskloop.yaml`` ``monitors`` (R11: the cheapest correct sensor decides):

* **tilt** -- IMU roll / pitch magnitude above ``tilt_deg``;
* **force** -- an Inspire hand pressing harder than ``unexpected_force_n`` where no contact is expected (with
  ``expect_contact`` the moving hand is exempt, the other one is still watched);
* **tracking** -- the measured joints (``monitors.tracking_joints`` of ``configs/taskloop_motion.yaml``) farther than
  ``tracking_error_rad`` from the exported 50 Hz reference (``reference_q.npz``) at every reference time within
  ``tracking_window_s`` of now (stream latency tolerance). Not for planner walks (no joint reference).

Nothing is checked during the first ``grace_s``; a breach must hold for ``confirm_samples`` consecutive polls (one
glitch is not a breach). The executor soft-stops on a breach (``stream.stop_on_breach``) and returns the
:class:`~agentic_humanoids.taskloop.interfaces.MonitorBreach` as a structured failure (R6).

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.taskloop.config import TaskloopConfig
    >>> from agentic_humanoids.taskloop.interfaces import RobotStateObs
    >>> from agentic_humanoids.taskloop.motion.config import MotionTrackConfig
    >>> ref = np.zeros((100, 29))
    >>> s = RobotStateObs(stamp=0, q=[0.0] * 29, imu_rpy_rad=(0.3, 0.0, 0.0))
    >>> evaluate_sample(s, 1.0, ref, TaskloopConfig(), MotionTrackConfig()).monitor
    'tilt'
    >>> q = [0.0] * 29; q[25] = 0.5
    >>> evaluate_sample(RobotStateObs(stamp=0, q=q), 1.0, ref, TaskloopConfig(), MotionTrackConfig()).detail
    'joint 25 (right_elbow_joint) 0.50 rad from the reference'
    >>> f = RobotStateObs(stamp=0, q=[0.0] * 29, hand_force_n={"right": [0, 0, 0, 9.5, 0, 0]})
    >>> evaluate_sample(f, 1.0, ref, TaskloopConfig(), MotionTrackConfig()).monitor, evaluate_sample(f, 1.0, ref, TaskloopConfig(), MotionTrackConfig(), exempt_hand="right")
    ('force', None)
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.interfaces import GeneratedMotion, Hand, MonitorBreach, RobotStateObs
from agentic_humanoids.taskloop.motion.config import MotionTrackConfig

__all__ = ["SonicMonitor", "evaluate_sample", "JOINT_SETS"]

#: joint index sets of ``monitors.tracking_joints`` (MuJoCo order: 12 leg joints, 3 waist, 7 + 7 arm)
JOINT_SETS = {"all": list(range(29)), "arms_waist": list(range(12, 29)), "legs": list(range(12))}


def evaluate_sample(s: RobotStateObs, t_s: float, ref_q: np.ndarray | None, cfg: TaskloopConfig, mc: MotionTrackConfig,
                    exempt_hand: Hand | None = None) -> MonitorBreach | None:  # fmt: skip
    """The first monitor ``s`` breaches at reference time ``t_s`` (tilt, then force, then tracking), else None.

    Example: see the module docstring.
    """
    m = cfg.monitors
    tilt = s.tilt_deg()
    if tilt > m.tilt_deg:
        return MonitorBreach(monitor="tilt", value=round(tilt, 2), threshold=m.tilt_deg, t_s=round(t_s, 3), detail=f"IMU tilt {tilt:.1f} deg")
    for hand, f in s.hand_force_n.items():
        if hand == exempt_hand or not f:
            continue
        fm = float(max(f))
        if fm > m.unexpected_force_n:
            return MonitorBreach(monitor="force", value=round(fm, 2), threshold=m.unexpected_force_n, t_s=round(t_s, 3),
                                 detail=f"{hand} hand force {fm:.1f} N with no contact expected")  # fmt: skip
    if ref_q is not None and len(ref_q):
        idx = JOINT_SETS[mc.monitors.tracking_joints]
        w = mc.monitors.tracking_window_s
        a, b = int(np.floor((t_s - w) * 50.0)), int(np.ceil((t_s + w) * 50.0))
        a, b = max(0, min(a, len(ref_q) - 1)), max(0, min(b, len(ref_q) - 1))
        seg = ref_q[a:b + 1][:, idx]
        q = np.asarray(s.q, float)[idx]
        per = np.abs(seg - q[None])  # (frames, joints)
        best = int(np.argmin(per.max(axis=1)))
        err = float(per[best].max())
        if err > m.tracking_error_rad:
            j = idx[int(np.argmax(per[best]))]
            return MonitorBreach(monitor="tracking", value=round(err, 3), threshold=m.tracking_error_rad, t_s=round(t_s, 3),
                                 detail=f"joint {j} ({G1_JOINT_NAMES[j]}) {err:.2f} rad from the reference")  # fmt: skip
    return None


class SonicMonitor:
    """R8 monitor over a :class:`~agentic_humanoids.taskloop.interfaces.StateReader` (module docstring).

    ``start`` is called when the motion starts playing (the executor calls it right after ``stream_motion.py``
    returns, so the reference clock is set back by ``stream.play_offset_s``; for planner walks before the walk, with
    no reference).

    Example:
        >>> import asyncio
        >>> from agentic_humanoids.taskloop.fakes import FakeStateReader
        >>> from agentic_humanoids.taskloop.interfaces import DCMotionSpec, ExportChecks
        >>> t = [0.0]
        >>> mon = SonicMonitor(FakeStateReader([RobotStateObs(stamp=0, q=[0.0] * 29, imu_rpy_rad=(0.4, 0, 0))]),
        ...                    TaskloopConfig(), MotionTrackConfig(), clock=lambda: t[0])
        >>> walk = GeneratedMotion(motion_id="w", spec=DCMotionSpec(text="w", kind="walk"), source="sonic_planner",
        ...                        npz_path="w.json", fps=50.0, n_frames=100, checks=ExportChecks(ok=True))
        >>> asyncio.run(mon.start(walk)); asyncio.run(mon.poll()) is None     # inside grace_s
        True
        >>> t[0] = 1.0; asyncio.run(mon.poll()) is None, asyncio.run(mon.poll()).monitor   # confirmed on the 2nd sample
        (True, 'tilt')
    """

    def __init__(self, reader: Any, cfg: TaskloopConfig | None = None, mc: MotionTrackConfig | None = None, *,
                 clock: Callable[[], float] = time.monotonic) -> None:  # fmt: skip
        from agentic_humanoids.taskloop.config import load_taskloop_config
        from agentic_humanoids.taskloop.motion.config import load_motion_config

        self.reader, self.cfg, self.mc, self.clock = reader, cfg or load_taskloop_config(), mc or load_motion_config(), clock
        self.ref: np.ndarray | None = None
        self.t0: float | None = None
        self.exempt: Hand | None = None
        self.n_bad = 0
        self.samples = 0
        self.max_seen: dict[str, float] = {}

    async def start(self, motion: GeneratedMotion, expect_contact: bool = False) -> None:
        """Arm the monitor for ``motion`` (loads its joint reference)."""
        self.ref, self.n_bad, self.samples, self.max_seen = None, 0, 0, {}
        offset = 0.0
        if motion.source != "sonic_planner" and motion.meta_path:
            meta = json.loads(Path(motion.meta_path).read_text())
            p = Path(meta.get("reference_dir", "")).parents[1] / "reference_q.npz"
            if p.exists():
                self.ref = np.load(p)["q_mj"].astype(float)
            offset = self.mc.stream.play_offset_s
        self.exempt = motion.spec.hand if expect_contact else None
        self.t0 = self.clock() - offset

    async def poll(self) -> MonitorBreach | None:
        """One sample: a confirmed breach, or None."""
        if self.t0 is None:
            return None
        t = self.clock() - self.t0
        if t < self.cfg.monitors.grace_s:
            return None
        s: RobotStateObs = await self.reader.read()
        self.samples += 1
        self.max_seen["tilt_deg"] = max(self.max_seen.get("tilt_deg", 0.0), s.tilt_deg())
        b = evaluate_sample(s, t, self.ref, self.cfg, self.mc, self.exempt)
        if b is None:
            self.n_bad = 0
            return None
        self.n_bad += 1
        return b if self.n_bad >= self.mc.monitors.confirm_samples else None

    async def stop(self) -> None:
        """Disarm."""
        self.t0 = None
