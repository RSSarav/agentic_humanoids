"""``SonicExecutor``: the task loop's :class:`~agentic_humanoids.taskloop.interfaces.Executor` -- approval card, then
SONIC streaming over the run's RobotLink, with the R8 monitors and a soft stop on a breach.

:meth:`SonicExecutor.approve_and_stream`, in order (nothing reaches the robot before step 4):

1. **Refusals without a card**: export checks failed (``motion.ok`` false: joint limits / speed / balance are a hard
   refusal); the reference folder changed since it was checked (sha256 digest in ``meta.json``); the motion does not
   start at the pose the controller holds (:class:`~.export.PoseTracker`, ``export.start_match_rad``: a jump would be
   commanded -- regenerate); no R8 runtime monitor (none passed and no ``reader`` to build a :class:`~.monitor.SonicMonitor`
   from), or no ``reference_q.npz`` for the tracking monitor (never streamed unwatched).
2. **Approval card, always asked**: ``ApprovalGate.ask_async(..., details={"moves_robot": True, ...}, always=True)``:
   shown even with approval mode off and never auto-approved (``real.approval``'s one rule). The card carries the
   text, target / palm goal / standoff, duration, checks, the generation host and the monitor thresholds. A rejection
   returns ``stop="rejected"`` with the user's note.
3. The controller runs in walk mode (``--input-type zmq_manager``), else ``stop="error"``, nothing sent.
4. Copy the folder to the robot (verified), then ``stream_motion.py --manager`` (or ``sonic_planner.py walk``). If
   ``stream_motion.py`` fails (non-zero rc, timeout, dropped ssh) the controller may already be playing the frames it
   got: soft stop, ``streamed=True`` (state unknown, treated as moved), ``stop="error"``.
5. Monitors (R8) at ``monitors.poll_hz`` until the motion's end + ``stream.end_margin_s``; a breach -> :meth:`soft_stop`
   -> ``stop="monitor"`` with the :class:`MonitorBreach`. Cancelling the call while the robot moves also soft-stops.
6. Completed: the tracker now holds the motion's last frame (a planner walk: the planner's standing pose).

Example (fake gate that rejects: no robot command is ever run):
    >>> import asyncio
    >>> from agentic_humanoids.taskloop.interfaces import DCMotionSpec, ExportChecks, GeneratedMotion
    >>> class Gate:
    ...     async def ask_async(self, tool, args, summary, details=None, always=False):
    ...         self.seen = (tool, details["moves_robot"], always); return False, "not now"
    >>> class NoLink:
    ...     async def run(self, *a, **k): raise AssertionError("must not touch the robot")
    >>> ex = SonicExecutor(NoLink(), Gate(), hosts={"AH_ROBOT_DIR": "/r", "AH_ROBOT_DEPLOY_DIR": "/d"})
    >>> bad = GeneratedMotion(motion_id="m1", spec=DCMotionSpec(text="x", kind="posture"), npz_path="", fps=50.0, n_frames=1,
    ...                       checks=ExportChecks(ok=False, messages=["joint speed 4.1 > 3.0 rad/s"]))
    >>> r = asyncio.run(ex.approve_and_stream(bad, "x")); r.approved, r.stop, r.note
    (False, 'export_refused', 'joint speed 4.1 > 3.0 rad/s')
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.real.bringup_config import BringupConfig
from agentic_humanoids.taskloop.config import TaskloopConfig, load_taskloop_config
from agentic_humanoids.taskloop.interfaces import ExecutionResult, GeneratedMotion
from agentic_humanoids.taskloop.motion.config import MotionTrackConfig, load_motion_config
from agentic_humanoids.taskloop.motion.export import PoseTracker, folder_digest
from agentic_humanoids.taskloop.motion.monitor import SonicMonitor, reference_q_path
from agentic_humanoids.taskloop.motion.transport import RobotTransport

__all__ = ["SonicExecutor", "card_details", "never_started"]

#: a robot command that failed this way never ran its body: argparse usage errors (exit 2), python cannot open the
#: script (exit 2), command not found / not executable (127 / 126)
_NEVER_STARTED = re.compile(r"(^usage: |: error: (argument |unrecognized arguments|the following arguments)|can't open file|"
                            r"command not found|No such file or directory|Permission denied)", re.M)  # fmt: skip


def never_started(r: Any) -> bool:
    """True when a failed robot command provably sent nothing: an argument-usage error, a missing script or a missing
    command (exit 2 / 126 / 127 with the matching message). The executor then leaves SONIC running instead of
    soft-stopping it: the robot is still standing, untouched (2026-12-11: ``sonic_planner.py release`` was not a
    command of the robot's copy, and every motion soft-stopped the robot before a frame was sent).

    Example:
        >>> from types import SimpleNamespace as R
        >>> err = "usage: sonic_planner.py [-h]\\nsonic_planner.py: error: argument cmd: invalid choice: 'release'"
        >>> never_started(R(rc=2, ok=False, timed_out=False, stderr=err, stdout=""))
        True
        >>> never_started(R(rc=1, ok=False, timed_out=False, stderr="Traceback ...", stdout=""))  # crashed while running
        False
        >>> never_started(R(rc=2, ok=False, timed_out=True, stderr=err, stdout=""))
        False
    """
    if r.ok or getattr(r, "timed_out", False) or r.rc not in (2, 126, 127):
        return False
    return bool(_NEVER_STARTED.search(f"{r.stderr or ''}\n{r.stdout or ''}"))

log = logging.getLogger("ah.taskloop.motion")


def card_details(motion: GeneratedMotion, meta: dict[str, Any], cfg: TaskloopConfig, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the approval card shows for ``motion`` (``moves_robot`` always True).

    Example:
        >>> from agentic_humanoids.taskloop.interfaces import DCMotionSpec, ExportChecks
        >>> m = GeneratedMotion(motion_id="m1", spec=DCMotionSpec(text="reach the cup", kind="reach", target_rb=(0.4, 0, 0.8)),
        ...                     npz_path="x.npz", fps=50.0, n_frames=300, checks=ExportChecks(ok=True, peak_joint_speed_rad_s=1.2))
        >>> d = card_details(m, {"palm_goal_rb": [0.33, 0, 0.8]}, TaskloopConfig()); d["moves_robot"], d["duration_s"], d["text"]
        (True, 6.0, 'reach the cup')
    """
    s = motion.spec
    mon = cfg.monitors
    d = {"moves_robot": True, "motion_id": motion.motion_id, "kind": s.kind, "source": motion.source, "text": s.text,
         "hand": s.hand, "grasp_type": s.grasp_type, "target_rb": s.target_rb, "goal_shift_rb": s.goal_shift_rb,
         "standoff_m": s.standoff_m, "palm_goal_rb": meta.get("palm_goal_rb"), "aim_rb": meta.get("aim_rb"),
         "walk": s.walk.model_dump() if s.walk else None, "explore": s.explore.model_dump() if s.explore else None,
         "duration_s": round(motion.duration_s, 2), "generation_host": motion.host, "gen_s": motion.gen_s,
         "export_checks": {"ok": motion.checks.ok, "peak_joint_speed_rad_s": motion.checks.peak_joint_speed_rad_s,
                           "max_joint_speed_rad_s": motion.checks.max_joint_speed_rad_s,
                           "joint_limit_violations": motion.checks.joint_limit_violations},
         "starts_from": meta.get("held_source"), "ik": meta.get("ik"),
         "monitors": {"tilt_deg": mon.tilt_deg, "unexpected_force_n": mon.unexpected_force_n,
                      "tracking_error_rad": mon.tracking_error_rad}}  # fmt: skip
    d.update(extra or {})
    d["moves_robot"] = True
    return {k: v for k, v in d.items() if v is not None}


class SonicExecutor:
    """Approval then SONIC streaming (module docstring).

    Args:
        link: the run's ``RobotLink``. gate: ``real.approval.ApprovalGate`` (anything with ``ask_async``).
        tracker: the :class:`~.export.PoseTracker` shared with the generator. hosts: ``configs/real/hosts.env`` values
        (default ``load_hosts()``). cfg / mc / bringup: configs (loaded when None). sleep / clock: injectable for tests.
        reader: the run's ``StateReader``; when a call passes no monitor, a :class:`~.monitor.SonicMonitor` on it is
        used (R8 never depends on the caller remembering one; without both the motion is refused).

    Example: see the module docstring.
    """

    def __init__(self, link: Any, gate: Any, *, tracker: PoseTracker | None = None, hosts: dict[str, str] | None = None,
                 cfg: TaskloopConfig | None = None, mc: MotionTrackConfig | None = None, bringup: BringupConfig | None = None,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep, clock: Callable[[], float] = time.monotonic,
                 reader: Any = None) -> None:  # fmt: skip
        from agentic_humanoids.real.config import load_hosts

        self.gate, self.cfg, self.mc = gate, cfg or load_taskloop_config(), mc or load_motion_config()
        self.hosts = load_hosts() if hosts is None else hosts
        self.tracker = tracker or PoseTracker.controller_default()
        self.transport = RobotTransport(link, self.hosts, self.mc, bringup)
        self.sleep, self.clock, self.reader = sleep, clock, reader
        self.soft_stops: list[dict[str, Any]] = []

    def _refuse(self, motion: GeneratedMotion, stop: str, note: str) -> ExecutionResult:
        log.warning("motion %s refused (%s): %s", motion.motion_id, stop, note)
        return ExecutionResult(motion_id=motion.motion_id, approved=False, stop=stop, note=note[:500])  # type: ignore[arg-type]

    async def approve_and_stream(self, motion: GeneratedMotion, summary: str, details: dict[str, Any] | None = None,
                                 monitor: Any = None) -> ExecutionResult:  # fmt: skip
        """See the module docstring. ``details["expect_contact"]``: the moving hand may touch (force monitor exempt).

        Example: see the module docstring; the full path: ``tests/unit/test_taskloop_motion.py``.
        """
        if not motion.ok:
            return self._refuse(motion, "export_refused", "; ".join(motion.checks.messages) or "export checks failed")
        try:
            meta = json.loads(Path(motion.meta_path or "").read_text())
        except (OSError, ValueError) as e:
            return self._refuse(motion, "error", f"meta.json unreadable: {e}")
        planner = motion.source == "sonic_planner"
        if not planner:
            ref = Path(meta["reference_dir"])
            if not ref.is_dir() or folder_digest(ref) != meta.get("reference_digest"):
                return self._refuse(motion, "error", "the reference folder changed since it was checked: regenerate")
            dev = float(np.abs(np.asarray(meta["start_q_mj"]) - np.asarray(self.tracker.held.q)).max())
            if dev > self.mc.export.start_match_rad:
                return self._refuse(motion, "error", f"motion starts {dev:.3f} rad from the pose the controller holds "
                                                     f"({self.tracker.held.source}): regenerate from the held pose")  # fmt: skip
            rq = reference_q_path(motion)
            if rq is None or not rq.exists():
                return self._refuse(motion, "error", f"no reference_q.npz ({rq}): the tracking monitor would be off; regenerate")
        if monitor is None and self.reader is not None:
            monitor = SonicMonitor(self.reader, self.cfg, self.mc, clock=self.clock)
        if monitor is None:
            return self._refuse(motion, "error", "no runtime monitor (R8): the executor has no state reader and none was passed")
        extra = dict(details or {})
        expect_contact = bool(extra.pop("expect_contact", False))
        card = card_details(motion, meta, self.cfg, extra)
        args = {"motion_id": motion.motion_id, "text": motion.spec.text, "kind": motion.spec.kind}
        ok, note = await self.gate.ask_async(f"taskloop_{motion.spec.kind}", args, summary, card, always=True)
        if not ok:
            return ExecutionResult(motion_id=motion.motion_id, approved=False, stop="rejected", note=note)
        logs: dict[str, str] = {"meta": str(motion.meta_path)}
        c_ok, c_msg = await self.transport.controller_ok()
        if not c_ok:
            return ExecutionResult(motion_id=motion.motion_id, approved=True, stop="error", note=c_msg, logs=logs)
        rdir = self.transport.remote_dir(motion.motion_id)
        src = Path(meta["walk_json"]).parent if planner else Path(meta["reference_dir"])
        cp_ok, cp_msg = await self.transport.copy_dir(src, rdir)
        logs["copy"] = cp_msg
        if not cp_ok:
            return ExecutionResult(motion_id=motion.motion_id, approved=True, stop="error", note=cp_msg, logs=logs)
        return await self._play(motion, meta, rdir, planner, monitor, expect_contact, logs)

    async def _play(self, motion: GeneratedMotion, meta: dict[str, Any], rdir: str, planner: bool, monitor: Any,
                    expect_contact: bool, logs: dict[str, str]) -> ExecutionResult:  # fmt: skip
        mid = motion.motion_id
        t0 = self.clock()
        task: asyncio.Task | None = None
        try:
            if planner:
                try:
                    await monitor.start(motion, expect_contact)
                except Exception as e:  # noqa: BLE001 - nothing sent yet: refuse
                    return ExecutionResult(motion_id=mid, approved=True, stop="error", note=f"monitor start failed: {e}"[:300], logs=logs)
                task = asyncio.create_task(self.transport.planner_walk(f"{rdir}/walk.json", float(meta["duration_s"]),
                                                                       log_path=f"{rdir}/odom.json"))  # fmt: skip
                end = None
            else:
                r = await self.transport.stream(rdir)
                logs["stream"] = f"{r.cmd_id}: rc {r.rc}"
                if never_started(r):  # usage error / missing script: nothing was sent, the robot stands untouched
                    log.error("stream command never started (no soft stop, SONIC still running): %s", r.cause())
                    return ExecutionResult(motion_id=mid, approved=True, streamed=False, stop="error", logs=logs,
                                           note=f"robot tool rejected the command, NOTHING was sent (robot untouched, SONIC still "
                                                f"running, not soft-stopped): {r.cause()}; Init's robot_tools check names the stale "
                                                f"tool")  # fmt: skip
                if not r.ok:  # the controller may already play what it got: stop it, and treat the robot as moved
                    await self.soft_stop(f"stream_motion.py failed: {r.cause()}")
                    return ExecutionResult(motion_id=mid, approved=True, streamed=True, stop="error", logs=logs,
                                           note=f"stream_motion.py failed (robot state unknown, soft-stopped): {r.cause()}")  # fmt: skip
                try:
                    await monitor.start(motion, expect_contact)
                except Exception as e:  # noqa: BLE001 - playing unwatched is not allowed
                    await self.soft_stop(f"monitor start failed: {e}")
                    return ExecutionResult(motion_id=mid, approved=True, streamed=True, stop="error", logs=logs,
                                           note=f"monitor start failed, soft-stopped: {e}"[:300])  # fmt: skip
                end = self.clock() - self.mc.stream.play_offset_s + motion.duration_s + self.mc.stream.end_margin_s
            dt = 1.0 / self.cfg.monitors.poll_hz
            while (task is not None and not task.done()) or (end is not None and self.clock() < end):
                br = await monitor.poll()
                if br is not None:
                    if task is not None:
                        task.cancel()
                    await self.soft_stop(f"monitor {br.monitor}: {br.detail}")
                    return ExecutionResult(motion_id=mid, approved=True, streamed=True, stop="monitor", breach=br,
                                           duration_s=round(self.clock() - t0, 2), logs=logs,
                                           note=f"{br.monitor} {br.value:g} > {br.threshold:g} at {br.t_s:.2f} s: {br.detail}")  # fmt: skip
                await self.sleep(dt)
            if task is not None:
                r = task.result()
                logs["walk"] = f"{r.cmd_id}: rc {r.rc}"
                if never_started(r):  # usage error / missing script: the walk was never sent
                    log.error("walk command never started (no soft stop, SONIC still running): %s", r.cause())
                    return ExecutionResult(motion_id=mid, approved=True, streamed=False, stop="error", logs=logs,
                                           note=f"sonic_planner.py rejected the walk command, NOTHING was sent (robot untouched, "
                                                f"SONIC still running, not soft-stopped): {r.cause()}")  # fmt: skip
                if not r.ok:
                    await self.soft_stop(f"sonic_planner.py walk failed: {r.cause()}")
                    return ExecutionResult(motion_id=mid, approved=True, streamed=True, stop="error",
                                           note=f"sonic_planner.py walk failed: {r.cause()}", logs=logs)  # fmt: skip
                self.tracker.reset(f"planner walk {mid}: the planner stands")
            else:
                self.tracker.hold(meta["final_q_mj"], meta["final_root_quat"], mid)
            return ExecutionResult(motion_id=mid, approved=True, streamed=True, completed=True, duration_s=round(self.clock() - t0, 2),
                                   logs=logs)  # fmt: skip
        except asyncio.CancelledError:
            if task is not None:
                task.cancel()
            await asyncio.shield(self.soft_stop(f"run cancelled while {mid} played"))
            raise
        finally:
            with contextlib.suppress(Exception):
                await monitor.stop()

    async def soft_stop(self, reason: str) -> None:
        """Send the breach stop (``stream.stop_on_breach``) over the link; the held pose goes back to the controller's
        standing pose (after Ctrl-C the controller ramps down and exits: Init again).

        Example: ``tests/unit/test_taskloop_motion.py`` (fake robot).
        """
        sent, msg = await self.transport.soft_stop()
        if not sent and self.mc.stream.stop_on_breach == "ctrl_c":  # link broken: the one-shot ssh of the UI's button
            from agentic_humanoids.real.robot_init import soft_stop as one_shot

            sent, msg = await one_shot(self.hosts, self.transport.bringup)
        self.soft_stops.append({"reason": reason, "sent": sent, "message": msg, "t": time.time()})
        log.warning("soft stop (%s): %s", reason, msg)
        self.tracker.reset(f"soft stop: {reason}")
