"""The MEASURED robot for the UI's 3D view: ``<run>/state.jsonl`` rows from the run's read-only ``rt/lowstate`` stream.

Before this module a real run wrote no state rows at all, so the 3D view drew SONIC's G1 standing at ``q = 0``
(``ui.sim3d.standing_view``), never the robot's actual joint positions. A real run (``scripts/real/ui_run.py``) now
runs a :class:`MeasuredStateWriter` next to its work: every ``1 / hz`` s it takes the newest sample of a
:class:`~agentic_humanoids.real.lowstate_stream.LowstateStream` (no extra robot traffic: the task loop's own stream,
or for ``home`` / ``stand`` runs a read-only stream of its own) and appends one row with
:class:`~agentic_humanoids.common.events.StateSampler` (same file and format as a sim run):

* ``q``: the 29 measured joint angles (SDK order = MuJoCo order);
* ``root_quat_wxyz``: the IMU attitude with its yaw replaced by the heading change since the run started (leg odometry),
  so the view starts facing +x like ``robot_base``;
* ``root_pos``: xy from :class:`~agentic_humanoids.real.leg_odometry.LegOdometry` (0, 0 at the start), z = pelvis
  height over the lower foot sole (:func:`agentic_humanoids.real.capture.pelvis_pose_from_state`: feet on the floor);
* ``hand_q``: per hand 6 actuated Inspire finger angles (radians, register order) from the LAST finger-angle reading
  the run made anyway (the task loop's ``hand_angles`` reads, teed by :func:`attach_reader`; no extra Modbus reads);
  ``hand_src`` says where they came from; a hand never read is drawn open;
* ``source``: ``"rt/lowstate"``, ``tick``: the robot's tick of the sample.

Example (a fake stream: two samples, the second one with the knees bent):
    >>> import tempfile, json
    >>> from pathlib import Path
    >>> from agentic_humanoids.real.capture import dc_stance_q29
    >>> d = Path(tempfile.mkdtemp()); q = dc_stance_q29().tolist()
    >>> s = {"q": q, "imu_quat_wxyz": [1.0, 0, 0, 0], "tick": 1}
    >>> w = MeasuredStateWriter(d, lambda: s, hz=10.0, monotonic=iter([0.0, 0.1, 0.2]).__next__)
    >>> w.step(), w.step()                                   # the same tick twice: one row
    (True, False)
    >>> w.set_hands({"angles": {"right": [1, 1, 1, 1, 0, 0]}})           # closing 0..1 of the six fingers
    >>> s = {**s, "tick": 2}; w.step()
    True
    >>> rows = [json.loads(x) for x in (d / "state.jsonl").read_text().splitlines()]
    >>> [r["source"] for r in rows], rows[0]["root_pos"][2], rows[1]["hand_q"]["right"][:2], rows[1]["hand_src"]
    (['rt/lowstate', 'rt/lowstate'], 0.7784, [1.4381, 1.4381], 'right: Inspire angle read; left: no reading (drawn open)')
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

__all__ = ["closing_to_radians", "measured_pose", "MeasuredStateWriter", "attach_reader"]

SOURCE = "rt/lowstate"


def closing_to_radians(closing6: Any, cfg: Any = None) -> list[float] | None:
    """Inspire finger closing (6 values 0..1 in register order little, ring, middle, index, thumb bend, thumb rotation;
    ``perception.sensors`` ``hand_angles``: closing = 1 - register / 1000) -> 6 actuated joint radians
    (``sim.inspire_hand.registers_to_radians``). A missing / non-finite value takes the open preset's register
    (``open_registers``; the real ``hand_angles`` sensor never reports the thumb ROTATION, so that one always does);
    None when the input is not 6 values or none of them is finite.

    Example:
        >>> closing_to_radians([0, 0, 0, 0, 0, 1])                 # open fingers, thumb rotation register 0 (opposed)
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.1641]
        >>> closing_to_radians([1, 1, 1, 1, 0.5, None])            # thumb rotation not read: the open preset (opposed)
        [1.4381, 1.4381, 1.4381, 1.4381, 0.2932, 1.1641]
        >>> closing_to_radians([None] * 6), closing_to_radians([0.1] * 5)
        (None, None)
    """
    from agentic_humanoids.sim.inspire_hand import InspireHandConfig, registers_to_radians

    c = _closing_array(closing6)
    if c is None or not np.any(np.isfinite(c)):
        return None
    hc = cfg or InspireHandConfig.from_yaml()
    regs = np.where(np.isfinite(c), 1000.0 * (1.0 - np.clip(np.nan_to_num(c), 0.0, 1.0)), np.asarray(hc.open_registers, float))
    return [round(float(v), 4) for v in registers_to_radians(regs, hc)]


def _closing_array(closing6: Any) -> np.ndarray | None:
    """6 floats (None / non-numbers -> nan), or None when the input is not 6 values."""
    try:
        vals = list(closing6)
    except TypeError:
        return None
    if len(vals) != 6:
        return None
    out = []
    for v in vals:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(float("nan"))
    return np.asarray(out, float)


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])  # fmt: skip


def measured_pose(q29: Any, imu_quat_wxyz: Any, odo: Any = None) -> tuple[list[float], list[float]]:
    """``(root_pos, root_quat_wxyz)`` of the pelvis for one lowstate sample (module docstring): z from the feet on the
    floor, roll / pitch from the IMU, xy and yaw from ``odo`` (a :class:`~agentic_humanoids.real.leg_odometry.LegOdometry`,
    updated here; None = xy 0 and yaw 0).

    Example (DreamControl's stance, IMU turned 90 deg: without odometry the view still faces +x):
        >>> from agentic_humanoids.real.capture import dc_stance_q29
        >>> p, qw = measured_pose(dc_stance_q29(), [0.7071068, 0, 0, 0.7071068]); p, [round(v, 4) for v in qw]
        ([0.0, 0.0, 0.7784], [1.0, 0.0, 0.0, 0.0])
    """
    from agentic_humanoids.real.capture import pelvis_pose_from_state

    q, imu = np.asarray(q29, float).reshape(29), np.asarray(imu_quat_wxyz, float).reshape(4)
    pose, _ = pelvis_pose_from_state(q, imu)
    level = np.asarray(pose.quat, float)  # IMU attitude, yaw removed (wxyz)
    xy, yaw = np.zeros(2), 0.0
    if odo is not None:
        xy = np.asarray(odo.update(q, imu), float)
        yaw = float(odo.yaw)
    quat = _qmul(np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]), level)
    quat = quat / np.linalg.norm(quat)
    return ([round(float(xy[0]), 4) + 0.0, round(float(xy[1]), 4) + 0.0, round(float(pose.pos[2]), 4)],
            [round(float(v), 6) + 0.0 for v in quat])  # fmt: skip (+ 0.0: no -0.0 in the rows)


class MeasuredStateWriter:
    """Writes measured-robot rows to ``<run>/state.jsonl`` (module docstring).

    Args:
        run_dir: the run folder.
        sample: newest lowstate sample or None (``{"q", "imu_quat_wxyz", "tick"?, "stamp"?}``; e.g.
            ``lambda: stream.latest`` of a ``LowstateStream``). A sample whose ``tick`` (else ``stamp``) did not change
            is not written again.
        hz: rows per second (``configs/ui.yaml`` ``sim3d.measured.hz``).
        hands: keep the finger angles given to :meth:`set_hands` (False: fingers always drawn open).
        monotonic: clock of the rows' ``t_sim`` (seconds since the writer started).
        stream: an object with ``start()`` / ``aclose()`` (a ``LowstateStream``) this writer starts and, if ``owns_stream``,
            closes.

    Example: see the module docstring.
    """

    def __init__(self, run_dir: str | Path, sample: Callable[[], dict | None], *, hz: float = 10.0, hands: bool = True,
                 monotonic: Callable[[], float] = time.monotonic, stream: Any = None, owns_stream: bool = False) -> None:  # fmt: skip
        from agentic_humanoids.common.events import StateSampler
        from agentic_humanoids.real.leg_odometry import LegOdometry

        self.sample, self.hz, self.keep_hands, self.monotonic = sample, float(hz), bool(hands), monotonic
        self.stream, self.owns_stream = stream, owns_stream
        self.sampler = StateSampler(run_dir, hz=self.hz)
        self.odo = LegOdometry()
        self.hand_q: dict[str, list[float]] = {}
        self._unread: dict[str, list[str]] = {}
        self.n_rows = 0
        self.n_errors = 0
        self._t0: float | None = None
        self._last_key: Any = None
        self._task: asyncio.Task | None = None

    def set_hands(self, reading: dict[str, Any] | None) -> None:
        """Remember a finger-angle reading (``{"angles": {hand: [6 closing 0..1]}}``, the task loop's
        ``hands_from_suite`` format); a hand with no usable value keeps its previous angles, a missing value (the
        thumb rotation, never reported by the real sensor) takes the open preset and is named in ``hand_src``.

        Example: see the module docstring.
        """
        if not self.keep_hands or not isinstance(reading, dict):
            return
        from agentic_humanoids.sim.inspire_hand import REGISTERS

        for side, vals in (reading.get("angles") or {}).items():
            rad = closing_to_radians(vals)
            if side in ("left", "right") and rad is not None:
                self.hand_q[side] = rad
                c = _closing_array(vals)
                self._unread[side] = [r for r, v in zip(REGISTERS, c) if not np.isfinite(v)]

    def _hand_src(self) -> str:
        def one(s: str) -> str:
            if s not in self.hand_q:
                return f"{s}: no reading (drawn open)"
            miss = self._unread.get(s) or []
            return f"{s}: Inspire angle read" + (f" ({', '.join(miss)} not read: open preset)" if miss else "")

        return "; ".join(one(s) for s in ("right", "left"))

    def step(self) -> bool:
        """Write one row if the stream has a sample newer than the last one written; returns True when it did.

        Example: see the module docstring.
        """
        d = self.sample()
        if not d or d.get("q") is None or d.get("imu_quat_wxyz") is None:
            return False
        key = d.get("tick", d.get("stamp"))
        if key is not None and key == self._last_key:
            return False
        now = self.monotonic()
        if self._t0 is None:
            self._t0 = now
        root_pos, root_quat = measured_pose(d["q"], d["imu_quat_wxyz"], self.odo)
        q = [round(float(v), 5) for v in np.asarray(d["q"], float).reshape(29)]
        self.sampler.sample(now - self._t0, root_pos=root_pos, root_quat=root_quat, q=q, objects={}, attached=None,
                            source=SOURCE, tick=d.get("tick"), hand_q=dict(self.hand_q) or None, hand_src=self._hand_src())  # fmt: skip
        self._last_key = key
        self.n_rows += 1
        return True

    async def run(self) -> None:
        """Write rows at ``hz`` until cancelled; a failing row is logged and skipped (the view must never stop a run).

        Example: see :meth:`start`.
        """
        if self.stream is not None and hasattr(self.stream, "start"):
            self.stream.start()
        period = 1.0 / self.hz
        while True:
            try:
                self.step()
            except Exception as e:  # noqa: BLE001 - a bad sample must not end the run
                self.n_errors += 1
                if self.n_errors <= 3:
                    log.warning("measured state row skipped: %s: %s", type(e).__name__, e)
            await asyncio.sleep(period)

    def start(self) -> None:
        """Start :meth:`run` as a task (idempotent; needs a running event loop).

        Example:
            >>> import tempfile
            >>> async def demo():
            ...     w = MeasuredStateWriter(tempfile.mkdtemp(), lambda: None, hz=50.0); w.start()
            ...     await asyncio.sleep(0.05); await w.aclose(); return w.n_rows
            >>> asyncio.run(demo())
            0
        """
        if self._task is None:
            self._task = asyncio.create_task(self.run(), name="measured-state")

    async def aclose(self) -> None:
        """Stop writing (and close an owned stream); never raises.

        Example: see :meth:`start`.
        """
        t, self._task = self._task, None
        if t is not None and not t.done():
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        with contextlib.suppress(Exception):
            self.sampler.close()
        if self.owns_stream and self.stream is not None and hasattr(self.stream, "aclose"):
            with contextlib.suppress(Exception):
                await self.stream.aclose()


def attach_reader(writer: MeasuredStateWriter, reader: Any) -> str:
    """Point ``writer`` at the task loop's state reader (``taskloop.perceive.state.LowstateReader``): its lowstate
    source, when that is a ``LowstateStream`` (the bound ``read`` method), becomes the writer's sample (and stream), and
    its ``hands`` source is wrapped so every finger-angle reading the loop makes is also given to
    :meth:`MeasuredStateWriter.set_hands`. Returns what was shared (for the run log).

    Example:
        >>> import tempfile
        >>> class Stream:
        ...     latest = {"q": [0.0] * 29, "imu_quat_wxyz": [1, 0, 0, 0], "tick": 7}
        ...     async def read(self): return self.latest
        >>> class Reader:
        ...     def __init__(self): self.lowstate, self.hands = Stream().read, lambda: {"angles": {"left": [0] * 6}}
        >>> w, r = MeasuredStateWriter(tempfile.mkdtemp(), lambda: None), Reader()
        >>> attach_reader(w, r)
        'lowstate stream shared; hand angles teed'
        >>> _ = r.hands(); w.hand_q["left"][5], w.step()
        (0.0, True)
    """
    out = []
    st = getattr(getattr(reader, "lowstate", None), "__self__", None)
    if st is not None and hasattr(st, "latest"):
        writer.sample = lambda: st.latest
        writer.stream = st
        out.append("lowstate stream shared")
    else:
        out.append("no lowstate stream (nothing measured to draw)")
    h = getattr(reader, "hands", None)
    if h is not None and writer.keep_hands:
        if inspect.iscoroutinefunction(h):
            async def tee_async() -> Any:
                r = await h()
                writer.set_hands(r)
                return r

            reader.hands = tee_async
        else:
            def tee() -> Any:
                r = h()
                writer.set_hands(r)
                return r

            reader.hands = tee
        out.append("hand angles teed")
    return "; ".join(out)
