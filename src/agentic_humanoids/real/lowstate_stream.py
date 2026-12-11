"""Streaming, read-only ``rt/lowstate`` over the run's :class:`~agentic_humanoids.real.robot_link.RobotLink`.

The robot runs ``scripts/real/robot/lowstate_stream.py`` (installed by ``g1_task.sh setup``), which prints ``AH_LS_READY``
and then one ``AH_LS {json}`` line per sample (about 25 Hz). :class:`LowstateStream` keeps the newest sample, stamped
with the **arrival time on this machine** (the robot's clock is not trusted), and serves it as a state *source* for
``taskloop.perceive.state.LowstateReader``. This is the source both perception and the runtime monitors (R8) read:
one ssh ``capture-lowstate`` per read takes seconds, more than the monitors' ``max_state_age_s``.

Lifecycle: the reader task starts on the first :meth:`LowstateStream.read` (or :meth:`start`) and ends on
:meth:`aclose` (the run's end: ``taskloop.wiring.aclose``), or when the link closes. :meth:`read` raises
``RuntimeError`` when no sample has arrived within ``first_sample_timeout_s``, when the newest sample is older than
``max_age_s``, or after the stream ended; the reader reports that as a stale / missing state (a monitor breach while a
motion plays, a refused perception otherwise). Nothing here commands the robot.

Example (a stand-in for the link; no robot):
    >>> import asyncio, contextlib
    >>> class FakeStream:
    ...     def __init__(self, lines): self.lines = lines
    ...     def __aiter__(self): return self._it()
    ...     async def _it(self):
    ...         for l in self.lines:
    ...             yield l
    ...         await asyncio.sleep(10)
    >>> class FakeLink:
    ...     @contextlib.asynccontextmanager
    ...     async def stream_lines(self, cmd, step=None, keep_all=True):
    ...         yield FakeStream(["AH_LS_READY", 'AH_LS {"q": [0.1], "imu_rpy": [0, 0, 0], "tick": 7}'])
    >>> async def demo():
    ...     s = LowstateStream(FakeLink(), "python3 lowstate_stream.py eth0", clock=lambda: 100.0)
    ...     d = await s.read()
    ...     await s.aclose()
    ...     return d["q"], d["tick"], d["stamp"], s.n_samples
    >>> asyncio.run(demo())
    ([0.1], 7, 100.0, 1)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shlex
import time
from typing import Any, Callable

__all__ = ["LowstateStream", "stream_command", "PREFIX", "READY"]

log = logging.getLogger(__name__)

PREFIX = "AH_LS "
READY = "AH_LS_READY"


def stream_command(hosts: dict[str, str], hz: float = 25.0, max_s: float = 3600.0) -> str | None:
    """The robot-side command for ``hosts`` (``configs/real/hosts.env`` keys ``AH_ROBOT_DIR``, ``AH_ROBOT_SIM_PY``,
    ``AH_ROBOT_IFACE``, ``AH_ROBOT_CYCLONEDDS_HOME``); None when one of the first three is missing.

    Example:
        >>> stream_command({"AH_ROBOT_DIR": "/home/u/ah", "AH_ROBOT_SIM_PY": "/py", "AH_ROBOT_IFACE": "eth0",
        ...                 "AH_ROBOT_CYCLONEDDS_HOME": "/cdds"})
        'CYCLONEDDS_HOME=/cdds /py /home/u/ah/ah_tools/lowstate_stream.py eth0 --hz 25 --max-s 3600'
        >>> stream_command({}) is None
        True
    """
    d, py, iface = hosts.get("AH_ROBOT_DIR"), hosts.get("AH_ROBOT_SIM_PY"), hosts.get("AH_ROBOT_IFACE")
    if not (d and py and iface):
        return None
    env = f"CYCLONEDDS_HOME={shlex.quote(hosts['AH_ROBOT_CYCLONEDDS_HOME'])} " if hosts.get("AH_ROBOT_CYCLONEDDS_HOME") else ""
    return f"{env}{shlex.quote(py)} {shlex.quote(d.rstrip('/') + '/ah_tools/lowstate_stream.py')} {shlex.quote(iface)} --hz {hz:g} --max-s {max_s:g}"


class LowstateStream:
    """Newest ``rt/lowstate`` sample from a streaming robot-side reader (module docstring).

    Args:
        link: the run's ``RobotLink`` (anything with an async-context ``stream_lines(cmd, step=, keep_all=)``).
        cmd: the robot-side command (:func:`stream_command`).
        max_age_s: a sample older than this (arrival clock) is refused by :meth:`read`.
        first_sample_timeout_s: how long :meth:`read` waits for the first sample after the start.
        clock: the arrival clock (wall clock; ``RobotStateObs.stamp`` uses the same).

    Example: see the module docstring.
    """

    def __init__(self, link: Any, cmd: str, *, max_age_s: float = 0.5, first_sample_timeout_s: float = 15.0,
                 clock: Callable[[], float] = time.time) -> None:  # fmt: skip
        self.link, self.cmd, self.max_age_s, self.first_timeout_s, self.clock = link, cmd, max_age_s, first_sample_timeout_s, clock
        self.latest: dict[str, Any] | None = None
        self.n_samples = 0
        self.n_bad = 0
        self.ended: str | None = None  # why the stream ended (None while it runs or before it starts)
        self.waiting: str = ""  # the last AH_LS_WAIT line (robot up, no lowstate)
        self._task: asyncio.Task | None = None
        self._first = asyncio.Event()

    def start(self) -> None:
        """Start the reader task (idempotent; needs a running event loop).

        Example: see the module docstring (``read`` starts it).
        """
        if self._task is None:
            self._first = asyncio.Event()
            self._task = asyncio.create_task(self._run(), name="lowstate-stream")

    async def _run(self) -> None:
        try:
            async with self.link.stream_lines(self.cmd, step="lowstate_stream", keep_all=False) as s:
                async for line in s:
                    if line.startswith(PREFIX):
                        try:
                            d = json.loads(line[len(PREFIX):])
                        except ValueError:
                            self.n_bad += 1
                            continue
                        d["robot_t"] = d.pop("t", None)
                        d["stamp"] = self.clock()
                        d["source"] = "rt/lowstate (stream)"
                        self.latest = d
                        self.n_samples += 1
                        self._first.set()
                    elif line.startswith("AH_LS_WAIT"):
                        self.waiting = line
            self.ended = "the robot-side reader exited" + (f" ({self.waiting})" if self.waiting else "")
        except asyncio.CancelledError:
            self.ended = "closed"
            raise
        except Exception as e:  # noqa: BLE001 - reported through read()
            self.ended = f"{type(e).__name__}: {e}"[:300]
            log.warning("lowstate stream ended: %s", self.ended)
        finally:
            self._first.set()  # wake a read() waiting for the first sample

    async def read(self) -> dict[str, Any]:
        """The newest sample (``q``, ``dq``, ``tau``, ``imu_quat_wxyz``, ``imu_rpy``, ``tick``, ``stamp``, ``source``);
        raises ``RuntimeError`` when there is none in time, it is older than ``max_age_s``, or the stream ended.

        Example: see the module docstring.
        """
        self.start()
        if self.latest is None:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._first.wait(), self.first_timeout_s)
        d = self.latest
        if d is None:
            why = self.ended or self.waiting or f"no sample within {self.first_timeout_s:g} s"
            raise RuntimeError(f"lowstate stream: {why}")
        age = self.clock() - float(d["stamp"])
        if self.ended is not None and self.ended != "closed":
            raise RuntimeError(f"lowstate stream ended: {self.ended}")
        if age > self.max_age_s:
            raise RuntimeError(f"lowstate stream: newest sample {age:.2f} s old (> {self.max_age_s:g} s)"
                               + (f"; {self.waiting}" if self.waiting else ""))  # fmt: skip
        return dict(d)

    async def aclose(self) -> None:
        """Stop the reader (the remote reader ends with the ssh session). Idempotent.

        Example: see the module docstring.
        """
        t, self._task = self._task, None
        if t is not None and not t.done():
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t

    def describe(self) -> dict[str, Any]:
        """Counters for logs and the UI.

        Example:
            >>> LowstateStream(None, "x").describe()["samples"]
            0
        """
        age = None if self.latest is None else round(self.clock() - float(self.latest["stamp"]), 3)
        return {"samples": self.n_samples, "bad_lines": self.n_bad, "age_s": age, "ended": self.ended, "waiting": self.waiting}
