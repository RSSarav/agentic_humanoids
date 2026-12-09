"""Replay pacing of a recorded run (ticket M8): which events go out, in which order, and how long to wait before each.

A replay sends the events with ``seq >= resume_from`` in ``seq`` order. ``resume_from`` is the **next** seq the
browser wants (its last received seq + 1), so a reconnect continues exactly where the stream broke, without a gap or a
repeat. The wait before an event is its recorded ``t_wall`` distance to the previous event, clamped to
``[min_gap_s, max_gap_s]`` and divided by the speed (``speed = 0``: no waiting). The first event after a (re)connect
goes out at once. :class:`ReplayControl` holds the browser's pause / play / speed commands while a replay runs.
A speed or ``resume_from`` must be a finite number >= 0 (:func:`finite_nonneg`): NaN would stall the pacing forever
and infinity is not valid JSON in the ``hello`` reply. A speed must also be 0 (instant) or at least ``replay.min_speed``
(:func:`valid_speed`): a tiny positive speed such as 1e-300 makes each wait ``gap / speed`` effectively endless.

Example:
    >>> evs = [{"seq": 0, "t_wall": 10.0}, {"seq": 1, "t_wall": 10.001}, {"seq": 2, "t_wall": 70.0}, {"seq": 3, "t_wall": 71.0}]
    >>> replay_delays(evs, speed=1.0, min_gap_s=0.3, max_gap_s=2.5)
    [0.0, 0.3, 2.5, 1.0]
    >>> [e["seq"] for e in events_from(evs, 2)], replay_delays(events_from(evs, 2), speed=2.0, min_gap_s=0.3, max_gap_s=2.5)
    ([2, 3], [0.0, 0.5])
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any

__all__ = ["events_from", "replay_delays", "ReplayControl", "finite_nonneg", "valid_speed"]


def finite_nonneg(value: Any) -> float | None:
    """``value`` as a float when it is a finite number >= 0, else None (negative, NaN, infinite, not a number).

    Example:
        >>> finite_nonneg("2"), finite_nonneg(0), finite_nonneg(-1), finite_nonneg("nan"), finite_nonneg("inf")
        (2.0, 0.0, None, None, None)
        >>> finite_nonneg("x"), finite_nonneg(None), finite_nonneg(True)
        (None, None, None)
    """
    if isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) and x >= 0 else None


def valid_speed(value: Any, min_speed: float) -> float | None:
    """``value`` as a replay speed: 0 (no waiting) or a finite number >= ``min_speed``, else None.

    Example:
        >>> valid_speed("2", 0.05), valid_speed(0, 0.05), valid_speed(0.05, 0.05)
        (2.0, 0.0, 0.05)
        >>> valid_speed(1e-300, 0.05), valid_speed(0.01, 0.05), valid_speed("nan", 0.05), valid_speed(-1, 0.05)
        (None, None, None, None)
    """
    x = finite_nonneg(value)
    return x if x is not None and (x == 0 or x >= min_speed) else None


def events_from(events: list[dict[str, Any]], resume_from: int) -> list[dict[str, Any]]:
    """Events with ``seq >= resume_from`` in seq order (``resume_from`` past the end: empty).

    Example:
        >>> events_from([{"seq": 1}, {"seq": 0}], 0), events_from([{"seq": 0}], 5)
        ([{'seq': 0}, {'seq': 1}], [])
    """
    if resume_from < 0:
        raise ValueError(f"resume_from must be >= 0, got {resume_from}")
    return sorted((e for e in events if e["seq"] >= resume_from), key=lambda e: e["seq"])


def replay_delays(events: list[dict[str, Any]], speed: float, min_gap_s: float, max_gap_s: float) -> list[float]:
    """Seconds to wait before sending each event (see module docstring); the first is always 0.

    Example:
        >>> replay_delays([{"t_wall": 0.0}, {"t_wall": 1.0}], speed=0.0, min_gap_s=0.3, max_gap_s=2.5)
        [0.0, 0.0]
    """
    if speed <= 0:
        return [0.0] * len(events)
    out = [0.0]
    for a, b in zip(events, events[1:]):
        gap = min(max(float(b["t_wall"]) - float(a["t_wall"]), min_gap_s), max_gap_s)
        out.append(round(gap / speed, 6))
    return out[: len(events)]


class ReplayControl:
    """Browser commands for one replay connection: ``pause``, ``play``, ``speed`` (``{"cmd": ..., "value": ...}``).

    :meth:`wait` sleeps for a recorded gap in short slices, so a pause holds the stream and a new speed applies to the
    remaining part of the gap at once.

    Example:
        >>> c = ReplayControl(speed=1.0, poll_s=0.01)
        >>> c.apply({"cmd": "speed", "value": 4}), c.apply({"cmd": "pause"}), c.paused
        ('speed=4.0', 'paused', True)
        >>> c.apply({"cmd": "jump"}), c.apply({"cmd": "speed", "value": "nan"}), c.speed
        ('unknown command', 'bad speed', 4.0)
        >>> c.apply({"cmd": "speed", "value": 1e-300}), c.speed      # below min_speed (0.05): would stall
        ('bad speed', 4.0)
        >>> c.apply({"cmd": "play"}); asyncio.run(c.wait(0.0))       # nothing to wait for
        'playing'
    """

    def __init__(self, speed: float, poll_s: float = 0.05, min_speed: float = 0.05) -> None:
        self.speed = float(speed)
        self.poll_s = float(poll_s)
        self.min_speed = float(min_speed)
        self.paused = False

    def apply(self, msg: dict[str, Any]) -> str:
        """Apply one command; returns a short acknowledgement (sent back to the browser).

        Example: see the class docstring.
        """
        cmd = msg.get("cmd")
        if cmd == "pause":
            self.paused = True
            return "paused"
        if cmd == "play":
            self.paused = False
            return "playing"
        if cmd == "speed":
            v = valid_speed(msg.get("value"), self.min_speed)
            if v is None:
                return "bad speed"
            self.speed = v
            return f"speed={v}"
        return "unknown command"

    async def wait(self, gap_s: float) -> None:
        """Wait ``gap_s`` recorded seconds (already clamped, at speed 1) at the current speed; hold while paused.

        Example:
            >>> c = ReplayControl(speed=0.0); asyncio.run(c.wait(100.0))  # speed 0: returns at once
        """
        left = float(gap_s)
        last = time.monotonic()
        while True:
            if not self.paused and (self.speed <= 0 or left <= 0):
                return
            await asyncio.sleep(self.poll_s if self.paused else min(self.poll_s, left / self.speed))
            now = time.monotonic()
            if not self.paused and self.speed > 0:
                left -= (now - last) * self.speed
            last = now
