"""Segment chaining without reset (issue 137): a queue of references executed back to back in one episode.

:class:`SegmentQueue` sits on top of :class:`~agentic_humanoids.tracking.sonic_tracker.SonicTracker`. Each pushed
segment is chained with :meth:`SonicTracker.set_motion` (re-grounded to the measured pelvis xy/yaw + a quintic
lead-in from the measured pose), run to its end, optionally followed by a hold, and reported as a RunSummary.
When the queue is empty the robot simply holds the last reference pose (the tracker extends the hold
automatically, so waits of minutes for asynchronous generation are safe).  ``on_segment_end`` callbacks
receive ``(tracker, summary)`` and may push the next segment (this is how closed-loop re-grounding, 139,
measures the pelvis and requests the next motion).

The queue logic is pure python; it only calls the tracker's public methods, so it is unit-tested with a fake
tracker.

Example:
    >>> class Fake:                                    # stands in for a SonicTracker (GPU)
    ...     def __init__(self): self.t = 0.0
    ...     def execute(self, m, **kw): self.t += 1.0; return {"status": "ok", "error": None, "segment": {"name": kw["name"]}}
    ...     def step(self, n): self.t += n * 0.02; return {"status": "running"}
    >>> q = SegmentQueue(Fake())
    >>> q.push("kick", name="kick", hold_s=1.0); q.push("press", name="press")
    >>> [s["segment"]["name"] for s in q.run()], len(q)
    (['kick', 'press'], 0)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class _Item:
    motion: Any
    blend_s: float | None
    name: str | None
    hold_s: float
    kw: dict = field(default_factory=dict)


class SegmentQueue:
    """FIFO of references executed without reset.

    Args:
        tracker: a ``SonicTracker`` (or anything with ``execute(motion, **kw)`` and ``step(n)``).
        max_s_per_segment: sim-time budget per segment (-> ``TIMEOUT`` in its summary).
        stop_on_error: stop the queue at the first non-``ok`` segment (default) or continue.

    Example:
        >>> SegmentQueue(object()).max_s_per_segment
        120.0
    """

    def __init__(self, tracker, max_s_per_segment: float = 120.0, stop_on_error: bool = True):
        self.tracker = tracker
        self.max_s_per_segment = max_s_per_segment
        self.stop_on_error = stop_on_error
        self._q: deque[_Item] = deque()
        self._cbs: list[Callable] = []
        self.summaries: list[dict] = []

    def __len__(self) -> int:
        """Number of queued (not yet started) segments.

        Example:
            >>> len(SegmentQueue(object()))
            0
        """
        return len(self._q)

    def push(self, motion, blend_s: float | None = None, name: str | None = None, hold_s: float = 0.0, **kw) -> None:
        """Queue a segment.

        Args:
            motion: ``CanonicalMotion`` or dict ``q, root_pos, root_quat, fps``.
            blend_s: lead-in seconds from the measured pose (``None`` = tracker default 0.5 s).
            name: label in telemetry.
            hold_s: extra seconds to keep holding the last pose after the motion ends.
            **kw: further ``set_reference`` keywords (``time_scale``, ``ground_fix_m``, ...).

        Example:
            >>> q = SegmentQueue(object()); q.push("m", name="a"); len(q)
            1
        """
        self._q.append(_Item(motion, blend_s, name, float(hold_s), dict(kw)))

    def on_segment_end(self, cb: Callable) -> None:
        """Register ``cb(tracker, summary)`` called after every segment (it may :meth:`push` more).

        Example:
            >>> q = SegmentQueue(object()); q.on_segment_end(lambda t, s: None); len(q._cbs)
            1
        """
        self._cbs.append(cb)

    def run(self, max_segments: int | None = None) -> list[dict]:
        """Execute queued segments until the queue is empty (or an error with ``stop_on_error``).

        Args:
            max_segments: stop after this many segments (``None`` = run the whole queue).  This is a segment count,
                not a time budget: the per-segment sim-time budget is the constructor's ``max_s_per_segment``.

        Returns:
            The RunSummary of each executed segment (also appended to ``self.summaries``).

        Example:
            >>> class Fake:
            ...     def execute(self, m, **kw): return {"status": "ok", "segment": {"name": kw["name"]}, "max_s": kw["max_s"]}
            >>> q = SegmentQueue(Fake(), max_s_per_segment=30.0)
            >>> for n in ("a", "b", "c"): q.push(n, name=n)
            >>> [(s["segment"]["name"], s["max_s"]) for s in q.run(max_segments=2)], len(q)
            ([('a', 30.0), ('b', 30.0)], 1)
        """
        out: list[dict] = []
        while self._q and (max_segments is None or len(out) < max_segments):
            it = self._q.popleft()
            kw = dict(it.kw)
            if it.blend_s is not None:
                kw["lead_in_s"] = it.blend_s
            s = self.tracker.execute(it.motion, max_s=self.max_s_per_segment, extra_hold_s=it.hold_s,
                                     name=it.name, **kw)
            out.append(s)
            self.summaries.append(s)
            for cb in self._cbs:
                cb(self.tracker, s)
            if s["status"] != "ok" and self.stop_on_error:
                break
        return out

    def hold(self, seconds: float) -> dict:
        """Keep the robot on its current (held) reference for ``seconds`` (e.g. while generation runs).

        Example:
            >>> class F:
            ...     def step(self, n): return {"status": "running", "steps": n}
            >>> SegmentQueue(F()).hold(1.0)["steps"]
            50
        """
        return self.tracker.step(int(round(seconds / 0.02)))
