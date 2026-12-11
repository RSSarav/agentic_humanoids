"""Wake-ups for runs waiting on an approval (``GET /api/approval/<id>/wait``, :mod:`agentic_humanoids.ui.server`).

The answer itself stays in the run folder (``<run>/approval/<id>.json``, :func:`agentic_humanoids.real.approval.write_answer`):
it is the durable record and the fallback protocol. :class:`ApprovalBoard` only tells a waiting long-poll *when* to
look: :meth:`ApprovalBoard.wait` parks the request on an :class:`asyncio.Event` per ``(run, approval id)``;
:meth:`ApprovalBoard.notify` (after ``POST /api/approval/<id>`` wrote the answer) and :meth:`ApprovalBoard.wake_all`
(approval mode switched, server shutting down) set and forget the events, so the next wait starts with a fresh one and
a waiter never spins. All methods run on the server's event loop (single thread: the "check the file, then park"
sequence of a waiter has no ``await`` in between, so an answer cannot slip between them);
:meth:`ApprovalBoard.wake_all_threadsafe` may be called from any thread or a signal handler.

Example:
    >>> import asyncio
    >>> async def demo():
    ...     b = ApprovalBoard()
    ...     waiter = asyncio.create_task(b.wait("run1", "a0", 5.0))
    ...     await asyncio.sleep(0.01); b.notify("run1", "a0")
    ...     woke = await waiter
    ...     return woke, await b.wait("run1", "a0", 0.01), b.pending()
    >>> asyncio.run(demo())
    (True, False, 0)
"""

from __future__ import annotations

import asyncio
import contextlib

__all__ = ["ApprovalBoard"]


class ApprovalBoard:
    """One :class:`asyncio.Event` per waited-on approval (see module docstring).

    Example: see the module docstring.
    """

    def __init__(self) -> None:
        self._events: dict[tuple[str, str], asyncio.Event] = {}
        self._waiters: dict[tuple[str, str], int] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    async def wait(self, run: str, approval_id: str, timeout_s: float) -> bool:
        """Park until :meth:`notify` / :meth:`wake_all` or ``timeout_s``; True when woken.

        Example: see the module docstring.
        """
        self._loop = asyncio.get_running_loop()
        key = (run, approval_id)
        ev = self._events.setdefault(key, asyncio.Event())
        self._waiters[key] = self._waiters.get(key, 0) + 1
        try:
            await asyncio.wait_for(ev.wait(), timeout_s)
            return True
        except asyncio.TimeoutError:
            return False
        finally:
            n = self._waiters.get(key, 1) - 1
            if n > 0:
                self._waiters[key] = n
            else:
                self._waiters.pop(key, None)
                if self._events.get(key) is ev:  # last waiter gone without a wake-up: drop the event
                    del self._events[key]

    def notify(self, run: str, approval_id: str) -> None:
        """Wake the waiters of one approval (its answer was just written).

        Example: see the module docstring.
        """
        ev = self._events.pop((run, approval_id), None)
        if ev is not None:
            ev.set()

    def wake_all(self) -> None:
        """Wake every waiter (approval mode changed, shutdown): each re-reads its answer and the mode.

        Example:
            >>> ApprovalBoard().wake_all()
        """
        evs, self._events = list(self._events.values()), {}
        for ev in evs:
            ev.set()

    def wake_all_threadsafe(self) -> None:
        """:meth:`wake_all` from another thread or a signal handler (no-op before the first wait).

        Example:
            >>> ApprovalBoard().wake_all_threadsafe()
        """
        loop = self._loop
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self.wake_all)

    def pending(self) -> int:
        """How many approvals have a parked waiter.

        Example: see the module docstring.
        """
        return len(self._events)
