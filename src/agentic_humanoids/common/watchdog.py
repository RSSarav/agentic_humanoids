"""Per-step stall watchdog: ends the process when one guarded step runs longer than its limit without progress
(:meth:`RunWatchdog.beat` marks progress inside a long step, e.g. after each skill of a sort episode).

A ``SIGALRM`` timeout only fires when the main thread returns to the Python interpreter; a simulator step stuck inside
native code (main thread blocked on a lock, a worker thread spinning) never does. This watchdog runs on its own daemon
thread, so it fires regardless: it calls ``on_timeout(key, elapsed_s)`` (e.g. to record a TIMEOUT row) and then
``os._exit(exit_code)``. A driver that sees ``exit_code`` relaunches with resume.

Example:
    >>> exits = []
    >>> wd = RunWatchdog(0.05, poll_s=0.01, exit_fn=exits.append, on_timeout=lambda k, s: exits.append(k))
    >>> with wd.guard("run-1"):
    ...     time.sleep(0.2)
    >>> exits[:2]
    ['run-1', 75]
    >>> with RunWatchdog(5.0, exit_fn=exits.append).guard("fast"):
    ...     pass
    >>> len(exits)
    2
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

__all__ = ["RunWatchdog", "STALL_EXIT_CODE"]

STALL_EXIT_CODE = 75  # EX_TEMPFAIL: "try again" (the driver relaunches with resume)


class RunWatchdog:
    """Watch one step at a time; ``timeout_s <= 0`` disables it (``guard`` is then a no-op).

    Example:
        >>> wd = RunWatchdog(0)
        >>> with wd.guard("x"):
        ...     pass
        >>> wd.enabled
        False
    """

    def __init__(self, timeout_s: float, *, on_timeout: Callable[[str, float], None] | None = None,
                 exit_code: int = STALL_EXIT_CODE, poll_s: float = 5.0,
                 exit_fn: Callable[[int], object] = os._exit) -> None:  # fmt: skip
        self.timeout_s = float(timeout_s)
        self.enabled = self.timeout_s > 0
        self._on_timeout, self._exit_code, self._poll_s, self._exit = on_timeout, exit_code, poll_s, exit_fn
        self._lock = threading.Lock()
        self._key: str | None = None
        self._t0 = 0.0
        self._fired = False
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._fired:
            time.sleep(self._poll_s)
            with self._lock:
                key, t0 = self._key, self._t0
            if key is None:
                continue
            elapsed = time.monotonic() - t0
            if elapsed > self.timeout_s:
                self._fired = True
                try:
                    if self._on_timeout is not None:
                        self._on_timeout(key, elapsed)
                except Exception as e:  # noqa: BLE001 - recording failed; exiting matters more
                    print(f"[watchdog] on_timeout failed: {e!r}", file=sys.stderr, flush=True)
                finally:
                    print(f"[watchdog] {key}: no progress for {elapsed:.0f} s (limit {self.timeout_s:.0f} s); exiting "
                          f"with code {self._exit_code}", file=sys.stderr, flush=True)  # fmt: skip
                    self._exit(self._exit_code)

    @contextmanager
    def guard(self, key: str) -> Iterator[None]:
        """Watch the enclosed step under ``key``.

        Example:
            >>> with RunWatchdog(10.0, exit_fn=lambda c: None).guard("a"):
            ...     "ok"
            'ok'
        """
        if not self.enabled:
            yield
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="run-watchdog", daemon=True)
            self._thread.start()
        with self._lock:
            self._key, self._t0 = key, time.monotonic()
        try:
            yield
        finally:
            with self._lock:
                self._key = None

    def beat(self) -> None:
        """Progress inside the guarded step (e.g. one skill of a multi-skill episode finished): restart its clock, so the
        limit applies to the time since the last progress, not to the whole step. No-op outside a guard.

        Example:
            >>> exits = []
            >>> wd = RunWatchdog(0.15, poll_s=0.01, exit_fn=exits.append)
            >>> with wd.guard("long-episode"):
            ...     for _ in range(4):
            ...         time.sleep(0.08); wd.beat()   # 0.32 s in total, never 0.15 s without progress
            >>> exits
            []
        """
        with self._lock:
            if self._key is not None:
                self._t0 = time.monotonic()
