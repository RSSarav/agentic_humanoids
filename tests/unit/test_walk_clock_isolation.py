"""Regression for the full-suite flake of ``test_walk.test_drive_stops_early_when_braking_would_reach_the_target``.

That test used to patch ``time.sleep`` / ``time.monotonic`` on the global ``time`` module. Any other thread that slept
during the test (a worker left over from an earlier test) then advanced its fake clock, the simulated walk ran past
the stop point, and the bounds check failed only in the full suite. With a sleeping background thread and a tiny GIL
switch interval this reproduced in 2 of 5 runs before the fix; the test now patches only ``sonic_planner.time``.
"""

from __future__ import annotations

import sys
import threading
import time

import test_walk


def test_drive_test_ignores_other_threads_sleeping(monkeypatch):
    stop = threading.Event()

    def worker() -> None:
        while not stop.is_set():
            time.sleep(0.001)  # a polling worker; with a global patch each call advanced the test's fake clock

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # let the worker run between the drive loop's iterations
    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        for _ in range(5):
            test_walk.test_drive_stops_early_when_braking_would_reach_the_target(monkeypatch)
            monkeypatch.undo()
    finally:
        stop.set()
        th.join(1.0)
        sys.setswitchinterval(old)
