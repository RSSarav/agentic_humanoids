#!/usr/bin/env python3
"""Our Inspire hands behind the hand interface of DreamControl's deploy scripts: Python 3.8+ standard library only.

DreamControl's real deploy scripts drive the hands through a class `UnitreeInspire` (DDS topic rt/inspire/cmd) with
three calls, made on every 50 Hz control tick:
    hands.grasp("right") or hands.release("right")    # sets a closed or open finger pose
    hands.publish_cmd()                               # sends it
`InspireHandAdapter` has the same three calls and drives the hands with inspire_hand.py (registers over Modbus TCP or
RS-485) instead:
  * grasp  = the contact-stop close (`grasp_close`: fingers, then thumb, each joint frozen where its fingertip force
             first reads --contact-force). The hand's own force limit does not stop the fingers (3505 read at a limit
             of 500), so a fixed closed pose is never commanded on an object.
  * release = open the hand.
  * The three calls return at once: one worker thread per hand does the register traffic (a close takes seconds).
  * A request takes effect only after it was repeated on `debounce_ticks` consecutive publish_cmd() calls, so a policy
    output flickering around its threshold does not start and abort closes. A release requested during a close
    aborts the close at the next register read and opens the hand, and the reverse.
  * Calls for a side with no hand configured are ignored.

Dry run against the fake hand (two terminals):
  inspire_hand_sim.py tcp --port 6000
  dc_hand_adapter.py --hand right=tcp:127.0.0.1:6000 --at 1.0:right:grasp --at 8.0:right:release --seconds 9 --yes
Output (empty fake hand: at speed 300 its staged close takes 8 s, so the release at 8.0 s aborts it):
  0.000 right release request
  0.097 right release commit
  0.097 right release start
  0.407 right release done angles=[1000, 1000, 1000, 1000, 1000, 1000] took_s=0.311
  1.004 right grasp request
  1.099 right grasp commit
  1.099 right grasp start
  8.010 right release request
  8.104 right release commit
  8.124 right grasp aborted took_s=7.025
  8.125 right release start
  10.798 right release done angles=[1000, 1000, 1000, 1000, 1000, 1000] took_s=2.673
  calls: 772 grasp/release/publish_cmd, slowest 0.48 ms
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inspire_hand as ih  # noqa: E402

SIDES = ("left", "right")
DEFAULTS = {"speed": 300, "force": 500, "contact_force": 150, "fingers": 0, "thumb_rot": 0, "thumb_bend": 0,
            "poll": 0.03, "tol": 30, "timeout": 4.0,
            "idle_fraction": 0.5}  # grasp_close refuses when an open joint already reads this x contact_force


class _Abort(Exception):
    """Raised inside a hand motion when the opposite action was requested."""


class _Preemptible:
    """A Hand whose register reads raise _Abort once `stop()` is true (grasp_close and settle poll through read)."""

    def __init__(self, hand, stop):
        self._hand, self._stop = hand, stop

    def read(self, field):
        if self._stop():
            raise _Abort
        return self._hand.read(field)

    def __getattr__(self, name):
        return getattr(self._hand, name)


class _Worker(threading.Thread):
    """Owns one hand: executes the latest committed action ("grasp" or "release"), one at a time."""

    def __init__(self, side, hand, settings, emit):
        super().__init__(daemon=True, name=f"hand-{side}")
        self.side, self.hand, self.a, self.emit = side, hand, settings, emit
        self.cond = threading.Condition()
        self.want, self.doing, self.state, self.result = None, None, "unknown", None
        self.prepared, self.alive = False, True

    def set(self, action):
        with self.cond:
            if action != self.want:
                self.want = action
                self.cond.notify()

    def stop(self):
        with self.cond:
            self.alive = False
            self.cond.notify()

    def busy(self):
        with self.cond:
            return self.doing is not None or (self.want is not None and self.state != self._done_state(self.want))

    @staticmethod
    def _done_state(action):
        return "closed" if action == "grasp" else "open"

    def run(self):
        while True:
            with self.cond:
                while self.alive and (self.want is None or self.state == self._done_state(self.want)):
                    self.cond.wait()
                if not self.alive:
                    return
                action = self.doing = self.want
            t0 = time.monotonic()
            self.emit(self.side, action, "start")
            hand = _Preemptible(self.hand, lambda action=action: self.want != action or not self.alive)
            try:
                if not self.prepared:
                    ih.prepare(self.hand, self.a)
                    self.prepared = True
                if action == "grasp":
                    self.state = "closing"
                    res = ih.grasp_close(hand, self.a)
                    self.result, self.state = res, "closed"
                    if res.get("refused"):  # force sensors not zeroed: nothing was closed
                        self.emit(self.side, action, "refused", why=res["refused"])
                    self.emit(self.side, action, "done", held=bool(res["held"]), peak_force=max(res["peak_force"]),
                              contact=[f for f, c in zip(ih.FINGERS, res["contact"]) if c],  # noqa: B905 (Python 3.8)
                              angles=res["angle_act"],
                              took_s=round(time.monotonic() - t0, 3))
                else:
                    self.state = "opening"
                    self.hand.write("angle_set", ih.POSES["open"])
                    act, _ = ih.settle(hand, range(6), ih.POSES["open"], self.a.tol, self.a.timeout)
                    self.result, self.state = None, "open"
                    self.emit(self.side, action, "done", angles=act, took_s=round(time.monotonic() - t0, 3))
            except _Abort:
                self.state = "unknown"
                self.emit(self.side, action, "aborted", took_s=round(time.monotonic() - t0, 3))
            except (ih.HandError, OSError) as e:
                self.state = "error"
                self.emit(self.side, action, "error", error=str(e))
                with self.cond:
                    if self.want == action:      # do not retry in a tight loop: wait for the next request
                        self.want = None
            finally:
                with self.cond:
                    self.doing = None


class InspireHandAdapter:
    """Drop-in for DreamControl's `UnitreeInspire`: `grasp(side)`, `release(side)`, `publish_cmd()`.

    hands: {"left" | "right": an inspire_hand.Hand (or anything with read / write / clear_errors / snapshot)}.
    settings: overrides of DEFAULTS (speed, force, contact_force, fingers, thumb_rot, thumb_bend, poll, tol, timeout,
    idle_fraction).

    Example (fake hand in the same process, as the tests do):
        import inspire_hand as ih, inspire_hand_sim as sim
        port, stop = sim.serve_tcp(sim.FakeHand(block={1: 400, 2: 400, 3: 400, 4: 600}))
        hands = InspireHandAdapter({"right": ih.Hand(f"right=tcp:127.0.0.1:{port}")}, debounce_ticks=1)
        hands.grasp("right"); hands.publish_cmd()          # returns at once
        hands.wait_idle(10.0); hands.result("right")["held"]   # -> True
        hands.close()
    """

    def __init__(self, hands, settings=None, debounce_ticks=5, log=None, clock=time.monotonic):
        self.a = SimpleNamespace(**dict(DEFAULTS, **(settings or {})))
        self.debounce = max(1, int(debounce_ticks))
        self.clock, self.t0 = clock, clock()
        self.events, self._lock = [], threading.Lock()
        self._log = open(log, "a") if log else None
        self._req, self._cand, self._count, self._committed = {}, {}, {}, {}
        self.ignored = set()
        self.calls, self.slowest_call_s = 0, 0.0
        self._workers = {s: _Worker(s, h, self.a, self._emit) for s, h in hands.items()}
        for w in self._workers.values():
            w.start()

    @classmethod
    def from_specs(cls, specs, **kw):
        """Open the hands from inspire_hand.py specs: {"right": "tcp:IP[:PORT]", ...}."""
        return cls({side: ih.Hand(f"{side}={spec}") for side, spec in specs.items()}, **kw)

    # ---- DreamControl's interface (called on every control tick; never blocks)
    def grasp(self, hand="", value=0.0):
        self._request(hand, "grasp")

    def release(self, hand=""):
        self._request(hand, "release")

    def publish_cmd(self, now=False):
        """Hand the requests to the workers; `now=True` skips the debounce (start-up poses)."""
        t = time.perf_counter()
        for side, action in list(self._req.items()):
            if self._committed.get(side) == action:
                self._cand.pop(side, None)
                continue
            if self._cand.get(side) != action:
                self._cand[side], self._count[side] = action, 0
                self._emit(side, action, "request")
            self._count[side] += 1
            if now or self._count[side] >= self.debounce:
                self._committed[side] = action
                self._cand.pop(side, None)
                self._emit(side, action, "commit")
                self._workers[side].set(action)
        self._timed(t)

    # ---- for the launcher and the tests
    def state(self, side):
        """"unknown", "opening", "open", "closing", "closed" or "error"."""
        return self._workers[side].state if side in self._workers else "absent"

    def busy(self, side=None):
        """True while a committed action has not finished."""
        return any(w.busy() for s, w in self._workers.items() if side in (None, s))

    def result(self, side):
        """The last completed grasp of this hand (inspire_hand.grasp_close's dict: held, contact, peak_force...)."""
        return self._workers[side].result if side in self._workers else None

    def wait_idle(self, timeout=15.0):
        """Block until no hand is moving (NOT for the control loop); returns False on timeout."""
        end = time.monotonic() + timeout
        while self.busy():
            if time.monotonic() > end:
                return False
            time.sleep(0.01)
        return True

    def close(self):
        for w in self._workers.values():
            w.stop()
        for w in self._workers.values():
            w.join(timeout=self.a.timeout + 1.0)
            try:
                w.hand.close()
            except OSError:
                pass
        if self._log:
            self._log.close()

    # ---- internals
    def _request(self, hand, action):
        t = time.perf_counter()
        for side in SIDES if hand == "" else (hand,):
            if side in self._workers:
                self._req[side] = action
            else:
                self.ignored.add(side)
        self._timed(t)

    def _timed(self, t):
        self.calls += 1
        self.slowest_call_s = max(self.slowest_call_s, time.perf_counter() - t)

    def _emit(self, side, action, event, **extra):
        rec = dict({"t": round(self.clock() - self.t0, 4), "side": side, "action": action, "event": event}, **extra)
        with self._lock:
            self.events.append(rec)
            if self._log:
                self._log.write(json.dumps(rec) + "\n")
                self._log.flush()


def event_line(rec):
    """One printed line per event.

    >>> event_line({"t": 1.1, "side": "right", "action": "grasp", "event": "commit"})
    '1.100 right grasp commit'
    """
    extra = " ".join(f"{k}={v}" for k, v in rec.items() if k not in ("t", "side", "action", "event"))
    return f"{rec['t']:.3f} {rec['side']} {rec['action']} {rec['event']}" + (f" {extra}" if extra else "")


def _show(hands, shown):
    n = len(hands.events)            # the workers append while this prints
    for rec in hands.events[shown:n]:
        print(event_line(rec), flush=True)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hand", action="append", required=True, metavar="side=spec", help="e.g. right=tcp:IP[:PORT]")
    ap.add_argument("--at", action="append", default=[], metavar="T:SIDE:ACTION", help="e.g. 1.0:right:grasp")
    ap.add_argument("--seconds", type=float, default=6.0, help="how long to call the adapter at --rate")
    ap.add_argument("--rate", type=float, default=50.0, help="calls per second, like the control loop")
    ap.add_argument("--debounce-ticks", type=int, default=5)
    ap.add_argument("--yes", action="store_true", help="do not ask before moving")
    for name, value in DEFAULTS.items():
        ap.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    a = ap.parse_args(argv)
    try:
        plan = sorted((float(t), side, action) for t, side, action in (x.split(":") for x in a.at))
        specs = dict(h.split("=", 1) for h in a.hand)
        if any(s not in SIDES for s in specs) or any(s not in specs or act not in ("grasp", "release") for _, s, act in plan):
            raise ValueError("sides are left/right, actions grasp/release, and every --at side needs a --hand")
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if not ih.confirm(a, f"About to move {', '.join(a.hand)}"):
        return 2
    try:
        hands = InspireHandAdapter.from_specs(specs, settings={k: getattr(a, k) for k in DEFAULTS},
                                              debounce_ticks=a.debounce_ticks)
    except ih.HandError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    want, shown, t0 = {s: "release" for s in specs}, 0, time.monotonic()
    while time.monotonic() - t0 < a.seconds:
        now = time.monotonic() - t0
        for t, side, action in plan:
            if t <= now:
                want[side] = action
        for side, action in want.items():
            (hands.grasp if action == "grasp" else hands.release)(side)
        hands.publish_cmd()
        shown = _show(hands, shown)
        time.sleep(1.0 / a.rate)
    hands.wait_idle(3 * a.timeout + 1.0)
    _show(hands, shown)
    print(f"calls: {hands.calls} grasp/release/publish_cmd, slowest {hands.slowest_call_s * 1e3:.2f} ms")
    hands.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
