#!/usr/bin/env python3
"""Scripted grasps for the G1's Inspire RH56 hands: pre-shape, staged close that stops each joint at contact, verdict.

For when the body-motion pipeline cannot be used: something else brings the object to the hand (or the hand to the
object) and this script closes the hand on it with the grasp type asked for. Python 3.8+ standard library only. Needs
inspire_hand.py in the same directory (it is the transport) and the grasp library as JSON, exported from
configs/real/hand_grasps.yaml with `python -m agentic_humanoids.real.grasp_library export --out hand_grasps.json`.
Guide: docs/hand_skills.md.

Usage:
  hand_skill.py list                                         # grasp types in the library; nothing moves
  hand_skill.py grasp --type pinch --hand right [--yes]      # MOVES: open, pre-shape, staged close; HELD or NOT_HELD
  hand_skill.py release --hand both [--yes]                  # MOVES: open the hand(s); OPEN or NOT_OPEN
  hand_skill.py preshape --type clamp --hand both [--yes]    # MOVES: open, then the grasp's pre-shape; nothing closes
Options:
  --grasps FILE     grasp library JSON (default: hand_grasps.json next to this script)
  --hand H          left | right | both (addresses from --config, else Unitree's G1 Ethernet defaults), or an address:
                    left=tcp:IP[:PORT][#ID], right=serial:PORT, right=rtu:PORT; repeatable
  --config FILE     gripper.json with {"hands": {"left": {"ip", "port", "unit"}, "right": {...}}}
  --result FILE     write the result as JSON (written whole, then renamed into place)
  --set KEY=VALUE   override one number of the library's `defaults` (e.g. --set contact_force=200); repeatable
  --wait S          two-hand clamp: seconds to wait for contact (default: the grasp's hold_wait_s)
  --yes             do not ask before moving
Exit code: 0 = every hand asked for ended HELD (grasp), OPEN (release) or PRESHAPED (preshape); 1 = it ran and at
least one did not; 2 = refused or failed before finishing (the result's "error" says why).

The close: each closing joint is frozen (commanded to its measured angle) when its fingertip force first reads
`contact_force`; the hand's own force limit does not stop a finger. A joint that stops moving short of its goal
without that force ("blocked"), or is still moving at the stage timeout, is frozen too and does not count as a
contact; so is a closing joint that reaches its goal. A joint is in contact when it was frozen by force more than
`tol` short of its goal; the library's held rule turns the contacts into the verdict. Before closing, a joint that
already reads `idle_force_max` stops the grasp (sensors not zeroed). A hand that is NOT_HELD stays as it closed:
`release` opens it. If a command fails or is interrupted part-way, every joint is commanded to where it is.

Sample output (grasp --type pinch --hand right; the fake hand of tests/unit/test_hand_skill.py, a cube between thumb
and index):
  right tcp:127.0.0.1:6000 pinch
    joint       last moved in    goal angle force  peak  stopped by
    pinky       preshape         1000  1000     0     0  goal
    ring        preshape         1000  1000     0     0  goal
    middle      preshape         1000  1000     0     0  goal
    index       pinch             400   700   250   250  contact
    thumb_bend  pinch             400   700   250   250  contact
    thumb_rot   preshape            0     0     0     0  goal
  GRASP HELD right (pinch): contact on ['index', 'thumb_bend']; peak force 250
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
import inspire_hand as ih  # noqa: E402  (the transport: Hand, parse_spec, prepare)

FORMAT = "hand_grasps/1"
RESULT_FORMAT = "hand_result/1"
SIDES = ("left", "right")
MOVING = ("grasp", "release", "preshape")
DEFAULT_KEYS = {"speed": int, "force_limit": int, "contact_force": int, "idle_force_max": int, "tol": int,
                "poll_s": float, "stage_timeout_s": float, "stall_polls": int, "stall_grace_s": float,
                "settle_s": float, "reply_timeout_s": float}


class SkillError(Exception):
    """A request this script refuses, with a code for the result file (UNKNOWN_GRASP, BAD_REQUEST, LIBRARY_INVALID)."""

    def __init__(self, code, message, **detail):
        super().__init__(message)
        self.code, self.message, self.detail = code, message, detail


# ---------------------------------------------------------------- library
def _pose(pose, what):
    """Check a {joint: angle} mapping; returns it as {joint index: angle}."""
    if not isinstance(pose, dict) or not pose:
        raise SkillError("LIBRARY_INVALID", f"{what}: want a non-empty {{joint: angle}} mapping")
    out = {}
    for name, angle in pose.items():
        if name not in ih.FINGERS or isinstance(angle, bool) or not isinstance(angle, int) or not 0 <= angle <= 1000:
            raise SkillError("LIBRARY_INVALID", f"{what}: bad entry {name!r}: {angle!r} (joints {ih.FINGERS}, angles 0-1000)")
        out[ih.FINGERS.index(name)] = angle
    return out


def check_defaults(d):
    """Check the motion numbers (library `defaults` after any --set).

    >>> try:
    ...     check_defaults({"speed": 300})
    ... except SkillError as e:
    ...     print(e.code, e.message)
    LIBRARY_INVALID defaults: missing force_limit
    """
    for key, kind in DEFAULT_KEYS.items():
        if key not in d:
            raise SkillError("LIBRARY_INVALID", f"defaults: missing {key}")
        if isinstance(d[key], bool) or not isinstance(d[key], (int, float)) or d[key] < 0:
            raise SkillError("LIBRARY_INVALID", f"defaults.{key}: want a number >= 0, got {d[key]!r}")
        d[key] = kind(d[key])
    if not 1 <= d["speed"] <= 1000 or not 0 <= d["force_limit"] <= 1000 or d["tol"] < 1:
        raise SkillError("LIBRARY_INVALID", "defaults: want speed 1-1000, force_limit 0-1000, tol >= 1")
    if d["poll_s"] <= 0 or d["reply_timeout_s"] <= 0:
        raise SkillError("LIBRARY_INVALID", "defaults: want poll_s > 0 and reply_timeout_s > 0")
    if not 0 < d["idle_force_max"] < d["contact_force"]:
        raise SkillError("LIBRARY_INVALID", "defaults: want 0 < idle_force_max < contact_force")


def check_library(lib):
    """Check a grasp library read from JSON; raises SkillError(LIBRARY_INVALID). Returns lib.

    >>> try:
    ...     check_library({"format": "something else"})
    ... except SkillError as e:
    ...     print(e.code, e.message)
    LIBRARY_INVALID grasp library format 'something else', want 'hand_grasps/1': export it again
    """
    if not isinstance(lib, dict) or lib.get("format") != FORMAT:
        got = lib.get("format") if isinstance(lib, dict) else type(lib).__name__
        raise SkillError("LIBRARY_INVALID", f"grasp library format {got!r}, want {FORMAT!r}: export it again")
    if tuple(lib.get("joints", ())) != ih.FINGERS:
        raise SkillError("LIBRARY_INVALID", f"library joints {lib.get('joints')} are not this hand's {list(ih.FINGERS)}")
    try:
        check_defaults(lib["defaults"])
        if len(_pose(lib["release"]["pose"], "release.pose")) != 6 or int(lib["release"]["tol"]) < 1:
            raise SkillError("LIBRARY_INVALID", "release: want all six joints in pose and tol >= 1")
        if not lib["grasps"] or "open" in lib["grasps"]:
            raise SkillError("LIBRARY_INVALID", "grasps: want at least one grasp type, none named 'open'")
        for name, g in lib["grasps"].items():
            if g["status"] not in ("tried", "guess") or len(g["width_m"]) != 2 or not g["use_for"] or not g["operator_first"]:
                raise SkillError("LIBRARY_INVALID", f"{name}: want status tried|guess, width_m [min, max], use_for, operator_first")
            at = _pose(g["preshape"], f"{name}.preshape")
            if len(at) != 6 or g["hands"] not in ("one", "both"):
                raise SkillError("LIBRARY_INVALID", f"{name}: want all six joints in preshape and hands one|both")
            for st in g["stages"]:
                for i, goal in _pose(st["goals"], f"{name}.{st['name']}").items():
                    if goal > at[i]:
                        raise SkillError("LIBRARY_INVALID", f"{name}.{st['name']}: opens {ih.FINGERS[i]}; stages may only close")
                    at[i] = goal
            if bool(g["stages"]) == (float(g.get("hold_wait_s") or 0.0) > 0.0):
                raise SkillError("LIBRARY_INVALID", f"{name}: want closing stages, or no stage and hold_wait_s > 0")
            for rule in g["held_when"] or [None]:
                if not rule or not set(rule["joints"]) <= set(ih.FINGERS) or not 1 <= int(rule["at_least"]) <= len(rule["joints"]):
                    raise SkillError("LIBRARY_INVALID", f"{name}.held_when: bad rule {rule!r}")
            if g.get("contact_force") is not None and int(g["contact_force"]) <= lib["defaults"]["idle_force_max"]:
                raise SkillError("LIBRARY_INVALID", f"{name}.contact_force must be above defaults.idle_force_max")
    except (KeyError, TypeError, ValueError) as e:
        raise SkillError("LIBRARY_INVALID", f"grasp library is missing or mistypes a field: {e!r}") from None
    return lib


def load_library(path):
    """Read and check the grasp library JSON (the export of configs/real/hand_grasps.yaml)."""
    try:
        with open(path) as f:
            return check_library(json.load(f))
    except (OSError, ValueError) as e:
        raise SkillError("LIBRARY_INVALID", f"cannot read the grasp library {path}: {e}. Export it with: python -m "
                         "agentic_humanoids.real.grasp_library export --out hand_grasps.json") from None


class Params:
    """The library's defaults, the grasp's own contact_force, then --set overrides; `force` is what prepare() reads.

    >>> lib = {"defaults": {"speed": 300, "force_limit": 500, "contact_force": 150, "idle_force_max": 100, "tol": 30,
    ...                     "poll_s": 0.03, "stage_timeout_s": 4.0, "stall_polls": 5, "stall_grace_s": 0.4, "settle_s": 0.3,
    ...                     "reply_timeout_s": 0.5}}
    >>> p = Params(lib, {"contact_force": 200}, ["speed=500"]); p.speed, p.contact_force, p.force
    (500, 200, 500)
    """

    def __init__(self, lib, grasp=None, overrides=()):
        d = dict(lib["defaults"])
        if grasp and grasp.get("contact_force") is not None:
            d["contact_force"] = grasp["contact_force"]
        for text in overrides or ():
            key, _, value = text.partition("=")
            try:
                d[key] = DEFAULT_KEYS[key](float(value))
            except (KeyError, ValueError):
                raise SkillError("BAD_REQUEST", f"--set {text}: want KEY=NUMBER, KEY one of {sorted(DEFAULT_KEYS)}") from None
        check_defaults(d)
        self.__dict__.update(d)
        self.force = d["force_limit"]


def held(grasp, contact):
    """The library's held rule on one hand's six contact flags: every rule needs at_least of its joints in contact.

    >>> g = {"held_when": [{"joints": ["index"], "at_least": 1}, {"joints": ["thumb_bend"], "at_least": 1}]}
    >>> held(g, [False, False, False, True, True, False]), held(g, [False, False, False, True, False, False])
    (True, False)
    """
    return all(sum(contact[ih.FINGERS.index(j)] for j in rule["joints"]) >= rule["at_least"] for rule in grasp["held_when"])


# ---------------------------------------------------------------- hands
def resolve_hands(values, config):
    """--hand values (left | right | both | left=SPEC | right=SPEC) -> [(name, spec)], left before right.

    Addresses come from a SPEC, else from --config (gripper.json), else Unitree's G1 Ethernet defaults.

    >>> resolve_hands(["both", "right=tcp:10.0.0.2:6001"], None)
    [('left', 'tcp:192.168.123.210'), ('right', 'tcp:10.0.0.2:6001')]
    """
    given, wanted = {}, []
    for text in values or ():
        if text in SIDES or text == "both":
            wanted += list(SIDES) if text == "both" else [text]
            continue
        try:
            name = ih.parse_spec(text)[0]
        except ih.HandError as e:
            raise SkillError("BAD_REQUEST", str(e)) from None
        if name not in SIDES:
            raise SkillError("BAD_REQUEST", f"--hand {text}: name the hand, left=... or right=...")
        given[name] = text.partition("=")[2]
        wanted.append(name)
    if not wanted:
        raise SkillError("BAD_REQUEST", "no hand given: --hand left|right|both, or --hand right=tcp:IP")
    if config:
        try:
            with open(config) as f:
                known = {n: f"tcp:{h['ip']}:{int(h.get('port', 6000))}#{int(h.get('unit', 1))}"
                         for n, h in json.load(f)["hands"].items()}
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise SkillError("BAD_REQUEST", f"cannot read the hand addresses from {config}: {e!r}") from None
    else:
        known = {n: f"tcp:{ip}" for n, ip in ih.G1_TCP if n in SIDES}
    known.update(given)
    missing = [n for n in SIDES if n in wanted and n not in known]
    if missing:
        raise SkillError("BAD_REQUEST", f"no address for the {' and '.join(missing)} hand in {config}")
    return [(n, known[n]) for n in SIDES if n in wanted]


def clamp(angles):
    return [min(max(int(v), 0), 1000) for v in angles]


def freeze(hand):
    """Best effort: command every joint to where it is now (called when a motion is interrupted)."""
    try:
        hand.write("angle_set", clamp(hand.read("angle_act")))
    except ih.HandError:
        pass


def drive(hand, target, goals, p, peak, contact_stop):
    """Command the joints in goals ({index: angle}) and watch each until it stops; returns {index: (how, angle)}.

    how: "goal" (rests within tol of its goal), "contact" (contact_stop only: a closing joint's fingertip force
    reached contact_force), "blocked" (stopped moving short of the goal), "timeout" (still moving after
    stage_timeout_s). In the last three, and for a closing joint at its goal, the joint is re-commanded to its
    measured angle: a joint resting within tol of its goal on something would otherwise keep pushing on it.
    Updates target (the commanded angles) and peak (largest force seen per joint) in place.
    """
    start = hand.read("angle_act")
    closing = {i for i, g in goals.items() if contact_stop and g < start[i]}
    for i, g in goals.items():
        target[i] = g
    hand.write("angle_set", target)
    done, still, prev, t0 = {}, dict.fromkeys(goals, 0), start, time.monotonic()
    while len(done) < len(goals):
        time.sleep(p.poll_s)
        force, act = hand.read("force_act"), hand.read("angle_act")
        waited, stopped = time.monotonic() - t0, False
        for i in range(6):
            peak[i] = max(peak[i], force[i])
        for i, goal in goals.items():
            if i in done:
                continue
            still[i] = still[i] + 1 if act[i] == prev[i] else 0
            if i in closing and force[i] >= p.contact_force:
                done[i] = ("contact", act[i])
            elif abs(act[i] - goal) <= p.tol and still[i]:
                done[i] = ("goal", act[i])
                if i not in closing:
                    continue                      # an opening joint stays commanded to its goal
            elif still[i] >= p.stall_polls and waited >= p.stall_grace_s:
                done[i] = ("blocked", act[i])
            elif waited > p.stage_timeout_s:
                done[i] = ("timeout", act[i])
            else:
                continue
            lo, hi = min(goal, start[i]), max(goal, start[i])     # never past the goal, never back past the start
            target[i] = min(max(act[i], lo, 0), hi, 1000)
            stopped = True
        if stopped:
            hand.write("angle_set", target)
        prev = act
    return done


class Run:
    """One hand during one command: its commanded angles, peak forces and how each joint last stopped.

    hand: an already connected hand to use instead of opening spec (inspire_hand.py track, for a typed grasp).
    refused turns True when idle_ok stops the grasp (force sensors not zeroed).
    """

    def __init__(self, name, spec, p, hand=None):
        self.name, self.hand = name, hand or ih.Hand(f"{name}={spec}", timeout=p.reply_timeout_s)
        self.refused = False
        self.target, self.peak = [1000] * 6, [0] * 6
        self.goal, self.stop, self.stage, self.contact = [None] * 6, [None] * 6, [None] * 6, [False] * 6
        self.stages = []
        self.reason = None

    def move(self, pose, p, label, contact_stop):
        """drive() the joints in pose ({index: angle}); records the stage. True if every joint reached its goal."""
        t0 = time.monotonic()
        how = drive(self.hand, self.target, pose, p, self.peak, contact_stop)
        for i, h in how.items():
            self.goal[i], self.stop[i], self.stage[i] = pose[i], h, label
        self.stages.append({"name": label, "joints": [ih.FINGERS[i] for i in sorted(pose)],
                            "seconds": round(time.monotonic() - t0, 2)})
        short = [f"{ih.FINGERS[i]} {h[0]} at {h[1]}" for i, h in sorted(how.items()) if h[0] != "goal"]
        if short and label in ("open", "preshape") and self.reason is None:
            self.reason = f"{label} not reached: {', '.join(short)}"
        return not short

    def start(self, p):
        ih.prepare(self.hand, p)
        self.target = clamp(self.hand.read("angle_act"))

    def to_preshape(self, grasp, lib, p):
        """Open, then the grasp's pre-shape (skipped when the hand is already there). True if it got there."""
        pre = _pose(grasp["preshape"], "preshape")
        act = self.hand.read("angle_act")
        if all(abs(act[i] - pre[i]) <= p.tol for i in range(6)):
            self.goal, self.stage = [pre[i] for i in range(6)], ["preshape"] * 6
            self.stop = [("goal", act[i]) for i in range(6)]
            return True
        return self.move(_pose(lib["release"]["pose"], "release.pose"), p, "open", False) and \
            self.move(pre, p, "preshape", True)

    def idle_ok(self, joints, p):
        """False (and a reason) if a joint about to be used for contact already reads idle_force_max or more."""
        force = self.hand.read("force_act")
        bad = [f"{ih.FINGERS[i]} {force[i]}" for i in joints if force[i] >= p.idle_force_max]
        if bad:
            self.refused = True
            self.reason = (f"force already {', '.join(bad)} before closing (limit {p.idle_force_max}): "
                           "empty the hand and zero the sensors (hand_task.sh calibrate)")
        return not bad

    def report(self, p, verdict, grasp_type=None):
        """Final reading -> this hand's part of the result; prints its table and verdict line."""
        time.sleep(p.settle_s)
        snap = self.hand.snapshot()
        self.peak = [max(a, b) for a, b in zip(self.peak, snap["force_act"])]  # noqa: B905 (strict= needs Python 3.10)
        joints = {}
        for i, name in enumerate(ih.FINGERS):
            how = self.stop[i] or ("-", None)
            joints[name] = {"stage": self.stage[i], "goal": self.goal[i], "command": self.target[i],
                            "angle": snap["angle_act"][i],
                            "force": snap["force_act"][i], "peak_force": self.peak[i], "stop": how[0],
                            "contact": bool(self.contact[i]),
                            "contact_angle": how[1] if how[0] == "contact" else None,
                            "status": snap["status"][i], "error": ih.err_text(snap["err"][i])}
        names = [n for n in ih.FINGERS if joints[n]["contact"]]
        out = {"spec": self.hand.spec, "verdict": verdict, "reason": self.reason, "contact": names,
               "peak_force": max(self.peak), "joints": joints, "stages": self.stages}
        print(f"{self.name} {self.hand.spec}{' ' + grasp_type if grasp_type else ''}")
        print(f"  {'joint':<11} {'last moved in':<15} {'goal':>5} {'angle':>5} {'force':>5} {'peak':>5}  stopped by")
        for n in ih.FINGERS:
            j = joints[n]
            if j["stage"] is not None:
                print(f"  {n:<11} {j['stage']:<15} {j['goal']:5d} {j['angle']:5d} {j['force']:5d} {j['peak_force']:5d}  {j['stop']}")
        return out


# ---------------------------------------------------------------- commands
def cmd_list(lib):
    print(f"{'type':<8} {'hands':<5} {'status':<6} {'width m':<13} use it for")
    for name, g in lib["grasps"].items():
        width = "{:.3f}-{:.3f}".format(*g["width_m"])
        print(f"{name:<8} {g['hands']:<5} {g['status']:<6} {width:<13} {g['use_for']}")
    print("release: opens the hand (hand_skill.py release). status 'guess' = never tried on a real hand.")
    return 0, {"grasps": {n: {k: g[k] for k in ("hands", "status", "width_m", "use_for")} for n, g in lib["grasps"].items()}}


def close_one(run, grasp, lib, p, check_idle=True):
    """Pre-shape, idle-force check, then the stages with the contact stop; sets run.contact. True = held.

    check_idle=False: the check was done earlier with the hand free (inspire_hand.py track, at its pre-shape).
    """
    if not run.to_preshape(grasp, lib, p):
        return False
    closing = sorted({ih.FINGERS.index(j) for st in grasp["stages"] for j in st["goals"]})
    if check_idle and not run.idle_ok(closing, p):
        return False
    for st in grasp["stages"]:
        run.move(_pose(st["goals"], st["name"]), p, st["name"], True)
    for i in closing:
        how, angle = run.stop[i]
        run.contact[i] = how == "contact" and angle - run.goal[i] > p.tol
    return held(grasp, run.contact)


def watch_both(runs, grasp, p, wait_s, deadline=None):
    """Two-hand clamp: nothing moves; poll the fingertip forces until every hand satisfies the held rule or wait_s
    passes (or, if given, the time.monotonic() value deadline). Sets each run.contact from the last reading; returns
    {hand name: held}."""
    t0 = time.monotonic()
    while True:
        ok = {}
        for run in runs:
            force = run.hand.read("force_act")
            run.peak = [max(a, b) for a, b in zip(run.peak, force)]  # noqa: B905
            run.contact = [f >= p.contact_force for f in force]
            ok[run.name] = held(grasp, run.contact)
        if all(ok.values()) or time.monotonic() - t0 >= wait_s or deadline is not None and time.monotonic() >= deadline:
            return ok
        time.sleep(p.poll_s)


def close_both(runs, grasp, lib, p, wait_s, grasp_type, start=True, check_idle=True, deadline=None):
    """The two-hand clamp: both hands to the pre-shape, the idle-force check, then wait up to wait_s for contact on
    both. Returns {hand name: its report}; the verdict is HELD on both or on neither.

    start=False: the hands are already prepared (inspire_hand.py track). check_idle=False: the idle-force check was
    done earlier, with the hands free; by now the paddles may already touch the object. deadline: see watch_both.
    """
    ready, out = True, {}
    for run in runs:
        if start:
            run.start(p)
        used = sorted({ih.FINGERS.index(j) for rule in grasp["held_when"] for j in rule["joints"]})
        ready = run.to_preshape(grasp, lib, p) and (not check_idle or run.idle_ok(used, p)) and ready
    if ready:
        print(f"hands in the {grasp_type} pre-shape; waiting up to {wait_s:g} s for contact on both", flush=True)
    ok = watch_both(runs, grasp, p, wait_s, deadline) if ready else {}
    for run in runs:
        if ready and not all(ok.values()):
            run.reason = f"no contact within {wait_s:g} s" if not ok[run.name] else "the other hand has no contact"
        out[run.name] = run.report(p, "HELD" if ready and all(ok.values()) else "NOT_HELD", grasp_type)
    return out


def cmd_grasp(a, lib, runs, p):
    grasp, out = lib["grasps"][a.type], {}
    if grasp["stages"]:                       # one-handed types: one hand after the other
        for run in runs:
            run.start(p)
            ok = close_one(run, grasp, lib, p)
            out[run.name] = run.report(p, "HELD" if ok else "NOT_HELD", a.type)
    else:                                     # the clamp: both hands to the pre-shape, then wait for contact on both
        out = close_both(runs, grasp, lib, p, grasp["hold_wait_s"] if a.wait is None else a.wait, a.type)
    for name, res in out.items():
        why = f"; {res['reason']}" if res["reason"] else ""
        print(f"GRASP {res['verdict'].replace('_', ' ')} {name} ({a.type}): contact on {res['contact'] or 'no joint'}; "
              f"peak force {res['peak_force']}{why}")
    return out


def cmd_release(a, lib, runs, p):
    pose, out = _pose(lib["release"]["pose"], "release.pose"), {}
    for run in runs:
        run.start(p)
        run.move(pose, p, "open", False)
        res = run.report(p, "OPEN")
        angles = [res["joints"][n]["angle"] for n in ih.FINGERS]
        if any(abs(angles[i] - pose[i]) > lib["release"]["tol"] for i in range(6)):
            res["verdict"] = "NOT_OPEN"
        out[run.name] = res
        print(f"RELEASE {res['verdict'].replace('_', ' ')} {run.name}: angles {angles}")
    return out


def cmd_preshape(a, lib, runs, p):
    grasp, out = lib["grasps"][a.type], {}
    for run in runs:
        run.start(p)
        ok = run.to_preshape(grasp, lib, p)
        out[run.name] = res = run.report(p, "PRESHAPED" if ok else "NOT_PRESHAPED", a.type)
        why = f"; {res['reason']}" if res["reason"] else ""
        print(f"PRESHAPE {res['verdict'].replace('_', ' ')} {run.name} ({a.type}): angles "
              f"{[res['joints'][n]['angle'] for n in ih.FINGERS]}{why}")
    return out


def write_result(path, result):
    """Write the result JSON whole, then rename it into place, so a reader never sees half a file."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def run(a):
    """One command -> (exit code, result). Raises SkillError / HandError for a refusal or a failure."""
    lib = load_library(a.grasps or os.path.join(HERE, "hand_grasps.json"))
    if a.cmd == "list":
        code, body = cmd_list(lib)
        return code, dict(body, ok=True)
    grasp = None
    if a.cmd in ("grasp", "preshape"):
        if a.type not in lib["grasps"]:
            raise SkillError("UNKNOWN_GRASP", f"unknown grasp type {a.type!r}; the library has {sorted(lib['grasps'])}",
                             known=sorted(lib["grasps"]))
        grasp = lib["grasps"][a.type]
    p = Params(lib, grasp, a.set)
    hands = resolve_hands(a.hand, a.config)
    names = [n for n, _ in hands]
    if grasp and grasp["hands"] == "both" and names != list(SIDES):
        raise SkillError("BAD_REQUEST", f"{a.type} is a two-hand grasp: use --hand both (got {' '.join(names)})")
    what = f"About to {a.cmd}{' ' + a.type if grasp else ''} with the {' and '.join(names)} hand"
    first = (grasp or lib["release"]).get("operator_first")
    if not ih.confirm(a, f"{what}. {first}" if first else what):
        raise SkillError("NOT_CONFIRMED", "not confirmed: nothing moved")
    runs = []
    try:
        for name, spec in hands:
            runs.append(Run(name, spec, p))
        try:
            out = {"grasp": cmd_grasp, "release": cmd_release, "preshape": cmd_preshape}[a.cmd](a, lib, runs, p)
        except BaseException:
            for r in runs:
                freeze(r.hand)
            raise
    finally:
        for r in runs:
            r.hand.close()
    good = {"grasp": "HELD", "release": "OPEN", "preshape": "PRESHAPED"}[a.cmd]
    ok = all(res["verdict"] == good for res in out.values())
    return (0 if ok else 1), {"ok": ok, "hands": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("list", "grasp types in the library; nothing moves"),
                       ("grasp", "MOVES: open, pre-shape, staged close with the contact stop; HELD or NOT_HELD"),
                       ("release", "MOVES: open the hand(s)"),
                       ("preshape", "MOVES: open, then the grasp's pre-shape; nothing closes")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--grasps", help="grasp library JSON (default: hand_grasps.json next to this script)")
        s.add_argument("--result", help="write the result JSON to this file")
        if name in MOVING:
            s.add_argument("--hand", action="append", metavar="left|right|both|NAME=SPEC")
            s.add_argument("--config", help="gripper.json with the hand addresses")
            s.add_argument("--set", action="append", metavar="KEY=VALUE", help="override one of the library's defaults")
            s.add_argument("--yes", action="store_true", help="do not ask before moving")
        if name in ("grasp", "preshape"):
            s.add_argument("--type", required=True, help="grasp type (see: hand_skill.py list)")
        if name == "grasp":
            s.add_argument("--wait", type=float, help="two-hand clamp: seconds to wait for contact")
    a = ap.parse_args(argv)
    result = {"format": RESULT_FORMAT, "cmd": a.cmd, "grasp_type": getattr(a, "type", None),
              "stamp": time.strftime("%Y%m%d_%H%M%S"), "ok": False, "hands": {}, "error": None}
    try:
        code, body = run(a)
        result.update(body)
    except SkillError as e:
        code, result["error"] = 2, dict(e.detail, code=e.code, message=e.message)
    except ih.HandError as e:
        code, result["error"] = 2, {"code": "HAND_ERROR", "message": str(e)}
    except KeyboardInterrupt:
        code, result["error"] = 2, {"code": "INTERRUPTED", "message": "interrupted; joints commanded to where they were"}
    if result["error"]:
        print(f"ERROR {result['error']['code']}: {result['error']['message']}", file=sys.stderr)
    if a.result:
        try:
            write_result(a.result, result)
        except OSError as e:
            print(f"ERROR: cannot write the result to {a.result}: {e}", file=sys.stderr)
            return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
