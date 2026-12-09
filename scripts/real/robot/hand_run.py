#!/usr/bin/env python3
"""Hand side of a streamed pick: fire the plan's hand actions from the moment stream_motion.py sends the motion.

Used by `stream_motion.py --hands hand_schedule.json` (same folder on the robot; Python 3.8+, standard library only).
Before anything is sent the schedule is read, checked against the motion and printed; a schedule with actions and no
hand tool stops there (exit 3, nothing sent): a pick never plays without its hand. Right after the send the hand tool
is started with that moment as time zero (plus --hand-t0-offset):
  python3 inspire_hand.py track --config gripper.json [--grasps hand_grasps.json] --track hand_schedule.json
      --start-on epoch --t0 <unix s> --yes --log <hand-out>/hand_log.jsonl --result <hand-out>/hand_result.json
(--grasps when hand_grasps.json is next to the hand tool. An action with a grasp type needs that file with the type,
and hand_skill.py; a two-hand type (the clamp) must be scheduled for both hands at the same time. Otherwise nothing is
sent, exit 3.) The moment of the send is written to <hand-out>/motion_sent.json.
stream_motion.py then waits for the hand tool, prints what its result says (pre-shapes, each action, grasp type, two
hands together or not) and exits 4 if it failed; the motion was sent by then and keeps playing.

The hand state before the motion (the schedule's "before") is not set here: scripts/real/g1_task.sh reads it with
  python3 hand_run.py before hand_schedule.json
Sample output:
  right:open

Hand steps of a plan (close_hand / open_hand run on their own; hand_steps.json is written by g1_task.sh push):
  python3 hand_run.py steps hand_steps.json --list                    # what would run; nothing moves
  python3 hand_run.py steps hand_steps.json --out DIR --yes           # MOVES: every step, in order
  python3 hand_run.py steps hand_steps.json --phase after --motion <reference folder> [--sent DIR/motion_sent.json]
      [--margin-s 1.0] --out DIR --yes
Each step runs `python3 hand_skill.py <step args> --grasps hand_grasps.json --config gripper.json --result
DIR/<step>_result.json [--yes]` (files next to this script). --phase before / after picks the steps on that side of
the plan's motion; with --motion the steps wait until the motion has ended (its frame count at 50 Hz) plus --margin-s:
counted from the send time in --sent (written by stream_motion.py --hands for this motion), else from now (call this
once stream_motion.py has returned). The first step that does not succeed stops the rest.
Exit code: 0 every step succeeded, 1 a step did not, 3 nothing was run (bad file, missing tool or library).
Sample output:
  hand step step0 (close_hand): grasp --type power --hand right
  ...
  hand steps: 1/1 done
"""
import argparse
import json
import os
import subprocess
import sys
import time

FPS = 50                                 # the controller plays references at 50 Hz
HAND_ACTIONS = ("open", "grasp", "release")
BEFORE_STATES = ("open", "close")
HANDS = ("left", "right", "both")
STEP_ACTIONS = ("grasp", "release")      # hand_skill.py commands a plan's hand step may run
EXIT_REFUSED = 3                         # the hand part cannot run: nothing was sent
EXIT_FAILED = 4                          # the motion was sent, the hand tool failed
AFTER_MARGIN_S = 1.0                     # a step after a motion starts this long after the motion's last frame is due
HERE = os.path.dirname(os.path.abspath(__file__))


def load_schedule(path):
    """Hand schedule of a pick: the file's dict with "before" as [(hand, state)] and "actions" as sorted
    [(t_s, hand, action, grasp type or "")].

    Times are seconds from the start of the streamed motion. Raises ValueError with the reason for an unreadable
    file, a version other than 1, or a hand, state or action this tool does not know.
    Sample: {"before": [{"hand": "right", "action": "open"}], "actions": [{"t_s": 12.3, "hand": "right", "action": "grasp"}]}
            -> {"before": [("right", "open")], "actions": [(12.3, "right", "grasp", "")]}
    """
    try:
        with open(path) as f:
            s = json.load(f)
        if not isinstance(s, dict):
            raise ValueError("not a JSON object")
        if s.get("version", 1) != 1:
            raise ValueError(f"version {s.get('version')!r} (this tool reads version 1)")
        actions = sorted((float(r["t_s"]), str(r["hand"]), str(r["action"]), str(r.get("grasp") or ""))
                         for r in s.get("actions") or [])
        before = [(str(r["hand"]), str(r["action"])) for r in s.get("before") or []]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path}: {e}") from None
    for t, hand, action, _ in actions:
        if not t >= 0 or hand not in HANDS[:2] or action not in HAND_ACTIONS:
            raise ValueError(f"{path}: bad action {t}:{hand}:{action} (hands {HANDS[:2]}, actions {HAND_ACTIONS})")
    for hand, state in before:
        if hand not in HANDS or state not in BEFORE_STATES:
            raise ValueError(f"{path}: bad before state {hand}:{state} (hands {HANDS}, states {BEFORE_STATES})")
    return dict(s, actions=actions, before=before)


def schedule_mismatch(sched, n_frames):
    """Why a schedule does not belong to a motion of n_frames frames (None when it fits).

    Sample: schedule_mismatch({"frames": 1500, "actions": [(12.3, "right", "grasp", "")]}, 1420)
            -> 'the schedule is for 1500 frames, the motion has 1420'
    """
    if sched.get("fps") not in (None, FPS):
        return f"the schedule is for {sched['fps']} Hz, the controller plays at {FPS} Hz"
    if sched.get("frames") is not None and sched["frames"] != n_frames:
        return f"the schedule is for {sched['frames']} frames, the motion has {n_frames}"
    late = [a[0] for a in sched["actions"] if a[0] > n_frames / FPS]
    if late:
        return f"the action at {late[0]:.2f} s is after the end of the motion ({n_frames / FPS:.2f} s)"
    return None


def hand_argv(tool, config, schedule, t0, out_dir, grasps=None):
    """Command line of the hand tool for one streamed motion (config None: the tool's own defaults; grasps: the
    grasp library for typed grasps, or None).

    Sample: hand_argv("inspire_hand.py", "gripper.json", "hand_schedule.json", 1765200000.25, "out")[2:] ->
      ['track', '--config', 'gripper.json', '--track', 'hand_schedule.json', '--start-on', 'epoch', '--t0',
       '1765200000.250000', '--yes', '--log', 'out/hand_log.jsonl', '--result', 'out/hand_result.json']
    """
    return ([sys.executable, tool, "track"] + (["--config", config] if config else [])
            + (["--grasps", grasps] if grasps else []) + ["--track", schedule, "--start-on", "epoch", "--t0", f"{t0:.6f}", "--yes",
               "--log", os.path.join(out_dir, "hand_log.jsonl"), "--result", os.path.join(out_dir, "hand_result.json")])


def typed_problem(actions, known):
    """Why the grasp library (its "grasps": {type: {"stages": [...]}}) cannot run a schedule's typed grasps, or None.

    A type without closing stages is a two-hand type (the clamp): the hand tool runs it only when exactly two hands
    have it at the same t_s, as one grasp.
    Sample: typed_problem([(8.0, "right", "grasp", "clamp")], {"clamp": {"stages": []}})
            -> 'the two-hand grasp type clamp at 8.00 s is scheduled for 1 hand(s): it needs both hands at the same time'
    """
    for t, _, action, kind in actions:
        if action != "grasp" or not kind:
            continue
        if kind not in known:
            return f"no grasp type {kind} (it has {', '.join(sorted(known))})"
        hands = {h for t2, h, a2, k2 in actions if (t2, a2, k2) == (t, action, kind)}
        if not known[kind].get("stages") and len(hands) != 2:
            return f"the two-hand grasp type {kind} at {t:.2f} s is scheduled for {len(hands)} hand(s): it needs both hands at the same time"
    return None


def result_lines(result):
    """What a hand tool result says happened, one line per pre-shape and per action that fired.

    Sample: result_lines({"preshaped": {"right": {"grasp_type": "tripod", "reached": True, "idle_ok": True}}, "events": [
                {"event": "grasp", "t_s": 8.08, "hand": "right", "late_s": 0.01, "grasp_type": "tripod", "held": True}]})
            -> ['right pre-shaped for tripod at the start: reached, idle-force check passed',
                't=  8.08 s  right grasp (tripod): HELD, 0.01 s late']
    """
    lines = []
    for name, p in sorted((result.get("preshaped") or {}).items()):
        check = "" if p.get("idle_ok") is None else ", idle-force check " + ("passed" if p["idle_ok"] else "FAILED")
        lines.append(f"{name} pre-shaped for {p.get('grasp_type')} at the start: {'reached' if p.get('reached') else 'NOT reached'}"
                     + check + (f" ({p['reason']})" if p.get("reason") else ""))
    for e in result.get("events") or []:
        if e.get("event") not in HAND_ACTIONS:
            continue
        line = f"t={e.get('t_s', 0.0):6.2f} s  {e.get('hand')} {e['event']}"
        if e["event"] == "grasp":
            line += (f" ({e.get('grasp_type', 'fixed')})" + (f" together with {e['together_with']}" if e.get("together_with") else "") + ": "
                     + ("HELD" if e.get("held") else f"REFUSED: {e['refused']}" if e.get("refused") else
                        "NOT HELD" + (f" ({e['reason']})" if e.get("reason") else "")))
        line += f", {e['late_s']:.2f} s late" if isinstance(e.get("late_s"), (int, float)) else ""
        lines.append(line + (f"; idle-force check {e['idle_check']}" if e.get("idle_check") else ""))
    if result.get("stopped_early"):
        lines.append("the tool stopped before every action had fired")
    if result.get("error"):
        lines.append(f"error: {result['error']}")
    if result.get("held_at"):
        lines.append(f"every joint was commanded to its measured angle: {result['held_at']}")
    return lines


class HandRun:
    """The hands of one streamed motion: checked and printed on creation, start() right after the send, finish() at the end.

    Raises ValueError (nothing may be sent then) when the schedule is unreadable or does not fit the motion, or when
    it has actions and the hand tool, a given config or the output folder is missing, or names a grasp type that the
    grasp library next to the tool (hand_grasps.json, with hand_skill.py) cannot run (typed_problem).
    start() also writes <out>/motion_sent.json ({"t_sent", "frames", "duration_s"}) for the hand steps after the motion.
    """

    def __init__(self, schedule, n_frames, out_dir=None, tool=None, config=None, t0_offset=0.0):
        self.path, self.offset, self.proc, self.why, self.frames = schedule, t0_offset, None, None, n_frames
        self.sched = load_schedule(schedule)
        self.out = out_dir or os.path.dirname(os.path.abspath(schedule))
        self.tool = tool or os.path.join(HERE, "inspire_hand.py")
        default = os.path.join(HERE, "gripper.json")   # written by scripts/real/g1_task.sh gripper
        self.config = config or (default if os.path.isfile(default) else None)
        grasps = os.path.join(os.path.dirname(os.path.abspath(self.tool)), "hand_grasps.json")
        self.grasps = grasps if os.path.isfile(grasps) else None   # typed grasps (g1_task.sh refreshes the file)
        self.result, self.sent = os.path.join(self.out, "hand_result.json"), os.path.join(self.out, "motion_sent.json")
        before = ", ".join(f"{h} {s}" for h, s in self.sched["before"])
        print(f"hands: {len(self.sched['actions'])} timed action(s) from {schedule}"
              + (f"; set before the motion: {before}" if before else ""), flush=True)
        for t, hand, action, kind in self.sched["actions"]:
            print(f"  t={t:6.2f} s  {hand} {action}" + (f" ({kind})" if kind else ""), flush=True)
        bad = schedule_mismatch(self.sched, n_frames)
        if bad:
            raise ValueError(f"{schedule}: {bad}")
        try:   # a send time or a result left by an earlier attempt must not be taken for this one
            os.makedirs(self.out, exist_ok=True)
            for old in (self.sent, self.result):
                if os.path.exists(old):
                    os.remove(old)
        except OSError as e:
            raise ValueError(f"cannot prepare the hand output folder {self.out} ({e})") from None
        if not self.sched["actions"]:
            return
        if not os.path.isfile(self.tool):
            raise ValueError(f"the plan moves the hands and the hand tool {self.tool} is missing (scripts/real/g1_task.sh setup)")
        if config and not os.path.isfile(config):
            raise ValueError(f"the hand config {config} is missing")
        typed = sorted({kind for _, _, action, kind in self.sched["actions"] if kind and action == "grasp"})
        if typed:   # without the library the tool would run its fixed close instead; a type it refuses fails after the send
            try:
                with open(grasps) as f:
                    bad = typed_problem(self.sched["actions"], json.load(f)["grasps"])
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                raise ValueError(f"the plan asks for grasp type {', '.join(typed)} and the grasp library {grasps} "
                                 f"cannot be read ({e}); scripts/real/g1_task.sh refreshes it on every run") from None
            if bad:
                raise ValueError(f"the grasp library {grasps}: {bad}")
            if not os.path.isfile(os.path.join(os.path.dirname(grasps), "hand_skill.py")):
                raise ValueError(f"typed grasps need hand_skill.py next to {self.tool} (scripts/real/g1_task.sh setup)")

    def start(self, t_sent):
        """Note the send time (motion_sent.json) and start the hand tool with time zero = t_sent + offset (call right
        after the motion is sent); never raises."""
        try:
            with open(self.sent + ".tmp", "w") as f:
                json.dump({"t_sent": t_sent, "frames": self.frames, "duration_s": self.frames / FPS}, f)
            os.replace(self.sent + ".tmp", self.sent)
        except OSError as e:   # the hand steps after the motion then count their wait from when they start
            print(f"hands: could not write {self.sent} ({e})", flush=True)
        if not self.sched["actions"]:
            return
        cmd = hand_argv(self.tool, self.config, self.path, t_sent + self.offset, self.out, self.grasps)
        try:
            self.proc = subprocess.Popen(cmd)
        except OSError as e:
            self.why = f"could not start ({e})"
        print(f"hands: time zero {t_sent + self.offset:.3f}; {' '.join(cmd)}", flush=True)

    def finish(self):
        """Wait for the hand tool; returns the exit code for stream_motion.py (0, or 4 with the reason printed)."""
        if self.proc is not None:
            try:
                rc = self.proc.wait()
            except KeyboardInterrupt:
                self.proc.terminate()
                rc = self.proc.wait()
            self.why = None if rc == 0 else f"exited with code {rc}"
            try:
                with open(self.result) as f:
                    lines = result_lines(json.load(f))
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                lines = [f"no readable result ({e})"]
            print(f"hands: the hand tool exited {rc}; its result {self.result} says:", flush=True)
            for line in lines:
                print(f"  {line}", flush=True)
        if self.why:
            print(f"stream_motion: HAND TOOL FAILED: {self.why}. THE MOTION WAS ALREADY SENT: the controller plays it "
                  f"without the planned hand actions, or with part of them. Watch the robot; stop it in the controller "
                  f"terminal if needed. Hand log and result, if any: {self.out}", file=sys.stderr, flush=True)
            return EXIT_FAILED
        return 0


def prepare(a, n_frames):
    """HandRun from stream_motion.py's arguments; on a problem prints why and exits 3 (nothing was sent)."""
    try:
        return HandRun(a.hands, n_frames, a.hand_out, a.hand_tool, a.hand_config, a.hand_t0_offset)
    except ValueError as e:
        print(f"stream_motion: NOT SENT: hands: {e}", file=sys.stderr, flush=True)
        sys.exit(EXIT_REFUSED)


def load_steps(path, phase="all"):
    """Steps of a hand_steps.json for one phase ("before" / "after" the plan's motion, or "all"), in order.

    Each step is {"step", "skill_id", "args": [hand_skill.py arguments], "after_motion"}. Raises ValueError with the
    reason for an unreadable file, a version other than 1, or a step that is not a grasp or a release.
    """
    try:
        with open(path) as f:
            d = json.load(f)
        if not isinstance(d, dict) or d.get("version") != 1:
            raise ValueError("not a version 1 hand_steps.json")
        steps = [dict(s, step=str(s["step"]), args=[str(w) for w in s["args"]]) for s in d["steps"]]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path}: {e}") from None
    for s in steps:
        if not s["args"] or s["args"][0] not in STEP_ACTIONS or os.sep in s["step"] or not s["step"]:
            raise ValueError(f"{path}: bad step {s['step']!r}: {' '.join(s['args'])} (actions {STEP_ACTIONS})")
    return [s for s in steps if phase == "all" or bool(s.get("after_motion")) == (phase == "after")]


def motion_seconds(motion_dir):
    """Duration of a reference folder at 50 Hz, from the rows of its joint_pos.csv. Sample: 1420 frames -> 28.4"""
    with open(os.path.join(motion_dir, "joint_pos.csv")) as f:
        rows = sum(1 for line in f if line.strip()) - 1   # one header line
    if rows < 1:
        raise ValueError(f"{motion_dir}/joint_pos.csv has no frames")
    return rows / FPS


def after_motion_wait(motion_dir, sent_file=None, margin_s=AFTER_MARGIN_S, now=None):
    """(seconds to wait before a step after the motion, how that was counted): until the motion's end plus margin_s.

    The end is the send time in sent_file (motion_sent.json of this motion: same frame count, not in the future) plus
    the motion's duration; without a usable send time it is counted from now, which is later, never earlier.
    Sample: a 1352-frame motion sent 10.4 s ago, margin 1.0 -> (17.64, "sent 10.4 s ago")
    """
    now = time.time() if now is None else now
    duration = motion_seconds(motion_dir)
    if sent_file:
        try:
            with open(sent_file) as f:
                sent = json.load(f)
            ago = now - float(sent["t_sent"])
            if sent.get("frames") == round(duration * FPS) and ago >= 0:
                return max(0.0, duration + margin_s - ago), f"sent {ago:.1f} s ago"
            why = f"{sent_file} is not of this motion"
        except (OSError, ValueError, KeyError, TypeError) as e:
            why = f"no send time in {sent_file} ({e})"
    else:
        why = "no send time"
    return duration + margin_s, f"{why}: counted from now"


def step_argv(step, tool, out_dir, yes):
    """Command line of the hand skill for one step.

    Sample: step_argv({"step": "step0", "args": ["grasp", "--type", "power", "--hand", "right"]}, "t/hand_skill.py", "out", True)[1:]
      -> ['t/hand_skill.py', 'grasp', '--type', 'power', '--hand', 'right', '--grasps', 't/hand_grasps.json',
          '--config', 't/gripper.json', '--result', 'out/step0_result.json', '--yes']
    """
    tools = os.path.dirname(tool)
    return ([sys.executable, tool] + step["args"]
            + ["--grasps", os.path.join(tools, "hand_grasps.json"), "--config", os.path.join(tools, "gripper.json"),
               "--result", os.path.join(out_dir, f"{step['step']}_result.json")] + (["--yes"] if yes else []))


def run_steps(path, phase="all", out_dir=None, motion_dir=None, yes=False, list_only=False, tool=None, sent_file=None,
              margin_s=AFTER_MARGIN_S):
    """Run (or list) the hand steps of one phase, in order; returns the exit code (0, 1 a step did not succeed,
    3 nothing was run). With motion_dir they first wait for the motion to end (after_motion_wait)."""
    tool = tool or os.path.join(HERE, "hand_skill.py")
    out = out_dir or os.path.dirname(os.path.abspath(path))
    try:
        steps = load_steps(path, phase)
        if list_only:
            for s in steps:
                print(f"{s['step']} {s.get('skill_id') or s['args'][0]}: {' '.join(s['args'])}")
            return 0
        if not steps:
            return 0
        for need in (tool, os.path.join(os.path.dirname(tool), "hand_grasps.json")):
            if not os.path.isfile(need):
                raise ValueError(f"{need} is missing (scripts/real/g1_task.sh setup; the grasp library is refreshed on every run)")
        wait, how = after_motion_wait(motion_dir, sent_file, margin_s) if motion_dir else (0.0, "")
        os.makedirs(out, exist_ok=True)
        for s in steps:   # a result left by an earlier attempt must not pass for this one
            old = os.path.join(out, f"{s['step']}_result.json")
            if os.path.exists(old):
                os.remove(old)
    except (OSError, ValueError) as e:
        print(f"hand steps: NOT RUN: {e}", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    if motion_dir:
        print(f"hand steps: waiting {wait:.1f} s for the motion to finish ({os.path.basename(os.path.normpath(motion_dir))}, "
              f"{motion_seconds(motion_dir):.1f} s + {margin_s:g} s; {how})", flush=True)
        time.sleep(wait)
    for i, s in enumerate(steps):
        print(f"hand step {s['step']} ({s.get('skill_id') or s['args'][0]}): {' '.join(s['args'])}", flush=True)
        try:
            rc = subprocess.call(step_argv(s, tool, out, yes))
        except OSError as e:
            rc = f"could not start ({e})"
        if rc != 0:
            left = [x["step"] for x in steps[i + 1:]]
            print(f"hand steps: {s['step']} did not succeed (exit {rc}): {os.path.join(out, s['step'] + '_result.json')}"
                  + (f"; NOT RUN: {', '.join(left)}" if left else ""), file=sys.stderr, flush=True)
            return 1
    print(f"hand steps: {len(steps)}/{len(steps)} done", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("before", help="print the hand states a schedule wants set before the motion")
    p.add_argument("schedule")
    p = sub.add_parser("steps", help="MOVES: run the hand steps of a plan (hand_steps.json)")
    p.add_argument("file")
    p.add_argument("--phase", choices=("all", "before", "after"), default="all", help="side of the plan's motion")
    p.add_argument("--out", metavar="DIR", help="folder for <step>_result.json (default: next to the file)")
    p.add_argument("--motion", metavar="DIR", help="reference folder just streamed: wait until it has ended first")
    p.add_argument("--sent", metavar="FILE", help="motion_sent.json of that motion (stream_motion.py --hands): its send "
                                                  "time; without it the wait is counted from now")
    p.add_argument("--margin-s", type=float, default=AFTER_MARGIN_S,
                   help=f"seconds after the motion's last frame is due before the first step (default {AFTER_MARGIN_S})")
    p.add_argument("--yes", action="store_true", help="passed on to hand_skill.py: do not ask before moving")
    p.add_argument("--list", action="store_true", help="only print the steps")
    a = ap.parse_args(argv)
    if a.cmd == "steps":
        return run_steps(a.file, a.phase, a.out, a.motion, a.yes, a.list, sent_file=a.sent, margin_s=a.margin_s)
    try:
        sched = load_schedule(a.schedule)
    except ValueError as e:
        print(f"hand_run: {e}", file=sys.stderr)
        return 1
    for hand, state in sched["before"]:
        print(f"{hand}:{state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
