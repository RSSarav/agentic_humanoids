#!/usr/bin/env python3
"""Hand side of a streamed pick: fire the plan's hand actions from the moment stream_motion.py sends the motion.

Used by `stream_motion.py --hands hand_schedule.json` (same folder on the robot; Python 3.8+, standard library only).
Before anything is sent the schedule is read, checked against the motion and printed; a schedule with actions and no
hand tool stops there (exit 3, nothing sent): a pick never plays without its hand. Right after the send the hand tool
is started with that moment as time zero (plus --hand-t0-offset):
  python3 inspire_hand.py track --config gripper.json [--grasps hand_grasps.json] --track hand_schedule.json
      --start-on epoch --t0 <unix s> --yes --log <hand-out>/hand_log.jsonl --result <hand-out>/hand_result.json
(--grasps when hand_grasps.json is next to the hand tool. An action with a grasp type needs that file with the type,
and hand_skill.py: without them nothing is sent, exit 3.)
stream_motion.py then waits for it and exits 4 if it failed; the motion was sent by then and keeps playing.

The hand state before the motion (the schedule's "before") is not set here: scripts/real/g1_task.sh reads it with
  python3 hand_run.py before hand_schedule.json
Sample output:
  right:open

Hand steps of a plan (close_hand / open_hand run on their own; hand_steps.json is written by g1_task.sh push):
  python3 hand_run.py steps hand_steps.json --list                    # what would run; nothing moves
  python3 hand_run.py steps hand_steps.json --out DIR --yes           # MOVES: every step, in order
  python3 hand_run.py steps hand_steps.json --phase after --motion <reference folder> --out DIR --yes
Each step runs `python3 hand_skill.py <step args> --grasps hand_grasps.json --config gripper.json --result
DIR/<step>_result.json [--yes]` (files next to this script). --phase before / after picks the steps on that side of
the plan's motion; with --motion the steps wait for the motion's whole duration first (its frame count at 50 Hz;
call this once stream_motion.py has returned). The first step that does not succeed stops the rest.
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


class HandRun:
    """The hands of one streamed motion: checked and printed on creation, start() right after the send, finish() at the end.

    Raises ValueError (nothing may be sent then) when the schedule is unreadable or does not fit the motion, or when
    it has actions and the hand tool, a given config or the output folder is missing, or names a grasp type that the
    grasp library next to the tool (hand_grasps.json, with hand_skill.py) cannot run.
    """

    def __init__(self, schedule, n_frames, out_dir=None, tool=None, config=None, t0_offset=0.0):
        self.path, self.offset, self.proc, self.why = schedule, t0_offset, None, None
        self.sched = load_schedule(schedule)
        self.out = out_dir or os.path.dirname(os.path.abspath(schedule))
        self.tool = tool or os.path.join(HERE, "inspire_hand.py")
        default = os.path.join(HERE, "gripper.json")   # written by scripts/real/g1_task.sh gripper
        self.config = config or (default if os.path.isfile(default) else None)
        grasps = os.path.join(os.path.dirname(os.path.abspath(self.tool)), "hand_grasps.json")
        self.grasps = grasps if os.path.isfile(grasps) else None   # typed grasps (g1_task.sh refreshes the file)
        self.result = os.path.join(self.out, "hand_result.json")
        before = ", ".join(f"{h} {s}" for h, s in self.sched["before"])
        print(f"hands: {len(self.sched['actions'])} timed action(s) from {schedule}"
              + (f"; set before the motion: {before}" if before else ""), flush=True)
        for t, hand, action, kind in self.sched["actions"]:
            print(f"  t={t:6.2f} s  {hand} {action}" + (f" ({kind})" if kind else ""), flush=True)
        bad = schedule_mismatch(self.sched, n_frames)
        if bad:
            raise ValueError(f"{schedule}: {bad}")
        if not self.sched["actions"]:
            return
        if not os.path.isfile(self.tool):
            raise ValueError(f"the plan moves the hands and the hand tool {self.tool} is missing (scripts/real/g1_task.sh setup)")
        if config and not os.path.isfile(config):
            raise ValueError(f"the hand config {config} is missing")
        typed = sorted({kind for _, _, _, kind in self.sched["actions"] if kind})
        if typed:   # without the library the tool would run its fixed close instead; an unknown type fails after the send
            try:
                with open(grasps) as f:
                    known = json.load(f)["grasps"]
                typed = [k for k in typed if not (known.get(k) or {}).get("stages")]
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                raise ValueError(f"the plan asks for grasp type {', '.join(typed)} and the grasp library {grasps} "
                                 f"cannot be read ({e}); scripts/real/g1_task.sh refreshes it on every run") from None
            if typed:
                raise ValueError(f"the grasp library {grasps} has no one-hand grasp type {', '.join(typed)}")
            if not os.path.isfile(os.path.join(os.path.dirname(grasps), "hand_skill.py")):
                raise ValueError(f"typed grasps need hand_skill.py next to {self.tool} (scripts/real/g1_task.sh setup)")
        try:
            os.makedirs(self.out, exist_ok=True)
            if os.path.exists(self.result):   # a result left by an earlier attempt must not pass for this one
                os.remove(self.result)
        except OSError as e:
            raise ValueError(f"cannot prepare the hand output folder {self.out} ({e})") from None

    def start(self, t_sent):
        """Start the hand tool with time zero = t_sent + offset (call right after the motion is sent); never raises."""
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
        if self.why:
            print(f"stream_motion: HAND TOOL FAILED: {self.why}. THE MOTION WAS ALREADY SENT: the controller plays it "
                  f"without the planned hand actions, or with part of them. Watch the robot; stop it in the controller "
                  f"terminal if needed. Hand log and result, if any: {self.out}", file=sys.stderr, flush=True)
            return EXIT_FAILED
        if self.sched["actions"]:
            print(f"hands: the hand tool exited 0 (every action fired, every grasp held); result {self.result}", flush=True)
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


def run_steps(path, phase="all", out_dir=None, motion_dir=None, yes=False, list_only=False, tool=None):
    """Run (or list) the hand steps of one phase, in order; returns the exit code (0, 1 a step did not succeed,
    3 nothing was run)."""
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
        wait = motion_seconds(motion_dir) if motion_dir else 0.0
        os.makedirs(out, exist_ok=True)
        for s in steps:   # a result left by an earlier attempt must not pass for this one
            old = os.path.join(out, f"{s['step']}_result.json")
            if os.path.exists(old):
                os.remove(old)
    except (OSError, ValueError) as e:
        print(f"hand steps: NOT RUN: {e}", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    if wait:
        print(f"hand steps: waiting {wait:.1f} s for the motion to finish ({os.path.basename(os.path.normpath(motion_dir))})", flush=True)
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
    p.add_argument("--motion", metavar="DIR", help="reference folder just streamed: wait its duration first")
    p.add_argument("--yes", action="store_true", help="passed on to hand_skill.py: do not ask before moving")
    p.add_argument("--list", action="store_true", help="only print the steps")
    a = ap.parse_args(argv)
    if a.cmd == "steps":
        return run_steps(a.file, a.phase, a.out, a.motion, a.yes, a.list)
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
