#!/usr/bin/env python3
"""Hand side of a streamed pick: fire the plan's hand actions from the moment stream_motion.py sends the motion.

Used by `stream_motion.py --hands hand_schedule.json` (same folder on the robot; Python 3.8+, standard library only).
Before anything is sent the schedule is read, checked against the motion and printed; a schedule with actions and no
hand tool stops there (exit 3, nothing sent): a pick never plays without its hand. Right after the send the hand tool
is started with that moment as time zero (plus --hand-t0-offset):
  python3 inspire_hand.py track --config gripper.json --track hand_schedule.json --start-on epoch --t0 <unix s> --yes
      --log <hand-out>/hand_log.jsonl --result <hand-out>/hand_result.json
stream_motion.py then waits for it and exits 4 if it failed; the motion was sent by then and keeps playing.

The hand state before the motion (the schedule's "before") is not set here: scripts/real/g1_task.sh reads it with
  python3 hand_run.py before hand_schedule.json
Sample output:
  right:open
"""
import json
import os
import subprocess
import sys

FPS = 50                                 # the controller plays references at 50 Hz
HAND_ACTIONS = ("open", "grasp", "release")
BEFORE_STATES = ("open", "close")
HANDS = ("left", "right", "both")
EXIT_REFUSED = 3                         # the hand part cannot run: nothing was sent
EXIT_FAILED = 4                          # the motion was sent, the hand tool failed
HERE = os.path.dirname(os.path.abspath(__file__))


def load_schedule(path):
    """Hand schedule of a pick: the file's dict with "before" as [(hand, state)] and "actions" as sorted [(t_s, hand, action)].

    Times are seconds from the start of the streamed motion. Raises ValueError with the reason for an unreadable
    file, a version other than 1, or a hand, state or action this tool does not know.
    Sample: {"before": [{"hand": "right", "action": "open"}], "actions": [{"t_s": 12.3, "hand": "right", "action": "grasp"}]}
            -> {"before": [("right", "open")], "actions": [(12.3, "right", "grasp")]}
    """
    try:
        with open(path) as f:
            s = json.load(f)
        if not isinstance(s, dict):
            raise ValueError("not a JSON object")
        if s.get("version", 1) != 1:
            raise ValueError(f"version {s.get('version')!r} (this tool reads version 1)")
        actions = sorted((float(r["t_s"]), str(r["hand"]), str(r["action"])) for r in s.get("actions") or [])
        before = [(str(r["hand"]), str(r["action"])) for r in s.get("before") or []]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path}: {e}") from None
    for t, hand, action in actions:
        if not t >= 0 or hand not in HANDS[:2] or action not in HAND_ACTIONS:
            raise ValueError(f"{path}: bad action {t}:{hand}:{action} (hands {HANDS[:2]}, actions {HAND_ACTIONS})")
    for hand, state in before:
        if hand not in HANDS or state not in BEFORE_STATES:
            raise ValueError(f"{path}: bad before state {hand}:{state} (hands {HANDS}, states {BEFORE_STATES})")
    return dict(s, actions=actions, before=before)


def schedule_mismatch(sched, n_frames):
    """Why a schedule does not belong to a motion of n_frames frames (None when it fits).

    Sample: schedule_mismatch({"frames": 1500, "actions": [(12.3, "right", "grasp")]}, 1420)
            -> 'the schedule is for 1500 frames, the motion has 1420'
    """
    if sched.get("fps") not in (None, FPS):
        return f"the schedule is for {sched['fps']} Hz, the controller plays at {FPS} Hz"
    if sched.get("frames") is not None and sched["frames"] != n_frames:
        return f"the schedule is for {sched['frames']} frames, the motion has {n_frames}"
    late = [t for t, _, _ in sched["actions"] if t > n_frames / FPS]
    if late:
        return f"the action at {late[0]:.2f} s is after the end of the motion ({n_frames / FPS:.2f} s)"
    return None


def hand_argv(tool, config, schedule, t0, out_dir):
    """Command line of the hand tool for one streamed motion (config None: the tool's own defaults).

    Sample: hand_argv("inspire_hand.py", "gripper.json", "hand_schedule.json", 1765200000.25, "out")[2:] ->
      ['track', '--config', 'gripper.json', '--track', 'hand_schedule.json', '--start-on', 'epoch', '--t0',
       '1765200000.250000', '--yes', '--log', 'out/hand_log.jsonl', '--result', 'out/hand_result.json']
    """
    return ([sys.executable, tool, "track"] + (["--config", config] if config else [])
            + ["--track", schedule, "--start-on", "epoch", "--t0", f"{t0:.6f}", "--yes",
               "--log", os.path.join(out_dir, "hand_log.jsonl"), "--result", os.path.join(out_dir, "hand_result.json")])


class HandRun:
    """The hands of one streamed motion: checked and printed on creation, start() right after the send, finish() at the end.

    Raises ValueError (nothing may be sent then) when the schedule is unreadable or does not fit the motion, or when
    it has actions and the hand tool, a given config or the output folder is missing.
    """

    def __init__(self, schedule, n_frames, out_dir=None, tool=None, config=None, t0_offset=0.0):
        self.path, self.offset, self.proc, self.why = schedule, t0_offset, None, None
        self.sched = load_schedule(schedule)
        self.out = out_dir or os.path.dirname(os.path.abspath(schedule))
        self.tool = tool or os.path.join(HERE, "inspire_hand.py")
        default = os.path.join(HERE, "gripper.json")   # written by scripts/real/g1_task.sh gripper
        self.config = config or (default if os.path.isfile(default) else None)
        self.result = os.path.join(self.out, "hand_result.json")
        before = ", ".join(f"{h} {s}" for h, s in self.sched["before"])
        print(f"hands: {len(self.sched['actions'])} timed action(s) from {schedule}"
              + (f"; set before the motion: {before}" if before else ""), flush=True)
        for t, hand, action in self.sched["actions"]:
            print(f"  t={t:6.2f} s  {hand} {action}", flush=True)
        bad = schedule_mismatch(self.sched, n_frames)
        if bad:
            raise ValueError(f"{schedule}: {bad}")
        if not self.sched["actions"]:
            return
        if not os.path.isfile(self.tool):
            raise ValueError(f"the plan moves the hands and the hand tool {self.tool} is missing (scripts/real/g1_task.sh setup)")
        if config and not os.path.isfile(config):
            raise ValueError(f"the hand config {config} is missing")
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
        cmd = hand_argv(self.tool, self.config, self.path, t_sent + self.offset, self.out)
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


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] != "before":
        print("usage: hand_run.py before <hand_schedule.json>", file=sys.stderr)
        return 2
    try:
        sched = load_schedule(argv[1])
    except ValueError as e:
        print(f"hand_run: {e}", file=sys.stderr)
        return 1
    for hand, state in sched["before"]:
        print(f"{hand}:{state}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
