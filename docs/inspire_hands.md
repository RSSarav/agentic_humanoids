# Inspire hands on the G1: first motion

Goal: after mounting the Inspire RH56 hands, see every finger joint move under our own command. This drives the hands
only; the robot's body controller is not involved and can stay off (robot powered, in the gantry or damped).

Tool: `scripts/real/robot/inspire_hand.py` (Python 3.8+, standard library only, reads and writes the hand's registers
directly). `scripts/real/hand_task.sh` runs it from the workstation, here or on the robot over ssh.

Two tools write the hand's registers. Both stop a close at contact (section 5); neither stop has run on a real hand.

| Tool | Use it for |
|---|---|
| `scripts/real/robot/inspire_hand.py` (this page) | bring-up (probe, status, wiggle, calibrate), a grasp joint by joint (`grasp`), hand actions timed to a motion (`track`) |
| `src/agentic_humanoids/real/gripper.py` (`g1_task.sh gripper`, `docs/real_robot.md`) | the hand as a parallel jaw with one width: `open`, `close`, `width W`; closes the hand before a press |

## 1. Which hand, which connection

| Hand | Cable | Spec for `hosts.env` | Runs on |
|---|---|---|---|
| RH56DFTP (tactile, "FTP") | Ethernet to the robot's network: left `192.168.123.210`, right `192.168.123.211`, Modbus TCP port 6000 | `tcp:192.168.123.210` | `local` (workstation on the robot network) or `robot` |
| RH56DFX | USB-RS485 adapter in the G1's development computer (PC2): `/dev/ttyUSB1`, `/dev/ttyUSB2`, 115200 baud, hand id 1 | `serial:/dev/ttyUSB1` | `robot` |
| RH56DFTP over RS-485 (no Ethernet cable) | USB-RS485 adapter, usually `/dev/ttyUSB0`, Modbus RTU | `rtu:/dev/ttyUSB0` | `robot` |

Which serial port is the left hand differs between Unitree's page (USB1 left) and Unitree's driver (USB1 right):
settle it in step 4 by moving one hand. A serial port has one user at a time: stop Unitree's hand service
(`inspire_g1`, `Headless_driver*.py`) before using this tool on it, and the reverse.

## 2. Connect

Ethernet cable from the workstation to the robot, adapter set to a manual address on the robot's network (for example
`192.168.123.222`, mask `255.255.255.0`, no router). Then:
```bash
scripts/real/hand_task.sh net
```
Pass: `ok` for this computer's address; PC2 (`192.168.123.164`) answers; Ethernet hands answer on `.210` / `.211`.
For serial hands, put the robot login in `configs/real/hosts.env` (`AH_ROBOT=user@192.168.123.164`,
`AH_HAND_RUN_ON=robot`); `net` then lists the robot's serial ports and says whether the user may open them.

## 3. Find and read the hands (nothing moves)

```bash
scripts/real/hand_task.sh probe
```
Ethernet hands are found directly. Serial ports are only listed; to query them (a read request goes to each port):
```bash
scripts/real/hand_task.sh probe --serial all
```
Each hand that answers prints `FOUND hand=<spec> id 1 angles [...]`. Put the specs in `hosts.env` as `AH_HAND_LEFT`
and `AH_HAND_RIGHT`, then:
```bash
scripts/real/hand_task.sh status
```
Pass: six joints per hand, angles between 0 and 1000 (1000 = open), no error, temperatures plausible. With nothing
touching the fingers the `force` column should be near 0; readings in the hundreds mean the force sensors need
`calibrate` (step 4). Check this after every power-on: whether the hands keep their calibration through a power cycle
is not known yet.

## 4. Move

Hands clear of people, cables and the table. Each joint in turn moves 200 of 1000 toward mid-range and back, at speed
300 and a 500 g fingertip force limit; the other joints hold where they are:
```bash
scripts/real/hand_task.sh wiggle
```
Pass: `WIGGLE PASS left: 6/6 joints moved` and the same for `right`, and the hand that moved first is the one you
configured as `left`. A `FAIL` line gives the joint's status. A finger that moves but does not come back, or
`force reached` on a free finger, means its force sensor reads a load that is not there: calibrate (nothing touching
the fingers; the hands open fully, then stay still for 10 s):
```bash
scripts/real/hand_task.sh calibrate
```
Pass: `CALIBRATE PASS`, idle force readings near 0. Full range, once the wiggle passes:
```bash
scripts/real/hand_task.sh move --pose close
```
```bash
scripts/real/hand_task.sh move --pose open
```
`wiggle`, `calibrate`, `move` and `grasp` ask for `yes` before anything moves. `--json <file>` saves the result for the trial record.

## 5. Grasp

Put the object in the open hand first: the command opens the hand, then closes at once. It closes the four fingers,
then rotates and bends the thumb, so the thumb never blocks a finger. Each joint stops where its fingertip force
first reads `--contact-force` (default 150) and is held at that angle; the result reports the peak force seen. A
joint is in contact when that happened short of its commanded angle; `HELD` means the thumb and at least one finger
are in contact.
```bash
scripts/real/hand_task.sh grasp
```
```bash
scripts/real/hand_task.sh move --pose open
```
The hand's own force limit (`--force`, default 500) does not cap the squeeze: closing to a fixed angle, a finger on
an object read 3505. That is why `grasp` stops on contact itself, and why `move --pose close` should not be used on
an object. The contact stop has run on the fake hand only. Keep fingers out from under a closing hand.
When a stage ends, every joint that was not stopped by contact is also commanded to its measured angle: a joint
resting within `--tol` of its goal on an object, stalled, or still moving at `--timeout` no longer stays commanded
to the goal (on the fake hand that left it pushing up to force 4000).

`gripper.py` (`close`, `width W`) moves all six joints together and has the same stop: while it waits for the jaw, it
reads the forces every `contact_poll_s` (0.03 s) and holds each finger at its measured angle the first time its force
reads `contact_force` (150), then prints `stopped at contact` with the held angles and the peak force. Both keys are
read from `gripper.json` when present. Its limits:
* It watches only while it waits: until the jaw (middle, index, thumb bend) is within `settle_tol` of the width, has
  not moved for 5 readings, or `timeout_s` passes. A finger that is still moving then, or that is blocked without its
  force reading `contact_force` (the index on the thumb, as seen with `move --pose close`), stays commanded to its
  target and is not watched.
* An opening is not watched.

Both stops compare the raw force reading with the threshold, so a sensor that is not zeroed (idle readings of
63-540 were measured before `calibrate`) would hold its finger before it moves. Both tools check first: if a finger
that is open and about to close already reads half the contact force (`--idle-fraction`, default 0.5, 0 = no check;
`contact_idle_fraction` in `gripper.json`), nothing moves and the message says to run `calibrate`. An open finger
that already touches something reads the same way and is refused too.
* `grasp` prints `GRASP REFUSED` and exits 2.
* `track` records that grasp as not held, with the reason in `refused`; later actions still fire; exit code 2.
* `gripper.py close` prints `NOT MOVED` and exits 1 (`g1_task.sh` does not press when the close fails).

A finger that is not open (already on an object, or resting on the thumb) is not checked.

`grasp` and `track` take `--config gripper.json` (the file `g1_task.sh` writes for `gripper.py`) in place of
`--hand`: the hands are the file's `hands`, and `contact_force` is the file's unless `--contact-force` is given.
`--hand` still wins over the file.

## 6. Hand actions timed to a reference

`track` fires `open`, `grasp` and `release` at set times after a SONIC reference starts playing. Time zero is the
first rising edge of `motion_playing` in the controller's CSV log. Start it once `run_real.sh` is waiting for keys and
before pressing T (with `AH_HAND_RUN_ON=robot`, the paths are on the robot):
```bash
scripts/real/hand_task.sh track --at 12.5:right:grasp --at 20:right:release --start-on '<robot dir>/logs/real_*/motion_playing.csv' --log hands.jsonl
```
* `grasp` here closes from where the hand is (no opening first), with the contact stop of step 5.
* Every action and a hand reading every 0.2 s go to `--log`, one JSON object per line; `--json` keeps the actions.
  A release reports the lowest force seen on the joints that were in contact, for scoring whether the object stayed.
* If the playback stops before an action is due, that action and all later ones are dropped and the hands stay as
  they are. Exit code 0 only if every action fired and every grasp was `HELD`.
* `--start-on now` starts the clock at once (dry run). `--track FILE` reads the actions from JSON:
  `{"actions": [{"t_s": 12.5, "hand": "right", "action": "grasp"}]}`.
* Actions run one after another: a grasp takes a few seconds, and an action due during it fires late (`late_s`).
* Keys the tool does not use are ignored, in the file (`version`, `motion`, `fps`, `frames`, `duration_s`, `arm`,
  `before`) and in an action (`frame`).

Grasp types (`docs/hand_skills.md`): a `grasp` action may name a type from the grasp library, `"grasp": "tripod"`
in the file or `--at 8:right:grasp:tripod`. With `--grasps hand_grasps.json` (the file `hand_skill.py` reads;
`hand_skill.py` must sit next to `inspire_hand.py`) that action runs the type's pre-shape, idle-force check and
staged contact-stop close from `hand_skill.py`, with the library's numbers (speed, force limit, contact force,
`idle_force_max`), not `--speed`, `--contact-force` or `--idle-fraction`.
* Each grasp in the result has `grasp_type`: the type that ran, or `fixed` for the fingers-then-thumb close of
  step 5 (an action without a type, or any action when `--grasps` is not given).
* A missing or invalid library, an unknown type, or a two-hand type (`clamp`) that is not scheduled for both hands
  at the same `t_s` refuses the whole run before any hand is written to: exit 2, `error` in `--result`.
* A typed grasp stopped by the library's idle-force check is recorded like the one above: `held` false, `refused`,
  exit 2. SIGTERM and SIGINT hold every joint during a typed grasp and during the pre-shape too.
* Pre-shape at the start: a hand whose first action is a typed grasp opens and goes to that type's pre-shape as soon
  as `track` starts, before it waits for anything, all such hands at the same time. The hand travels pre-shaped and only
  closes at the grasp time. Each is a `preshape` event in `--log` and an entry in the result's `preshaped`
  (`{"right": {"grasp_type", "reached", "idle_ok", "reason", "seconds", "angle", "wall"}}`). An action that comes due
  while the hands pre-shape fires late (`late_s`).
* The library's idle-force check runs right after that pre-shape, with the hand still free. If it fails, the hand
  stays pre-shaped, `idle_ok` is false with the reason, and the run goes on: the motion is already playing and the
  other actions must still fire. The grasp runs the check again when it fires and is refused there if it still fails.
* A hand that passed that check and is still at the pre-shape when its first grasp fires is not checked again: it was
  brought to the object and may already touch it. Each typed grasp in the result says so: `idle_check` (`ran` or
  `skipped`) and `idle_check_why`.
* If the hand is not at the type's pre-shape when the action fires, it opens and pre-shapes then, as before.
* Two-hand type: `{"hand": "left", "action": "grasp", "grasp": "clamp"}` and the same for `right` at one `t_s` run as
  one grasp. Both hands are read together until both feel the object or the type's `hold_wait_s` passes; no finger
  closes. `held` is true on both or on neither; each hand's entry in `grasps` has `together_with` (the other hand)
  and, when not held, `reason`. The idle-force check runs on both at that moment unless both passed it at the start
  and are still pre-shaped. The wait for contact ends `--grasp-margin` (0.5 s) plus the two settle pauses before the
  next scheduled action of those hands, so that action fires on time: `wait_s` is the wait allowed, and a wait that
  ran out at that limit has `wait_cut_short` (and says so in `reason`). `hand_skill.py grasp` keeps the full wait.
* Actions of different hands due at the same `t_s` (open, release, one-hand grasps) run at the same time, one thread
  per hand; a second action of the same hand at that time runs after the first. SIGTERM, SIGINT or a lost hand stops
  every thread before the hands are held.

From a clock time instead of the log, as the executor calls it on the robot:
```bash
python3 inspire_hand.py track --config gripper.json --track hand_schedule.json --start-on epoch --t0 1765200000.123 --yes --log hand_log.jsonl --result hand_result.json
```
* `--start-on epoch --t0 <unix seconds>`: time zero is that time on the clock of the computer running the tool. An
  action already due fires at once, with its lateness in `late_s`; the `start` event's `seen_late_s` is how long
  after time zero the tool started. A `--t0` more than `--wait` (600 s) ahead is refused.
* No playback is watched in this mode: **the actions keep firing if the controller stops.** Whoever starts the tool
  must stop it, with SIGTERM (or Ctrl-C). `track` and `grasp` then command every joint of every hand to its measured
  angle, so no finger keeps closing unwatched, and exit with 128 + the signal number (143, 130). SIGKILL gives the
  tool no chance to do this: the fingers keep their last command.
* `--result FILE` is written once, at the end, through `FILE.tmp` and a rename: `t0`, `events`, `stopped_early`,
  `planned`, `fired`, `exit_code`, `grasps` (one entry per grasp: `held`, `contact`, `peak_force`, `late_s`) and
  `still_holding` (hands with joints in contact that were not released, with the lowest force seen on those joints).
  When the tool refuses to run or loses a hand, the file holds `error` and `exit_code` 2. If a hand stops answering
  after a joint was commanded (`track` or `grasp`), every hand is first reconnected and commanded to its measured
  angles, and the file also holds `held_at`: the angles per hand, or `NOT HELD: <why>` for a hand that could not be
  reached, whose last command then stands. After SIGTERM or SIGINT it
  holds `error`, `interrupted` (the signal), `in_progress` (the action that was cut short), `fired_actions`,
  `held_at` (the angles each hand was commanded to) and the events so far. A `FILE` left by an earlier run is removed
  when `track` starts.

## 7. Without hardware

```bash
python3 scripts/real/robot/inspire_hand_sim.py tcp --port 6000
```
```bash
AH_HAND_LEFT= AH_HAND_RIGHT=tcp:127.0.0.1:6000 scripts/real/hand_task.sh wiggle
```

## 8. What was verified, and what was not

Without hardware: the serial frames equal the bytes Unitree's driver sends (`dfx_inspire_service`,
`include/inspire.h`: read position, read force, clear error, set position); probe, status, wiggle, move, calibrate and clear run
against the fake hand over Modbus TCP, the Inspire serial protocol and Modbus RTU, with and without an echoing RS-485
adapter; the contact-stop grasp holds each blocked joint at its contact angle; `track` fires actions within 0.1 s
of their time from a deploy-style log and drops them after the playback stops, and within 0.1 s of their time from
`--t0`; `--result`, `--config` and a schedule with extra keys; SIGTERM during a `track` grasp and SIGINT during a
`grasp` (tool run as a subprocess) leave every joint commanded where it was; a grasp with idle force on open fingers
is refused; a schedule grasp with a type runs that type from the library, its refusals, SIGTERM during it; a joint
resting within `--tol` of its goal on an object is commanded to where it rests; the pre-shape at the start of
`track`, idle force at that point, SIGTERM during it; a `clamp` scheduled for both hands, held and not held, and
refused for one hand; a failed read mid-close and a hand that stops answering; a pre-shaped hand that reads force
when its grasp fires closes, one not pre-shaped at the start is refused; two hands due at the same time open, close
and pre-shape together, SIGTERM and a lost hand while they do; a `clamp` wait cut short by the next action
(`tests/unit/test_inspire_hand.py`, 50 cases).
`gripper.py` against its own fake hand (`FakeModbus(block=...)`: fingers blocked at set angles, force rising with
every reading while commanded past them): a close holds the blocked fingers at their contact angle with a peak force
of 180 against the 4000 the fake reaches without the stop; an opening and a close on nothing send the same commands
as before; `close` on an open hand with idle force exits 1 without moving (`tests/unit/test_gripper.py`).

On the lab G1, December 7, 2026, two RH56DFTP hands on Ethernet, tool run on the robot's computer over ssh
(`AH_HAND_RUN_ON=robot`):
* both hands answer at Unitree's addresses (left `.210`, right `.211`, id 1); probe and status read them;
* wiggle: 12 of 12 joints moved (one run; left then right, delta 200, speed 300, force limit 500);
* before the first command every joint reports status 255; after it, 2 (position reached);
* before calibration the fingertip force readings were not zero with nothing in the hand (left 63-355, right
  90-540), and the right index, reading 540 against the 500 limit, moved but did not return (commanded 175, rested
  at 552);
* `calibrate` (one run): idle force with the hands open went from 8-351 (left) and 9-449 (right) to 0-2 on both;
* wiggle after calibration: 12 of 12 moved and returned within 13 of their start;
* `move --pose close`, then `open` (one run each): every joint reached 0-3 except both index fingers (431 left,
  446 right) and the right thumb rotation (146), with no error flag; all returned to 986-1000 on `open`. Both hands
  stop the index at the same place, which points at the thumb closing into its path when all six joints close
  together; not confirmed by looking. Idle force after the cycle: -111 to 7.

* `grasp` with empty hands (one run, both hands): all four fingers reached 0-1, so closing the fingers before the
  thumb removes the index stop seen with `close`; the thumb rested on the fingers (bend 698 left, 569 right);
  verdict `EMPTY` on both;
* `grasp` with a 3D-printed handle across the left palm, right hand empty (one run): left `HELD`, right `EMPTY`.
  Ring, middle and index stopped at 86-100 with force 531-1248; the pinky closed past the handle; the thumb
  rotation stopped at 304 and the thumb did not bend. The operator let go and the hand kept the handle; `open`
  released it;
* `grasp` with the same handle across the right palm (one run): right `HELD`. Ring, middle and index stopped at
  119, 100 and 36; the pinky closed past the handle; the thumb rotated fully and its bend stopped at 770 with force
  524. The index read force 3505 and current 1625 as the close ended, then 1425-1442 and 0 a few seconds later.
  While holding, the right middle finger reported status 7 (actuator fault) with no error flag; cause not known.
  `open` released the handle, the middle finger opened to 999 and every joint read status 2 with idle force -56 to 43.

Not verified: typed grasps from `track` on a real hand; what a pre-shaped hand reads when it is brought against an object; how
long the pre-shape takes on a real hand; a `clamp` on real hands (whether an object pressed on the paddles reads on
the fingertip sensors); the hold after a lost hand on a real link; anything `gripper.py` does on a real hand (its `open`, `close` and contact stop have only run on
the fake: whether a real finger's force crosses 150 before it stalls, how far it overshoots in one 0.03 s reading
interval, and whether all six joints closing together reach an object before they block each other); `track
--start-on epoch` on the robot (clock agreement between the computer that picks `--t0` and the one running the tool
is assumed, not checked); `--config` with the file `g1_task.sh` writes on the robot; the stop on a signal with a
real hand (it closes the connection and opens a new one before commanding the hold; whether a real hand accepts that
at once is not known); whether half the contact force separates an unzeroed sensor from a zeroed one on these hands
(idle readings after `calibrate` were 0-2, and -111 to 7 after one close and open); `track` against the real controller (whether it writes `motion_playing.csv` while running or only
when it exits is not known; if it writes late, the row's own clock column sets time zero when it reads as a clock,
and `seen_late_s` reports the delay), the contact-stop `grasp` on a real hand (the handle grasps above closed to a fixed angle; whether the
force reading crosses 150 in free motion, and the peak it reaches on an object, are not known), whether the
calibration survives a power cycle (the save-to-flash register was not written), a grasp
with the thumb wrapped over the object, any other object or a lift under load, the two RS-485 protocols and their calibration
on a real hand, and which of the two addresses is physically the left hand (seen by the operator, not by the tool).

Next, once fingers move: the hands as DDS topics for the pipeline (`rt/inspire/cmd` or `rt/inspire_hand/ctrl/*`,
through Unitree's services), and a grasp in place of the attachment-grasp abstraction.
