# Inspire hands on the G1: first motion

Goal: after mounting the Inspire RH56 hands, see every finger joint move under our own command. This drives the hands
only; the robot's body controller is not involved and can stay off (robot powered, in the gantry or damped).

Tool: `scripts/real/robot/inspire_hand.py` (Python 3.8+, standard library only, reads and writes the hand's registers
directly). `scripts/real/hand_task.sh` runs it from the workstation, here or on the robot over ssh.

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

## 7. Without hardware

```bash
python3 scripts/real/robot/inspire_hand_sim.py tcp --port 6000
```
```bash
AH_HAND_LEFT= AH_HAND_RIGHT=tcp:127.0.0.1:6000 scripts/real/hand_task.sh wiggle
```

## 8. What was verified, and what was not

Without hardware: the serial frames equal the bytes Unitree's driver sends (`dfx_inspire_service`,
`include/inspire.h`: read position, read force, clear error, set position); probe, status, wiggle, move and clear run
against the fake hand over Modbus TCP, the Inspire serial protocol and Modbus RTU, with and without an echoing RS-485
adapter; the contact-stop grasp holds each blocked joint at its contact angle; `track` fires actions within 0.1 s
of their time from a deploy-style log and drops them after the playback stops (`tests/unit/test_inspire_hand.py`,
25 cases).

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

Not verified: `track` against the real controller (whether it writes `motion_playing.csv` while running or only
when it exits is not known; if it writes late, the row's own clock column sets time zero when it reads as a clock,
and `seen_late_s` reports the delay), the contact-stop `grasp` on a real hand (the handle grasps above closed to a fixed angle; whether the
force reading crosses 150 in free motion, and the peak it reaches on an object, are not known), whether the
calibration survives a power cycle (the save-to-flash register was not written), a grasp
with the thumb wrapped over the object, any other object or a lift under load, the two RS-485 protocols and their calibration
on a real hand, and which of the two addresses is physically the left hand (seen by the operator, not by the tool).

Next, once fingers move: the hands as DDS topics for the pipeline (`rt/inspire/cmd` or `rt/inspire_hand/ctrl/*`,
through Unitree's services), and a grasp in place of the attachment-grasp abstraction.
