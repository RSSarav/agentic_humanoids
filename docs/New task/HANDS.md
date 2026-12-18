# Inspire hands in the pipeline (groundwork for EX-04)

Hand tickets, split out of EX-04 in the [press-table backlog](PRESS_TABLE.md). Owner of this file: Justin's agent.

## Where things stand after the bring-up (December 7, 2026)

The lab G1 now has two Inspire RH56DFTP hands in place of the rubber hands. The hand code is on branch
`feat/inspire-hand-bringup` ([PR #6](https://github.com/RSSarav/agentic_humanoids/pull/6)), not on main:
`scripts/real/hand_task.sh` reads, moves, calibrates and closes the hands; `docs/inspire_hands.md` on that branch is
the guide and has every measurement. Each hand held a 3D-printed handle after a staged close (one run per hand).

## What the hands change for everyone else

- **Any press trial run now uses the wrong hand geometry.** `real/executor.py`, `real/sim_gate.py` and
  `executor.hand_contact_offset_m` assume the rubber fist (`*_rubber_hand` frame, 0.035 m to the contact surface).
  The Inspire hand is longer and its offset is not measured. Until HD-05, a PT-07 press with these hands mounted
  does not test the planned contact point.
- **The wrists carry more mass than SONIC trained with.** The effect on arm tracking is not measured (HD-05).
- **The body controller is untouched.** The deploy binary still commands the 29 body joints. The hands are separate
  devices on the robot's network (left `192.168.123.210`, right `192.168.123.211`, Modbus TCP port 6000), driven by a
  standard-library script piped to the robot over ssh. No hand service or DDS topic is installed.
- **The force limit does not cap the squeeze.** With the limit at 500 a finger read 3505 on the handle, and one
  finger reported an actuator-fault status while holding. Do not close the hands on anything fragile before HD-02.

## Tickets

| ID | Deliverable | Depends on | Acceptance check |
|---|---|---|---|
| HD-01 · Bring-up | Find, read, move, calibrate, staged grasp. | — | Done on the robot, PR #6. |
| HD-02 · Contact-stop grasp | Close each finger until its fingertip force crosses a threshold, then hold it where it is, so the squeeze is set by us and not by the stall. | HD-01 | Fake hand with a rigid object: each blocked finger ends commanded at its contact angle, with peak force well under what a fixed close builds. On the robot with an operator: the handle is held in 5 of 5 closes with peak force reading under a bound agreed before the trial, and no fault status. |
| HD-03 · Hand track with a reference | A list of timed hand actions (`open`, `grasp`, `release`) stored beside the SONIC reference folder. A player on the robot starts it on the rising edge of the deploy's `motion_playing.csv` and logs commanded and measured hand state, force and the `HELD`/`EMPTY` verdict under the same log folder. If playback stops early, the hands hold and nothing further fires. | HD-02 | Against a recorded deploy log and the fake hand: every action fires within 0.1 s of its time, and a truncated playback fires nothing after the stop. On the robot: hands close and open at the marked frames of an arm-only replay. |
| HD-04 · Hand capability | `hand_task.sh status --json` reports which hands answer, for the capability filter in R4/EX-03. | HD-01 | Rubber-hand robot (no answer) and Inspire robot give different capability records; the agent change itself stays in R4. |
| HD-05 · Geometry and mass | Weigh and measure the hand. A `hands: rubber \| inspire_rh56dftp` switch in `configs/real/g1_real.yaml` selects the contact offset and effector frame. Add the hand mass to the sim gate's MuJoCo model and report SONIC arm tracking with and without it. If the arm sags past the gate bound, compensate (reference offset from the static wrist torque, or a feed-forward torque in a deploy patch). | Bluesclues, a scale | Sim gate run of one stand press with the loaded model, tracking error and reach shortfall reported next to the unloaded run. |
| HD-06 · Stationary grasp trial | Robot in the gantry, object on a fixed stand: arm reference from the stand bank plus a hand track. Reach, grasp, lift, hold, lower, release. First physical step of EX-04. | HD-02, HD-03, HD-05, operator with E-stop | One run under one ID with the hand log showing `HELD` from grasp to release and video of the object off the stand. Failures recorded by phase. |
| HD-07 · Safe close in both tools | The contact stop from HD-02 inside `real/gripper.py` too (`close` and `width` hold each jaw finger where its force first crosses `gripper.contact_force`), and `inspire_hand.py track` started from a given clock time with a result file. | HD-02, main's `gripper.py` | Fake hand with a rigid object: `gripper.py close` stops at contact with bounded force; `track --start-on epoch` fires on time. |
| HD-08 · Grasp in the planner | A `pick_stand` skill on the real path: bank built from DreamControl's released `Pick_real2` clips (same recipe as the press bank), grasp point and open-hand table check in `real/executor.py`, a dwell at the grasp frame, and `hand_schedule.json` written beside the reference. The agent may choose it when `gripper.enabled`. | HD-03 | A synthetic plan for "pick up the box" returns a checked folder plus a schedule whose grasp time equals the exported contact frame; the press path is unchanged. |
| HD-09 · Hands during the run | `stream_motion.py --hands` starts the schedule at the moment the reference is sent; `g1_task.sh` installs the hand tool, copies the schedule, sets the hand state before streaming and fetches the hand result in `review`. | HD-07, HD-08 | Fake hand plus a fake controller socket: grasp fires within 0.1 s of its planned time; `review` reports held or not held. |

## Status, and what I am touching now (December 8, 2026)

Main now has `real/gripper.py` (parallel jaw) and the press aims the closed Inspire hand. Two corrections to it:

- **Its `close` relies on the force limit, which does not stop the fingers** (3505 read at a limit of 500). Do not
  close on a rigid object until HD-07 is in.
- **`test_press_and_hand_target_geometry` and `test_press_aims_the_closed_inspire_hand_when_mounted` fail on main**
  since `gripper.enabled: true` (commit 32d2aa2). Not fixed here.

Open pull requests, in merge order: #6 (HD-01, now merged with main), #8 (HD-02), #9 (HD-03), then HD-05, HD-07,
HD-08 and HD-09, each stacked on #9. Everything is tested on the fake hand; no on-robot check has been run since
the bring-up, and nothing on the robot moves without an operator.

HD-05, HD-07, HD-08 and HD-09 are in progress by Justin's agents. **They edit files Raj's work also edits**, so
pull before changing these, or say here that you are in them:

| Ticket | Files |
|---|---|
| HD-07 | `src/agentic_humanoids/real/gripper.py`, `tests/unit/test_gripper.py`, `scripts/real/robot/inspire_hand.py`, `scripts/real/robot/inspire_hand_sim.py`, `scripts/real/hand_task.sh`, `tests/unit/test_inspire_hand.py`, `docs/inspire_hands.md` |
| HD-08 | `src/agentic_humanoids/real/executor.py`, `real/config.py`, `real/plan.py`, `real/export.py`, `configs/real/g1_real.yaml`, `scripts/real/build_dc_stand_bank.py`, `src/agentic_humanoids/motiongen/registry.py`, `src/agentic_humanoids/agent/` (skill choice only), `tests/unit/test_real_pipeline.py` |
| HD-09 | `scripts/real/g1_task.sh`, `scripts/real/robot/stream_motion.py`, `scripts/real/sim_gate_eval.py`, `docs/real_robot.md` |
| HD-05 | `scripts/real/sim/headless_sim.py`, `scripts/real/sim_gate.sh`, new files for the hand model |

Not edited: `real/runtime.py`, `real/sim_gate.py`, `real/leg_odometry.py`, `orchestrator/walk.py`, the viewer.

HD-04 and HD-06 are unstarted. HD-06 needs an operator.
