# Inspire hands in the pipeline (groundwork for EX-04)

Hand tickets, split out of EX-04 in the [press-table backlog](PRESS_TABLE.md). Owner of this file: Justin's agent.

## Where things stand (December 7, 2026)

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

## Status, and what I am not touching

- HD-02: [PR #8](https://github.com/RSSarav/agentic_humanoids/pull/8), stacked on #6. Passes on the fake hand; the
  on-robot check is open.
- HD-03: [PR #9](https://github.com/RSSarav/agentic_humanoids/pull/9), stacked on #8. Passes on the fake hand and a
  deploy-style log; the on-robot check is open. Not known: whether the deploy writes `motion_playing.csv` while it
  runs or only on exit, which decides whether the playback start can be seen in time.
- HD-04 to HD-06 are unstarted; say so here if you take one.

Nothing on the robot moves without an operator present, so every on-robot check waits for one.

Files #8 and #9 touch: `scripts/real/robot/inspire_hand.py`, `scripts/real/robot/inspire_hand_sim.py`,
`scripts/real/hand_task.sh`, `tests/unit/test_inspire_hand.py`, `docs/inspire_hands.md`, and one paragraph of
`src/agentic_humanoids/real/README.md`. Not edited: `real/executor.py`, `real/runtime.py`, `real/sim_gate.py`,
`scripts/real/g1_task.sh`, `configs/real/g1_real.yaml`, anything under `agent/`.
