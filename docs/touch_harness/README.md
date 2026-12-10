# Touch / button-press harness on the real G1: what we learned

Findings from building and debugging the DreamControl + GEAR-SONIC touch harness (stationary and walk + touch), up to
2026-12-10. Every number is measured: in the MuJoCo sim2sim bench (`scripts/real/touch_sim.py`) or from the robot's
own captures and controller logs. Operating steps: [HOWTO.md](HOWTO.md). Robot workflow: [../real_robot.md](../real_robot.md).

## 1. The root cause of the real robot's short touch: ankle encoder zero offsets

On 2026-12-09 the fist stopped about 6 cm short of the box face; 4-5 cm of that was the pelvis sitting back. The sim
errs the other way (about 2.7 cm too far). The cause:

* **The robot misreads its ankles.** Standing on a flat floor, the leg encoders plus the IMU put the feet tilted
  toes-up. At zero ankle torque (12-10 controller log, 20 min, 2419 still samples) the left foot reads **-3.96 deg**
  in pitch, the right **-1.34 deg**, and the left **-0.76 deg** in roll. A flat foot reads 0, and does in the sim
  (0.0 +- 0.1 deg).
* **SONIC balances on what it reads.** Thinking its feet are tilted, the policy holds the robot's pelvis **4.6-5.4 cm
  behind** the feet (ankle torque about -1 Nm). The sim, with exact readings, stands **+6 cm in front** (ankle torque
  +26 Nm), from the same reference.
* **The hand rides with the pelvis.** SONIC tracks joint angles, never the pelvis position, so the hand moves back
  with the body. The reach itself leans the body about 2.5-3 cm further back, in sim and real alike.

### Ruled out

| Hypothesis | Test | Result |
|---|---|---|
| Wrong mass model (hands, payload) | MuJoCo model CoM at the robot's own joint angles vs its measured ankle torque | predicts -0.5 / -0.9 Nm, measured -0.2 to -1.5 Nm; sim: +24.4 predicted vs +26.4 measured. The model is right in both |
| Gantry rope pulling | 12-10 log before / after the rope went slack | stance unchanged (-4.6 to -5.4 cm throughout) |
| IMU tilted | the same CoM test with the IMU pitch shifted | 1 deg of IMU pitch changes the predicted ankle torque by about 4 Nm; the measured torque pins it to about 0.3-0.5 deg |
| IMU -1.3 deg + left ankle (sim) | `--sensor-offsets imu_tilt_left_leg.json` | sim stance moved only 6 mm |
| Same reading as IMU +2 deg + ankles 2 deg more (sim) | `ankle_zeros_imu.json` | pelvis -5.1 to -6.3 cm, but the fist stops 10-15 cm short: twice the robot's miss |
| Heavier hands (+1 kg each, sim) | `--extra-hand-kg 1` | 7.5 cm error, 6.6 cm low, every trial hits the table: a different signature (low, not short) |

### Reproducing the symptom in the sim

`headless_sim.py --sensor-offsets <json>` adds the offsets to the joint angles the sim publishes and to the motors' PD
error (as a mis-zeroed encoder does); physics and the truth log stay exact. Stand suite, 6 placements, approach on:

| Sim | Pelvis vs feet at plan | Fist depth past the face (2 cm planned) | Tool-centre error | Valid |
|---|---|---|---|---|
| No offsets | +5.9 to +6.2 cm | 5.2 cm | 2.5 cm | 5 / 6 |
| Ankle offsets L -3.0, R -1.3, L roll -0.9 | -1.2 to +1.2 cm | 0.8 cm | 3.0 cm | 5 / 6 |
| Robot's 12-10 offsets, uncorrected | - | 0.65 cm (3 of 6 never touched) | 3.0 cm | 2 / 6 |
| Robot's 12-10 offsets, **corrected by the deploy patch** | +4.9 to +5.7 cm | 5.2 cm | 2.8 cm | 5 / 6 |
| Same, corrected, **servo on** | - | 2.6 cm | **1.1 cm** (max 2.3) | **6 / 6, 0 collisions** |
| Walk + touch (walk suite), corrected, servo on | - | 2.6 cm | 0.9 cm (max 1.3) | 4 / 6, 0 collisions; 2 refused at planning after the walk ended 9 cm too far / out of reach |

"Tool-centre error" is the fist centre's offset from the target. The bench's "first-contact error" (4.3 cm standing,
5.3 cm walking) is the first point of the fist's flat face (9 x 8 cm, `touch.fist_half_size_m`) to touch: a corner
when the fist is slightly tilted. In stand trial 0, for example, the contact point is at (-4.3, -3.8) cm, the
fist's corner, while its centre is 0.4 cm from the target. A button under the fist face is pressed. For a fingertip
tool (`touch.tool: point`) the two would be the same point.
| Ankle offsets, uncorrected, servo on | - | 2.7 cm | 2.3 cm | 5 / 6 |

The patch restores the stance and the touch depth of the offset-free sim. With the offsets uncorrected the touch comes
up short, the robot's symptom. The servo alone recovers the depth but cannot fix the stance.

### Two complications

* **The reading moves with ankle torque**: about **0.061 deg/Nm (left)** and **0.179 deg/Nm (right)** in pitch
  (r = 0.94 / 0.95, residual sd 0.06 / 0.15 deg over 0..22 Nm). That is deflection between encoder and sole. The
  calibration subtracts it (`encoders.compliance_deg_per_nm`); the controller patch applies only the fixed offset.
* **The zero changes between sessions.** On 12-08 both feet read about **2.6 deg** further toes-down than on 12-09 /
  12-10, by nearly the same amount; the left-minus-right difference (about **-2.2 to -2.6 deg**) held every day. A
  common shift points at something both feet share: where the robot stood (a sloped floor is read relative to
  gravity) or the IMU bias after a reboot. It cannot be the torque (12-08 would need 44 Nm on the left ankle standing
  still). Either way, a correction measured where the robot works makes a flat-footed stance read flat, the stance
  SONIC was trained on. So: **calibrate every session**, and gate on it.

  The head camera cannot separate floor from IMU here: its floor-plane pitch jumped about 3.3 deg on 12-09 between
  18:15 and 18:34 with no change in the foot reading (camera bumped or re-mounted).

## 2. The fix

| Piece | File | What it does |
|---|---|---|
| Config | `configs/real/g1_real.yaml` `encoders:` | `offsets_deg` (read = true + offset), `compliance_deg_per_nm`, `gate_deg` (0.8) |
| Library | `src/agentic_humanoids/real/encoder_offsets.py` | `corrected`, `deploy_env_value`, `foot_tilt_deg`, `flat_foot_reading_deg`, `estimate_from_standing`, `check_standing` |
| Controller | `scripts/real/deploy_patches/apply_joint_offset_patch.py` | with `AH_JOINT_OFFSETS` set, every received joint angle has the offset subtracted and every commanded one added: the policy, the logs and the motors' PD use the true angle. Unset = upstream, byte for byte |
| Launch | `scripts/real/robot/run_real.sh` | sources `encoder_offsets.env`; refuses to start with offsets and an unpatched binary; `JOINT_OFFSETS=0` runs uncorrected |
| Our readers | `capture.py`, robot `reach_servo.py` (`servo.json` carries the offsets), `sonic_planner.py` leg odometry | same correction on the raw `rt/lowstate` |
| Capture | `scripts/real/robot/capture_lowstate.py` | also records `tau` (tau_est) so the calibration can remove the torque part |
| Calibration | `scripts/real/calibrate_encoders.py`, `g1_task.sh calibrate [--write]` | offsets from standing samples; `--check` = the gate |
| Gate | `g1_task.sh check` | with a controller standing: samples the robot, passes only if every ankle reads within 0.8 deg of flat after the correction |
| Bench | `touch_sim.py --sensor-offsets J [--correct-offsets --deploy-dir D]` | inject the offsets; optionally apply the fix in a patched deploy copy |

Should every motion benefit? Yes in principle: every motion starts from the stance the encoders bias (standing press,
ground pick, two-hand pick, chair push, walking). Only the standing touch (and walk + touch, running) were checked in
the sim with offsets; nothing of this has run on the robot yet.

## 3. The touch harness itself (sim, stationary)

* **Straight approach** (`executor.approach`): the hand settles at a standoff in front of the face, then moves
  straight in along the face normal, so it cannot sweep into the table or the box edge first. Mean tool-centre error
  2.2 cm over 12 placements, 2 table hits, 1 out of reach.
* **Reach servo** (`executor.servo`, robot side `scripts/real/robot/reach_servo.py`): during the holds it computes the
  fist from `rt/lowstate` (forward kinematics from the feet, which do not move) and re-sends the remaining frames with
  the arm shifted by minus the error (cap `max_correction_m` 12 cm). Nominal: 2.1 / 1.8 cm. With the sim made wrong on
  purpose (+1 kg per hand): 7.5 cm without, 1.7 cm with the servo. Its limit is SONIC's balance sway, 1-1.5 cm with the
  reference held still.
* **Table hits before the first hold** under large errors were not fixed: moving the standoff back 7 cm or up 3 cm, or
  holding first at a clear point 4 cm back / 6 cm up (`approach.clear_*`, `servo.clear_*`), all made the approach IK
  miss, and the plan then falls back to the unshaped clip, which the table check refuses (4 of 6 placements). The
  clear point stays available but off.
* **Why not command the hand in the world**: none of SONIC's encoders take world-frame hand targets (mode 0 = joints,
  mode 1 = wrists and head relative to the root, mode 2 = SMPL joints relative to their root). The correction has to
  be made on our side, in the frame of the feet.
* **Hand mass**: the nominal sim uses the URDF Inspire mass (0.963 kg per wrist link + hand, closed pose,
  `measured: false`); +1 kg was a stress test only.
* **Scoring robot runs**: from the deploy's own CSV logs (`touch_bench.score_deploy_logs`). Against sim truth on 23
  touches it reads 12.6 mm further left, 3.4 mm lower and 5.9 mm deeper, mostly foot slip it cannot see.
* **A sim-fitted correction (`executor.aim_model`, `AH_TWIN=1`) must not be used on the robot**: the sim and the
  uncorrected robot err in opposite directions.

## 4. Open items

* Not run on the robot: the patched controller, the calibration, the gate, the servo.
* Calibrated from the latest robot log (12-10, 6123 still samples, torque removed): left pitch -3.95, right pitch
  -1.37, left roll -0.78, right roll +0.12 deg; 5th-95th percentile spread 0.19 / 0.27 / 0.27 / 0.62 deg (1 % of the
  samples, crouch transitions, read off by more than 1 deg). These are in `configs/real/g1_real.yaml`. The sim checks
  above used -3.96 / -1.34 / -0.76 (within 0.03 deg; right roll 0).
* Older captures have no `tau`, so the gate on them is inconclusive (they read 1-2 deg off: the torque part cannot be
  removed).
* Whether the session-to-session shift is the floor or the IMU: calibrate twice at one spot across a reboot, and at
  two spots in one session.
* Walk placement is the weak point of walk + touch: leg odometry ended 5-9 cm off the commanded displacement, and 2 of
  6 walk trials were refused at planning (no motion) because of it.
* The patched controller with `AH_JOINT_OFFSETS` unset behaves like the unpatched one: stand suite 5 / 6 valid, 2.8 cm,
  depth 5.2 cm (unpatched, earlier: 2.5 cm, 5.2 cm), no `[JointOffset]` line in its log.
* Ground pick, two-hand pick and crouching were not tested in the sim with offsets.
