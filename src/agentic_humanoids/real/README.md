# real: language instruction -> real Unitree G1 (rubber hands, gantry), planned offline

**Gate limitation verified December 6, 2026.** The evaluator counts rows after the first playback edge even if playback immediately stops. An offline test with one active tick, missing pelvis-height samples and 696 subsequent reference-aligned rows returned a pass. Until the evaluator checks continuous playback and required telemetry, inspect the raw playback interval, joint telemetry and pelvis-height coverage before interpreting any pass. Preserve failed attempts in the trial record.


Env: the planning machine (a GPU server over ssh, or `AH_SERVER=local`): Python 3.10+ with numpy, scipy, pydantic,
pyyaml, jsonschema, pillow (CPU only). The sim
gate additionally uses the gear_sonic MuJoCo sim and the x86 build of the deploy binary (one GPU, ~0.2 GB).
Guide for running it on the robot: [docs/real_robot.md](../../../docs/real_robot.md).

## What it does
One head-camera capture and one instruction ("touch the orange box") become a **checked SONIC reference folder** that
the user plays on the robot with the stock `gear_sonic_deploy` controller. The module is glue: every step is an
existing API or module, run on real data instead of simulator state.

```
robot (read-only)          GPU server (this module)                                          robot (user runs it)
D435i RGB-D + lowstate --> real.capture: pelvis pose from feet + IMU, camera pose (URDF mount)
                           -> API-3 execute_instruction(instruction, runtime=real):
                                perceive  RealTabletopPerceiver = perception.localize_tabletop + HSV grounder
                                decide    agent.AgentDriver + MockProvider (keyword; no live LLM), one skill enabled
                                ground    agent.grounding (scene object -> robot_base target)
                                execute   RealPressExecutor: press point -> API-1 generate_motion(mode=bank_only)
                                          (bank = DreamControl's released real-G1 stand presses + repo arm IK)
                                          -> real.export (slow-down, 50 Hz, return to frame 0, FK, SONIC CSVs
                                             via the deploy's own convert_motions.py) + gantry safety checks
                           -> scripts/real/sim_gate.sh: MuJoCo sim2sim with the same deploy binary  --> run_real.sh
```

## Files
| File | Contents |
|---|---|
| `config.py` | `configs/real/g1_real.yaml` models (`load_real_config`) and the git-ignored host file (`load_hosts`) |
| `capture.py` | `Capture`, `load_capture`, `pelvis_pose_from_state`, `frame_from_capture` -> `PerceptionFrame`, `synthetic_capture` (rendered test scene) |
| `runtime.py` | `RealTabletopPerceiver`, `RealRobot` (pose only), `agent_registry` / `driver_factory`, `rewrite_instruction` |
| `claude_agent.py` | `ClaudeCodeProvider`: the agent's LLM through headless `claude -p` (the planning machine's Claude Code login, no API key; no tools/MCP/settings), keyword `MockProvider` fallback; `agent.provider` in `configs/real/g1_real.yaml` |
| `executor.py` | `press_point`, `hand_target`, `press_geometry` (an object on a stand, `GraspTarget.support_z`: its measured height replaces `box_extents_m[2]`), `table_check_args`, `export_checked`, `RealPressExecutor` (API-3's executor slot; never drives the robot; a `walk_to` step writes `walk.json`) |
| `export.py` | `sonic_arrays`, `safety_check`, `load_writer`, `write_reference_folder` |
| `plan.py` | `check_robot_state`, `plan_instruction` (API-3 on the real runtime + `summary.json`) |
| `sim_gate.py` | `evaluate_gate` (deploy CSV logs vs plan; used for the sim gate and for `g1_task.sh review` of a real run), `evaluate_walk` (commanded vs measured walk in the sim gate) |
| `check_image.py` | `check_image` / `save_check_image`: box outline, press point and hand target on the head-camera picture (`perception_check.png` of every plan) |
| `gripper.py` | Inspire hands (Modbus TCP, port 6000) as parallel jaws: `InspireHand` (`configure`, `set_width(w)` -> finger angles sent, `angles()` / `forces()` = measured `angle_act` / `force_act` registers, `width()` = measured jaw opening in [0, 1], `wait(w)` -> (width, s)), `jaw_angles`, `width_of`, `ModbusTCP` (`read(addr, n)` function 0x03, `write(addr, values)` function 0x10), `FakeModbus` (in-memory registers for tests; setpoints reached at once), `load_cfg`; CLI `main` = `python3 gripper.py status|open|close|width W --hand left|right|both` (stdlib only, runs on the robot; returns 1 if a hand did not answer); `g1_task.sh gripper` |
| `planted.py` | `plant_feet` (a whole-body clip with its steps removed: stand, crouch, grasp held, stand; legs re-solved so both feet stay fixed), `solve_legs` |
| `balance.py` | `com_positions` (numpy FK + `g1_mass.py`, optional Inspire mass per wrist), `support_polygon`, `support_margin` (CoM inside the feet) |
| `g1_mass.py` | GENERATED body masses / centres of mass (SONIC MJCF; `scripts/tools/gen_g1_mass.py`) |
| `ground_pick.py` | `planted_clip`, `plan_ground_pick` (SONIC planner walk to the clip's grasp spot, planted DreamControl top-grasp clip, arm IK, whole-body export and checks); CLI `scripts/real/plan_ground_pick.py`, robot path `g1_task.sh ground setup/plan/run` |
| `leg_odometry.py` | `LegOdometry`: pelvis displacement from leg joint angles + IMU (rt/lowstate), used by `sonic_planner.py walk --odom-iface` to stop walks at the target (numpy only, runs on the robot) |
| `viewer.py`, `viewer_data.py`, `viewer_media.py` | `build_viewer`: one self-contained `viewer.html` per run (agent, perception + segmentation, DreamControl motion videos, sim gate and real run vs reference); `scripts/real/make_viewer.py`, `g1_task.sh view` |

Scripts: `scripts/real/g1_task.sh` (workstation orchestrator: check, setup, capture, plan, push, go, synthetic, review, view, stream, start, run), `plan_task.py` (server entry), `sim_gate.sh` +
`sim_gate_eval.py`, `build_dc_stand_bank.py` (bank), `sim/headless_sim.py`, `robot/` (read-only capture, camera
server, `run_real.sh` (`WALK=1`: zmq_manager input), `stream_motion.py`, `sonic_planner.py` (walk commands)), `deploy_patches/` (gear_sonic_deploy patches, applied to deploy copies only with `apply_all.sh`: soft stop on
Ctrl-C, optional init pose, and the history-pad patch: the stock deploy zero-pads the policy's 10-frame history for 0.2 s after "]", a zero gravity vector the policy
never saw in training, and the legs jolt; the patch repeats the oldest real entry, as Isaac Lab does).

Inspire hands (separate from the press pipeline): `scripts/real/hand_task.sh` + `robot/inspire_hand.py` find, read, move,
calibrate and grasp with the G1's Inspire RH56 hands over their registers (Ethernet or RS-485), `robot/inspire_hand_sim.py` is a fake hand for
dry runs. Guide: [docs/inspire_hands.md](../../../docs/inspire_hands.md). Run on the lab G1's two RH56DFTP hands (December 7, 2026): all 12 joints moved (wiggle), `calibrate` zeroed idle force, `grasp` reported `HELD` on a handle with either hand and `EMPTY` with empty hands.

## Walking (`walk.enabled`, off by default)
An out-of-reach object gets a `walk_to` step (SONIC planner) before the press, then the robot re-captures and re-plans.
`perceive()` marks each object `reachable` with API-1's workspace check (`press_reachability`). See
[docs/real_robot.md](../../../docs/real_robot.md) "Walking up to an out-of-reach object".

## Whole-body clips (ground pick)
`export.sonic_arrays(..., whole_body=True)` keeps a clip that steps or crouches as it is (no pelvis slide back to the
start, continuous root orientation, the final blend to standing with the feet planted where the clip ends) and
`safety_check` then applies `safety.whole_body` instead of "legs and pelvis still". See docs/real_robot.md "Ground pick".
Balance: DreamControl's top-grasp clip is not balanced at its grasp (it stands on one foot), so `plant_feet` moves the
pelvis until the centre of mass is over the feet (`ground_pick.plant.balance`), and `safety_check` refuses any whole-body
clip whose centre of mass leaves the feet's support polygon (`safety.whole_body.min_com_support_margin_m`); docs/real_robot.md
"Balance".

## Grippers and the table check
`gripper.enabled` (hands mounted): the press aims the closed Inspire hand and the hand is closed before streaming.
Every export runs `export.hand_table_clearance` over all frames against the measured table plane (`safety` failure if
any hand point over the table is within `gripper.table_clearance_m`). See docs/real_robot.md "Inspire hands".

## The start ("]") and the gantry
The reference starts and ends in the controller's standing pose (`export.start_pose: controller_default`), so "]" asks
for no pose change. The sim gate follows the operator procedure: rope carrying the robot through INIT and "]", 3 cm of
slack added once the policy holds it, then "t". Peak joint speed in the first second after "]" (sim): stock deploy,
rope slack 8.1-13.5 rad/s (6 runs); patched deploy, rope carrying 5.3-6.6 rad/s (7 runs). Details:
[docs/real_robot.md](../../../docs/real_robot.md), section 6.

## Frames
* **Motion frame** = feet-anchored world: pelvis over the origin in DreamControl's stance, x = pelvis heading, z = 0 at
  the soles. The bank clips are written in it, the hand target is computed in it, and API-1 gets it as a
  `robot_base` target with an identity frame pose. With the gantry rope slack the feet carry the robot and stay
  planted, so box-relative-to-feet is what stays fixed between capture and execution.
* Pelvis pose at capture: xy from the measured foot positions (forward kinematics), height from the lowest sole,
  roll/pitch from the IMU (yaw removed).
* Camera: `perception.camera.camera_pose_world` with the real head D435 mount
  (`perception.interop.extrinsics.hse_mount_override`, 47.6 deg down) + `perception.pitch_correction_deg`.

## Scope and limits (stated plainly)
* One skill: `press_button_stand` used as "touch/press/tap an object" with the right fist (left if the object is left
  of the pelvis: API-1 mirrors). Picking and walking are reported as infeasible by the agent: the G1 has rubber hands
  and is in a gantry.
* Reach: the bank covers hand targets x 0.26-0.37 m, y -0.29..-0.04 m, z 0.87-1.03 m (mirrored for y > 0); API-1
  accepts targets within 0.15 m of a clip and checks arm reachability (`TARGET_UNREACHABLE` otherwise).
* Perception is a colour threshold (HSV) on one RGB-D frame plus the tabletop rules; the box size comes from config.
* Nothing is executed by this module. A `SUCCEEDED` step means "a checked folder is ready"
  (`provenance.extra.executed_on_robot = False`).

## Example

```bash
scripts/real/g1_task.sh check                    # workstation readiness for the standing press
scripts/real/hand_task.sh status                 # read-only Inspire hand state (docs/inspire_hands.md)
```

## Tests
```bash
.envs/sonic/bin/python -m pytest -m "not sim and not gpu" tests/unit/test_real_pipeline.py tests/unit/test_inspire_hand.py --doctest-modules src/agentic_humanoids/real
```
The two end-to-end tests need the bank (`runs/motiongen/bank/dc_real_v1`, built by `g1_task.sh setup`).
