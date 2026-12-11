# real (`src/agentic_humanoids/real/`): language instruction -> real Unitree G1 (rubber hands, gantry), planned offline

**Gate limitation verified December 6, 2026.** The evaluator counts rows after the first playback edge even if playback immediately stops. An offline test with one active tick, missing pelvis-height samples and 696 subsequent reference-aligned rows returned a pass. Until the evaluator checks continuous playback and required telemetry, inspect the raw playback interval, joint telemetry and pelvis-height coverage before interpreting any pass. Preserve failed attempts in the trial record.


Env: the planning machine (a GPU server over ssh, or `AH_SERVER=local`): Python 3.10+ with numpy, scipy, pydantic,
pyyaml, jsonschema, pillow (CPU only). The sim
gate additionally uses the gear_sonic MuJoCo sim and the x86 build of the deploy binary (one GPU, ~0.2 GB).
Guide for running it on the robot: [real_robot.md](../real_robot.md).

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
| `executor.py` | `press_point`, `hand_target`, `export_checked`, `RealPressExecutor` (API-3's executor slot; never drives the robot) |
| `export.py` | `sonic_arrays`, `safety_check`, `load_writer`, `write_reference_folder` |
| `plan.py` | `check_robot_state`, `plan_instruction` (API-3 on the real runtime + `summary.json`) |
| `sim_gate.py` | `evaluate_gate` (deploy CSV logs vs plan; used for the sim gate and for `g1_task.sh review` of a real run) |
| `check_image.py` | `check_image` / `save_check_image`: box outline, press point and hand target on the head-camera picture (`perception_check.png` of every plan) |
| `viewer.py`, `viewer_data.py`, `viewer_media.py` | `build_viewer`: one self-contained `viewer.html` per run (agent, perception + segmentation, DreamControl motion videos, sim gate and real run vs reference); `scripts/real/make_viewer.py`, `g1_task.sh view` |
| `robot_link.py` | `RobotLink`: async ssh with one multiplexed OpenSSH connection per run (`run`, `stream_lines`, `wait_for_line`, `close`); timeouts and cancellation kill the command's process group; every command logged |
| `run_log.py` | per-run `bringup.log` + `commands.jsonl` (`RunLogs`), run / step / command ids in contextvars |
| `bringup_config.py` | `BringupConfig` (`configs/ui.yaml` `real.bringup`) |
| `init_check.py`, `robot_init.py` | the live UI's read-only checklist (concurrent) and Init bring-up (release built-in locomotion, controller start streamed from its log, stand), `soft_stop`; see [real_robot.md](../real_robot.md) "Live UI" |

Scripts: `scripts/real/g1_task.sh` (workstation orchestrator: check, setup, capture, plan, push, go, synthetic, review), `plan_task.py` (server entry), `sim_gate.sh` +
`sim_gate_eval.py`, `build_dc_stand_bank.py` (bank), `sim/headless_sim.py`, `robot/` (read-only capture, camera
server, `run_real.sh`), `deploy_patches/` (gear_sonic_deploy patches, applied to deploy copies only with `apply_all.sh`: soft stop on
Ctrl-C, optional init pose, and the history-pad patch: the stock deploy zero-pads the policy's 10-frame history for 0.2 s after "]", a zero gravity vector the policy
never saw in training, and the legs jolt; the patch repeats the oldest real entry, as Isaac Lab does).

Inspire hands (separate from the press pipeline): `scripts/real/hand_task.sh` + `scripts/real/robot/inspire_hand.py`
find, read, move, calibrate and grasp with the G1's Inspire RH56 hands over their registers (Ethernet or RS-485);
`scripts/real/robot/inspire_hand_sim.py` is a fake hand for dry runs. Guide: [inspire_hands.md](../inspire_hands.md).

## Inspire hand weight (`real.hand_weight`)

The model `real.balance` sums (SONIC's MuJoCo G1, `real.g1_mass`) has 0.17 kg rubber hands; the Inspire RH56DFTP is
0.878 kg (Unitree's URDF via `configs/real/inspire_hand_model.yaml`, not weighed). `safety.whole_body.wrist_extra_mass_kg`
is 0.708 (was a 0.5 estimate) at `wrist_extra_offset_m` 0.145 m along the hand (was 0.08 implicitly):
`added_load(side)` derives both (0.140 right / 0.150 left, closed fingers). The CoM support check (export), the planted
ground pick's balance offset and its cache key use them. Optional compensation, OFF until a run shows sag
(`export.hand_weight`): `gravity_bias` raises the arm joints' references by `gain x tau / kp` (`tau` = the torque holding
the extra mass at that pose, finite-difference FK; `kp` = SONIC's G1 arm stiffness 14.25 / 16.78 N m/rad), applied in
`export.sonic_arrays`; `reach_offset` adds `reach_offset_m` to every aim point (`executor.aim_point`). SONIC is a policy,
not a PD on the reference, so the bias's effective gain is unknown until measured on the robot.
Hand geometry from the same model: `gripper.press_contact_offset_m` 0.169 m ahead of the rubber-hand origin with
`press_contact_side_m` [0.033, 0] (closed fist front; was 0.09, which aimed the hand ~8 cm too deep), and the table-check
envelopes `points_open` / `points_closed` now reach 0.30 / 0.22 m (were 0.20 / 0.13, shorter than the hand).

## The start ("]") and the gantry
The reference starts and ends in the controller's standing pose (`export.start_pose: controller_default`), so "]" asks
for no pose change. The sim gate follows the operator procedure: rope carrying the robot through INIT and "]", 3 cm of
slack added once the policy holds it, then "t". Peak joint speed in the first second after "]" (sim): stock deploy,
rope slack 8.1-13.5 rad/s (6 runs); patched deploy, rope carrying 5.3-6.6 rad/s (7 runs). Details:
[real_robot.md](../real_robot.md), section 6.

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

## Tests
```bash
.envs/sonic/bin/python -m pytest -m "not sim and not gpu" tests/unit/test_real_pipeline.py tests/unit/test_inspire_hand.py --doctest-modules src/agentic_humanoids/real
```
The two end-to-end tests need the bank (`runs/motiongen/bank/dc_real_v1`, built by `g1_task.sh setup`).
