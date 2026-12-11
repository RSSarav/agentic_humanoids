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
                                          (bank = DreamControl's released real-G1 stand presses + repo arm IK;
                                          executor.generation_mode: live = DreamControl generates it on the
                                          API-1 GPU service, with the agent's motion_prompt if agent.motion_prompt)
                                          -> real.export (slow-down, 50 Hz, return to frame 0, FK, SONIC CSVs
                                             via the deploy's own convert_motions.py) + gantry safety checks
                           -> scripts/real/sim_gate.sh: MuJoCo sim2sim with the same deploy binary  --> run_real.sh
```

## Files
| File | Contents |
|---|---|
| `config.py` | `configs/real/g1_real.yaml` models (`load_real_config`) and the git-ignored host file (`load_hosts`) |
| `capture.py` | `Capture`, `load_capture`, `pelvis_pose_from_state`, `frame_from_capture` -> `PerceptionFrame` (joint angles corrected by `encoders.offsets_deg`), `synthetic_capture` (rendered test scene; its readings carry the offsets like the robot's) |
| `encoder_offsets.py` | ankle encoder zero corrections: `offsets_rad`, `corrected`, `deploy_env_value` (`AH_JOINT_OFFSETS`), `foot_tilt_deg`, `flat_foot_reading_deg` (torque-compliance removed), `estimate_from_standing`, `check_standing` (the per-session gate); `scripts/real/calibrate_encoders.py`, `g1_task.sh calibrate` |
| `runtime.py` | `RealTabletopPerceiver`, `RealRobot` (pose only), `agent_registry` / `driver_factory`, `rewrite_instruction` |
| `claude_agent.py` | `ClaudeCodeProvider`: the agent's LLM through headless `claude -p` (the planning machine's Claude Code login, no API key; no tools/MCP/settings), keyword `MockProvider` fallback; `agent.provider` in `configs/real/g1_real.yaml` |
| `executor.py` | `press_point`, `hand_target`, `press_geometry` (an object on a stand, `GraspTarget.support_z`: its measured height replaces `box_extents_m[2]`), `table_check_args`, `export_checked`, `RealPressExecutor` (API-3's executor slot; never drives the robot; a `walk_to` step writes `walk.json`) |
| `motion_prompt.py` | `with_motion_prompt`: lets the real agent write `motion_prompt` (`agent.motion_prompt: true`); the press forwards it to API-1 `options.prompt` in `live` mode |
| `export.py` | `sonic_arrays`, `safety_check`, `load_writer`, `write_reference_folder` |
| `pick.py` | pick with an Inspire hand, pure functions: `grasp_geometry`, `with_retreat`, `with_dwell`, `export_pick`, `hand_schedule` |
| `pick_step.py` | `plan_pick_step` (called by `RealPressExecutor` for `pick.skill_id`), `bank_pick_motion`, `agent_registry` / `driver_factory` with the pick skill |
| `pick_bimanual.py`, `pick_bimanual_config.py` | two-hand variant of the pick for a box too wide for one hand, pure functions: `two_hands_wanted`, `clamp_geometry`, `pose_ik`, `clamp_motion`, `squeeze_estimate`, `with_set_down`, `export_bimanual`, `clamp_checks`, `clamp_schedule`; config model `PickBimanualCfg` |
| `pick_bimanual_step.py` | `plan_bimanual_step` (called by `plan_pick_step` when `two_hands_wanted`) |
| `pick_top.py` | grasp from above for `pick_stand` (`configs/real/pick_top.yaml`): `top_variant`, `top_grasp_geometry`, `top_margins`, `top_grasp_type`, `top_config`, `check_top_grasp` |
| `pick_top_motion.py` | arm motion of a top grasp: `top_pick_ik` (`early_arrival`, `approach_offsets`, `descent_offsets`, `approach_raise`, `hold_pose_shift`) |
| `grasp_library.py` | scripted grasp types for the Inspire hands (`configs/real/hand_grasps.yaml`): `load_grasp_library`, `select_grasp`, JSON for the robot |
| `hand_skill_plan.py` | the agent skills `close_hand` / `open_hand`: `hand_skills`, `build_hand_step`, `add_to_schedule` |
| `hand_step.py` | the two hand skills in a plan: `agent_registry` / `driver_factory` with them, `plan_hand_step` (called by `RealPressExecutor`), `summarize` (`hand_steps` in `summary.json`) |
| `dc_policy.py`, `dc_policy_sim.py` | DreamControl's shipped task policies (`configs/real/dc_policies.yaml`): observation, target frame, step record, MuJoCo runner (`docs/dc_policy_skills.md`) |
| `dc_policy_step.py` | a shipped policy as a planned-only step of a plan (`gripper.dc_policy_skills`, off by default): `plan_dc_policy_step`, `dc_policy_steps` in `summary.json` |
| `hand_steps.py` | the `now` hand steps of a plan for `g1_task.sh`: `plan_hands`, `robot_steps` (the robot's `hand_steps.json`), `review_steps`; CLI `kind`, `export`, `describe`, `review` |
| `hand_review.py` | `review_hands`: the hand tool's result against a pick's `hand_schedule.json` (fired, on time, held, grasp type; pre-shapes, two-hand grasps and a tool error are reported); `describe_schedule` |
| `plan.py` | `check_robot_state`, `plan_instruction` (API-3 on the real runtime + `summary.json`) |
| `sim_gate.py` | `evaluate_gate` (deploy CSV logs vs plan; used for the sim gate and for `g1_task.sh review` of a real run), `evaluate_walk` (commanded vs measured walk in the sim gate) |
| `check_image.py` | `check_image` / `save_check_image`: box outline, press point and hand target on the head-camera picture (`perception_check.png` of every plan) |
| `gripper.py` | Inspire hands (Modbus TCP, port 6000) as parallel jaws: `InspireHand` (`configure`, `set_width(w)` -> finger angles sent, `angles()` / `forces()` = measured `angle_act` / `force_act` registers, `width()` = measured jaw opening in [0, 1], `wait(w)` -> (width, s)), `jaw_angles`, `width_of`, `ModbusTCP` (`read(addr, n)` function 0x03, `write(addr, values)` function 0x10), `FakeModbus` (in-memory registers for tests; setpoints reached at once), `load_cfg`; CLI `main` = `python3 gripper.py status|open|close|width W --hand left|right|both` (stdlib only, runs on the robot; returns 1 if a hand did not answer); `g1_task.sh gripper` |
| `planted.py` | `plant_feet` (a whole-body clip with its steps removed: stand, crouch, grasp held, stand; legs re-solved so both feet stay fixed), `solve_legs` |
| `balance.py` | `com_positions` (numpy FK + `g1_mass.py`, optional Inspire mass per wrist), `support_polygon`, `support_margin` (CoM inside the feet) |
| `g1_mass.py` | GENERATED body masses / centres of mass (SONIC MJCF; `scripts/tools/gen_g1_mass.py`) |
| `ground_pick.py` | `planted_clip`, `plan_ground_pick` (SONIC planner walk to the clip's grasp spot, planted DreamControl top-grasp clip, arm IK, whole-body export and checks); CLI `scripts/real/plan_ground_pick.py`, robot path `g1_task.sh ground setup/plan/run` |
| `leg_odometry.py` | `LegOdometry`: pelvis displacement from leg joint angles + IMU (rt/lowstate), used by `sonic_planner.py walk --odom-iface` to stop walks at the target (numpy only, runs on the robot) |
| `touch_eval.py` | world-frame touch score from a TRUE trajectory: `TouchScene` (box on a table, press point, face normal), `motion_frame` (feet-anchored frame of a stance), `tool_geometry` (fist front or a point tool, at the planner's contact point), `arm_points`, `score_touch` (first contact, valid = tool through the near face with nothing earlier, contact error in the face plane, collisions with the table / object before the touch, press depth, shortfall), `evaluate_trajectory` |
| `touch_bench.py` | touch bench helpers: `scene_from_spec`, `scene_grid` (suites of `configs/real/touch_bench.yaml`), `scene_from_plan`, `rebase_scene` (the same world box after a walk = a perfect re-perception), `plan_geometry`, `load_state` (`headless_sim.py --state-log`), `score_run`, `score_deploy_logs` (a robot run from its own CSV logs), `check_reference`, `touch_error`, `summarize` |
| `approach.py` | `shape_approach`: straight final approach along the face normal (standoff, settle hold, optional near-face hold, held/aligned hand orientation, optional dwell, straight retract, corridor, padding) as an arm-IK post-pass on the API-1 clip (`executor.approach`); `standoff_for` (start behind the table edge) |
| `reach_servo.py` | plan side of the reach servo: `servo_spec` (the holds and measure-and-correct checkpoints in export frames -> `servo.json` in the reference folder), `hold_seconds`, `tool_path` (the robot tool's own FK over the export) |
| `press_point.py` | `press_point`: the scripted press of a point the head camera sees, no agent: `PointObservation` (pixel, depth, intrinsics, joints, IMU), `locate` (-> motion frame), `button_geometry`, `plan_point` (reach check + `plan_press` with approach and servo), `walk_goal` (the stance a walk aims for, by the point's height), `press_point` (look, walk, look again, plan, play on a `PressPointRuntime`), `register_press_point` (API-2 skill `press_point`), `plan_press_point_step` (plan only, from a capture pixel), `observe_point` (synthetic head camera for the bench and tests) |
| `press_sim.py` | The solid press target of the `press_point` sim bench: `scene_spec` (spring-loaded button, table, one Inspire-sized hand box per wrist, for `scripts/real/sim/press_scene.py`), `placement` (world pose for a trial), `load_press_log`, `score_press` (first contact, hand-centre error, cap travel, peak force, other contacts) |
| `plan_graph.py`, `plan_graph_html.py` | what every run tried, as a graph: `run_graph` (a robot run's `summary.json`: the agent's steps with `depends_on`, reasoning and assumptions, and per step its stages: perception + grounding, walk plan, target and aim shifts, DreamControl motion, approach shaping, reference collision check, export checks, sim gate), `trial_graph` (a touch-bench trial: place box, walk, re-perceive, plan, stream, score), `collect`, `render` (one self-contained page); `scripts/real/make_plan_graph.py` |
| `viewer.py`, `viewer_data.py`, `viewer_media.py` | `build_viewer`: one self-contained `viewer.html` per run (agent, perception + segmentation, DreamControl motion videos, sim gate and real run vs reference); `scripts/real/make_viewer.py`, `g1_task.sh view` |

Scripts: `scripts/real/g1_task.sh` (workstation orchestrator: check, setup, capture, plan, push, go, synthetic, review, view, stream, start, run, gripper, hand; its hand part is `g1_hands.sh`), `plan_task.py` (server entry), `sim_gate.sh` +
`sim_gate_eval.py` (with the sim's `state.csv`: the world-frame touch score, `sim_gate.touch_gate`), `touch_sim.py` (touch bench: many scored touches in one MuJoCo session, stand or walk + re-perceive, `--iterations` per-target learning), `press_point_sim.py` (the `press_point` skill through API-2 in the same sim session, suites of `configs/real/press_point_bench.yaml`; `press_point_render.py` renders its runs), `fit_touch_model.py` (fits `executor.aim_model` from bench results), `build_dc_stand_bank.py` (bank), `build_dc_pick_bank.py` (pick clips of the bank), `measure_dc_bimanual.py` (FK numbers of DreamControl's two-hand clips), `sweep_pick_bimanual.py` (two-hand pick over box widths and positions), `sim/headless_sim.py`, `robot/` (read-only capture, camera
server, `run_real.sh` (`WALK=1`: zmq_manager input), `stream_motion.py` (`--hands`: with `hand_run.py`, the hand tool starts at the send), `hand_run.py`, `hand_skill.py`, `sonic_planner.py` (walk commands)), `deploy_patches/` (gear_sonic_deploy patches, applied to deploy copies only with `apply_all.sh`: soft stop on
Ctrl-C, optional init pose, and the history-pad patch: the stock deploy zero-pads the policy's 10-frame history for 0.2 s after "]", a zero gravity vector the policy
never saw in training, and the legs jolt; the patch repeats the oldest real entry, as Isaac Lab does).

## Touch accuracy (`touch_eval`, `touch_sim.py`, `approach`, `reach_servo`, `aim_model`)

The press used to be checked only in the pelvis frame (arm joints vs reference). A touch happens in the world, and
SONIC tracks joint angles, not the hand: the pelvis leans while the arm is out and the arm sags, so the same arm angles
put the hand elsewhere (robot, 2026-12-09: hand 60 mm short, 41-50 mm of it the pelvis). The touch harness measures
and removes that, in this order (each one is a config switch, measured by the bench before it is turned on):

1. **Measure in the world.** `headless_sim.py --state-log` writes the simulator's true pelvis pose and joints;
   `touch_eval` scores the touch against a virtual box on a table in the feet-anchored motion frame: where the tool
   first met the object (interpolated between ticks), its offset from the press point on the face, which face it came
   through, any table / object contact of hand or forearm before it, and how deep it pressed. The sim gate does this
   for every plan (`sim_gate.touch_gate`); `scripts/real/touch_sim.py` runs a suite of placements (or walk + touch) in
   one sim session with the real deploy binary.
2. **Remove the stance offset**: `executor.aim_from_measured_pelvis` (pelvis vs DreamControl's stance at capture).
3. **Straight final approach** (`executor.approach`): the last few cm along the face normal, hand orientation held
   and turned into the face. Depth errors stop turning into sideways errors at the contact, and nothing but the tool
   arrives at the object first.
   The rest of the clip keeps the tip at least `standoff_m` in front of the face plane (`corridor`), the straight
   part starts behind the table's near edge (`standoff_for`, `table_edge_x_m` / perceived edge), and a clip too
   short for the shaped window is padded by holding its first / last pose (`max_pad_s`).
4. **Reach servo** (`executor.servo`; `real.reach_servo` plans it, `scripts/real/robot/reach_servo.py` runs it inside
   `stream_motion.py --servo`): the reference holds the hand still at the standoff point; while it does, the robot
   computes the tool from its own joint angles and IMU (`rt/lowstate`, forward kinematics in the frame of the feet),
   subtracts the reference's tool at the same frames, and re-sends the rest of the motion with the arm shifted by
   minus that error (damped least squares on the 7 arm joints, hand orientation kept), ramped in during the hold and
   faded out at the end. gear_sonic_deploy's stream merger overwrites the frames not yet played and keeps the playback
   position. It is feedback, not a model: it removes whatever the lean, the sag and the tracking do on that robot,
   with no fitted numbers, so it does not depend on the sim matching the robot. When it cannot measure (no lowstate,
   too few samples, error > `max_plausible_m`) it sends nothing and the planned motion plays on; errors above
   `max_correction_m` are clipped. Log: `servo_log.json` next to `servo.json` (`g1_task.sh review` fetches it).
   The sim gate and the touch bench run it exactly as the robot does (`--servo-iface lo`).
5. **Feed-forward correction** (`executor.aim_model`, `scripts/real/fit_touch_model.py`): the closed loop's remaining
   systematic error, affine in the target, subtracted from the aim. **Fitted in sim it is wrong for the robot**: the
   sim overshoots (~+2.7 cm) where the real G1 fell 6 cm short, so `configs/real/g1_real.yaml` keeps it at zero and
   bench runs set it with `--set`. Fit it for the robot only from robot runs (`touch_bench.score_deploy_logs`).
6. **Per-target iterations** (`touch_sim.py --iterations`, `AH_TWIN=1`): the same target again with the sim's last
   error subtracted: sim only, for the same reason.

Measured in sim (`touch_sim.py`, standing suite, seed 1, 6 placements, tool-centre error at the touch; no sim-fitted
correction; 2026-12-10):

| Setup | Valid touches | Tool-centre error mean / median | Note |
|---|---|---|---|
| approach, no servo (12 placements) | 9 / 12 | 2.2 cm / - | 2 table hits, 1 out of reach |
| approach + servo (2 holds) | 4 / 6 | 2.1 / 1.8 cm | 2 not planned (since fixed: padding at the contact) |
| sim made wrong: +1 kg per hand, no servo | 0 / 6 | 7.5 / 7.4 cm | every trial hits the table; 6.6 cm low |
| same, servo on | 1 / 6 | 1.7 / 1.5 cm | the error is gone; 5 table hits before the servo's first hold |

In the nominal sim the hand sways about 1-1.5 cm with the reference held still (SONIC's balance), which no one-shot
correction removes; the servo's job is the large steady error, as the +1 kg rows show. The table hits there came on the
way to the first hold (unmeasured hand up to 11 cm low and 5 cm too far forward, against about 3 cm of planned
clearance) or after a correction cut short by the 8 cm cap (now 12 cm). Moving the standoff back 7 cm or 3 cm higher,
or holding first at a clear point 4 cm back / 6 cm up (`approach.clear_*`, `servo.clear_*`), did not help: the
approach IK from there misses and the plan falls back to the unshaped clip, which the table check refuses (4 of 6
placements). The clear point stays available but off (0). The cause of the real robot's large error is the encoder
offsets (below), which are corrected before the servo has to.

Root cause of the real short touch (`encoder_offsets.py`, `docs/real_robot.md` "Encoder zero offsets"): the robot's
ankle encoders read its flat feet tilted (12-10 log, zero-torque: left pitch -3.96, right -1.34, left roll -0.76 deg),
so SONIC stands 4.6-5.4 cm back on its heels (sim: 6 cm forward) and the hand comes up short. Checked in the sim
(`touch_sim.py --sensor-offsets`, stand suite, 6 placements, approach on):

| sim | standing pelvis vs feet | touch depth past the face (2 cm planned) | tool-centre error |
|---|---|---|---|
| no offsets | +6.1 cm | 5.2 cm | 2.5 cm |
| ankle offsets 12-06..10 captures (L -3.0, R -1.3, L roll -0.9) | -1.2..+1.2 cm | 0.8 cm | 3.0 cm, 1 table hit |
| same, as IMU +2 deg + ankles 2 deg more | -5.1..-6.3 cm | no touch (10-15 cm short) | - |
| ankle offsets, servo on | - | 2.7 cm | 2.3 cm (5 / 6 valid) |
| robot's 12-10 offsets, uncorrected | - | 0.65 cm (3 of 6 no touch) | 3.0 cm (2 / 6 valid) |
| same, corrected by the deploy patch | +4.9..+5.7 cm | 5.2 cm | 2.8 cm (5 / 6 valid) |
| same, corrected, servo on | - | 2.6 cm | 1.1 cm (6 / 6 valid, 0 collisions) |
| walk + touch, corrected, servo on | - | 2.6 cm | 0.9 cm (4 / 6 valid, 0 collisions, 2 refused after the walk) |

Robot runs are scored from the deploy's own CSV logs (`touch_bench.score_deploy_logs`: feet-anchored FK of `q.csv` +
`base_quat.csv`, no camera). Checked against sim truth on 23 sim touches: it reads 12.6 mm (sd 3.0) further left,
3.4 mm (sd 3.4) lower and 5.9 mm (sd 2.1) deeper than the truth; most of the sideways part is foot slip the feet-fixed assumption
cannot see (the sim's feet slid 6-9 mm sideways during the reach).
Visual servoing is not used.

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

Inspire hands (separate from the press pipeline): `scripts/real/hand_task.sh` + `robot/inspire_hand.py` find, read, move
and calibrate the G1's Inspire RH56 hands over their registers (Ethernet or RS-485), close them on an object until contact (`grasp`)
and fire timed hand actions from the start of a reference playback (`track`); `robot/inspire_hand_sim.py` is a fake
hand for dry runs. Guide: [docs/inspire_hands.md](../../../docs/inspire_hands.md). Run on the lab G1's two RH56DFTP hands (December 7, 2026): all 12 joints moved (wiggle), `calibrate` zeroed idle force, `grasp` reported `HELD` on a handle with either hand and `EMPTY` with empty hands.

Hands in a run (`g1_task.sh`; guide: docs/real_robot.md "A pick run" and "Hand skills"):

| Command | Pick (`hand_schedule.json`) | `now` hand steps (`summary.json` `hand_steps`) |
|---|---|---|
| `push <run>` | schedule -> `<AH_ROBOT_DIR>/logs/ah_hand/<run>/` | `hand_steps.json` there; a plan without a motion copies no reference |
| `stream <run>`, `run <run>` | sets the `before` hand state, then `stream_motion.py --hands`: `inspire_hand.py track` fires the timed actions from the send | asks for `yes`; steps before the motion, the motion, steps after it once it has ended (send time + duration + 1 s); a plan without a motion runs the steps only |
| `review <run>` | `hand_review.json`, `HAND REVIEW PASS` / `FAIL` | `hand_steps_review.json`, `HAND STEPS PASS` / `FAIL` |
| `hand <args>` | | `hand_skill.py` on the robot by hand: `list`, `grasp --type T --hand H`, `release --hand H` |

A press without hand steps runs as before. Nothing of this has run on the robot.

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
* SONIC tracks joints, not the pelvis position, so the hand lands relative to the real pelvis. Measured on the robot
  (one standing touch, 2026-12-09, controller joint log): pelvis 22 mm behind the stance at capture and 41-50 mm behind
  while the arm was out; the hand ended 60 mm short of the plan, 41-50 mm of it from the pelvis, 7-19 mm from arm and
  waist tracking; legs moved up to 0.19 rad, pelvis tilt stayed under 1.2 deg. `executor.aim_from_measured_pelvis`
  aims the clip by minus the capture offset (`aim_point`; not after a walk step), `executor.target_bias_m` adds a
  measured residual. `plan.json` records `hand_target` (where the hand should end) and `aim` (what the clip is solved to).
* Camera: `perception.camera.camera_pose_world` with the real head D435 mount
  (`perception.interop.extrinsics.hse_mount_override`, 47.6 deg down) + `perception.pitch_correction_deg`.

## Pick (`pick_stand`)
Planned when the instruction asks for it ("pick up", "grab", "grasp", "take", "lift", "hold": `pick.aliases`) and both
`pick.enabled` and `gripper.enabled` are true; "touch / press" still plans the press, and `walk_to` goes in front of
either. The skill is not in `configs/skills.yaml`: `real.pick_step` adds it to the real agent's registry and plans it
from the bank directly, so `motiongen.api.generate_motion` and `real.runtime` (reach check, walk target) do not know
it; a walk before a pick aims the press hand target.

* **Bank**: 300 clips of DreamControl's released `Pick_real2`, stored next to the presses under `pick_stand`
  (`g1_task.sh setup` does not build them):
  ```bash
  <dc_python> scripts/real/build_dc_pick_bank.py dump  --dc-dir <DreamControl> --out runs/real/dc_pick_real2_npz
  <ah_python> scripts/real/build_dc_pick_bank.py build --npz-dir runs/real/dc_pick_real2_npz
  ```
  The contact frame is the first frame at which the hand rests after the released `grab_idx` (frame 36 of 195 in 253
  clips, 35 in 18, 33 in 29); the hand is then at x 0.27..0.39, y -0.40..-0.03, z 1.04..1.05 m and the wrist within
  2.5 deg of the pelvis axes: a side grasp, hand along +x, right palm toward +y. It rests 0.3 s, lifts about 6 cm and
  stays lifted to the end of the clip.
* **Grasp**: grasp point = object centre, raised until the hand envelope is `gripper.table_clearance_m` +
  `pick.table_margin_m` above the table. The hand target puts `gripper.grasp_center_offset_m` on it with the wrist
  orientation the clip has at its contact frame (FK). The plan is repeated (`pick.refine_iters`) while the grasp
  centre of the planned motion is more than `pick.grasp_tol_m` off, or, with the grasp raised by the shortfall, when
  the hand dips closer to the table than allowed on its way in. Refused with `INVALID_REQUEST`: an object wider than
  `gripper.max_grasp_width_m` along the closing axis, or one whose top is less than `pick.top_margin_m` above the
  lowest grasp height. With the config values that height is 0.104 m above the table, so objects shorter than
  0.114 m are refused, the configured 0.10 m box included.
* **Motion**: slow-down and 50 Hz as for a press; the arm holds still for `pick.dwell_s` at the contact frame (speed
  eased in and out over `pick.dwell_ease_s`); after the lift and `pick.hold_lifted_s` the hand goes back along the
  approach, played backwards, so the blend to the start pose does not cross the table. The object stays in the hand.
* **Checks**: those of a press, with the picking arm's open and closed hand envelopes (`pick.hand_points_open` added
  to the press's points) and the held object's bottom (`pick.object_clearance_m`) in the table check.
* **Files**: the step folder of a pick also holds `hand_schedule.json`, times and frames in the exported motion:
  ```json
  {"version": 1, "motion": "pick_stand", "fps": 50, "frames": 1352, "duration_s": 27.04, "arm": "right",
   "before": [{"hand": "right", "action": "open"}],
   "actions": [{"t_s": 8.08, "frame": 404, "hand": "right", "action": "grasp"}]}
  ```
  `grasp` is at the first frame of the dwell. `pick.release: true` adds a `release` near the end; a press writes no
  schedule. `summary.json` gains `skill_id` and `hand_schedule` (path in the run folder, or null); `press_step` stays
  the step whose reference is gated and pushed. In `plan.json`, `export.grasp_frame` is the start of the dwell and
  `export.press_frame` its middle, the frame the sim gate checks the hand around.

* **Two hands**: an object at least `pick_bimanual.min_width_m` wide across the robot is planned with both hands
  (`real.pick_bimanual`, `"variant": "two_hand"` in the plan, `"arm": "both"` in the schedule): open hands pressed on
  the two side faces, lifted, set back down and released. Same step folder and summary keys; no bank entries needed.
  Geometry, the squeeze and what is not verified: `docs/hand_skills.md`, "Two-hand pick".

### Top grasp (`real.pick_top`, `real.pick_top_motion`, `configs/real/pick_top.yaml`)
The agent asks for `pick_stand` as before. When the side grasp refuses the object as too low or too wide
(`pick_top.after_side_refusals`) the planner tries a grasp from above: palm down, fingers forward, the straight thumb
at the object's near face, the index and middle fingertips coming down behind its far face. `plan.json`
`grasp.variant` is `side` or `top` (null when both refuse) and `grasp.variant_why` says why; a top plan adds
`grasp.side_refusal` and `grasp.top` (`margins`, `margins_at_grasp`, `grasp_type`, `ik`). Step folder, `summary.json`
keys, `export` keys and the schedule's shape are the side pick's; the grasp action carries the grasp type:
`{"t_s": 6.84, "frame": 342, "hand": "right", "action": "grasp", "grasp": "tripod"}`.

* **Bank**: 300 of the 301 clips of DreamControl's released `Pick_Top_real1`, under `pick_top_stand` (commands and
  measurements: `scripts/real/build_dc_pick_bank.py`). At the contact frame the wrist is within 2.6 deg of palm
  down and the hand rests 0.87-0.89 m above the floor, so over a 0.90 m table the clip is moved up about 0.15 m
  (`pick_top.bank_max_distance_m`).
* **Hand geometry** (Unitree's URDF, not measured): with the thumb across the palm its tip is 0.112 m below the
  wrist axis, the lowest point. The fingertips start 0.013 m below it and come down and back as they close, to at
  most 0.080 m. The hand closes along its own length, so the object's size along the hand is what must fit.
* **Where the hand stops** (`top_grasp_geometry`): the thumb tip `gripper.table_clearance_m` + `pick.table_margin_m`
  above the table, so the wrist is 0.137 m above it; the object the same distance from the thumb and from where the
  fingertips pass its top edge. Refused: `object_too_low` (the fingertips do not get `min_finger_below_top_m` below
  the top edge: cubes under about 0.065 m on a table), `object_too_wide` (less than `min_x_tolerance_m` on each
  side: over about 0.105 m), `wrist_not_palm_down`. For a 0.10 m cube the margins are 0.005 m on each side and the
  fingertips 0.009 m below the top edge.
* **Grasp type** (`top_grasp_type`): `select_grasp`'s choice when its pre-shape has the thumb across the palm
  (`pick_top.grasp_types`), else `tripod`. For the 0.10 m cube `select_grasp` gives the two-hand clamp, and for
  0.08 m `power`, which closes the fingers with the thumb out to the side; both become `tripod`, whose guessed
  width range (0.02-0.06 m) does not cover them. The plan is for a hand that travels pre-shaped, thumb across the
  palm, which is what `inspire_hand.py track --grasps` does with a typed grasp; without `--grasps` the tracker
  closes the fingers with the thumb out to the side, which is not this grasp.
* **Motion** (`top_pick_ik`, in place of API-1's arm IK for this grasp): the clip's hand path is moved onto the hand
  target with the clip's wrist orientation kept in every frame; the way down is straight from where the thumb tip
  is 0.03 m above the object's top and ends at rest two clip frames before the contact frame (the clips stop from
  0.5 m/s within one frame); the approach is raised where a hand point, or on the way back the held object's
  bottom, would be over the table lower than allowed. A hand pose the arm cannot hold fails with
  `TARGET_UNREACHABLE` (`pose_shift_residual`).
* **Checks**: those of the side pick with the top grasp's envelope (fingertips of the open, thumb-across and closed
  poses, the closing paths, the palm), plus `check_top_grasp`: the margins of the exported pose the hand closes in
  and the thumb's distance from the near face on the way down.

Not verified:
* The sim gate has not been run on a pick. Its arithmetic passes on a perfect log of a pick reference (unit test);
  it checks the arm only (no fingers, no object) and its messages say "fist" and "face".
* Nothing has been run on the robot: not the motion, not the schedule with `inspire_hand.py track`.
* `grasp_center_offset_m`, `max_grasp_width_m` and `pick.hand_points_open` come from Unitree's URDF via HD-05, not
  from measurements on our hands.
* The Claude provider has not been asked for a pick; the keyword fallback has (unit tests).
* Top grasp: not run in simulation or on the robot. The `tripod` type is a guess in `hand_grasps.yaml` and has not
  closed on a real object; a 0.07-0.10 m cube is outside its guessed width range. The margins are 0.003-0.008 m
  (fingertips 0.006-0.010 m below the top edge) against a sim-gate aim tolerance of 0.05 m; the hand numbers are
  link-frame origins from the URDF, finger thickness not included. A `close_hand` step after the pick replaces the
  pick's grasp action, type included (`real.hand_step`).

## Scope and limits (stated plainly)
* One skill: `press_button_stand` used as "touch/press/tap an object" with the right fist (left if the object is left
  of the pelvis: API-1 mirrors). Picking and walking are reported as infeasible by the agent: the G1 has rubber hands
  and is in a gantry. With the Inspire hands mounted (`gripper.enabled`) and `pick.enabled`, the agent may also
  choose `pick_stand` (section above).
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
.envs/sonic/bin/python -m pytest tests/unit/test_real_pick.py    # the pick; bank tests skip without the pick clips
.envs/sonic/bin/python -m pytest tests/unit/test_hand_run.py     # the hands in g1_task.sh (fake ssh / scp, stub tools)
.envs/sonic/bin/python -m pytest tests/unit/test_hand_chain.py   # planner -> g1_task.sh -> robot tools on fake hands (241 s on a laptop)
.envs/sonic/bin/python -m pytest tests/unit/test_real_pick_bimanual.py    # the two-hand variant; needs no bank
```
The two end-to-end tests need the bank (`runs/motiongen/bank/dc_real_v1`, built by `g1_task.sh setup`).
