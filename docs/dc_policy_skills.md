# DreamControl task policies as skills

DreamControl ships task policies (`Sim2Real/deploy/policies/*.pt`) with MuJoCo and real deploy scripts. This page says
which pick policies work in simulation, what each needs, and how one is run as a skill with our Inspire hand driver.
**Nothing here has run on the robot.** The DreamControl checkout is read only; its location comes from `AH_DC_DIR`.

| File | Contents |
|---|---|
| `configs/real/dc_policies.yaml` | every policy: checkpoint, deploy script, sizes, target frame and ranges, object, measured status, test scenes |
| `src/agentic_humanoids/real/dc_policy.py` | config models, `motion_to_policy_target`, `object_to_motion_target`, `make_policy_step` (the planner's record), `real_blockers`, `real_command` |
| `src/agentic_humanoids/real/dc_policy_sim.py` | `run_policy_sim`: port of DreamControl's MuJoCo loop with measurements |
| `scripts/real/dc_policy_run.py` | `list`, `step`, `sim`, `real` (prints the operator command; starts nothing) |
| `scripts/real/robot/dc_hand_adapter.py` | `InspireHandAdapter`: DreamControl's hand interface on `inspire_hand.py` |
| `scripts/real/robot/dc_policy_launch.py` | operator-run launcher (upper-body policies), with `--dry-run` |

## What was measured in MuJoCo

Two kinds of run. *Shipped*: DreamControl's `deploy_mujoco_*.py` executed unmodified and headless (viewer replaced by a
logger), 85 s, twelve 7-s episodes at the script's random targets. *Runner*: `run_policy_sim`, nine targets
(x 0.35 / 0.39 / 0.43, y -0.28 / -0.15 / -0.02 m). With a script's own scene and settings the runner reproduces the
script's first episode: object within 1.5 mm, pelvis within 1 mm.
"Training scene" = platform and object of the training environment; "real settings" = 50 Hz, phase period 15 s and the
real script's policy time. Lift = object height above its resting height. The simulated hand is Unitree's Dex3-1.

| Policy | Run | Robot stays up | Object lifted | Lift | Held at the end |
|---|---|---|---|---|---|
| Pick_UB | shipped | fixed base | 4/12; in 8/12 the object falls off the platform before the arm moves (platform edge at x 0.41 m, objects from 0.34 m) | 0.011-0.030 m at the 7 s reset, still rising | 4/12 |
| Pick_UB | runner, training scene, real settings (11 s) | fixed base | 9/9 | 0.039-0.065 m | 9/9 |
| Pick_UB | same, 29-DoF model, waist held | fixed base | 9/9 | 0.034-0.063 m | 9/9 |
| Pick_Top_UB | shipped (the script loads the tall cuboid, not the trained block) | fixed base | 0/12 (8 fall off, 4 pushed 6-11 cm) | 0.001 m | 0/12 |
| Pick_Top_UB | runner, training scene, real settings | fixed base | 0/9; hand never touches the block at 5/9 | 0.013 m at most | 0/9 |
| Pick | shipped | 12/12 (pelvis above 0.764 m, tilt up to 1.8 deg) | 0/12: the object always falls off (platform edge at x 0.86 m) | 0 | 0/12 |
| Pick | runner, training scene (15 s) | 9/9 (tilt up to 3.0 deg) | 1/9; 7/9 knocked over | 0.049 m peak | 0/9: back on the support at 15 s |
| Pick | runner, shipped scene with the platform moved under the object (15 s) | 9/9 (tilt up to 4.8 deg) | 2/9 | 0.045-0.047 m peak | 0/9: one put back, one dropped |
| Pick | runner, training scene, 29-DoF model | 8/9 (one fall) | 0/9 | - | 0/9 |
| Bimanual_Pick | shipped | does not start: `scene_full_kick.xml` is not in the checkout | - | - | - |
| Bimanual_Pick | shipped with `scene_full.xml` substituted (no object); runner with the script's values | falls 5 s after the policy starts (steps backwards) | no | - | - |
| Bimanual_Pick | runner, real script's values (height 0.6495, pick 6.85 s) | yes (pelvis down to 0.66 m, tilt up to 27.9 deg) | no (box pushed 0.055 m) | 0.003 m | no |

The Bimanual scene is rebuilt from the training environment; where the box stands relative to the reference motion
was not checked. The 29-DoF model is DreamControl's `g1_29dof_with_hand.xml` with the 27-DoF model's joint damping,
armature, friction and finger force limits copied onto it (as shipped it has none, and Pick_UB lifted 0/9). Runner
scenes other than the shipped upper-body ones start from the default pose, as the real scripts do; the upper-body
MuJoCo scripts start from the zero pose, which puts the hand inside a platform that reaches under the object.

**Pick_UB is the only policy that picks in simulation.** What it tolerates (runner, training scene, real settings):

| Change | Result |
|---|---|
| 25 Hz instead of 50 Hz (shipped scene, platform moved) | 9/9 held |
| phase period 10 s (as `deploy_mujoco_Pick_UB.py`) instead of 15 s (same scene) | lifted, then lowered again: 2/9 held at 11 s |
| object 0.5 kg / 1.0 kg (trained 0.1-1.0) | 9/9 held (0.014-0.039 m) / 0/9 |
| support top 0.86-0.92 m / 0.84, 0.94, 0.96 m (trained 0.90) | 9/9 / 8/9 |
| target z 0.25 or 0.33 instead of 0.293, object unchanged | hand stays 0.31-0.40 m from the object |
| object moved away from where the target says (one target) | held at +-2 cm in x, +4 cm x, -2 and -4 cm y; lost at -4 cm x, +2 and +4 cm y |
| 5 cm cube instead of the 5 x 5 x 20 cm cuboid, supports 0.90-1.05 m | 0/9 held |
| fingers close over 0.25-3 s / 5 s / 8 s from the command (3 targets) | 3/3 held: 0.034-0.063 / 0.017-0.031 / 0.018 m |

## What each policy needs

* **Observation.** Upper-body (57): projected gravity 3, joint position minus default 15, joint velocity 15, last
  action 17, phase and sin(2 pi phase) 2, target 3, hand state 2. Whole-body (96): base angular velocity 3 first, 27
  joints, last action 29. The upper-body MuJoCo script feeds an upright gravity vector; the real script uses the IMU.
* **Action.** 15 (waist yaw + two 7-joint arms) or 27 (12 leg joints added) joint targets, `default + 0.5 * action`,
  then one value per hand.
* **27 vs 29 DoF.** `waist_roll_joint` and `waist_pitch_joint` do not exist in the policies' model. DreamControl's real
  configs append them to `joint_names` with kp 200, kd 5, default 0; the start-up pose commands them to 0 and that
  command is kept for the whole run. The policy neither observes nor commands them.
* **Rate and gains.** Real: 50 Hz (`control_dt` 0.02); training 4 x 0.005 s; `deploy_mujoco` `g1.yaml` runs the
  upper-body policies at 25 Hz. kp: hips 200 / 150 / 150, knee 200, ankles 20, waist yaw 200, arms 40; kd 5, 5, 5, 5,
  2, 2, waist 5, arms 10. DreamControl's real loop sleeps the rest of 20 ms after its work, so it is not fixed-rate
  (dry run on a Mac: 418 ticks in 11 s).
* **Target.** x forward, y left from the pelvis at start, and a **constant** z: 0.293 (Pick_UB), 0.213 (Pick,
  Pick_Top_UB). Training computes z against a fixed pelvis height of 0.753 m, so the object must stand at the trained
  height relative to the pelvis: support top 0.147 m above the pelvis origin for Pick_UB. Ranges x 0.34-0.44,
  y -0.30-0.0 m. Bimanual_Pick: (0, 0, height above the floor). The real scripts get x, y from a RealSense and a cloud
  detector (GRID Cortex, `CORTEX_API_KEY`); the launcher here takes them from the step record instead.
* **Hand command.** Policy output: `action[-1] < 0.5` -> `grasp("right")`, else `release("right")`, on every tick. It
  follows the hand-state observation, which is a function of time only: the grasp command comes at 4.76 s of policy
  time (PICK_TIME 4.75 s) whatever the hand has reached; the object leaves the support 0.74-0.80 s after it.
  Pick_Top_UB uses exponential signals and its command chatters (grasp between 3.0 and 4.6 s). Bimanual_Pick keeps
  both hands closed. The left hand is closed and the right hand opened before the policy.
* **Object.** Pick_UB: upright cuboid 5 x 5 x 20 cm (MuJoCo scene 4 x 4 x 20), 0.1-1.0 kg in training, support top
  0.90 m (MuJoCo 0.86), centre at target + (0.015, 0.015) m. Pick: 5 x 5 x 30 cm on 0.80 m. Pick_Top_UB: block
  5 x 15 x 8 cm on 0.90 m. Bimanual_Pick: box 15 x 37 x 20 cm on 0.50 m.
* **Upper-body vs whole-body at deployment.** Upper-body scripts publish waist and arm targets on `rt/arm_sdk` with
  weight 1 while Unitree's own controller keeps the legs and the balance (training fixes the base). Whole-body scripts
  put the robot in debug mode, publish all joints on `rt/lowcmd`, balance with `Stand_Still.pt` until button B, and
  end with a damping command.
* **Defects in the shipped scripts.** `deploy_real_Pick.py` calls `controller.run(exec_cmd=False)` on a `run()` without
  that argument; `deploy_real_Bimanual_Pick.py` builds `Controller(config, hands)` without the required policy name;
  `deploy_mujoco_Bimanual_Pick.py` asks for `scene_full_kick.xml` (not in the checkout) and `stand_still.pt` (the
  file is `Stand_Still.pt`);
  `controller.target_loc` comes from the base module, so `deploy_real_Pick_Top_UB.py` with `obj = "none"` feeds z
  0.293 to a policy trained on 0.213; the upper-body ending turns the waist 1.3 rad and opens the right hand.

## Running one as a skill

```bash
export AH_DC_DIR=<DreamControl checkout>
<python> scripts/real/dc_policy_run.py list
<python> scripts/real/dc_policy_run.py step --skill dc_pick_side_ub --object-xy 0.405 -0.135 --support-top 0.90 \
    --pelvis-height 0.753 --out step.json
<python> scripts/real/dc_policy_run.py sim --step step.json --hand fake      # needs torch, mujoco
<python> scripts/real/dc_policy_run.py real --step step.json --iface <interface> --hand right=tcp:<ip>
```

* **Step record** (`kind: dc_policy_step`): skill id, checkpoint, target in our motion frame and in the policy's
  frame, hands, deploy script / controller / config, `ok` + `problems`, measured status, `executed_on_robot: false`.
  Motion frame (feet-anchored world, z 0 at the soles, x forward) to policy frame: subtract the pelvis xy, rotate by
  minus the pelvis yaw, subtract the pelvis height; z must then be within the tolerance of the trained constant
  (0.04 m for Pick_UB) and is replaced by it. Verified in MuJoCo with the pelvis at the origin: nine targets across
  the range are grasped, and moving the object 4 cm from where the target says loses the grasp in two of four
  directions. The yaw and xy terms are arithmetic (unit test), not measured.
* **Hand adapter.** `grasp(side)`, `release(side)`, `publish_cmd()` as DreamControl's `UnitreeInspire`. A request acts
  after 5 consecutive ticks; grasp is `inspire_hand.grasp_close` (fingers, then thumb, each joint frozen at contact) on
  a worker thread; a release during a close aborts it. Calls return in under 1 ms (measured 0.5 ms at most).
* **`sim --hand fake`** runs the loop in real time with the adapter on an in-process fake hand: grasp request 4.76 s,
  commit 4.84 s; the fake hand's staged close at speed 300 ends 5.0 s later with an object in it, 8.4 s empty. The
  fake hand's stroke time is its own assumption, not a measurement of the real hand.
* **`real`** prints the checklist and two commands (dry run, run) for `dc_policy_launch.py`, and only for a policy
  whose simulation status is `works` and whose step has no problem: today `dc_pick_side_ub`. The launcher imports
  DreamControl's script as a module, builds its controller with our adapter in place of `UnitreeInspire`, sets the
  target and repeats the script's own call sequence without the camera step. The run needs a typed confirmation on a
  terminal and button A. `--dry-run` replaces `unitree_sdk2py` and `cyclonedds` by in-process fakes (no DDS); the hands
  still move. Dry run measured against DreamControl's `ControllerPick` and the fake hand: grasp request 4.77 s.

## Not verified

* Anything on the robot: no policy, launcher or adapter call has run there.
* The Inspire hand on the object: the simulation uses the Dex3-1 hand; the fake Inspire hand has no geometry.
* The real hand's closing time against the lift that starts 0.74-0.80 s after the command.
* Unitree's controller holding the legs while the arms move (the simulation fixes the base), and what it does with
  the leg entries DreamControl's start-up pose writes into the `rt/arm_sdk` message.
* Our 29-DoF robot against the policy's 27-DoF model beyond the waist-held simulation above (masses and link offsets
  of DreamControl's 29-DoF file differ from its 27-DoF file).
* The pelvis pose from our capture as the origin of the policy's target, and any target taken from our perception.
* `--after hold` (keep the grasp after the policy) and the launcher's error path: dry run only.
* Pick, Pick_Top_UB and Bimanual_Pick on the robot: not attempted, no command is printed for them.

Tests: `python -m pytest tests/unit/test_dc_hand_adapter.py tests/unit/test_dc_policy.py` (CPU, no checkout);
`AH_DC_DIR=<checkout> python -m pytest tests/unit/test_dc_policy_sim.py` (torch, mujoco, scipy; skips without them).

## In a plan

`gripper.dc_policy_skills: true` (`configs/real/g1_real.yaml`, off by default; needs `gripper.enabled` and
`gripper.hand_skills`) offers every policy whose simulation status is `works` to the real agent, today
`dc_pick_side_ub` ("policy pick ..." / "dreamcontrol pick ..."). `real.dc_policy_step` then writes
`step<k>/dc_policy_step.json`: the target in the policy's frame (object centre, table height, measured pelvis
height), the problems, and the operator's command. `summary.json` lists it under `dc_policy_steps`.

Such a plan is never `ready` and `g1_task.sh` does not run it: the policy needs Unitree's built-in controller
(`rt/arm_sdk`), which cannot run next to the SONIC deploy. A target outside what the policy was trained on (support
about 0.90 m high, x 0.34 to 0.44 m, y -0.30 to 0 m) is refused with the reasons.
