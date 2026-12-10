# HOWTO: a touch / button press on the real G1 with the encoder correction

Background and numbers: [README.md](README.md). Full robot workflow, safety and stages: [../real_robot.md](../real_robot.md).
Paths are relative to the repository root; hosts come from `configs/real/hosts.env`.

## Once: patch and rebuild the robot's controller

```bash
scripts/real/g1_task.sh setup
```
This copies the robot tools (including `apply_joint_offset_patch.py`), writes the robot's `encoder_offsets.env` from
`configs/real/g1_real.yaml`, and updates an old `run_real.sh` (keeping a `run_real.sh.bak_<date>`). On the robot (no
motors move):
```bash
bash <AH_ROBOT_DIR>/ah_tools/apply_all.sh <AH_ROBOT_DEPLOY_DIR>
```
```bash
cd <AH_ROBOT_DEPLOY_DIR> && source scripts/setup_env.sh && just build
```
```bash
grep -ac JointOffset <AH_ROBOT_DEPLOY_DIR>/target/release/g1_deploy_onnx_ref
```
A count above 0 means the patch is in. `scripts/real/g1_task.sh check` prints `joint-offset patch ok`.

## Every session: calibrate, restart, gate

1. On the robot, gantry carrying it, E-stop in hand: `bash <AH_ROBOT_DIR>/run_real.sh`, then `]`. Let it stand still,
   both soles flat (rope slack or carrying, either is fine).
2. On the workstation, measure:
   ```bash
   scripts/real/g1_task.sh calibrate
   ```
   It takes 5 raw `rt/lowstate` samples 3 s apart, removes the torque part, and prints the offsets. NOT OK means the
   samples disagree by more than 1 deg: the robot moved or a foot is not flat; fix that and repeat.
3. If the offsets differ from `configs/real/g1_real.yaml` `encoders.offsets_deg` by more than about 0.5 deg, store them:
   ```bash
   scripts/real/g1_task.sh calibrate --write
   ```
   This writes the config and the robot's `encoder_offsets.env`.
4. Restart the controller so it applies them (rope carrying, `Ctrl-C`, `bash run_real.sh`, `]`). It prints
   `Encoder corrections ON`. Expect the robot to stand with its weight further forward than before (in the sim the
   pelvis sits about 6 cm in front of the feet; uncorrected, the robot sat about 5 cm behind).
5. Gate:
   ```bash
   scripts/real/g1_task.sh check
   ```
   With the controller standing it samples the robot again; `ENCODER CHECK OK` = every ankle reads within 0.8 deg of
   flat after the correction. Do not run a press on `ENCODER CHECK FAILED`.

`JOINT_OFFSETS=0 bash run_real.sh` starts the controller without the corrections (the old behaviour) if you need to
compare.

## The press

As in `docs/real_robot.md` (Stage 3 onward), with `executor.approach.enabled: true` and, for the servo,
`executor.servo.enabled: true`. Roll the servo out in order: `AH_SERVO=measure` first (it only logs), then without the
box, then with it. After a run:
```bash
scripts/real/g1_task.sh review <run>
```
Note that a controller started with corrections logs corrected angles, so its own logs can no longer be used to
calibrate. Calibrate from `g1_task.sh calibrate`, which reads raw `rt/lowstate`.

## Re-measuring offline

From standing captures that have `lowstate.npz` (new captures also record `tau`):
```bash
.envs/local/bin/python scripts/real/calibrate_encoders.py runs/real/<capture>/ runs/real/<capture2>/ runs/real/<capture3>/
```
Add `--check` to test them against the configured offsets, or `--write` to store the result. From an uncorrected
controller log (`q.csv`, `base_quat.csv`, `motor_torque.csv`): `--deploy-log <log dir>`.

## Testing in the sim before the robot

The bench injects the robot's offsets into the sim and can apply the fix through a patched copy of the x86 deploy
tree (`apply_all.sh` on a copy, then build it as in `docs/real_robot.md` 3b):
```bash
python scripts/real/touch_sim.py --suite stand --n 6 --seed 1 --out runs/real/touch_bench/fixed --set executor.approach.enabled=true --sensor-offsets configs/real/sensor_offsets/real_20261210.json --correct-offsets --deploy-dir <patched deploy copy>
```
Run it with the planning machine's Python (`AH_PY`). Leave out `--correct-offsets` to see the uncorrected (short) touch;
use `--suite walk` for walk + touch; add `--set executor.servo.enabled=true` for the servo. Its `deploy.log` shows
`[JointOffset] encoder zero corrections (rad): ...` when the patch is active.
