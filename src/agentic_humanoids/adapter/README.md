# adapter: DreamControl 27-DoF -> CanonicalMotion -> SONIC reference

Turns DreamControl (DC) `*_n.pkl` trajectories into the project's `CanonicalMotion` (29-DoF, sole-grounded, wxyz, phases,
FK-recomputed target), validates them, re-times / blends them, and writes SONIC motion-lib PKLs.
Issues: 134 import, 041 joint map + FK, 042 root/grounding, 043 kinematic validator, 044 contact validator,
045 resampling, 046 time scaling, 132 SONIC exporter, 133 blend from measured state; plus the binding user decision
"adapter strict" (27 + zeros only, `strict.py`).
Memory/contract file: `internal/Docs/memory/adapter.md`. Results: `internal/results/phase1_M2B_adapter.md`.

## Environments
Pure numpy/scipy (+ `joblib` for the exporter) except `import_dc.py`, which unpickles jax/jaxlie/torch objects and therefore runs
in **trajgen** (`.envs/trajgen/bin/python`, set `JAX_PLATFORMS=cpu`). Everything else, including `fk.py`, imports in trajgen,
sonic and dreamcontrol. Data crosses envs only as `CanonicalMotion .npz` (never pickled jax/torch).

## Pipeline
```
DC pkl --(import_dc: length check, 27->29 by name, root wxyz, +0.035 m, phases, FK target, 043/044 report)--> CanonicalMotion .npz
CanonicalMotion --resample (045) --time_scale (046) --blend_from_state (133) --validate/repair (043/044)--> CanonicalMotion
CanonicalMotion(s) --enforce_strict (waist 13/14 == 0, or arm re-IK) --export_motionlib (132)--> SONIC motion-lib .pkl (+ .meta.json)
q29 (any 29-DoF source) --map_29_to_27 (strict: reject non-zero waist, or arm re-IK)--> q27
```

## Files
| file | purpose |
|---|---|
| `g1_kinematics.py` | GENERATED (`scripts/tools/gen_g1_kinematics.py`, `--check`): MJCF tree/axes/foot spheres, URDF limits + velocity limits + rubber-hand offset |
| `joint_map.py` | `map_27_to_29` / `map_29_to_27` by name (waist roll/pitch = MuJoCo idx 13, 14, filled 0); `map_29_to_27` is strict |
| `strict.py` | strict 27+zeros contract: `check_waist` (WAIST_NONZERO), `mapping_report`, `apply_waist_policy`, `enforce_strict`, `reik_arms`, `WaistNonZeroError` |
| `fk.py` | numpy FK for the 30 MJCF bodies, `fk_positions`, `effector_pos` (incl. `*_rubber_hand`), `foot_sole_points/height` |
| `root.py` | `convert_root` (SE3 wxyz_xyz -> pos + wxyz), `reground` (constant +0.035 m or FK `sole`), `min_sole_z` |
| `report.py` | `Issue`, `ValidationReport`, `CODES` |
| `validate.py` | 043 checks (`check_*`), `validate`, `validate_arrays`, `repair`, `limits_table`, `velocity_limits` |
| `contact.py` | 044 `contact_labels`, `contact_stats`, `check_contact` |
| `resample.py` | 045 `resample(motion, fps_out, method, return_qd)`, `output_length` (== SONIC loader count) |
| `timescale.py` | 046 `time_scale(motion, factor | {phase: factor})` |
| `blend.py` | 133 `blend_from_state`, `quintic_hermite` |
| `export_sonic.py` | 132 `export_motionlib`, `motion_to_entry`, `DOF_AXIS` |
| `import_dc.py` | 134 `import_dc_pkl/dict/folder`, CLI, `MotionImportError` |
| `config.py` | `AdapterConfig`, `load_adapter_config` (reads `configs/adapter/adapter.yaml`) |
| `smpl_converter.py` | 148 / E6: human joint positions (HumanML3D / DreamControl) -> SONIC SMPL-encoder inputs (`human_to_sonic_smpl`), analytic fit of SONIC's SMPL-X skeleton, `validate_on_sonic_sample`; `configs/adapter/smpl_converter.yaml` |
| `native29.py` | 153 / R29: `DualRetargeter` (DreamControl's PyRoki retarget, unchanged, with the 27- and the free-waist 29-DOF G1; trajgen), `solver_frame_map`, `choose_layout`, `transfer_delta`; `configs/adapter/native29.yaml` |

## SMPL converter (issue 148, E6) and native 29-DOF retarget (issue 153, R29)
**SMPL converter.** SONIC's SMPL encoder reads 24 SMPL joints that SONIC computes with its own SMPL-X FK
(`compute_human_joints`, rest joints `gear_sonic/data/human/human_joints_info.pkl`, 4 kB, in the pinned submodule):
root rotated y-up -> z-up, pelvis fixed at the rest pelvis `J[0]`, thumb tips = SMPL-X joints 39 / 54. DreamControl
gives 22 joint positions only, so `human_to_sonic_smpl` fits that skeleton analytically: each joint's global rotation
is the minimal rotation pointing its bone at the observed child (Kabsch over the children for the pelvis and spine3),
leaves keep the parent's rotation. Output: `pose_aa` (y-up root, SONIC's `smpl_y_up: true`), `smpl_joints`, `transl`,
the encoder root orientation and a fit report. No SMPL body model and no 32 GB archive are needed.
Check on SONIC's own paired sample (`validate_on_sonic_sample`, 2002 frames): body joints 0.0005 mm median (max 0.003),
encoder root orientation 0.005 deg median (max 0.03), SMPL vs robot heading 0.3 deg; **thumb tips 49 mm median
(p95 62, max 102)**: wrist and forearm twist are not observable from joint positions, so the hands follow the forearm.

**Native free-waist retarget.** `DualRetargeter` runs DreamControl's `solve_retargeting` (imported unchanged; same
per-task weights from each `<Task>_sim/retarget.py`, same keypoints and pick point) with `g1_27dof.urdf` (A27) and
`g1_29dof.urdf` (A29, identical links; waist roll/pitch revolute). The pipeline reference R27 also carries the
post-processing (hold + blend, grab freeze, arm return, stand refine + arm IK), so the native reference is
`R29 = R27 + w * (A29 - A27)` at the solver frame behind each pipeline frame (`solver_frame_map`, layout chosen by the
leg-joint residual `choose_layout`): all joints and the root for DreamControl clips (R29 equals the native 29-DOF solve
on every frame the refine copied), the waist only for stand references (legs / pelvis / left arm are pipeline
constants), followed by the same arm IK (`motiongen.ik`, radius 0.30 m). R29 has a non-zero waist and therefore never
goes through the strict exporter; it is tracked directly (`SonicTracker.reset(reference=...)` / eval arm R29).

## Conventions (the part other modules must know)
* **Joint order**: 29 MuJoCo/SDK order (`schemas.g1.G1_JOINT_NAMES`). DC order = same minus waist roll/pitch. MuJoCo->IsaacLab mapping is *not* applied here.
* **Single height fix**: the importer adds **+0.035 m** (ankle_roll origin -> foot sole) once; CanonicalMotion is sole-at-z=0. The exporter never shifts heights and SONIC
  loads with `fix_height=no_fix`. Do not add 0.035 m again downstream (`reground` records `provenance.grounded`; a different second method is refused without `force=True`).
* **Quaternions**: wxyz everywhere; xyzw only inside `export_sonic.motion_to_entry` (`root_rot`, and the rotvec in `pose_aa[:,0]`).
* **Target**: recomputed by FK of the task effector at `contact_frame` (`target.world`; `target.pelvis` is in the pelvis frame at frame 0; `frame_pose_world` is that pelvis pose). The pkl tag is stored only as `provenance.tag_value_world` / `target_tag_error_m`. `kick_pos` is the right hand.
* **Phases** (frames `[start,end)`): hold [0,10), blend [10,20), approach [20,c-20) (omitted if c-20<=20), reach [max(20,c-20),c), contact [c,c+1), retract [c+1,T).
* **Rubber hand** = `wrist_yaw_link` frame + `(0.0415, +-0.003, 0)` m (DC URDF); `head_link` and the hand meshes are geoms in the MJCF, not bodies.
* **`qd`** is not part of CanonicalMotion; `resample`/`time_scale` return it beside the motion (`return_qd=True`).

## Validation codes (043 / 044, thresholds in `configs/adapter/adapter.yaml`)
`NAN_INF`, `SHAPE`, `JOINT_LIMIT` (error > 1 mrad outside limits, warning within 0.02 rad), `JOINT_VEL` (error > per-joint limit 20-37 rad/s, warning > 0.8x), `JOINT_ACC` (warning > 800 rad/s^2),
`ROOT_SPEED` (3 m/s, 6 rad/s), `JUMP` (single-frame |dq|*fps > 2x limit), `QUAT_FLIP`, `DURATION` (warning outside 2-30 s), `PENETRATION` (warning > 5 mm, error > 20 mm),
`SKATE` (warning > 50 mm, error > 150 mm per contact segment; contact = sole < 20 mm and < 0.05 m/s), `STAND_DRIFT` (error > 30 mm, only when `provenance.variant == "stand"`), `TARGET_MISMATCH` (importer warning),
`WAIST_NONZERO` (error when |waist roll/pitch| > `strict.waist_tol_rad` = 1e-4 rad; warning on measured-state blend frames).
`validate()` is report-only; `repair()` is opt-in (clamp overshoot <= 0.1 rad, unwrap quaternion sign) and logs every repair.
Every report carries `mapping` (`validation["mapping"]`, see below).

## Strict 27+zeros contract (binding user decision "adapter strict")
DreamControl holds `waist_roll_joint` / `waist_pitch_joint` (MuJoCo idx 13, 14) at 0, and R1 measured 83-322 mm of hand displacement when a used waist is
dropped with the arms kept. So the adapter only accepts and emits 27 + zeros:
* **Check** (`validate`, `validate_arrays`): `WAIST_NONZERO` error for any frame with |waist roll/pitch| > `strict.waist_tol_rad` (1e-4 rad, < 0.1 mm at the hand); joint names must be the 29 MuJoCo-order names (`SHAPE` otherwise).
* **Mapping report** (`strict.mapping_report`, stored as `validation["mapping"]`, in every exporter sidecar entry and returned by `map_29_to_27(..., return_report=True)`):
  `contract`, `configured_policy`, `waist_idx` [13, 14], `waist_tol_rad`, `joint_names_match`, `joint_order_matches`, `names_missing`, `names_unexpected`, `frames`,
  `waist_max_abs_rad` {roll, pitch}, `waist_nonzero_frames`, `waist_exempt_frames`, `first_nonzero_frames`, `waist_zero`, `waist_policy`
  (`zero` | `zero+measured_blend` | `arm_reik` | `violated`), plus `projection` when re-IK ran.
* **Reject** (default `strict.waist_policy: reject`): `map_29_to_27`, `enforce_strict` and `export_motionlib` raise `WaistNonZeroError`
  (`INVALID_REQUEST`, stage `adapter.strict`, `detail.reason = "waist_nonzero"`, `waist_max_abs_rad`, `frames`, `first_frames`, `hint`; the exporter adds `motion`
  and writes nothing). It is a `JointMapError` (an `AHError`), so it serialises with `.to_json()`.
* **Arm re-IK** (`strict.waist_policy: arm_reik`, or `policy="arm_reik"`): waist roll/pitch are zeroed on the offending frames and both 7-DoF arms are re-solved
  (Levenberg-Marquardt on the numpy FK, `strict.reik`) so each hand keeps its pelvis-frame pose (rubber-hand point + `wrist_yaw_link` orientation). Legs, waist yaw
  and the root are untouched. If a hand cannot be kept within `reik.max_residual_m` (20 mm, R1 E-R5) / `max_residual_rad` (0.1 rad),
  `WaistNonZeroError(reason="waist_reik_failed")` is raised. `provenance["waist_projection"]` records the before/after numbers.
* **Measured-state blend**: `blend_from_state` starts at the robot's measured waist; those frames (the `blend` phase at frame 0 of a motion with
  `provenance["blend"]`) only warn (`strict.allow_measured_blend: true`). Everything after must be 27 + zeros.
* **Config**: `waist_fill` must be 0 (a non-zero value fails `load_adapter_config` with a `ConfigError`).

Measured (CPU, `.envs/sonic`, `python -m agentic_humanoids.adapter.strict runs/import_dc runs/adapter/strict/reik.json --limit 30`: 121 imported clips,
30 each of Button_Press / Kick / Open_Drawer / Pick + Sit, constant waist injected, task hand):
| waist roll, pitch (rad) | re-IK passes | naive drop, max over frames (median / max) | re-IK residual at contact (median / p95 / max) | worst-frame residual (median / max) | solve |
|---|---|---|---|---|---|
| 0.045, 0.037 (R1: typical SONIC waist) | 121/121 | 24.1 / 30.1 mm | 0.02 / 0.22 / 6.8 mm | 0.14 / 6.9 mm | 0.33 s median |
| 0.3, -0.2 (approval reproduction) | 0/121 (`waist_reik_failed`) | 89.8 / 152.1 mm | 0.04 / 37.6 / 62.5 mm | 38.3 / 76.2 mm | 1.73 s median |

Example, `Button_Press/0_n` with (0.045, 0.037): naive right-hand drop up to 22.0 mm; after re-IK 0.08 mm at the contact frame and 6.3 mm on the worst frame
(arm hanging almost straight, out of reach with the waist at 0); 1.9 s for 215 frames.

## Example
```python
# trajgen env
from agentic_humanoids.adapter.import_dc import import_dc_pkl
from agentic_humanoids.adapter.resample import resample
from agentic_humanoids.adapter.timescale import time_scale
from agentic_humanoids.schemas import save_npz

m = import_dc_pkl(
    "runs/trajgen/baseline/TrajGen/sample/Button_Press_sim2/0_n.pkl"
)  # 215 x 29, contact_frame 103
m.validation["passed"], m.target["world"], [p.name for p in m.phases]
# (True, [1.685, 0.2764, 0.8957], ['hold', 'blend', 'approach', 'reach', 'contact', 'retract'])
save_npz(resample(time_scale(m, 1.5), 50.0), "runs/x/button0_slow.npz")
# any env
from agentic_humanoids.adapter.export_sonic import export_motionlib

export_motionlib(
    {"button0": m}, "runs/x/clips.pkl"
)  # SONIC motion-lib dict + runs/x/clips.pkl.meta.json
```
Bulk CLI: `JAX_PLATFORMS=cpu .envs/trajgen/bin/python -m agentic_humanoids.adapter.import_dc <folder> <out_dir> --task Button_Press` -> `<out_dir>/*.npz`, `summary.csv`, `summary.json`.

## 133 and the SONIC evaluation reset
In SONIC evaluation the environment teleports the robot to the reference start: under `is_evaluating` the reset sets `motion_start_time_steps = 0`
(`gear_sonic/envs/manager_env/mdp/commands.py:2856-2867`; with `start_from_first_frame` in training, `:2903`) and then writes joint and root state from the reference (`:3040-3083`).
`blend_from_state` replaces that: frame 0 is the measured state, the reference is re-anchored by the SE(2) transform that puts its root xy/yaw at the first active frame (end of `blend`) onto the robot's xy/yaw,
the joints follow a quintic (min-jerk) Hermite to the reference state and velocity at that frame (>= 1 s, lengthened to keep peak joint speed under 2 rad/s, or 1.5x the end velocities if those are larger), and z/tilt are smoothed.

## Tests
```
JAX_PLATFORMS=cpu .envs/trajgen/bin/python -m pytest tests/unit/test_adapter_*.py --doctest-modules src/agentic_humanoids/adapter -q          # needs the DC data under runs/ or submodules/
CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest tests/unit/test_adapter_*.py tests/sim/test_adapter_sonic_roundtrip.py --doctest-modules src/agentic_humanoids/adapter -q   # sonic: SONIC loader + MuJoCo FK
```
Evidence scripts: `scripts/adapter/{run_adapter_report,validate_shipped,fk_equivalence,sonic_loader_check,export_clips,make_phase1_M2B_clip,write_results_md}.py`.

## Known limits
Open_Drawer (195 vs 215) motions are rejected by design. Pick tag is 21-55 mm from the hand origin. Grounding uses a constant, so 9-25 mm of sole penetration remains during walking (reported, not removed).
`time_scale` maps `contact_frame` to the nearest output frame (exact only for integer global factors). SONIC's loader replaces slow joints by the midpoint of neighbouring frames (see results doc, section 7).
The strict rule has no pass-through policy: native free-waist 29-DoF references (issue 153) cannot go through `map_29_to_27` / `export_motionlib` unchanged; they must be
fed to tracking directly or the user must approve a relaxation. `motion_to_entry` is the raw, unchecked conversion.
