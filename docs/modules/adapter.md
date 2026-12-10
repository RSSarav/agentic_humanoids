# adapter: DreamControl 27-DoF -> CanonicalMotion -> SONIC reference

> Interface as of this snapshot. This module is still being extended; the docstrings carry runnable examples.

`src/agentic_humanoids/adapter/`. **Env:** pure numpy/scipy, so it runs in any env, except `import_dc.py`, which
unpickles JAX/torch objects and therefore runs in **trajgen** (`JAX_PLATFORMS=cpu`). `native29.DualRetargeter`
also runs in trajgen. The exporter needs `joblib`.

## Purpose

The adapter turns DreamControl (DC) `*_n.pkl` trajectories (27 DoF, ankle-origin heights) into the project's
`CanonicalMotion` (29 DoF, sole at z = 0, wxyz, phases, FK-recomputed target). It validates motions, re-times and
blends them, and writes SONIC motion-library PKLs.

## How it works

```
DC pkl --import_dc: length check, 27->29 by name, root wxyz, +0.035 m, phases, FK target, validation--> CanonicalMotion .npz
CanonicalMotion --resample --time_scale --blend_from_state --validate/repair--> CanonicalMotion
CanonicalMotion(s) --enforce_strict (waist roll/pitch == 0, or arm re-IK) --export_motionlib--> SONIC motion-lib .pkl (+ .meta.json)
```

* **Joint order:** 29 joints in MuJoCo/SDK order. DC order is the same minus waist roll and pitch (MuJoCo
  indices 13 and 14), which are filled with 0.
* **Single height fix:** the importer adds **+0.035 m** (ankle-roll origin -> foot sole) exactly once. The exporter
  never shifts heights again, and SONIC loads the result with `fix_height=no_fix`.
* **Target:** recomputed by FK of the task effector at `contact_frame`. The pkl tag is kept only as provenance.
* **Phases** (frames `[start, end)`): hold [0,10), blend [10,20), approach, reach [c-20, c), contact [c, c+1),
  retract [c+1, T).
* **Strict 27 + zeros contract** (a binding project decision): any frame with |waist roll/pitch| > 1e-4 rad is a
  `WAIST_NONZERO` error. The default policy `reject` raises `WaistNonZeroError` (INVALID_REQUEST). The policy
  `arm_reik` zeroes the waist and re-solves both arms so each hand keeps its pelvis-frame pose, and fails if the
  residual exceeds 20 mm. Frames of a measured-state blend only warn.
* **Blend from measured state:** frame 0 is the robot's measured state. The reference is re-anchored by the SE(2)
  transform of its first active frame, and the joints follow a quintic (min-jerk) Hermite curve that lasts at
  least 1 s, longer if needed to keep peak joint speed under 2 rad/s.

## Public interface

```python
import_dc_pkl(path, task: str | None = None, cfg: AdapterConfig | None = None, run_validation: bool = True) -> CanonicalMotion  # trajgen
import_dc_dict(d, task, kind="sim", source_path=None, cfg=None, run_validation=True)
import_dc_folder(folder, out_dir, task=None, cfg=None, limit=None, pattern="*_n.pkl") -> list[dict]          # MotionImportError: GENERATION_FAILED, detail.reason in
                                                             #   {length_mismatch, missing_key, bad_shape, unknown_task, unreadable}
resample(motion, fps_out: float = 50.0, method: str = "linear", return_qd: bool = False, clamp: bool = True)
time_scale(motion, factor: float | dict[str, float], method: str = "cubic", return_qd: bool = False, cfg=None)
blend_from_state(motion, q_now, root_pose_now, qd_now=None, duration_s=None, method="minjerk", return_qd=False, cfg=None)
validate(motion, cfg=None, limits="mjcf", contact=False, attach=False) -> ValidationReport
repair(motion, cfg=None, limits="mjcf") -> (CanonicalMotion, list[dict])   # opt-in repair
validate_arrays(q, root_pos, root_quat, fps, cfg=None, limits="mjcf", ...) -> ValidationReport
contact_labels(motion, cfg=None) ; contact_stats(motion, cfg=None) ; check_contact(motion, cfg=None)   # 044
convert_root(global_pose_wxyz_xyz) ; reground(motion, method=None, offset_m=None, frames=None, force=False, cfg=None)
map_27_to_29(q27, names27=DC_JOINT_NAMES, waist_fill=0.0)
map_29_to_27(q29, names29=G1_JOINT_NAMES, policy=None, cfg=None, return_report=False)   # strict
enforce_strict(motion, cfg=None, policy=None) -> (CanonicalMotion, report) ; mapping_report(q, ...) ; reik_arms(q29, frames=None, cfg=None)
export_motionlib(motions: dict[str, CanonicalMotion], path, extra_height_m: float = 0.0, compress: bool = True,
                 cfg=None, policy: str | None = None) -> Path
fk_positions(q, root_pos, root_quat_wxyz, links=...) ; effector_pos(..., name="right_rubber_hand") ; fk_bodies(...) ; foot_sole_points(...) ; foot_sole_height(...)  # numpy FK of the 30 MJCF bodies (incl. *_rubber_hand)
human_to_sonic_smpl(p_world, fps, skeleton=None, cfg=None)                      # SONIC SMPL-encoder inputs from 22 human joints (E6)
load_adapter_config(overrides=None) -> AdapterConfig
DualRetargeter(cfg=None)                                     # DreamControl retarget with the 27- and the free-waist 29-DoF G1 (trajgen)
```

Example (the importer runs in trajgen, everything else in any env):

```python
from agentic_humanoids.adapter.import_dc import import_dc_pkl
from agentic_humanoids.adapter.resample import resample
from agentic_humanoids.adapter.timescale import time_scale
from agentic_humanoids.adapter.export_sonic import export_motionlib
from agentic_humanoids.schemas import save_npz
m = import_dc_pkl("submodules/DreamControl/TrajGen/sample/Button_Press_sim2/0_n.pkl")
m.validation["passed"], [p.name for p in m.phases]
# (True, ['hold', 'blend', 'approach', 'reach', 'contact', 'retract'])
save_npz(resample(time_scale(m, 1.5), 50.0), "runs/x/button0_slow.npz")
export_motionlib({"button0": m}, "runs/x/clips.pkl")       # SONIC motion-lib dict + runs/x/clips.pkl.meta.json
```

Bulk CLI: `JAX_PLATFORMS=cpu .envs/trajgen/bin/python -m agentic_humanoids.adapter.import_dc <folder> <out_dir>
[--task Button_Press] [--limit N]` writes `<out_dir>/*.npz`, `summary.csv` and `summary.json`.

Validation codes (thresholds in `configs/adapter/adapter.yaml`): `NAN_INF, SHAPE, JOINT_LIMIT, JOINT_VEL,
JOINT_ACC, ROOT_SPEED, JUMP, QUAT_FLIP, DURATION, PENETRATION, SKATE, STAND_DRIFT, TARGET_MISMATCH,
WAIST_NONZERO`. `validate()` only reports. `repair()` is opt-in: it clamps overshoot up to 0.1 rad, unwraps the
quaternion sign, and logs every repair.

Errors (all `AHError` subclasses): `MotionImportError` (GENERATION_FAILED, `detail.reason`), `JointMapError` /
`WaistNonZeroError` (INVALID_REQUEST), `ExportError` (INVALID_REQUEST), `SlowDownError` (INVALID_REQUEST),
`GroundingError` (INVALID_REQUEST, conflicting second grounding).

Re-IK measurement CLI: `.envs/sonic/bin/python -m agentic_humanoids.adapter.strict <npz_dir> <out.json> [--limit N]`.
Evidence scripts live in `scripts/adapter/` (see `scripts/adapter/README.md`).

## Configs read

`configs/adapter/adapter.yaml` (thresholds, strict policy, re-IK limits), `configs/adapter/smpl_converter.yaml`,
`configs/adapter/native29.yaml`.

## Tests

```bash
JAX_PLATFORMS=cpu .envs/trajgen/bin/python -m pytest tests/unit/test_adapter_*.py --doctest-modules src/agentic_humanoids/adapter -q
CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest tests/unit/test_adapter_*.py tests/sim/test_adapter_sonic_roundtrip.py \
  --doctest-modules src/agentic_humanoids/adapter -q      # SONIC loader + MuJoCo FK
```

Some tests read DC data from `submodules/` or from imported clips under `runs/`
([getting_started](../getting_started.md#3-local-data-some-modules-read-built-from-the-submodules)).

## Limitations

* Open_Drawer clips whose lengths differ (195 vs 215 frames) are rejected by design: in a measured import,
  201 of 201 such files were rejected.
* Grounding uses a constant offset, so 9-25 mm of sole penetration remains in the middle of walking clips. It is
  reported, not removed.
* `time_scale` maps `contact_frame` to the nearest output frame. This is exact only for integer global factors.
* Native free-waist 29-DoF references (non-zero waist) cannot pass the strict exporter. They are fed to the
  tracker directly.
* The SMPL converter cannot observe wrist and forearm twist from joint positions. Thumb tips are 49 mm off
  (median, measured on SONIC's own paired sample); body joints are within 0.003 mm.
