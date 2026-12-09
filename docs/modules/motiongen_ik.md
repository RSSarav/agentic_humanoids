# motiongen/ik: reachability maps and target-correcting arm IK

> Interface as of this snapshot (part of motiongen, still being extended).

`src/agentic_humanoids/motiongen/ik/`. **Env:** any (numpy, CPU). It runs in both trajgen and sonic.

## Purpose

* **Reachability:** which targets a standing G1-29 can reach. It uses voxel maps per arm, a fast `is_reachable`,
  and the benchmark's reachable button set.
* **Arm IK post-pass:** re-solves one 7-DoF arm of a generated reference so the hand tip hits the exact target at
  `contact_frame`. The pelvis, the legs and the other arm are left untouched.

## How it works

* `arm_chain.py`: numpy FK and analytic Jacobians of one arm in the pelvis frame, plus batched damped
  least-squares (DLS) position IK.
* `workspace.py`: voxel maps `assets/workspace/g1_29_<arm>_<tip>_waist-<mode>.npz`, built automatically on first
  use (or by `scripts/motiongen_ik/build_workspace.py`, about 1 min per map on CPU). A cell counts as reachable
  when every arm joint stays at least 0.05 rad from its limits.
* `correct.py`: a trajectory-level correction over a window around the contact frame. It is temporally smooth,
  limit-aware, and restarts from static IK (`ik.restart_seeds`) when the solve ends more than 5 mm off.
* Mirror rule everywhere: the right hand for y <= 0, the left hand for y > 0. Left-hand references are mirrored
  right-hand clips.

## Public interface

```python
from agentic_humanoids.motiongen.ik.api import correct_to_target
correct_to_target(motion: CanonicalMotion, target_xyz, frame: str = "pelvis", *, arm: str = "auto",
                  pelvis_pose_world: Pose | None = None, cfg: IKConfig | None = None,
                  max_correction_m: float | None = None, check_workspace: bool = True) -> IKResult
# frame: "pelvis" | "robot_base" | "world" (with pelvis_pose_world = the MEASURED pelvis, for re-grounding)
# res.ok, res.motion (corrected; provenance["ik_correction"]), res.report {status, delta_m, residual_m,
#   kinematic_err_m, arm, mirrored, limits_ok, solve_s, workspace{...}}, res.error (ErrorInfo)

from agentic_humanoids.motiongen.ik.workspace import is_reachable
is_reachable(target_xyz, frame="robot_base", arm="auto", margin=0.0, *, pelvis_height_m=None,
             joint_margin_rad=None, waist_yaw="fixed", workspace=None, cfg=None) -> ReachResult   # (reachable, margin_m, reason, arm)
from agentic_humanoids.motiongen.ik.reachable_set import button_reachability, compute_reachable_set
button_reachability(target_xyz, frame="robot_base", arm="auto", *, press_depth_m=None, margin=None,
                    pelvis_height_m=None, cfg=None) -> ReachResult     # target AND target + 2 cm press depth
compute_reachable_set() -> ReachableSet                                  # .cells, .reachable, .out_of_workspace, .save(path)
from agentic_humanoids.motiongen.ik.mirror import mirror_motion, mirror_q, mirror_point
```

Errors are returned, never raised, and are checked in this order:
1. `TARGET_UNREACHABLE` with `detail.reason = out_of_workspace`. The motion is unchanged; do not regenerate.
2. `GENERATION_FAILED` with `detail.reason = TARGET_CORRECTION_TOO_LARGE` (more than `ik.max_correction_m` =
   0.30 m). Regenerate.
3. `TARGET_UNREACHABLE` with `detail.reason = ik_residual_above_tol`. A best-effort motion is returned.
4. `INVALID_REQUEST`.

Example: on a stand clip (pelvis 0.778 m), `correct_to_target(m, [0.30, 0.15, 1.00], "robot_base")` returns
ok with arm `left`, `mirrored=True` and `kinematic_err_m` about 1e-6. The solve takes 0.07-0.15 s (median) on one
CPU thread. `button_reachability([0.30, 0.2, 1.1])` is reachable (`ok`, left arm), and
`button_reachability([0.30, 0.0, 1.4]).reason` is `out_of_reach`.

## Configs read

`configs/motiongen/ik.yaml`: `max_correction_m` 0.30, `asset_dir`, restart seeds, `blas_threads` (OpenBLAS is
pinned to 1 thread during solves), window and limit margins.

## Scripts

`scripts/motiongen_ik/`: `build_workspace.py`, `workspace_report.py`, `reachable_set_report.py`,
`gen_reachable_grid.py` (GPU), `eval_reachable_grid.py`, `exp_ik_correct.py`, `exp_radius_sonic.py` (GPU),
`render_ik_demo.py`.

## Tests

```bash
for e in trajgen sonic; do .envs/$e/bin/python -m pytest -q tests/unit/test_motiongen_ik.py tests/unit/test_motiongen_ik_api.py \
  --doctest-modules src/agentic_humanoids/motiongen/ik; done
```

## Limitations

* The benchmark reachable set (tip x = 0.30 m in robot_base, y in {-0.4..0.4}, z in {0.9..1.5}) has 19 of 35
  cells reachable, z 0.9-1.3 (measured). Out-of-workspace cells are reported separately and never counted as
  failures.
* The maps assume the waist is fixed and the standing pelvis is at 0.778 m.
* Corrections of 15 cm or more double SONIC's hand tracking error (median 42 vs 18.5 mm, measured), and inward
  corrections (toward the midline) track worse.
* Keep BLAS threads low. With default threads on a loaded many-core host the unit tests took over 600 s instead
  of 4 s.

## Extending

New tips, guards and grids: see the "Extending this module" section of `src/agentic_humanoids/motiongen/ik/README.md`.
