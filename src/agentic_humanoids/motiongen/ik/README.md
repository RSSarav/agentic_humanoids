# motiongen/ik — reachability (issue 037) and target-correcting arm IK (issue 130)

## Purpose
* **037** — decide in well under 1 ms whether a standing G1-29 can put its hand tip on a target, and define the benchmark's
  *reachable button set* (user rule: benchmark only reachable cells, roughly 0.9–1.3 m; left hand for y > 0; out-of-workspace
  cells reported separately, never as failures).
* **130** — make a generated reach/press reference hit the **exact** target at its contact frame by re-solving one arm
  (7 joints, optional waist yaw) over the reach window. Pelvis, legs, the other arm, waist roll/pitch and every frame outside the
  window stay bit-identical. This is the "IK" half of the closed-loop re-grounding (139): regenerate/keep a stand reference,
  then correct the arm to the target expressed in the *measured* pelvis frame.

## How it works
* `arm_chain.py` — numpy FK of `pelvis → waist → torso → shoulder … wrist_yaw → tip` from the SONIC MJCF constants
  (`adapter.g1_kinematics`), analytic position and rotation Jacobians, batched damped-least-squares position IK. Tip default =
  `rubber_hand` origin (where DreamControl defines `hit_pos`), 41.6 mm from `wrist_yaw_link`.
* `workspace.py` — per arm, 2·10⁶ random in-limit arm configurations → 2 cm voxel map (count, best joint-limit margin, best
  σ_min), boundary closed by BFS shells of DLS IK; signed-distance grid for trilinear queries. Maps live in `assets/workspace/`
  (built on first use, ~1 min). `is_reachable` → `ReachResult` (`reachable`, margin, `reason`, `arm`); reasons `ok | near_limit | out_of_reach | below_floor`.
* `reachable_set.py` — the benchmark grid: tip x = 0.30 m, y ∈ {−0.4 … 0.4}, z ∈ {0.9 … 1.5}; a cell is reachable when the target
  **and** the press-depth point (+2 cm along +x) are reachable with ≥ 0.05 rad joint margin (stand pelvis 0.778 m, waist fixed).
* `correct.py` — one trajectory-level solve per clip: desired tip path = original path + `w(t)·Δ` (quintic ramp from the start of
  `reach` to the contact frame, short hold, ramp out). Unknowns = joint corrections in the window, warm-started at 0; damped
  Gauss-Newton/LM with box projection; residuals = tip position (heavy in the hold window), hand orientation (soft), correction
  ridge, first/second differences of the correction, velocity bound `1.2·peak + 0.5 rad/s` (capped at 0.9·URDF limit). If the
  contact error stays above 5 mm, the solve is re-seeded once from a multi-start static IK at the contact frame (closest
  configuration to the original arm), which rescued 212 of 4,800 sweep solves. Guards, in order: 037 workspace check (target first
  mapped to the waist-zero frame, because generated clips carry waist yaw up to ~0.2 rad at contact) → `TARGET_UNREACHABLE`;
  correction radius `ik.max_correction_m` (0.30 m, chosen from the SONIC radius experiment) → `TARGET_CORRECTION_TOO_LARGE`;
  5 mm residual tolerance. OpenBLAS is pinned to 1 thread during the solve (`blas_threads.py`).
* `api.py` — `correct_to_target`: target frame conversion (`pelvis | robot_base | world`, optional measured pelvis pose), arm choice
  by the mirror rule, automatic mirroring of right-hand clips (`mirror.py`), solve, independent whole-body FK check
  (`kinematic_target_error`, the G2A metric).

## Public interface
```python
from agentic_humanoids.motiongen.ik.api import correct_to_target, kinematic_target_error, target_to_pelvis
from agentic_humanoids.motiongen.ik.correct import correct_motion, IKResult, world_to_pelvis
from agentic_humanoids.motiongen.ik.workspace import is_reachable, select_arm, reachable_box, get_workspace
from agentic_humanoids.motiongen.ik.reachable_set import button_reachability, compute_reachable_set, load_reachable_set
from agentic_humanoids.motiongen.ik.mirror import mirror_motion, mirror_q, mirror_point
from agentic_humanoids.motiongen.ik.config import load_ik_config        # configs/motiongen/ik.yaml
```
Signatures (keyword-only after `*`):
* `correct_to_target(motion, target_xyz, frame="pelvis", *, arm="auto", pelvis_pose_world=None, cfg=None, max_correction_m=None, check_workspace=True) -> IKResult`
* `correct_motion(motion, target_pelvis, *, cfg=None, arm=None, tip=None, use_waist_yaw=None, check_workspace=True, workspace=None, rot_target=None, w_rot_target=None) -> IKResult`
* `is_reachable(target_xyz, frame="robot_base", arm="auto", margin=0.0, *, pelvis_height_m=None, joint_margin_rad=None, waist_yaw="fixed", workspace=None, cfg=None) -> ReachResult`
* `button_reachability(target_xyz, frame="robot_base", arm="auto", *, press_depth_m=None, margin=None, pelvis_height_m=None, cfg=None) -> ReachResult`
* `compute_reachable_set(cfg=None, standoff_m=None, *, pelvis_height_m=None) -> ReachableSet`; `load_reachable_set(path)`, `load_reachable_set_from_dict(d)`
* Helpers: `api.with_max_correction(cfg, m)`, `correct.envelope(...)`, `correct.waist_equivalent_target(...)`,
  `workspace.{build_workspace, load_workspace, asset_path, proposal_grid, WorkspaceMap}`, `arm_chain.{ArmChain,
  tip_offset_for, joint_limits}`, `blas_threads.limit_blas_threads(n)`, `mirror.other_side`.
Errors are returned in `IKResult.error` (never raised): `GENERATION_FAILED` + `detail.reason="TARGET_CORRECTION_TOO_LARGE"`
(motion unchanged; regenerate), `TARGET_UNREACHABLE` + `out_of_workspace` / `ik_residual_above_tol`, `INVALID_REQUEST`.

## Example I/O
```python
>>> from agentic_humanoids.motiongen.ik.reachable_set import compute_reachable_set, button_reachability
>>> rs = compute_reachable_set(); len(rs.reachable), len(rs.out_of_workspace)
(19, 16)
>>> button_reachability([0.30, 0.2, 1.1]).arm, button_reachability([0.30, 0.0, 1.4]).reason
('left', 'out_of_reach')
>>> res = correct_to_target(stand_clip, [0.30, -0.2, 1.20], "robot_base")      # stand_clip: CanonicalMotion, right hand
>>> res.ok, res.report["arm"], round(res.report["kinematic_err_m"] * 1000, 2)   # e.g. (True, 'right', 0.0)
```
Runnable versions of these are the doctests of each module.

## Environment
Pure numpy + scipy (+ the shared `agentic_humanoids` package). Runs in `.envs/trajgen` (py3.10) and `.envs/sonic` (py3.11); no GPU.
Scripts that generate references (`gen_reachable_grid.py`) need the trajgen env and one GPU; the SONIC radius experiment
(`exp_radius_sonic.py make` → patched SONIC eval wrapper → `exp_radius_sonic.py report`) needs the sonic env and one GPU for the
eval step (via `scripts/remote/clifford/run_job.sh`).

## Scripts (`scripts/motiongen_ik/`)
| script | what |
|---|---|
| `build_workspace.py` | (re)build the voxel maps into `assets/workspace/` |
| `workspace_report.py` | 037 report (map statistics, proposal grid tables) → `runs/motiongen_ik/workspace/` |
| `reachable_set_report.py` | reachable-set artifact `runs/ik/reachable_set.json` + `.png` (+ G2A per-cell errors) |
| `gen_reachable_grid.py` | GPU: stand references from the 032.3 pipeline for every reachable cell → `runs/ik/gen/` |
| `eval_reachable_grid.py` | G2A: IK on every reachable cell (best of K), per correction radius → `runs/ik/g2a_<source>/` |
| `exp_ik_correct.py` | displacement sweep on shipped clips (kinematic quality) → `runs/motiongen_ik/exp/` |
| `exp_radius_sonic.py` | SONIC tracking of corrected references per correction size (decides the radius), and of the G2A references per cell (mpjpe_l, pelvis-relative + world hand error, root drift, success) → `runs/ik/radius_sonic*/report.{md,json}` |
| `render_ik_demo.py` | MuJoCo EGL demo clips (`grid` stage = four reachable cells) |

## Configs
`configs/motiongen/ik.yaml` (`IKConfig`): `workspace.*` (tip, voxel, samples, joint margin, refine, grid, pelvis heights,
`asset_dir`), `ik.*` (`max_correction_m`, `residual_tol_m`, `use_waist_yaw`, window frames, residual weights, velocity
bound, `max_iters`, `restart_seeds`, `blas_threads`), `benchmark.*` (standoff, heights, lateral, press depth, margin, arms).

## Extending this module
- **New effector tip** (e.g. a palm point for picks): add it to `arm_chain.tip_offset_for`, build its maps
  (`scripts/motiongen_ik/build_workspace.py`; `asset_path` keys maps by arm, tip and waist mode) and pass `tip=` to
  `correct_motion` / `is_reachable`.
- **New guard or residual term:** a field in `IKCfg` (`config.py`) + `configs/motiongen/ik.yaml`, used in `correct.py`;
  errors stay in `IKResult.error` (never raise). Keep the contract that pelvis, legs, the other arm and frames outside
  the window are bit-identical; `tests/unit/test_motiongen_ik.py` checks it.
- **New benchmark grid:** edit `benchmark.*` in `ik.yaml`; regenerate `runs/ik/reachable_set.json` with
  `scripts/motiongen_ik/reachable_set_report.py`.

## How to test
```bash
.envs/trajgen/bin/python -m pytest -q tests/unit/test_motiongen_ik.py tests/unit/test_motiongen_ik_api.py
.envs/trajgen/bin/python -m pytest -q --doctest-modules src/agentic_humanoids/motiongen/ik
# same two commands with .envs/sonic/bin/python
```
