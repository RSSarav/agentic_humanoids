# Measured results so far

Everything here was **measured in simulation**. The setup: Isaac Sim 5.1 / Isaac Lab 2.3.2, the pretrained SONIC
checkpoint (`last.pt`, unmodified), one RTX 3090 per job, domain randomization **off**, and the simulator's
pelvis pose (no perception) unless stated otherwise. Rates come with Wilson 95 % intervals. Most success rates use
n = 10-18 per arm, below the protocol's n >= 50 for task claims: they show that the pipeline works, and they are
**not benchmark claims**. The pre-registered benchmark (E1-E4 and the pelvis-source ablation, n = 50-70 per arm) is
in [Pre-registered benchmark](#pre-registered-benchmark-api-2-button-press) at the end of this page.

Re-run commands are run from the repository root. `<gpu>` is an idle GPU index, and
`services/motiongen_server/run_gpu.sh` is the job runner ([getting_started](getting_started.md#4-running-on-a-gpu)).
Most simulator experiments need the local banks from
[getting_started step 3](getting_started.md#3-local-data-some-modules-read-built-from-the-submodules).

## Button press, open loop vs closed loop (API-2)

The source clip is the DreamControl stand-in-place bank, followed by arm IK and the press stroke. "Hand err" is
the median world hand-to-target distance at contact.

| scenario | condition | pressed | Wilson 95 % | hand err | drift |
|---|---|---|---|---|---|
| walk-up, 6 targets x 3 seeds | first open-loop sim (n = 6) | 1/6 | [0.03, 0.56] | 55-694 mm (range) | - |
| | C1: open loop | **0/18** | [0.00, 0.18] | 533.0 mm | 537.7 mm |
| | C3: re-ground + IK | **15/18** | [0.61, 0.94] | 43.2 mm | 19.8 mm |
| | C3+S2: C3 + arm servo | **16/18** | [0.67, 0.97] | 19.5 mm | 25.3 mm |
| stand-in-place, 5 targets (z 0.90-1.25 m) x 3 seeds | C1b: open loop | **3/15** | [0.07, 0.45] | 79.5 mm | 15.8 mm |
| | C3 | **5/15** | [0.15, 0.58] | 76.3 mm | 17.8 mm |
| | C3+S2 | **15/15** | [0.80, 1.00] | 24.3 mm | 15.8 mm |

* Walking, open loop fails on drift alone: SONIC walks 0.4-0.7 of the commanded distance. Re-grounding brings
  drift down to 20-25 mm.
* Standing, the pelvis drifts only 13-28 mm, so re-grounding alone barely helps. The misses come from SONIC's arm
  tracking error, 50-120 mm for buttons at 1.0 m and above. The arm servo (S2) removes most of it. That is why
  C3+S2 is the API default.
* Drift warp without re-grounding (C2, seed 0, 3 targets each): stand 2/3 for both warps, walk-up 0/3. A warp
  cannot absorb 0.47-0.61 m of walk-up drift.
* The 2 falls (walk-up) happened during the approach walk, not during the reach or a hold.

```bash
services/motiongen_server/run_gpu.sh <gpu> logs/orch_walkup.log scripts/orchestrator/run_m2e_m3d.sh v4 walkup            # ~2 h
services/motiongen_server/run_gpu.sh <gpu> logs/orch_stand.log  scripts/orchestrator/run_m2e_m3d.sh v4 stand hold warp   # ~1.2 h
.envs/sonic/bin/python scripts/orchestrator/summarize_runs.py runs/integration/closed_loop_button/{walkup,stand}_v4/summary.json
```

## Natural-language button press (API-3)

This is "Press the elevator button" with the **replayed** agent (pre-built outputs), the `gt` perception tier,
retries off, 10 seeded button positions at z 1.00-1.30 m, and the robot starting 1.5-1.8 m from the wall.

| version | condition | SUCCEEDED | Wilson 95 % |
|---|---|---|---|
| current (approach fixes + reach escalation to a 0.30 m IK radius, then API-1) | C3+S2 (default) | **9/10** | [0.60, 0.98] |
| earlier pass | C3+S2 | 6/10 | |
| earlier pass | C3 | 1/10 | |

The agent chose `press_button(button_1)` on every seed. The remaining failure is a button 0.3 m to the left: after
the first walk it is about 0.4 m to the side, and the walk clips only walk forward.

```bash
services/motiongen_server/run_gpu.sh <gpu> logs/orch_nl.log .envs/sonic/bin/python scripts/orchestrator/run_nl_button.py \
  --benchmark --out runs/orchestrator/m3d/nl_button          # add --condition C3 for the pre-registered C3
```

Agent replay (CPU, no simulator): all 101 golden cases match their expected pipeline outcome (0 mismatches). This
covers direct, spatial, ambiguous, multi-step, infeasible and fault-injection cases. Re-run:
`.envs/sonic/bin/python scripts/agent/run_demo.py`.

## Generation (API-1)

The benchmark covers 3 seeds, K = 8 and ddim100, under host CPU load:

* **81/81** reachable requests SUCCEEDED (stand 63/63, walk-up 18/18). Post-IK FK contact error was at most
  1.01 mm (stand at most 0.04 mm). Out-of-workspace cells were answered `TARGET_UNREACHABLE` in about 0.05 s.
* Before IK, the selected candidate missed by 8.1 cm median (stand) and 5.0 cm (walk-up). Best-of-8 vs a single
  candidate: 6.6 vs 10.0 cm (stand) and 3.5 vs 12.6 cm (walk-up).
* Latency per live K = 8 request: stand **133.1 s** median (p90 139.8: sample 61.0, retarget 10.1, refine 58.7),
  walk-up **76.1 s**. The first retarget in a process compiles JAX for about 147 s. A cache hit takes 0.09 s, and
  `bank_only` 0.13 s.
* HTTP service: cold start 17.1 s. Refusals at POST take about 0.1 s. Stand K = 4 ddim50: the first job took
  294.5 s (JAX compile) and the second 150.6 s. All 4 candidates were valid, with 0.0013 mm hand error after IK.
  Default mode is not byte-identical between identical requests; `--deterministic` is.
* Pick skills (K = 8, kinematic only, attachment grasp, not executed in SONIC): side grasp standing 8/8, walk-up
  6/6, top grasp 10/10 with the palm-down IK fallback (0/10 from diffusion alone), ground pick 6/10 (fails for
  x >= 0.9 m).

```bash
services/motiongen_server/run_gpu.sh <gpu> logs/motiongen_bench.log .envs/trajgen/bin/python scripts/motiongen/bench_generation.py \
  --out runs/bench/generation/v1 --seeds 0 1 2
.envs/sonic/bin/python scripts/motiongen/bench_generation.py --out runs/bench/generation/v1 --rebuild --summarize-only
.envs/sonic/bin/python services/motiongen_server/smoke.py --url http://127.0.0.1:8765 --target 0.30 -0.15 1.0 --k 4 --respacing ddim50
services/motiongen_server/run_gpu.sh <gpu> logs/pick_experiments.log .envs/trajgen/bin/python scripts/motiongen/pick_experiments.py \
  --out runs/motiongen/pick/v1 --stages calib,bench,bank,bank_eval
```

## Per-cell API-1 table (ticket P2)

One record per API-1 request: request -> refusal or valid reference -> SONIC tracking in Isaac -> contact. Measured on
clifford (one RTX GPU, Isaac Sim 5.1, SONIC `last.pt`, DR off, nominal spawn), branch `wave5/p2-per-cell`. The full table
(every cell) is written to `runs/eval/p2_per_cell/per_cell.md`; this section gives the totals.

**Press grid.** The 132 requests of the API-1 generation benchmark above (44 cells x 3 seeds, K = 8). Each valid
reference was tracked **open loop, exactly as API-1 returned it** (no re-grounding, no IK correction, no servo): reset at
the nominal spawn, 1 s settle, button face placed 0.1545 m (= `reach.palm_to_patch_m` - `press.penetration_m`) ahead of
the requested palm point in the measured robot_base frame. Contact = the button detector's contact rule (PhysX contact
sensor on the cap, `contact_data: sensor` in all 81 runs). This measures the API-1 reference alone; API-2's closed loop is
measured in the benchmark below (E1).

| group | requests | refused (`TARGET_UNREACHABLE`) | references | tracked | fell | contact |
|---|---|---|---|---|---|---|
| main (stand, x 0.30) | 105 | 48 | 57 (live 36, cache 21) | 57 | 0 | **19/57** |
| depth (stand, x 0.25 / 0.35 / 0.40, z 1.1) | 9 | 3 | 6 | 6 | 0 | **0/6** |
| walk-up (x 1.6) | 18 | 0 | 18 | 18 | 0 | **0/18** |
| total | 132 | 51 | 81 | 81 | 0 | **19/81** |

* Contact by height (main group, all y and seeds): z 0.9 **7/9**, z 1.0 **9/15**, z 1.1 **3/15**, z 1.2 **0/9**, z 1.3 **0/9**.
  z 1.4 and 1.5 are refused at every y.
* Pressing hand contact patch to the button face centre, minimum over the reference: stand median 47.2 mm (22.7 mm in
  the runs with contact, 54.5 mm in the runs without); walk-up median 522.6 mm (SONIC does not track root position, so the
  open-loop walk ends short of the button). 19 of the 44 stand runs without contact moved the cap, but less than the
  5 mm threshold for 3 steps. The contact links were finger links (`*_hand_middle_1_link` 17, `*_hand_index_1_link` 2).

**Pick grids, tracked** (API-2 pick, `scripts/orchestrator/pick_run.py --no-video`; API-1 serves the reference from the
pick bank, `bank_only`; grasp = **attachment abstraction**, fixed Dex3 fingers).

| task | requests | refused by API-1 | tracked | fell | attached | lifted >= 5 cm | picked (detector) |
|---|---|---|---|---|---|---|---|
| t061 side table pick (3 layouts x 3 spawn seeds) | 9 | 5 (`TARGET_UNREACHABLE` out_of_reach, after the approach walks ended out of reach) | 4 | 0 | 4 | 4 | **4/9** |
| t062 ground pick, ball on a 0.36 m stand (3 positions x 2 seeds) | 6 | 0 | 6 | 0 | 1 | 1 | **1/6** |
| t062 floor-level cells | 3 | 3 (`TARGET_UNREACHABLE` out_of_reach) | 0 | - | - | - | - |

Picked runs lifted the object 0.26-0.29 m. The five t062 runs without attach failed at the grasp window (4) or with
drift (1) (`failure_mode` of the pick detector).

**Pick generation grid** (live API-1, K = 8, kinematic only, not tracked; `runs/motiongen/pick/v1`): 52 requests,
30 references (side stand 8, side walk-up 6, top with the palm-down IK fallback 10, ground 6), 8 refused
(`TARGET_UNREACHABLE`), 14 `NO_FEASIBLE_CANDIDATE` (top without the fallback 10: `grasp:not_top`; ground 4:
`heading_too_large`, `ik:out_of_workspace`, `ik:carry_residual`, `pelvis_not_crouched`, `contact_error_exceeds_max`).

**Sit / reach gaps.** One API-1 request per skill on this branch (`--stage gaps`), each refused before generation:

| skill | API-1 answer | s |
|---|---|---|
| sit | `INVALID_REQUEST` no_pipeline (status unsupported) | 0.89 |
| reach | `INVALID_REQUEST` no_pipeline (press pipeline with a hold: needs its own refine profile, no `press_hold` refine yet) | 0.66 |
| kick_ball | `INVALID_REQUEST` no_pipeline (status unsupported) | 0.71 |
| squat | resolved to `play_motion`, `INVALID_REQUEST` no_pipeline (not generated) | 0.73 |
| punch | `UNKNOWN_SKILL` | 0.05 |

**Timing split** (API-1 seconds per request, every grid above; `runs/eval/p2_per_cell/timing.json`):

| served as | n | median | p90 | max |
|---|---|---|---|---|
| live generation | 104 | 95.3 | 137.7 | 234.4 |
| cache hit (mirrored y > 0 press cells) | 21 | 0.089 | 0.302 | 0.479 |
| bank hit (tracked picks) | 10 | 5.2 | 6.7 | 7.0 |
| refusal | 69 | 0.051 | 0.713 | 1.551 |

Live per skill (median): `press_button_stand` 133.1 s (n 42), `press_button` 76.1 s (18), `pick_side_table` 81.8 s (14),
`pick_top_table` 79.4 s (20), `pick_ground` 115.7 s (10). Live includes the `NO_FEASIBLE_CANDIDATE` requests (they ran
the full generation). Bank: `pick_side_table` median 2.9 s (n 4), `pick_ground` 5.8 s (6).

**Benchmark asset fingerprints: recovered.** The frozen cell files pin the 037 workspace maps by
`assets_sha256_16` {right: `972b40f63a3a127b`, left: `ca5d87ba2ec6c3b9`}. The copies on clifford
(`assets/workspace/g1_29_{right,left}_rubber_hand_waist-fixed.npz`, 1332891 / 1332808 bytes) match both fingerprints,
and `scripts/eval/build_protocol_cells.py --check` reports `v1: up to date` and `v2: up to date` (exit 0). The Bluesclues
checkout, where the audit's check failed, holds a different build of the same two files (sha256 prefixes `f8046b297224fdb4`
right, `038f1d9d014c0e01` left). Copying clifford's two files to a host restores the pinned inputs; no protocol amendment
is needed. Bluesclues' files were not changed.

```bash
scripts/remote/clifford/run_job.sh <gpu> logs/p2_pick_grids.log bash -c 'for t in t061 t062; do .envs/sonic/bin/python \
  scripts/orchestrator/pick_run.py --task $t --out runs/eval/p2_per_cell/pick/$t --no-video --run-timeout-s 900 --resume; done'
scripts/remote/clifford/run_job.sh <gpu> logs/p2_track_press.log env PYTHONPATH=src .envs/sonic/bin/python \
  scripts/eval/per_cell_table.py --stage track-press --out runs/eval/p2_per_cell
.envs/sonic/bin/python scripts/eval/per_cell_table.py --stage gaps --out runs/eval/p2_per_cell
.envs/sonic/bin/python scripts/eval/per_cell_table.py --stage table --out runs/eval/p2_per_cell
.envs/sonic/bin/python scripts/eval/build_protocol_cells.py --check
```

## Hint calibration: where the DreamControl target hint puts the robot hand (ticket 031.2)

A grid sweep generated candidates at known hints and recorded the retargeted robot contact point before arm IK
(`contact_pre_ik`, robot_base, sole at z = 0); a map `robot_hand = f(hint)` was fitted per skill and cross-validated by
leaving one hint out (LOHO). Numbers below are the fit statistics stored with the maps in
`configs/motiongen/hint_calibration.yaml` (run `runs/calib_hint/v1`, K = 8, seeds 0 and 1).

| skill | model | samples / hints | train RMS | LOHO mean [p90] | LOHO per-hint mean | baseline calibration error | hypothesis RMS <= 3 cm |
|---|---|---|---|---|---|---|---|
| press_button_stand | affine | 714 / 62 | 11.4 cm | 10.7 [16.6] cm | 7.0 cm | 15.2 cm | **fails** |
| press_button (walk-up) | affine | 429 / 27 | 6.8 cm | 6.0 [10.3] cm | 1.2 cm | 10.4 cm | **fails** |
| pick_side_table (stand) | affine | 615 / 53 | 7.2 cm | 5.7 [11.0] cm | 4.8 cm | 8.6 cm | **fails** |
| pick_top_table | per-axis | 606 / 53 | 9.0 cm | 7.2 [14.7] cm | 6.1 cm | 7.9 cm | **fails** |
| pick_ground | height-affine | 189 / 27 | 7.5 cm | 6.9 [10.6] cm | 3.0 cm | 7.5 cm | **fails** |

* **The 3 cm hypothesis fails for every skill.** No fitted map explains the contact point to within 3 cm RMS; the residual
  is dominated by sample-to-sample spread at a fixed hint (per-hint means are 1.2-7.0 cm, single samples 5.7-10.7 cm).
* The fitted maps still beat the baseline calibration on every skill (for example 10.7 vs 15.2 cm for the standing press).
* This is why the pipeline relies on best-of-K selection and the target-correcting arm IK (ticket 130): after IK the
  contact error is at most about 1 mm for reachable targets (see Generation above), regardless of the hint error.
* **Not recoverable from tracked files:** per-seed variance, the generation rejection rate and the held-out A/B through
  API-1 were in the run directory, which is not in the repository. Re-run with
  `scripts/motiongen/calib_study.py --stages sweep fit validate report` (GPU for sweep and validate) to regenerate them.

```bash
.envs/sonic/bin/python -c "import yaml; d=yaml.safe_load(open('configs/motiongen/hint_calibration.yaml'))['maps']; [print(k, v['model'], v['n'], v['n_hints'], v['train_rms_m'], v['loho_mean_m'], v['loho_p90_m'], v['current_err_mean_m']) for k, v in d.items()]"
```

## Reachability and arm IK

* Reachable button set (hand tip 0.30 m ahead, y -0.4..0.4, z 0.9..1.5 m): **19 of 35** cells reachable
  (z 0.9-1.3). The other 16 are reported as out of workspace, never as failures.
* Gate G2A (kinematic error <= 2 cm on >= 80 % of reachable cells, generated stand references, best of 4): with
  correction radius 0.15 m, 13/19 (FAIL); 0.25 m, 16/19; **0.30 m (configured), 19/19, max error 0.05 mm**.
  Before IK, the best-of-4 miss was 124.5 mm (median).
* Those 19 IK-corrected references tracked by SONIC: 19/19 without a fall. Pelvis-relative hand error was 19.9 mm
  median (p90 48.7, max 66.0), and world hand error 47.3 mm median. This SONIC step
  (`scripts/motiongen_ik/exp_radius_sonic.py`) runs SONIC's evaluation through the in-repo recorder
  `scripts/sonic/run_sonic_eval_record.sh`, so it can be re-run from a clone.
* IK sweep over 40 shipped clips (4,800 solves): residual < 5 mm on 99.6 % (stand) / 98.9 % (walk) of in-workspace
  solves up to 15 cm.

```bash
.envs/trajgen/bin/python scripts/motiongen_ik/reachable_set_report.py [--g2a runs/ik/g2a_generated/summary.json]
services/motiongen_server/run_gpu.sh <gpu> logs/ik_gen.log env OMP_NUM_THREADS=4 .envs/trajgen/bin/python \
  scripts/motiongen_ik/gen_reachable_grid.py --k 4 --respacing ddim50 --out runs/ik/gen
OMP_NUM_THREADS=1 .envs/trajgen/bin/python scripts/motiongen_ik/eval_reachable_grid.py --source generated --gen-dir runs/ik/gen \
  --out runs/ik/g2a_generated --radii 0.15 0.25 0.30 0.35
OMP_NUM_THREADS=1 .envs/trajgen/bin/python scripts/motiongen_ik/exp_ik_correct.py --workers 8 --max-correction 0.5 --out runs/ik/exp_ik_correct
```

## Tracking (SONIC runtime)

* Native SONIC clips (mpjpe_l): kick 25.5 mm, squat 36.3 mm, walking 20.0 mm.
* Two DreamControl references chained in one episode **without reset** (stand -> Kick -> Button_Press, in the
  button scene): kick 20.6 mm, press 18.6 mm, button pressed (10 mm travel). Two fresh processes with the same
  seed were bitwise identical on all 32 telemetry channels.
* 14 DreamControl clips re-tracked: mean mpjpe_l 21.23 mm, 0 falls, with the +0.035 m ground fix. **14/14 fall**
  without it.
* Our step loop vs SONIC's own eval loop: max action difference 0.0. Speed is about 15 control steps/s.

```bash
services/motiongen_server/run_gpu.sh <gpu> logs/tracking_final.log scripts/tracking/run_final_validation.sh      # ~75 min, all stages + clips
.envs/sonic/bin/python -m agentic_humanoids.eval.regression --launch-sim <gpu>   # re-tracks the 14 clips with and without the fix
scripts/eval/run_regression.sh            # then the suite; with --mutate no_height_fix it must FAIL
```

## Named example clips: `play_motion` (API-2, ticket 155)

`play_motion` plays one of SONIC's 13 example clips (6 motions plus mirrors `_M`) open loop from a standing start.
Success means the clip finished and SONIC never terminated, including a 1 s stand after the clip
(`configs/orchestrator_play_motion.yaml`). These runs used one RTX 6000 Ada.

| condition | runs | completed | falls | Wilson 95 % (completed) |
|---|---|---|---|---|
| DR on, seeds 0-2 | 39 | 39 | 0 | 0.91-1.00 |
| DR off, seeds 0-2 | 39 (13 distinct) | 39 | 0 | 0.77-1.00 (n = 13) |

* Every clip completed on every seed. Per-clip tables, rows and summaries are in
  [`results_data/155/`](results_data/155/).
* With DR off, the 3 seeds of every clip are bitwise identical (max joint difference 0), so that pass is 13
  independent runs. With DR on, seeds differ (max joint difference between seeds 0.06-0.77 rad per clip).
* Mean |q - q_ref| per run, DR on: 0.067-0.118 rad (mean 0.093 over the 39 runs).
* Clip lengths are 3.3-27.5 s. Wall time per run is 29-153 s (mean 68 s), plus 85 s for the one Isaac launch.
* The agent selects `play_motion` from text in replay only (golden cases such as "dance", "do a squat" and
  "do a lunge"; `scripts/agent/run_demo.py`). No live LLM was used.
* Clip: [`results_data/155/phase2_M155_completed.mp4`](results_data/155/phase2_M155_completed.mp4). It shows the
  recorded robot state of dance, squat, lunge and kick (DR on, seed 0), with the reference pose as a ghost.

```bash
scripts/remote/clifford/run_job.sh <gpu> logs/play_motion_dr_on.log .envs/sonic/bin/python \
    scripts/orchestrator/run_play_motion.py --seeds 0 1 2 --dr on --run-timeout-s 600 \
    --out runs/orchestrator/play_motion/dr_on          # ~45 min; --dr off for the other pass
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<gpu> .envs/sonic/bin/python scripts/orchestrator/render_play_motion_clip.py \
    --run-dir runs/orchestrator/play_motion/dr_on --panels dance_in_da_party_001__A464:0 squat_001__A359:0 \
    forward_lunge_R_001__A359_M:0 neutral_kick_R_001__A543:0 \
    --out runs/orchestrator/play_motion/phase2_M155_completed.mp4
```

## `rotate_wrist`: why the wrist pitch stops near 23 deg in Isaac (wave3 A-fixes)

`scripts/orchestrator/wrist_effort_probe.py` (one standing episode, seed 0, physics only, clifford; log
`logs/afx_wrist_effort_v2.log`, data `runs/orchestrator/wrist/effort_v2/`; calls and thresholds in the `probe` block of
`configs/orchestrator_rotate_wrist.yaml`) logged, per control step, the reference angle, SONIC's raw action, the PD
target of the env's action term (default + 0.0745 rad x action for the wrist pitch/yaw), the measured angle and the PD
torque, and read the asset's limits and gains from Isaac. Verdicts are the ones the log records.

| call (`target_deg`, closed loop) | reference | PD target max | measured max | applied torque | effort limit | verdict |
|---|---|---|---|---|---|---|
| right pitch +40 | 70 | 20.55 | 24.08 | -0.97 .. -1.40 N m | 5 N m | policy_target |
| right pitch -40 | -70 | -26.54 | -23.12 | -0.99 .. -1.41 N m | 5 N m | policy_target |
| left pitch +40 | 70 | 28.00 | 30.94 | -0.85 .. -1.33 N m | 5 N m | policy_target |
| right yaw +40 (control) | 40 | 42.31 | 42.22 | -0.11 .. 0.14 N m | 5 N m | tracking |
| right roll +40 (control) | 48.3 | 39.94 | 39.22 | -0.04 .. 0.09 N m | 5 N m | tracking |

The first run (`logs/a3_wrist_effort_v1.log`, bluesclues) matches within 0.1 deg on the pitch calls.

* The PD target, i.e. SONIC's pretrained policy output, stops at 20.5-28.0 deg while the reference asks for 70 deg
  (raw action 4.8-6.6; the yaw joint, same action scale, reached 9.9). The measured angle follows the PD target (3-4
  deg past it under the hand's weight: ~1.1 N m / 16.78 N m/rad).
* Not the joint limits (Isaac reads +-92.5 deg, the MJCF value; soft limits +-83.25 deg) and not the effort limit
  (at most 1.41 N m of 5 N m). SONIC is upstream and pretrained, so nothing in this repository fixes it; a wrist pitch
  request beyond about 20-28 deg is not reached in Isaac. Details:
  [`orchestrator/README.md`](../src/agentic_humanoids/orchestrator/README.md) (`rotate_wrist`).

## World camera for the agent UI (ticket M0c)

Can a headless, world-fixed third-person RGB camera record the robot while SONIC tracks a motion, and at what cost?
Yes on clifford (RTX 3090, driver 570.133.07, `AH_ISOLATE=bwrap`). The test clip was `macarena_001__A545`: 1480 control
steps (29.6 s sim). The camera was 640x480. Speeds are control steps per wall-clock second (real time is 50).

Run v4 is the timing to use: one Isaac process, four conditions, 3 rounds, each round in a fresh seeded random order,
each run compared with the in-process baseline `ref` (camera present, rendering gated and never requested) of the
same round. No other job of ours ran beside it; other users' jobs did (1-min load 10-17 in rounds 0-1, 18-34 in
round 2).

| run v4 | `ref` | N = 10 gated | N = 5 gated (default) | N = 5 ungated |
|---|---|---|---|---|
| steps/s, rounds 0 / 1 / 2 | 13.69 / 14.05 / 12.46 | 13.87 / 13.27 / 11.30 | 12.84 / 12.90 / 10.17 | 10.06 / 10.02 / 8.05 |
| cost vs `ref`, same round | 0 | -1.3 / 5.6 / 9.3 % | 6.2 / 8.2 / 18.4 % | 26.5 / 28.7 / 35.4 % |

* Ungated, Isaac Lab renders every step once an RTX sensor exists: 26-35 % of steps/s (19-36 % in the earlier runs).
* Gated rendering (`sim.cameras.recorder.RenderGate`: Kit renders only on capture steps) cuts the cost to a median of
  8.2 % at N = 5 and 5.6 % at N = 10. A captured frame costs one render plus read, 25-40 ms, plus a 2.5-3.5 ms JPEG write.
  Gated frames show the current step: in a robot crop, the mean absolute pixel difference to the ungated frame of the
  same step is 2.95, against 1.91 between two runs (noise floor) and 6.59 to the frame 5 steps earlier.
* An earlier claim that gated rendering ran at camera-off speed (runs v1-v3) was a run-order artefact: the gated
  conditions always ran last, after the jobs beside them had finished. v4 replaces those timings.
* Tracking error is identical with and without the camera inside the same Kit experience (`mpjpe_l` 25.67 mm).
  Physics-only Kit gives 25.77 mm.
* The MuJoCo EGL replica of the same view, rendered from telemetry, costs 1.6-2.2 ms per frame.
* The camera spawn offset is applied in Isaac world, not relative to the env origin (env 0 origin (-20, -76, 0.004)).
  The first run therefore saw only the floor. The pose is now written at runtime (`place_world_camera`).
* `configs/ui.yaml`: `video.source: isaac_rtx`, `fallback_source: mujoco_egl` (bluesclues, driver 595.91, segfaults
  in RTX), N = 5, gated. No run without bwrap was attempted (Kit would enumerate every GPU of the shared host).
* All tables (including v1-v3), the staleness numbers and the commands:
  [`sim/cameras/README.md`](../src/agentic_humanoids/sim/cameras/README.md).

## End to end: typed instruction to Isaac (API-3)

Nine golden instructions ran through `execute_instruction` in one Isaac session (one RTX 6000 Ada, seed 0, golden
scene `btn_far`, `configs/demo_nl_skills.yaml`). The agent is replayed (no live LLM) and perception is the `gt` tier.

| instruction | plan | result |
|---|---|---|
| Press the elevator button | `press_button(button_1)` | SUCCEEDED, 10.0 mm travel, no fall |
| Dance | `play_motion(dance_in_da_party_001__A464)` | SUCCEEDED |
| Do a squat | `play_motion(squat_001__A359)` | SUCCEEDED |
| Do a lunge | `play_motion(forward_lunge_R_001__A359_M)` | SUCCEEDED (assumption: only the mirrored clip ships) |
| Do a kick | `play_motion(neutral_kick_R_001__A543)` | SUCCEEDED (assumption: right leg) |
| Dance and then do a squat | two `play_motion` steps | SUCCEEDED, both steps |
| Press the button and then dance | `press_button(button_1)`, then `play_motion` (dance) | SUCCEEDED, both steps, 10.0 mm travel |
| Do some exercise | none | NEEDS_CLARIFICATION (AMBIGUOUS_INSTRUCTION) |
| Do the moonwalk | none | TASK_FAILED (UNKNOWN_SKILL) |

* No step fell. Wall time is 20-163 s per case that executes a step and 0.2 s for the other two. The whole run
  took 595 s, including 40 s to launch Isaac.
* `play_motion` resets the simulator to a standing pose at the start of each step, so in "press then dance" the
  robot dances from the reset pose, not from where it pressed.
* One seed per case: this is a demo, not a success-rate measurement.
* Rows and summaries: [`results_data/e2e_demo/`](results_data/e2e_demo/). Video:
  [`results_data/e2e_demo/e2e_skills_demo.mp4`](results_data/e2e_demo/e2e_skills_demo.mp4), a title card per
  instruction (instruction, replayed plan, result), then the recorded robot state of each executed step.

```bash
scripts/remote/clifford/run_job.sh <gpu> logs/nl_demo.log .envs/sonic/bin/python scripts/orchestrator/run_nl_demo.py \
    --out runs/orchestrator/nl_demo                    # ~10 min
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<gpu> .envs/sonic/bin/python scripts/orchestrator/render_nl_demo.py \
    --run-dir runs/orchestrator/nl_demo --out runs/orchestrator/nl_demo/e2e_skills_demo.mp4
```

## End to end with a live agent: Claude Fable 5.2 + live API-1 generation (API-3)

The same nine instructions through `scripts/orchestrator/run_full_pipeline.sh` (`configs/pipeline_full.yaml` with
`perception.backend=gt`): the agent is **live** (`claude-fable-5-2`, effort `high`, `agent.llm.claude`), the press
reach clips are **generated live** by API-1 (DreamControl over HTTP, best of 8), then API-2 and SONIC in Isaac Lab.
One RTX 6000 Ada, seed 0. Perception is the `gt` tier: Isaac's RTX renderer crashes on this host's driver (595.91)
even in a bare `SimulationApp`, so the live torso camera could not run.

| instruction | Claude's plan | result |
|---|---|---|
| Press the elevator button | `press_button(button_1)` | SUCCEEDED, 7.5 mm travel, generated clip |
| Dance | `play_motion(dance_in_da_party_001__A464)` | SUCCEEDED |
| Do a squat | `play_motion(squat_001__A359)` | SUCCEEDED |
| Do a lunge | `play_motion(forward_lunge_R_001__A359_M)` | SUCCEEDED |
| Do a kick | `play_motion(neutral_kick_R_001__A543)` | SUCCEEDED |
| Dance and then do a squat | dance, then squat | SUCCEEDED, both steps |
| Press the button and then dance | `press_button(button_1)`, then dance | SUCCEEDED, both steps, 10.0 mm travel |
| Do some exercise | `play_motion(squat_001__A359)` | SUCCEEDED (Claude chose a squat; the replay asks instead) |
| Do the moonwalk | none | TASK_FAILED (UNKNOWN_SKILL) |

* No step fell. Wall time per case is 2.7-246 s (the two presses, which include live generation: 208 s and 246 s);
  the whole run took 836 s including a 29 s Isaac launch.
* Claude's choice for the open-ended "Do some exercise" varies between runs: in a CPU run (kinematic fake) it chose
  a squat then a lunge. One seed per case: a demo, not an accuracy measurement.
* Rows, summaries and video: [`results_data/e2e_live/`](results_data/e2e_live/). The video's title cards show the
  instruction, the model, its plan and assumptions, the perception and motion source, and the result.

## Sort MVP benchmark (ticket M11)

**Status: pending run.** No benchmark episode has been aggregated into this section yet; every cell below says so. The
numbers will be pasted from the generated table (`sort_mvp_benchmark.md`), never typed.

**Protocol (pre-registered, `configs/experiments/sort_mvp.yaml`).** Task `t200_sort`: 3 cubes on a table, each to the
bucket of its colour (buckets on stands at the M0a reach-map layouts). 6 layouts x 3 seeds = 18 episodes per condition,
one Isaac process per layout. Perception is `gt` (the simulator's object poses, privileged). The grasp is the attachment
abstraction (SONIC's G1 has fixed fingers). Every episode records video. A stall of 900 s writes a TIMEOUT row, which
counts as a failed, unscored episode; `--resume` does not re-run it. Headline: full sort (all 3 cubes correct after the
final settle, SortDetector) with a Wilson 95 % interval. Also reported: the same rate with missing cells counted as
failures, mean cubes correct and its histogram, success per layout, per-skill success, the failure taxonomy (episode
failure labels, ErrorCodes and failure modes of failed skill calls), falls and wall time. For agent conditions:
tool calls and failed calls per episode, recoveries (a failed skill call later followed by a success of the same skill on
the same object), loop outcomes, tokens and the provider-reported Claude cost per turn and per episode
(`claude -p`'s `total_cost_usd`, recorded in each episode's `loop.json`).

| condition | launch | full sort, Wilson 95 % | mean cubes correct | tool calls / episode | cost USD / episode |
|---|---|---|---|---|---|
| scripted (no LLM) | `sort_run.py` | pending run | pending run | n/a | n/a |
| plan + replay | blocked: needs G1 (agent semantics merge) | not run | not run | not run | not run |
| plan + live Claude | blocked: needs G1 (agent semantics merge) | not run | not run | not run | not run |
| loop + live Claude | `sort_run.py --agent claude_cli` | pending run | pending run | pending run | pending run |

To produce the table (GPU runs first, one idle GPU per layout; then the CPU-only aggregation):

```bash
.envs/sonic/bin/python scripts/eval/sort_benchmark.py --print-commands     # the 12 pre-registered launch commands (one idle GPU each: replace <gpu> per line)
.envs/sonic/bin/python scripts/eval/sort_benchmark.py      # -> runs/orchestrator/sort/sort_mvp_benchmark.{json,md}
```

Runs started before the protocol was frozen (another output directory) can be aggregated with
`--glob 'scripted=runs/orchestrator/sort/base_v2_L*'`. The headline counts only protocol-conforming episodes. An
episode is excluded, and listed in a separate "Deviating episodes" table with its deviations, when its directory's
`config_snapshot.json` differs from the protocol (video off, CPU fake, another agent, config overrides) or its own row
does (no video recorded, another agent provider or perception). `sort_run.py` rewrites the snapshot on every launch,
so an episode that ran before the latest `--resume` relaunch, or that cannot be dated, is flagged as "snapshot may not
cover" in the headline. Token and cost cells give `mean (n/N)`: the episodes that recorded them out of the headline
episodes. The model named in each agent condition's section is the model the CLI reported per turn (`loop.json`), not
the configured one (`claude_cli` runs the CLI default, configured as null). Missing cells
and rows outside the protocol are listed by run id, not dropped. Code:
[`eval/sort_benchmark.py`](../src/agentic_humanoids/eval/sort_benchmark.py).

## Perception

3D error of the button estimate vs ground truth, Isaac RTX torso camera, median / p95 / max in mm:

| backend | grid set (33 captures, z 0.9-1.3 m) | proposal set (30 captures, z 1.0-1.5 m, y +-0.4 m) |
|---|---|---|
| oracle (renderer segmentation + sim depth) | 0.3 / 0.8 / 1.2 | 0.2 / 0.4 / 0.5 |
| hybrid (OWLv2 + SAM 2.1, sim depth) | 0.5 / 1.0 / 1.2 | 0.3 / 0.7 / 0.9 |
| hybrid (Grounding DINO + SAM 2.1) | 0.4 / 0.8 / 1.2 | 0.2 / 0.4 / 0.5 |
| learned (monocular depth) | 234.2 / 444.3 / 485.9 | 293.3 / 460.3 / 523.3 |

All backends detected the button in every RTX capture. Most of the learned backend's error is depth along the
optical axis (grid median 228 mm depth vs 55 mm lateral).
* Tabletop grasp point vs the ground-truth rule, p95: oracle 1.7 mm, hybrid 3.7 mm, learned 131 mm. Table height
  error at most 0.8 mm (oracle and hybrid).
* Camera back-projection, p95: 0.003 mm standing, and 0.005 mm after a 30 deg waist yaw.
* Perceived pelvis from a wall fiducial (oracle): position p95 1.2-1.4 mm, yaw p95 0.003 deg.

```bash
scripts/perception/run_m3b.sh <gpu>             # button captures, all backends, tables, clip (~8 min)
scripts/perception/run_m3b_tabletop.sh <gpu>    # tabletop, waist-yaw calibration, perceived pelvis (~8 min)
```

## Adapter

* Imported DreamControl motions (regenerated with the upstream pipeline): Button_Press 98/98 imported and 97/98
  passed validation; Kick 68/68 imported, 58/68 passed (sole penetration warnings); Pick 68/68 imported, 55/68
  passed. Open_Drawer files with mismatched lengths: 201/201 rejected by design.
* Strict waist contract with arm re-IK: 121/121 clips pass at a typical SONIC waist (0.045, 0.037 rad). The
  residual at contact was 0.02 mm median (max 6.8 mm), compared with up to 30 mm hand drop when the waist is
  simply zeroed.

```bash
JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/run_adapter_report.py      # reads runs/trajgen/baseline (regenerated motions)
JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/run_shipped_import.py       # the shipped sets (below)
```

Shipped DreamControl references (`submodules/DreamControl/TrajGen/sample/<Task>_sim2`, CPU, summary in
`docs/New task/evidence/adapter_shipped.json`):

| task | files | imported | validation passed | target-tag error (median / max) | foot penetration (median / max) |
|---|---|---|---|---|---|
| Button_Press | 96 | 96 | 96/96 | 0.0 / 809.0 mm (95 of 96 within 1 mm) | 13.0 / 17.6 mm |
| Pick | 67 | 67 | 56/67 (8 skate, 3 joint-limit errors) | 32.2 / 61.8 mm | 13.3 / 19.1 mm |
| Kick | 66 | 66 | 55/66 (10 penetration, 2 joint-limit errors) | 0.0 / 0.0 mm | 15.6 / 23.9 mm |
| Sit | 1 | 1 | 0/1 (penetration error) | 133.0 mm | 22.2 mm |

* Every shipped file imports. Pick's tag error is the offset between DreamControl's stored `grab_pos` (collision point)
  and the hand keypoint, not an import error; Sit's tag is a pelvis target compared with the hand point.
* Foot penetration after grounding stays at 13-16 mm median (the 044 spec asked for <= 5 mm): the constant ground offset
  cannot remove mid-clip sole dips, as on the regenerated sets.

```bash
.envs/sonic/bin/python -c "import json; d=json.load(open('docs/New task/evidence/adapter_shipped.json'))['tasks']; print({t: (s['imported'], s['validation_passed']) for t, s in d.items()})"
```

<!-- BEGIN GENERATED: benchmark (from docs/results_data/benchmark.md.in by scripts/eval/results_doc.py render; edit the template) -->
## Pre-registered benchmark (API-2 button press)

Every number in this section is rendered from the tracked analysis snapshot in [`results_data/`](results_data/)
(`scripts/eval/results_doc.py render`), and `scripts/dev/trace_numbers.py` checks that each one traces to a snapshot file.
To refresh after re-running an analysis: `results_doc.py snapshot`, then `render`.

**Status.** Protocol bundle `8486c72e342eddea`, status **draft**: the freeze is pending, so the
verdicts below are provisional until it is approved. Hypotheses, decision rules and thresholds are in
`configs/experiments/protocol_v1.yaml`.

**Setup.** Button targets on a grid of wall cells (height x lateral offset x standoff depth); only cells inside the robot's
reachable set run (the rest are reported as out of workspace, never as failures). Each cell runs with five generation
seeds; the pairing unit is (cell, seed), every arm of an experiment runs on the same units, and arms that use generated
motion for the same skill replay the same stored API-1 candidate set per unit (in E1 and the ablation a few units were
served by more than one stored set; the experiments' `verdict.json` warnings list them). Domain randomization (DR, physics only) on is the headline condition. Success is API-2's live
contact detector (a hand push that moves the button); an offline geometric press check is reported next to it. Rates
carry Wilson 95 % intervals (E2's selector rates: bootstrap over units); paired differences carry paired-bootstrap 95 %
intervals (10000 resamples, fixed seed). A run whose target falls outside the workspace after its
seed's spawn perturbation or noise draw is not executed: it counts as unsuccessful in the rates but gets no failure label.

Terms: a *pair* is one unit run in both arms (hand-error comparisons use only pairs where both arms executed a reach);
the *reach box* is the region of pelvis positions from which a reach is planned; the *named share* is the share of
failures that get a category other than `other`.

| arm | what runs |
|---|---|
| A | walk-up request, open loop (C1): the generated walk-and-reach clip is executed as planned |
| Ab | stand-in-place request, open loop (C1b) |
| B | stand-in-place, closed-loop re-grounding (C3): the reach is re-planned in the measured pelvis frame |
| BS | B plus the arm servo (C3+S2) |
| G | B with the generated motion replaced by a minimum-jerk path to an IK solution (C5, IK-only) |
| H | B executed for every stored candidate of a unit, so candidate selectors can be compared offline |
| D | B with the pelvis pose estimated by perception instead of read from the simulator (C3p) |
| Bw, BSw | B and BS after a closed-loop walk-up (post hoc) |

### Overview

| experiment | claim | arms | runs ok / planned (all DR conditions) | verdict (DR on) | geometric cross-check |
|---|---|---|---|---|---|
| E1 (H1) | closed-loop re-grounding beats the open-loop walk-up on world hand error and success | A, Ab, B, BS | 560 / 560 | **supported** | supported |
| E2 (H2) | best-of-K selection by a candidate score beats a random feasible candidate at the largest K (see the naming note under E2) | H | 400 / 400 | **not supported** | not supported |
| E3 (H3) | generated motion + re-grounding is non-inferior to IK-only on success | B, G | 280 / 280 | **supported** | supported |
| E4 (H4) | success falls with target noise, closed loop above open loop at every noise level | A, B | 500 / 500 | **inconclusive** | inconclusive |
| Ablation | perception vs simulator pelvis pose | B, D | 200 / 200 | descriptive | - |
| E1W (post hoc) | closed loop after a walk-up | A, B, BS, Bw, BSw | 350 / 350 | descriptive | - |

Infrastructure errors: E1 0, E2 0,
E3 0, E4 0, ablation
0, E1W 0.

### E1: open loop vs closed-loop re-grounding (H1)

| arm | condition | success | Wilson 95 % | geometric check | median world hand error at contact, mm [95 % CI] | success, DR off |
|---|---|---|---|---|---|---|
| A | C1 walk-up | 0/70 | [0.000, 0.052] | 0 | 595.5 [572.3, 615.7] | 0/70 |
| Ab | C1b stand | 29/70 | [0.306, 0.531] | 14 | 75.3 [62.6, 93.9] | 27/70 |
| B | C3 stand | 35/70 | [0.386, 0.614] | 25 | 61.2 [50.3, 80.6] | 34/70 |
| BS | C3+S2 stand | 60/70 | [0.757, 0.921] | 56 | 26.8 [24.1, 29.5] | 60/70 |

**H1: supported.** Paired median difference B - A in world hand error at contact:
-542.2 mm, 95 % CI [-557.0,
-524.0], 61 pairs. Rule outcome:
"CI excludes 0, reduction 542.2 >= 20.0 mm, success CIs non-overlapping".

B - A mixes stance with the loop: A walks up and stops a median 0.60 m
short of its standoff, while B stands at it. The paired success differences separate the parts:

| comparison | what it isolates | paired success difference [95 % CI] |
|---|---|---|
| B - Ab | re-grounding alone (both stand) | +0.086 [+0.029, +0.157] |
| BS - B | the arm servo | +0.357 [+0.243, +0.486] |
| B - A | stance and loop together | +0.500 [+0.386, +0.614] |

Standing, re-grounding alone adds little (B - Ab); the arm servo, which corrects SONIC's arm tracking error, adds far
more (BS - B). Most of B - A is the stance: standing instead of walking up, both open loop, raises success from
0 to 29 of 70 (Ab vs A).

### E1W (post hoc): closed-loop re-grounding after a walk-up

Designed after E1's results were seen; descriptive only, never pooled with E1. Bw and BSw send A's walk-up request with
the loop closed (each walk is re-planned from the measured pelvis, up to a fixed number of walks), on E1's units and A's stored
candidate sets; A, B and BS are E1's runs.

| arm | success | Wilson 95 % | walk stop from standoff, median (m) | time to press, median (s, simulated) |
|---|---|---|---|---|
| A (walk-up, open loop) | 0/70 | [0.000, 0.052] | 0.597 | - |
| Bw (walk-up, C3) | 26/70 | [0.268, 0.489] | 0.076 | 29.6 |
| BSw (walk-up, C3+S2) | 48/70 | [0.570, 0.782] | 0.072 | 29.6 |
| B (stand, C3) | 35/70 | [0.386, 0.614] | - | 7.5 |
| BS (stand, C3+S2) | 60/70 | [0.757, 0.921] | - | 7.7 |

| paired success difference | value [95 % CI] |
|---|---|
| Bw - A | +0.371 [+0.257, +0.486] |
| BSw - A | +0.686 [+0.571, +0.800] |
| Bw - B (walking up first vs standing) | -0.129 [-0.243, -0.014] |
| BSw - BS (walking up first vs standing) | -0.171 [-0.314, -0.029] |
| BSw - Bw (arm servo after a walk-up) | +0.314 [+0.186, +0.443] |

Closing the loop partly recovers the walk-up, but walking up first still costs success against pressing in place. Much
of that cost is plans refused before the reach, or walks that end outside the reach box. A refusal because the needed IK
correction exceeds the orchestrator's cap (`regrounding.ik_max_correction_m`) is labelled *generation*, or *walk ended
out of reach* when the walk also ended outside the box; a refusal by the predicted-error or posture gates is labelled
*IK gate*. Failure labels of the new runs:

| arm | failures | walk ended out of reach | generation | IK gate | tracking | drift | contact |
|---|---|---|---|---|---|---|---|
| Bw | 44 | 11 | 3 | 7 | 21 | 1 | 1 |
| BSw | 22 | 7 | 3 | 5 | 7 | 0 | 0 |

### E2: best-of-K candidate selection (H2)

Arm H executes all stored candidates of each unit, so each selector's pick is replayed offline. S0 picks a random
feasible candidate, S1 ranks by API-1's combined score, S2 by the predicted (pre-IK) contact error.

**Naming note.** The registered text of H2 calls the combined score "S2". In the implementation, and in this section,
the combined score is S1 and S2 is the predicted contact error; the H2 verdict below compares S2 (predicted contact
error) with S0. Reconciling the registered text with the implementation is open for the protocol freeze.

| selector | success at K = 1 [95 % bootstrap CI] | K = 4 | K = 8 |
|---|---|---|---|
| S0 random feasible | 0.400 [0.260, 0.540] | 0.423 [0.305, 0.548] | 0.423 [0.310, 0.539] |
| S1 combined score | 0.400 [0.260, 0.540] | 0.420 [0.280, 0.560] | 0.460 [0.320, 0.600] |
| S2 predicted contact error | 0.400 [0.260, 0.540] | 0.400 [0.260, 0.540] | 0.400 [0.260, 0.540] |

**H2: not supported.** At K = 8, paired success difference S2 - S0:
-0.023, 95 % CI [-0.099, +0.051],
50 units. Rule outcome: "CI of the paired success difference includes 0".
Ranking by S2 does not raise success over a random feasible pick; S1's intervals overlap S0's at every K.

### E3: generated motion vs IK-only (H3)

| arm | success | Wilson 95 % | success, DR off |
|---|---|---|---|
| B (generated motion + re-grounding) | 35/70 | [0.386, 0.614] | 34/70 |
| G (IK-only) | 28/70 | [0.293, 0.517] | 32/70 |

**H3 (non-inferiority on success): supported.** Paired success difference B - G:
+0.100, 95 % CI [-0.057, +0.257].
Rule outcome: "CI lower bound -0.057 > -0.1".

**Naturalness: no claim.** The protocol allows a better-naturalness claim only if B's jitter is lower with a CI excluding 0.
It is higher: paired median difference B - G in RMS joint jerk (rad/s³) +8.27
[+7.38, +9.71].
B tracks its reference more closely (MPJPE-L difference -1.38 mm
[-1.90, -1.14]).

### E4: target-noise sensitivity (H4)

Isotropic Gaussian noise of standard deviation sigma is added to the target before planning. Both arms execute motion-bank
clips instead of generated motion (stored candidate sets are generated toward the true target and would leak it), so
E4's B is not E1's B; the arms' generated-motion behaviour is E1's.

| sigma (cm) | 0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| B success | 0.580 | 0.420 | 0.280 | 0.200 | 0.080 |
| B Wilson interval | [0.442, 0.706] | [0.294, 0.558] | [0.175, 0.417] | [0.112, 0.330] | [0.032, 0.188] |
| A success | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| runs per arm | 50 | 50 | 50 | 50 | 50 |

**H4: inconclusive.** B falls with sigma (Spearman rho -0.37,
permutation p 1.0e-04, the smallest value its permutation count allows, n = 250) and stays at or
above A at every sigma, but A presses at no noise level, so its trend is undefined and the support rule cannot hold.
Rule outcome: "neither the support nor the reject condition holds".

### Ablation: perception vs simulator pelvis pose

| arm | success, DR on | Wilson 95 % | success, DR off | perception failures, DR on |
|---|---|---|---|---|
| B (simulator pelvis) | 23/50 | [0.330, 0.596] | 24/50 | - |
| D (perceived pelvis) | 21/50 | [0.294, 0.558] | 22/50 | 9 |

Paired success difference D - B (DR on): -0.040, 95 % CI
[-0.140, +0.060].
With DR on, perception returned no pelvis pose in 9 of
50 D runs. The target position is ground truth in both arms; perception estimates only the pelvis
pose, from oracle (simulator) segmentation.

### Failure modes

Every failed run gets one label, from the first matching rule of a fixed table (`configs/experiments/failure_modes.yaml`,
revision v2; the first revision is kept frozen
next to it). Pooled over E1-E4 and the ablation, each physical run counted once:
1700 runs,
1098 failures, named share
100.0 % (first revision
95.6 %);
19 runs whose target fell outside the
workspace count as unsuccessful but get no failure label.

| category | meaning | runs | share of failures (%) |
|---|---|---|---|
| tracking | the reach ran; the hand missed mainly through SONIC's arm tracking error | 510 | 46.4 |
| drift | the reach ran; the hand missed mainly because the body was not where the reach was planned | 371 | 33.8 |
| generation | no usable motion (no feasible candidate, correction too large), or the plan itself missed (predicted error dominates) | 119 | 10.8 |
| ik | the plan was refused by the reachable-set, IK, posture or predicted-error gates | 87 | 7.9 |
| perception | no pelvis pose or target could be perceived | 10 | 0.9 |
| contact | the hand reached the button but the press did not register | 1 | 0.1 |

Almost all drift labels come from the open-loop walk-up arm A (367 of
371); the other arms' failures are mostly tracking.

Threshold sensitivity (each threshold scaled down and up by a quarter; labels that change out of all pooled runs). The
drift, tracking and generation thresholds only mark a run's dominant error term as small in its rule id, so by
construction they cannot change a label; only the contact threshold can:

| threshold | base | scaled down | labels changed | scaled up | labels changed |
|---|---|---|---|---|---|
| `drift_mm` | 100.0 | 75.0 | 0 | 125.0 | 0 |
| `tracking_mm` | 50.0 | 37.5 | 0 | 62.5 | 0 |
| `generation_mm` | 30.0 | 22.5 | 0 | 37.5 | 0 |
| `contact_mm` | 30.0 | 22.5 | 1 | 37.5 | 9 |

The rule first specified for executed misses (large drift with a small pelvis-frame hand error is drift, anything
else is tracking) agrees with these labels on
559 of 883 executed misses
(63.3 %). A blind review of a fixed random sample by a person who has
not seen the labels is still pending.

### Execution time

Robot time is simulated time from the start of a run (successful runs only for the press). Wall time is API-2's own
timing with two jobs per GPU and stored candidate sets (a cache read in place of generation); the live generation cost is
API-1's single-tenant latency below.

| experiment, arm (DR on) | time to press, median [P10, P90] (s, simulated) | wall time per run, median (s) |
|---|---|---|
| E1 B | 7.54 [6.88, 8.15] | 89 |
| E1 BS | 7.74 [6.14, 8.58] | 98 |
| E3 G | 8.41 [8.26, 9.30] | 70 |
| ablation D | 7.98 [7.38, 8.54] | 123 |
| E1 A (never presses; to API-2's contact step) | 15.90 [14.40, 17.37] | 142 |

| API-1 generation (DDIM, scaled guidance) | K = 1 | K = 4 | K = 8 |
|---|---|---|---|
| total latency per request, median (s) | 47.5 | 79.2 | 82.8 |
| requests succeeded / timed | 6/8 | 8/8 | 8/8 |

### Not run, and exploratory items

- **E5 (agent golden set) and E6 (SMPL-encoder tracking path)** are exploratory: no pass/fail claim. E5's replayed
  agent results are in [Natural-language button press](#natural-language-button-press-api-3); E6 is in the
  [tracking module README](../src/agentic_humanoids/tracking/README.md).
- **Not run in the benchmark sweeps:** left-hand target cells; the drift-warp arm (C2) and the arm without the IK
  post-pass (C4); the ablation's target-source arms (manual, perception and agent-selected targets); E4's depth-axis
  noise series and its optional arm Ab; DR off for E2 and E4 (run with DR on only).

### Limitations

- **Simulation only.** No hardware and no sim-to-real claim.
- **Oracle segmentation.** Perception estimates the pelvis pose from the simulator's segmentation masks, and benchmark
  targets are ground truth; no learned detector is in the loop.
- **Attachment grasp.** SONIC's G1 asset has fixed fingers, so picks attach the object to the hand; every pick result
  says so. (The benchmark above is button presses only.)
- **Single robot model.** Unitree G1, 29 DoF, one pretrained SONIC checkpoint, unmodified.
- **Rendering.** Videos are headless MuJoCo replays of recorded runs; Isaac RTX cameras are used only where the host
  driver supports them.
- **Provisional verdicts.** The protocol is a draft until the freeze; the blind review of failure labels is pending.
<!-- END GENERATED: benchmark -->
