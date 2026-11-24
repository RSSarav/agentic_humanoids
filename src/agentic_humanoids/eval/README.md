# eval — metrics, statistics, gates, experiment protocol + sweep runner, analysis, figures, regression

**Env:** any (`.envs/trajgen` py3.10 and `.envs/sonic` py3.11 both tested). Pure numpy + pydantic + pyyaml (scipy only for the optional Wilcoxon p; pandas not used).
**GPU:** none in this package's own code. The metric/analysis/figure code reads files only; the **sweep runner** (issue 094) launches
worker processes, one GPU each, through `scripts/remote/clifford/run_job.sh` and calls the executors (API-2 / SONIC tracker) there.
Configs: `configs/eval_gates.yaml` (thresholds, statistics, T1/T2/T3 gates), `configs/experiments/` (protocol, cells, experiments, arms,
noise, runner settings), `configs/eval_regression.yaml` (regression suite). Nothing numeric is hard-coded in code.

## Experiment infrastructure (M4: issues 084, 117, 094, 095, 097, 098, 099, 100, E1-E6, 153)
Human-readable protocol + pre-registration: `internal/results/phase4_M4_protocol.md`; dry-run report: `internal/results/phase4_M4_dryrun.md`.
```
configs/experiments/protocol_v1.yaml ─┐ cells_button_v1.yaml (037)  E1..E6/R153/ABL.yaml   ablations/*.yaml (arms)   sweep.yaml
                                      └─> expand.expand(exp, profile) -> Plan{runs: [RunSpec], out_of_workspace, blocked_required, not_run}
sweep.run_sweep: refuse blocked/preflight-failing required arms (optional ones -> "not run") -> wait for (or refuse) live workers of an
   earlier launch (_workers/) -> resume scan (partial dirs of live-claimed runs kept) -> group by process key (DR, encoder) -> jobs of
   runs_per_job, ids <exp>_L<launch>_j<n>, each with its own process_seed -> launcher.fan_out (run_job.sh per GPU, busy GPUs refused)
   -> worker.run_job (one process, registered in _workers/: backend.setup(process_seed) once, per run: exclusive claim (_claims/) ->
   manifest running -> backend.run under timeout -> classify code -> result/metrics/manifest -> index -> release claim)
analysis.analyze(exp_dir) -> _analysis/{runs.csv, dr_on|dr_off/{summary,paired,failures}, out_of_workspace, not_run, excluded, errors,
   selection*, monotonicity (E4), boundary_037, verdict.json, analysis.json, report.md}
   figures.make_all -> _figures/*.png|pdf + results_table.{md,tex}
```

**Restart safety.** Workers started by `run_job.sh` (`nohup setsid`) outlive a killed launcher. A restarted `sweep run` lists the processes
registered in `<exp_dir>/_workers/` that are still alive (pid + host + /proc start time) and waits for them (`--orphans wait`, default) or
exits 2 (`--orphans refuse`); a worker claims each run exclusively (`<exp_dir>/_claims/<run_id>.json`, `O_EXCL`), so a run never executes
twice at once and a partial dir held by a live process is never deleted; a claim of a dead process is taken over. New launches get new
job ids, so job, status and log files are never shared.

**DR draws.** SONIC's startup DR is drawn once per worker process. Each job gets `process_seed` = a hash of (experiment, process key, its
run ids): distinct per worker process, reproducible for the same job, passed to the runtime/tracker as `seed`, and recorded in every run
manifest as `seeds.process`. About `runs_per_job` (12) runs share one draw until tracking re-draws DR per reset. The per-run reset seed is
`sim_seed` = 1000 + generation seed (same in every arm).

**EE error against the true target (095).** API-2 measures `ee_err_world_mm_at_contact` against the target it was sent (the noisy one in
E4). With `adapter: orchestrator` the backend recomputes the hand tip at API-2's `contact_step` (side from `plan.json`) against the true
contact point (true button face + 17.5 mm penetration along the press direction) from `runtime.sim.recorder`: `ee_err_world_at_contact_mm`
= that value with `ee_err_ref: true_target`; API-2's own value stays as `ee_err_request_at_contact_mm`. If the recompute is impossible the
column falls back to API-2's value with `ee_err_ref: request_target`, and the analysis report counts such noisy runs in a warning.

**E4 noise series (096).** `noise_axis` factor: `iso` (main curves; the H4 verdict uses only these rows, `analysis.verdict_filter`) and
`depth` (full profile); sigma 0 is axis-independent, run once and shared (`factor_skip`). The analysis adds `monotonicity.csv` (per DR, arm
and series: non-increasing point estimates, and no significant increase between Wilson CIs) and, for every cell experiment,
`boundary_037.csv` (037-reachable cells with 0 successes across all seeds at the baseline level, near-boundary flags).

**E2 score direction.** Declared per column in `E2.yaml` `score_direction`, matching the producer (`motiongen/api.py`: `score_s1 = -(131
score)` and `score_s2 = -(pre-IK contact error)`, higher is better; a raw `score_131` is lower is better). An undeclared column without a
default is an error. `score_correlations.csv` checks each declared direction against the sign of rho(score, EE error) and flags `inverted?`.

**Protocol amendment 1 (M4 benchmarks, before the first result; `protocol_v1.yaml` `amendments[0]`, bundle hash `ad6fdab6fd098594`).**
* **Cell -> request** (`backends/execute_skill_backend.request_mapping`, from `fixed_settings`, carried in every job): the 037 cells
  are rubber_hand (palm) points, so the button FACE is placed at `cell + button_face_offset_m` (0.1545 m = the orchestrator's
  `reach.palm_to_patch_m` 0.172 - `press.penetration_m` 0.0175; API-2's own 037 query point is then exactly the cell; a unit test
  checks the identity against `configs/orchestrator.yaml`). Walk-up arms (A, C) get the button `walkup_extra_m` = 1.15 m further
  ahead, so the robot walks ~1.15-1.2 m to the 0.45 m standoff first (issue 146: arm A must show the 150-690 mm drift regime).
* **Seeds**: generation seed `g >= 1` perturbs the spawn (`spawn_for`: 5 cm disc, +-0.1 rad, `default_rng(1000 + g)`, the
  orchestrator's experiment convention; identical in every arm), and the robot stands `settle_after_reset_s` (1 s) after each
  reset. Without this, DR-off seeds would be bitwise repeats (bank clips ignore the seed). DR on is drawn per reset from the sim
  seed (tracking `dr_per_reset`), so `process_seed` no longer sets any run's draw.
* **Arms**: BS = C3+S2 (re-grounding + arm servo, the API-2/API-3 default after the user decision) joins E1; H, J, K, L, M name
  `condition: C3` ("B settings"), because API-2 runs C3+S2 when no condition is named. API-2 refuses a run whose effective label
  differs from the named condition (`INVALID_REQUEST condition_mismatch`), so no run is mislabelled.
* **Profiles** `m4` (E1/E3: the 21 depth-0.30 reachable cells (`reachable_primary`) x 3 seeds x DR on + off; n = 63 per arm per
  DR, the protocol's §6 reduction order) and `m4h` (E2, E4 isotropic, headline DR only: the 10 smoke cells x 5 seeds, n = 50);
  ABL (C3 vs C3p) runs `m4` on the smoke cells.

**Protocol amendment 2 (protocol 1.2, before the headline run, after the pilot; `protocol_v1.yaml` `amendments[1]`; bundle hash
then `42977926ca69cfa0`; `files_hash` `f573026c9bbdcd2b`).**
* **Grid v2** (`configs/experiments/cells_button_v2.yaml`, `grid.py`, `scripts/eval/build_protocol_cells.py`): the 70 cells
  classified with API-2's own workspace query (`orchestrator.regrounding.workspace_verdict` = `button_reachability` incl. its
  2 cm press-depth check) for the stand stance and the walk-up stance, with a stand margin >= 0.02 m (one 2 cm voxel; API-2
  queries from the measured stance after the reset + settle, 28 mm median / 56 mm max from the nominal spawn in the pilot).
  22 cells (14 right-hand, 8 left-hand; both depths); the other 48 stay listed with their reason. Profiles with
  `cells_file:` use it (`load_cells(protocol, profile)`); `smoke`/`full`/`m4`/`m4h` keep grid v1.
* **Variants** (chosen at the code freeze): `m4a3` / `m4a5` (all cells, 3 / 5 seeds) and `m4r3` / `m4r5` (right-hand cells) for
  E1 / E3 / ABL, `m4ha` / `m4hr` (DR on, 5 seeds, 10 cells) for E2 / E4. n per arm per DR in E1 / E3: 66 / 110 (all), 42 / 70
  (right; 3 seeds is below the n >= 50 claim rule).
* **Success**: headline = API-2's live detector with the 085 contact rule (`press_verify.yaml headline_success: detector`); the
  geometric check is the cross-check column (`success_contact`) with its own verdict (`verdict.json` `verdict_crosscheck`);
  runs recorded with the legacy proximity rule (`detector_rule != contact`) are counted in `warnings`.
* **E2 candidates** (`candidate_cache.py`): arm H uses `motion_source: api1` + `candidate_set: precomputed`: one API-1 live
  K = 8 request per (cell, seed) is generated before the sweep and replayed by all 8 runs of the unit, so `score_s1` exists.
  API-1's stand generator is right-handed, so E2 runs the right-hand smoke cells in both variants. Generalised by amendment 3.

**Protocol amendment 3 (protocol 1.3, before the headline run; `protocol_v1.yaml` `amendments[2]`, bundle hash
`8486c72e342eddea`, `files_hash` `6e35b26166100800`).**
* **Correction** of amendment 1 (d) (recorded in `amendments[2].corrections`; amendment 1's text corrected in place): the C3p
  pilot pressed 2/8 (DR on 0/4, DR off 2/4: only z0.90 y-0.20; the left-hand cell failed `PERCEPTION_FAILED` in both DR-off
  runs), not "DR off 2/2".
* **Generated motion for every "fresh" arm** (`motion_provenance.py`, `candidate_cache.py`, `scripts/eval/precompute_candidates.py`):
  API-2 reads the arm word `fresh` as its bank-first chain (the pilot's fresh arms all executed bank clips), so eval never forwards
  it: `effective_motion(arm, experiment)` gives `generated` (API-2 `motion_source: api1`, stored set), `bank` (arm J; any arm under
  an experiment's `motion_source_override`: E4, whose clips would have to be generated toward each noisy target) or `ik` (G).
  Every generated-motion arm (A, Ab, B, BS, C, D, I, K, L, M, H; `candidate_set: precomputed`) replays ONE stored API-1 live
  K = 8 set per (cell, generation seed, skill) under `runs/M4_candidates/<cell>__g<seed>[__press_button]/`, shared by every arm
  and experiment: stand arms use the request at the seed's spawn (`press_button_stand`), walk-up arms the request at the planned
  standoff stance (`press_button`; open-loop reach planned where the approach should end); selector-S1 arms execute API-1's
  selected clip, H all 8. Stage `CAND` of `run_m4_benchmarks.sh` generates them before E1 (`m4_plan.candidate_units`: right
  104 / 140 requests at 3 / 5 seeds, all 128 / 180, x 133 s + 147 s per process). Preflight refuses a run without its stored
  set, a generated-motion arm without `candidate_set: precomputed`, and stand runs at left-hand cells (API-2's API-1 source is
  right-handed: the `all` variant is refused, 24 / 40 unservable units, until API-2 serves left-hand API-1 clips). Per run:
  `motion_source_eval`, `cand_set_sha16`, `cand_set_skill`, `cand_selected_index`, `cand_request_offset_mm`.
* **Plan vs results** (`reconcile.py`): the analysis reports every run of `_plan.json` as `ok` / `failed` / `excluded` /
  `missing` (placeholder rows for runs without a directory, so `summary.csv` `n` / `n_planned` / `n_missing` count them;
  `reconciliation.csv`, `missing.csv`, `verdict.json` `reconciliation` + `missing_runs`, a report section). The verdict is
  `REFUSED: ...` when missing planned runs exceed `stopping_rules.max_missing_fraction` (0.02, proposed) overall or among the
  verdict's headline rows, when there is no `_plan.json`, or when any completed run's executed clip contradicts its arm
  (`max_provenance_mismatch_fraction` 0; `motion_provenance.csv`). A result whose `config_hash` differs from the plan is stale = missing.
* **API-2 telemetry** (`telemetry.py` layout `api2`, `api2_telemetry.py`, `metrics.contact_stability_metrics` /
  `telemetry_row`): every API-2 run's `<run>/orchestrator/telemetry.npz` gives `tel_*` columns (088 tracking from FK bodies,
  089 pressing wrist vs the reference wrist at API-2's `contact_step`, 090 falls / tilt / foot slip, 091 jitter, press-contact
  stability: press steps, episodes, longest press, force, travel std, tip scatter) and H3's `jitter_rms_jerk` (robot jerk RMS,
  all 29 joints). Columns that are zero by construction without a reference root (mpjpe_g, drift) are dropped. The analysis
  fills them offline for runs recorded before (pilot: 129 of 156 runs have telemetry).
* **E6 / R153 samples**: `sample_ids` (E6 = 10 DreamControl button samples) and `exclude_samples` (s013, s027) in the experiment files.

**GPU packing.** `sweep.yaml` `jobs_per_gpu: 2` (+ `gpu_min_free_mib`, `max_procs: 10`): `launcher.fan_out` keys running jobs by
slot `(gpu, k)`, fills slot 0 of every GPU first, and `RunJobLauncher` passes `AH_GPU_SHARE` / `AH_GPU_MIN_FREE_MIB`
(`SweepConfig.share_env`) to `run_job.sh`, which starts a job only on a GPU whose every compute process is a job of this
checkout (cwd under the repo root and `AH_ROOT` set to it; another project of the same unix user is refused), below the cap
and the memory floor; anything else is exit 3 = busy, backed off for `busy_retry_s`. `--set jobs_per_gpu=1` = idle GPUs only
(also when the shell exported `AH_GPU_SHARE`). A code snapshot is its own checkout: its jobs pack with each other only.
Co-tenancy has not been measured yet: before trusting packed numbers, re-run the `sim_baseline_14` regression 2 per GPU and
compare with the unpacked run (`m4_plan.yaml packed_slowdown` stays 1.0 until then).

**Launch plan** (`m4_plan.py`): `python -m agentic_humanoids.eval.m4_plan --matrix` prints, per variant and seed count, the
stages of `scripts/eval/run_m4_benchmarks.sh` with executed / reused runs, n per arm per DR, GPU hours and a wall-time estimate
(measured per-run times in `configs/experiments/m4_plan.yaml`, jobs chunked as the sweep does, list-scheduled on
`len(gpus) x jobs_per_gpu` processes). `scripts/eval/run_m4_benchmarks.sh --plan --variant right --seeds 5` prints one.

**Runner additions.** `sweep run ... --arms B,D` runs a subset (left-out arms are listed "not run: not selected"); `--reuse-from DIR`
(repeatable) copies finished `ok` runs with the same run id, arm config, unit, seeds, DR, factors, backend and protocol hash from
another experiment dir instead of re-running them (manifest `reused_from`; E3 and ABL reuse E1's arm B). Caution: runs are not
bitwise reproducible across worker processes (pilot: the same B request gave 14.9 / 18.5 / 14.4 mm in three processes), so reuse
means "the same request and seeds", not "the same numbers". `backends.execute_skill.hard_exit: true` ends a worker with
`os._exit(0)` after its summary (the Isaac RTX kit under bwrap does not exit after `close()`); `runtime: {perception_pose: true}`
builds the runtime with `orchestrator.live_perception.make_c3p_runtime` (arm D; run with `--set isolate=bwrap`).
`scripts/eval/run_m4_benchmarks.sh [STAGE ...]` runs CAND -> E1 -> E3 -> E2 -> E4 -> ABL (candidate sets, then sweep + analysis +
figures per stage) in the background (`logs/eval_m4_driver.log`).

**Frozen code (`scripts/eval/snapshot_code.sh`).** Other streams edit the orchestrator / sim / tracking code while sweeps run, and
every worker process imports the code at its own start, so a long sweep silently mixes versions (it happened: the first E1
sweep spanned the contact-rule detector change and the orchestrator reach lead-in fix; discarded, `runs/M4_discarded/`).
`snapshot_code.sh` copies `src/`, `configs/`, `scripts/`, `tests/` into `.snapshots/m4_<hash>/` (hash over `src/` + `configs/`)
and links the data dirs back; the snapshot's own `scripts/eval/run_m4_benchmarks.sh` sets `AH_ROOT` + `PYTHONPATH` to it, so
every launcher and worker imports the frozen copy (run manifests stay `runs/...`-relative). Record the snapshot hash with
the results.

**Failure modes (119-style, `failure_modes.py`, rules `configs/experiments/failure_modes.yaml`).** One label per run, first match
wins: success / infrastructure / out_of_workspace (API-2's 037 refusal before anything moves; still a TARGET_UNREACHABLE result,
success = false) / fall / timeout / approach (closed-loop walk-up stopped outside the reach box) / generation (no clip) / ik (plan
rejected: beyond IK reach, contorted posture, predicted contact error) / executed misses: contact (hand < 30 mm, no press) or the
DOMINANT term of API-2's error split at contact: generation (plan error `predicted_error_mm`), tracking (`tracking_err_mm`, SONIC
joint tracking) or drift (`drift_mm`). Analysis writes `failure_modes.csv` (+ `failure_mode` per run in `runs.csv`) and, per DR,
`summary_by_hand.csv` (the cell's 037 hand; API-2 presses left-hand cells with the right hand today); figures add
`failure_modes_dr<dr>` and use API-2's split in `drift_decomposition`.

**Statistics.** Analysis and verdicts use the protocol's `statistics` block (bootstrap resamples and seed, Wilson confidence, n >= 50),
which is inside the bundle hash, not `configs/eval_gates.yaml`; a test checks that the two files agree.
| Command (env `.envs/sonic/bin/python`) | What it does |
|---|---|
| `-m agentic_humanoids.eval.sweep plan all --profile smoke [--all-features] [--strict] [--out F]` | dry-run expansion: counts per arm / DR, stated-vs-expanded check, blocked arms, out-of-workspace cells |
| `scripts/eval/run_sweep.sh E1 smoke [--gpus 8,2] [--limit N] [--shard i/n] [--required-only] [--set key=val]` | background sweep (logs `logs/eval_sweep_E1_smoke.log`, worker logs `logs/eval_E1_smoke_L<launch>_jNNN.log`, progress `runs/E1_smoke/status.json`) |
| `-m agentic_humanoids.eval.sweep run E1 --profile tiny --backend stub --launcher inline` | CPU-only synthetic sweep (CI); `--launcher local` = subprocess per job without run_job.sh |
| `-m agentic_humanoids.eval.analysis runs/E1_smoke` | analysis + pre-registered verdict (headline DR on, DR off reported too) |
| `scripts/eval/make_figures.sh runs/E1_smoke [--dr all]` | the six 099 figures + results tables, from the analysis tables only |
| `scripts/eval/run_regression.sh [--quick] [--mutate no_height_fix]` | issue-100 suite -> `runs/regression/<UTC stamp>/report.{json,md}`; with `--mutate` the sim check runs on the no-ground-fix re-run and the suite must FAIL |
| `-m agentic_humanoids.eval.regression --launch-sim 8` | starts `scripts/eval/regression_sim.py` (14 DC clips re-tracked in Isaac, with and without the 0.035 m fix) through run_job.sh; outputs `runs/regression/sim/{baseline,no_height_fix}.json` |
| `scripts/eval/build_protocol_cells.py [--check]` | regenerate / check grid v1 (037 `is_reachable`) and grid v2 (API-2's workspace query, amendment 2) |
| `scripts/eval/run_m4_benchmarks.sh [--variant all\|right] [--seeds 3\|5] [--gpus L] [--share 2] [--plan] [STAGE ...]` | M4 headline launch (CAND E1 E3 E2 E4 ABL; `E2C` = alias of CAND), packed `--share` jobs per GPU; `--plan` prints counts + wall-time estimate only |
| `scripts/eval/precompute_candidates.py plan\|run\|launch [--variant V --seeds S \| --exp E --profile P]` | stored API-1 candidate sets of every generated-motion arm: status + estimate / generate (trajgen, one GPU) / start shards on idle GPUs (`precompute_e2_candidates.py` forwards with `--exp E2`) |
| `-m agentic_humanoids.eval.m4_plan [--variant V] [--seeds S] [--matrix] [--json]` | launch plan: runs per stage, n per arm per DR, GPU-h, wall h (packed and unpacked) |
| `scripts/eval/dryrun_m4.sh [GPU_LIST]` | the end-to-end stub dry run of every experiment through run_job.sh |

**RunSpec fields** (stored in `manifest.json["config"]` with factors flattened): `run_id, exp, profile, arm, unit (cell|candidate|sample),
cell, z, y, depth, hand, sample_id, generation_seed, sim_seed (= 1000 + generation seed, same in every arm), dr (on|off), factors
(sigma_cm, noise_axis, candidate_index, joint_noise), backend, config_hash, protocol_hash`. Run ids:
`<arm>__<cell|sample>__g<seed>__dr<on|off>[__ax<axis>][__k<i>][__sig<s>]`. Manifest `seeds = {generation, sim, process}`.

**Run status:** `ok` = completed (a task failure such as ROBOT_FELL / TARGET_UNREACHABLE / TIMEOUT / NO_FEASIBLE_CANDIDATE is a completed run with
`success=false`); `error` = infrastructure; `error` + `excluded` = SIM_ERROR / SERVICE_UNAVAILABLE after one automatic re-run with the same seeds
(084). Crash rate (errors + excluded) / runs > 10 % replaces the verdict by `STOP` (fix and re-run).

**Backends** (`backends/`; add one by subclassing `ArmBackend` and registering it in `backends/base.py:REGISTRY`): `stub` (synthetic,
labelled `synthetic: true`), `execute_skill` (API-2; `adapter: orchestrator` applies the arm switches to the orchestrator's runtime config,
resets the sim per run with the run's sim seed and places the button at the TRUE target; switches API-2 lacks are refused in preflight),
`track_motion` (SONIC tracker for E6 / R153; inputs `runs/E6_inputs/...`, `runs/R153_inputs/...` from 148 / 153).

**Pairing rule:** arms are compared on identical `(cell or sample, generation_seed)` within one DR condition (and factor level); the noise draw of
E4 is `default_rng([spec.seed, generation_seed, crc32(cell)])`, identical in every arm. **Figures** (`figures/`): fixed colour + marker per arm
id (validated 8-slot palette), unreachable cells hatched, n and CI type in every footer, PNG/PDF byte-reproducible; each figure reads
`_analysis/runs.csv` / `dr_<dr>/summary.csv` only (tracking example: a run's telemetry). **Regression** (issue 100): to refresh a fixture value,
re-measure it and edit `configs/eval_regression.yaml` (expected value + source); skipped checks are reported as skipped, never as passes.
`offline_baseline_14` is a METRIC-CODE regression only (it re-reads the recording that defined its expected value); adapter/tracking
regressions are caught by `sim_baseline_14` (the 14 clips re-tracked in Isaac; measured 21.226 mm, 0 falls vs 21.23 expected) and the
`no_height_fix` mutation makes the suite fail (measured: 14/14 falls).

## Files
| File | Purpose |
|---|---|
| `telemetry.py` | `Telemetry` dataclass; loaders for the sim layout (`runs/sim/*/telemetry.npz`), the foundation layout (`schemas.telemetry`), API-2's recorder (`<run>/orchestrator/telemetry.npz`, bodies by numpy FK, reference at the measured pelvis) and the compat SONIC recording (`traj.npz`, split per motion, joints re-ordered to MuJoCo order) |
| `metrics.py` | 088 `tracking_metrics`, 089 `ee_metrics`, 090 `stability_metrics`, 091 `jitter_metrics`, T1 `reference_quality`, press `contact_stability_metrics`, `evaluate_run`, `flatten_metrics`, `telemetry_row`, `to_execution_metrics` |
| `api2_telemetry.py` | amendment 3: `run_telemetry_metrics(run_dir)` (`tel_*` + `jitter_rms_jerk` of one API-2 run), `enrich_rows` (analysis, offline) |
| `motion_provenance.py` | amendment 3: `effective_motion(arm, experiment)` (generated / bank / ik + API-2's word), `provenance_mismatch` |
| `reconcile.py` | amendment 3: plan vs results (`reconcile`, `placeholder_rows`, `reconciliation_table`, `missing_fraction`) |
| `latency.py` | 092 `latency_rows`, `latency_summary` (reads recorded `timings`; times nothing) |
| `stats.py` | 098 `wilson_interval`, `bootstrap_ci`, `cluster_bootstrap_ci`, `summarize`, `paired_compare`, `paired_proportion_diff`, `rule_of_three_upper` |
| `gates.py` | T1/T2/T3 gate evaluation: `evaluate_gates`, `tier_verdicts`, `GateResult` |
| `aggregate.py` | run dirs -> rows -> `summary.csv/md`, `paired.csv`, `failures.csv`; CLI `python -m agentic_humanoids.eval.aggregate <exp_dir>` |
| `report.py` | markdown tables (`md_table`, `gate_table_md`, `summary_md`, `regression_md`) |
| `config.py` | pydantic view of `configs/eval_gates.yaml` (`load_eval_config`) |
| `protocol.py` | 084/117: `Protocol`, `CellsFile`, `ExperimentCfg`, `load_protocol`, `load_cells(protocol, profile)`, `cells_file_for`, `load_experiment_cfg`, `bundle_hash`, `amendment_files_hash` |
| `grid.py` | amendment 2: `classify_cell`, `api2_queries` (API-2's `workspace_verdict`, stand + walk-up), `STANCE_MARGIN_M`, `spread` |
| `candidate_cache.py` | amendments 2-3: `nominal_request(..., skill)`, `entry_dir`, `entry_status`, `units_for`, `CachedApi1Client` (stored API-1 sets per (cell, seed, skill), shared by all generated-motion arms) |
| `m4_plan.py` | M4 launch stages (CAND first), run counts, API-1 requests and wall-time estimate (`stages`, `sweep_pairs`, `candidate_units`, `estimate`, `makespan`, `profiles_for`; CLI) |
| `arms.py` | 097: `ArmConfig`, `load_arms`, `blocked_reason` (feature probes, no imports) |
| `expand.py` | 094 step 1: `RunSpec`, `Plan`, `expand`, `shard`, `make_run_id` |
| `sweep_config.py` | `SweepConfig` (`configs/experiments/sweep.yaml`), `runs_root` |
| `rundir.py` | run-dir lifecycle: `start_run`, `finish_run`, `completed_ok`, `reset_partial`, `rebuild_index`, `status_counts`; restart safety: `claim_run`, `release_claim`, `live_claims`, `register_worker`, `live_workers` |
| `worker.py` | one job in one process: resume, claim, timeout (`RunTimeout`, a `TimeoutError`), re-run-on-excludable, classification (`execute_one`, `run_job`, `process_seed`) |
| `launcher.py` | GPU fan-out: `fan_out` (slots `(gpu, k)`, `jobs_per_gpu`), `RunJobLauncher` (run_job.sh, env incl. `AH_GPU_SHARE`), `LocalLauncher`; `LaunchResult.pid`, `JobOutcome.slot` |
| `sweep.py` | CLI `plan / run / worker / status`, `run_sweep`, `build_jobs`, `next_launch`, orphan wait/refuse |
| `noise_study.py` | 096 checks: `monotonicity` (success vs sigma per series), `boundary_vs_037`, `grid_neighbours` |
| `backends/` | `base.py` (contract, registry), `stub.py`, `execute_skill_backend.py` (API-2), `orchestrator_adapter.py`, `track_motion.py` (054) |
| `noise.py` | 095: `NoiseSpec`, `apply_target_noise`, `apply_depth_noise`, `apply_extrinsic_noise`, `rng_for` (pairing) |
| `selection_replay.py` | 151: best-of-K replay (`select`, `replay`, `selection_summary`, `paired_selector_diff`, `spearman`, `score_correlations`) |
| `verdicts.py` | 117 decision rules H1-H4 (`verdict_h1..h4`, `apply_verdict`, `permutation_p_spearman`) |
| `analysis.py` | 098 on a sweep dir: DR split (headline first), all pairs, exclusions, out-of-workspace, plan vs results, motion provenance, verdict (+ amendment-3 refusals), `report.md`; CLI |
| `figures/` | 099: `style.py` (palette, deterministic save), `plots.py` (6 figures + `results_table.{md,tex}`; the tracking example reads API-2's `<run>/orchestrator/telemetry.npz`, the heatmap the profile's grid), CLI `python -m agentic_humanoids.eval.figures` |
| `regression.py` | 100: checks + `report.{json,md}`; CLI `python -m agentic_humanoids.eval.regression [--quick] [--mutate no_height_fix] [--launch-sim GPU]` |
| `failure_modes.py` | 119-style first-pass failure labels (`classify`, `label_rows`, `failure_table`); rules in `configs/experiments/failure_modes.yaml` |
| `../../../scripts/eval/run_m4_benchmarks.sh` | the M4 benchmark driver: E1 -> E3 -> E2C -> E2 -> E4 -> ABL (sweep + analysis + figures), packed, background, `logs/eval_m4_driver.log` |
| `../../../scripts/eval/regression_sim.py` | sim part of 100 (Isaac, run through run_job.sh): 14 DC clips with / without the 0.035 m ground fix |

## Definitions (SONIC code lines read in this repo)
* `mpjpe_g`: per-body world distance, mean over the 14 bodies (`smpl_eval.py:71`). `mpjpe_l`: after subtracting the pelvis (body 0) from both sets, translation only (`:77-81`).
  `mpjpe_pa`: Procrustes with scale (`:98-118`, bit-identical to `smpl_sim.p_mpjpe` on identical arrays).
* Subsets `vr_3points`, `legs`, `other_upper_bodies`, `foot` are computed inside the subset, so the subset's first body is its root (`vr_3points` is torso-relative): `im_eval_callback.py:553-640`.
* `vel_dist` / `accel_dist`: mean-over-bodies norm of the 1st / 2nd difference of (robot - reference), mm per frame / frame^2; the per-run value is the sum divided by the frame count N (SONIC's convention, copied).
* Per-run value = mean over frames; averaging over runs is the caller's choice (macro per clip or micro weighted by `n_frames`; SONIC's `eval/success/*` is micro).
* End effector (089), with `p` the hand marker (wrist link, optionally plus a rigid offset in the wrist frame), `tgt` the target (default: the reference hand at contact):
  `e_world = p_rob - tgt`, `drift = pelvis_rob - pelvis_ref`, `local = (p_rob - pelvis_rob) - (p_ref - pelvis_ref)`, `gen = p_ref - tgt`, and `e_world = drift + local + gen` exactly.
  `local` in world axes is the "pelvis-relative" error of `experiment.md`; `ee_err_pelvis_at_contact_mm` rotates each hand into its own pelvis frame when quaternions exist.
  With a press normal `n` (pointing into the button) the error is split into a signed along-normal part (negative = under-reach) and a lateral part. Worked example (Button_Press_0, compat run, grab frame 260):
  world 690.0 mm = drift 691.1 mm (pelvis moved 0.69 m) + local 21.5 mm (what the arms did) + gen 0.
* Stability (090): fell = pelvis z < 0.45 m or tilt > 45 deg continuously for more than 0.2 s (same defaults as the 058 guard; configurable); `terminated_early` is SONIC's own flag, reported separately;
  gate metric `fell_int = fell or terminated_early`. Foot slip = horizontal path of a robot ankle while the reference ankle is in stance and the robot ankle is low; unintended step = robot ankle lifted 3 cm above its stance height while the reference ankle is in stance.
  Stance = reference ankle z below the run's minimum reference ankle z + 3 cm and slower than 0.1 m/s (a proposal; the absolute 0.05 m of the spec fails on crouching clips).
* Jitter (091): `rms(accel)/rms(vel)` (1/s, finite differences; the T1 smoothness gate), max joint speed, Savitzky-Golay jerk RMS (window 9, order 4, interior samples only), Welch PSD ratio above 5 Hz, per joint group, for reference and executed, plus `jitter_added`.
* Statistics (098): Wilson 95 % for rates; percentile bootstrap, 10 000 resamples, seed 20261123; cluster bootstrap over clips; paired differences with bootstrap CIs and Wilcoxon p.

## Telemetry contract (what the loaders accept)
| Layout | Key fields | Notes |
|---|---|---|
| sim (`runs/sim/*/telemetry.npz`) | `t, q_ref, q, root_pos, root_quat(wxyz), bodies_pos (T,30,3)+body_names, ref_bodies_pos (T,14,3)+cmd_body_names, bodies_quat, ref_bodies_quat, button_travel, valid, terminated, frame, joint_names` | validated on `open_loop_v1` (6 clips) |
| foundation (`schemas.telemetry.TELEMETRY_KEYS`) | `time_s, robot_q, ref_q, robot_root_pos/quat, ref_root_pos/quat, robot_body_pos, ref_body_pos (T,14,3), terminated` | the body arrays are optional in the spec but required here; tracking's recorder must write them |
| api2 (`<run>/orchestrator/telemetry.npz`) | `step, time_s, segment, root_pos, root_quat, q, q_ref, q_tracker, hand_tip (T,2,3), wrist_pos/quat, button_travel, button_force, pressed, terminated, body_names, button_pos, button_yaw` | no body positions and no reference root: bodies = numpy FK (`adapter.fk`, reproduces the recorded wrists to < 0.1 mm), reference posed at the measured pelvis (`meta.reference_root = robot`); `frame` = recorder row (API-2's `contact_step`); `q_ref` required |
| compat (`traj.npz`) | `robot_q, ref_q (S,N,29), robot_body, ref_body (S,N,14,3), motion_ids, frame, terminated, motion_keys` | joints are in Isaac Lab order and are re-ordered by name; no quaternions, so no tilt |

## Example
```python
from agentic_humanoids.eval.telemetry import load_compat_traj
from agentic_humanoids.eval.metrics import evaluate_run, flatten_metrics, to_execution_metrics
from agentic_humanoids.eval.gates import evaluate_gates
from agentic_humanoids.eval.report import gate_table_md

t = load_compat_traj("runs/compat_investigation/experiment/run2_unlocked/traj.npz",
                     keys=["F29__dc_Button_Press_0_n"])["F29__dc_Button_Press_0_n"]
ev = evaluate_run(t, contact_frame=260)                     # contact_frame: 50 Hz motion frame of the reference contact
ev["tracking"]["mpjpe_l_mm"], ev["ee"]["ee_err_world_at_contact_mm"], ev["ee"]["ee_err_pelvis_at_contact_mm"]
# (15.95, 690.02, 21.47)
to_execution_metrics(ev)    # keys of ExecutionResult.metrics: mpjpe_l_mm, mpjpe_g_mm, ee_err_world_mm_at_contact, ee_err_pelvis_mm, min_ee_target_dist_mm, fell, duration_s
rows = [flatten_metrics(ev, {"pressed": True})]             # one flat row per run; add detector fields (pressed, unintended_contacts, commanded_penetration_mm)
print(gate_table_md(evaluate_gates(rows)))                  # T1/T2/T3 table; gates that cannot be decided say NOT_EVALUATED / INSUFFICIENT_N
```

## Gating semantics
A gate looks at the runs whose key matches `applies` (and not `exclude`), skips runs that lack the metric or fail `requires` (e.g. commanded penetration >= 15 mm), then either checks every run (`stat: value`) or reduces first
(mean, median, p90, p95, max, min, rate, wilson_lower). Fewer than `min_n` runs gives `insufficient_n` (T3 needs 50). Gates marked `provisional` are shown but never decide the tier verdict. Nothing is silently skipped or counted as a pass.

## Example (sweep, synthetic)
```python
from agentic_humanoids.eval.sweep import run_sweep
from agentic_humanoids.eval.analysis import analyze
st = run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir="/tmp/e3", quiet=True)
st["counts"]                    # {'ok': 16, 'pending': 0}
analyze("/tmp/e3")["verdict"]["hypothesis"]   # 'H3'  (numbers are SYNTHETIC with the stub backend)
```

## Run
```bash
.envs/sonic/bin/python -m pytest tests/unit/test_eval_*.py tests/contract/test_eval_regression.py --doctest-modules src/agentic_humanoids/eval -q   # also in .envs/trajgen (figures need matplotlib: sonic only)
.envs/sonic/bin/python scripts/eval/m4_metrics.py       # regression note: internal/results/phase4_M4_metrics.md, numbers in runs/eval/m4/results.json
```

## Known limits
* GPU packing (2 sweep jobs per GPU) is unit-tested and smoke-tested with stub jobs only; its effect on run time and on outcomes
  (co-tenancy) is not measured yet, so the packed wall-time estimate is a lower bound.
* Generated motion exists for right-hand stand targets only (API-2's `Api1Source`); the `all` grid variant is refused at preflight
  until API-2 serves left-hand API-1 clips (request in `internal/Docs/memory/orchestrator.md`). E4 runs on the motion bank (override).
* API-2 telemetry has no reference root: `tel_*` tracking / hand columns are pelvis-frame (local) only; world-frame EE error and
  drift come from API-2's own metrics and the true-target recompute.
* E2: API-2 maps `candidate_index` i to the i-th candidate FILE API-1 stored; when API-1 drops a candidate (no npz), later
  indices shift (request filed with the orchestrator). `entry_status` reports sets with fewer than K files.
* The headline M4 benchmarks have not been run yet (pilot runs only on GPU, `internal/results/phase4_M4_pilot.md`); before that the
  runner was dry-run with the stub backend and with the orchestrator's kinematic fake runtime only
  (`internal/results/phase4_M4_dryrun.md`). E2/E3/E6/R153 and the L/M/D/E/F/G/H/J arms are refused until their executors expose the switches
  (see eval memory "Requests"). SONIC's startup DR is drawn once per worker process (a distinct, recorded `process_seed` per process;
  about 12 runs share one draw), not per run.
* The true-target EE recompute needs `runtime.sim.recorder` and API-2's `contact_step`; API-2 picks that step as the closest tip-to-REQUEST-target
  step in a window, so under noise "at contact" is API-2's definition.
* `aggregate.py` expects `manifest.json / result.json / metrics.json` per run dir (field lookup rules in its docstring); no parquet output (no pyarrow in the trajgen env).
* Press normal from the compat data is a proxy (reference hand motion), not the real button normal; T1 lateral/penetration gates need a real `target_world` and button geometry and are `NOT_EVALUATED` otherwise.
* Foot-sole-at-z=0 (T1) is not implemented (needs the ankle-to-sole offset); contact metrics 093 (forces, unintended contacts) are not implemented here: `unintended_contacts` must be supplied by the sim detector.
