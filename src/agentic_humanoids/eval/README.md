# eval — metrics, statistics, gates, experiment protocol + sweep runner, analysis, figures, regression

**Env:** any (`.envs/trajgen` py3.10 and `.envs/sonic` py3.11 both tested). Pure numpy + pydantic + pyyaml (scipy only for the optional Wilcoxon p; pandas not used).
**GPU:** none in this package's own code. The metric/analysis/figure code reads files only; the **sweep runner** (issue 094) launches
worker processes, one GPU each, through `scripts/remote/clifford/run_job.sh` and calls the executors (API-2 / SONIC tracker) there.
Configs: `configs/eval_gates.yaml` (thresholds, statistics, T1/T2/T3 gates), `configs/experiments/` (protocol, cells v1/v2, experiments, arms,
noise, runner settings, `failure_modes*.yaml`, `press_verify.yaml`, `m4_plan.yaml`, `post_hoc/`), `configs/eval_regression.yaml` (regression suite),
`configs/eval/results_doc.yaml` (results write-up). Nothing numeric is hard-coded in code.

## Experiment infrastructure (M4: issues 084, 117, 094, 095, 097, 098, 099, 100, E1-E6, 153)
Protocol + pre-registration: `configs/experiments/protocol_v1.yaml` and the experiment files below; results: [M4 headline runs](#m4-headline-runs-e1-e4-abl).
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
   figures.make_all -> _figures/<figure>_dr<dr>[_<factor level>].png|pdf + results_table_dr<dr>.{md,tex}
```

**Restart safety.** Workers started by `run_job.sh` (`nohup setsid`) outlive a killed launcher. A restarted `sweep run` lists the processes
registered in `<exp_dir>/_workers/` that are still alive (pid + host + /proc start time) and waits for them (`--orphans wait`, default) or
exits 2 (`--orphans refuse`); a worker claims each run exclusively (`<exp_dir>/_claims/<run_id>.json`, `O_EXCL`), so a run never executes
twice at once and a partial dir held by a live process is never deleted; a claim of a dead process is taken over. New launches get new
job ids, so job, status and log files are never shared.

**DR draws.** Each job gets `process_seed` = a hash of (experiment, process key, its run ids): distinct per worker process, reproducible
for the same job, passed to the runtime/tracker as `seed`, and recorded in every run manifest as `seeds.process`. With DR on, tracking
re-draws every startup DR term at each reset from the run's seed (`configs/tracking.yaml` `dr_per_reset: true`), so no run uses the
per-process startup draw. The per-run reset seed is `sim_seed` = 1000 + generation seed (same in every arm). Runs record the seed but not
the draw itself, so "the same draw in every arm" follows from the shared `sim_seed` and is not stored per run.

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
  ahead, so the robot is commanded to walk ~1.15-1.2 m to the 0.45 m standoff first (issue 146: arm A must show the 150-690 mm
  drift regime). Measured in E1: SONIC covers a median 0.56 m (0.21-1.01 m) of it and presses from about 0.6 m short of the
  standoff (138/140 runs); that shortfall is arm A's world error.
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
  **Stale sets.** `runs/M4_candidates` is shared by every code snapshot, so `entry_status` reports state `stale` (`ok`
  False, the reason names the mismatch) when `entry.json`'s request (ignoring `options.out_dir`) differs from
  `nominal_request_for(cell, seed, k=k, skill=skill)` now; when the recorded API-1 `config_hash` (`result.json` provenance, else
  `entry.json`) differs from `motiongen.api.expected_config_hash(request)` now; when the recorded `hint_files_sha16` (the
  bytes of the hint-calibration files the request read, which the config hash only names) differs from
  `motiongen.api.hint_files_sha16(request)` now; or when either is not recorded. CAND's skip filter, the sweep preflight
  and `CachedApi1Client` all use `entry_status`: CAND regenerates stale sets (moving the unit's previous attempt to
  `<unit>.prev`, one kept per unit), the preflight refuses them. `entry.json` records `config_hash`, `hint_files_sha16`
  and `code_snapshot` (`AH_CODE_SNAPSHOT`, else the `SNAPSHOT.json` id); `CachedApi1Client.last_info` adds `config_hash`;
  `plan` notes stale sets and counts them in "to generate". A stored set has ONE K: `units_for` raises when arms that
  share a unit ask for different `num_candidates`.
* **Plan vs results** (`reconcile.py`): the analysis reports every run of `_plan.json` as `ok` / `failed` / `excluded` /
  `missing` (placeholder rows for runs without a directory, so `summary.csv` `n` / `n_planned` / `n_missing` count them;
  `reconciliation.csv`, `missing.csv`, `verdict.json` `reconciliation` + `missing_runs`, a report section). The verdict is
  `REFUSED: ...` when missing planned runs exceed `stopping_rules.max_missing_fraction` (0.02, proposed) overall or among the
  verdict's headline rows, when there is no `_plan.json`, or when any completed run's executed clip contradicts its arm
  (`max_provenance_mismatch_fraction` 0; `motion_provenance.csv`). A result whose `config_hash` differs from the plan is stale = missing.
* **API-2 telemetry** (`telemetry.py` layout `api2`, `api2_telemetry.py`, `metrics.contact_stability_metrics` /
  `telemetry_row`): every API-2 run's `<run>/orchestrator/telemetry.npz` gives `tel_*` columns (088 tracking from FK bodies
  in the pelvis frame, which is not SONIC's `mpjpe_l` (see Definitions), 089 pressing wrist vs the reference wrist at API-2's
  `contact_step`, 090 falls / tilt / foot slip, 091 jitter, press-contact stability: press steps, episodes, longest press,
  force, travel std, tip scatter) and H3's `jitter_rms_jerk` (robot jerk RMS, all 29 joints). Columns that are zero by
  construction without a reference root (mpjpe_g, drift) are dropped. The analysis
  fills them offline for runs recorded before (pilot: 129 of 156 runs have telemetry).
* **E6 / R153 samples**: `sample_ids` (E6 = 10 DreamControl button samples) and `exclude_samples` (s013, s027) in the experiment files.

**GPU packing.** `sweep.yaml` `jobs_per_gpu: 2` (+ `gpu_min_free_mib`, `max_procs: 10`): `launcher.fan_out` keys running jobs by
slot `(gpu, k)`, fills slot 0 of every GPU first, and `RunJobLauncher` passes `AH_GPU_SHARE` / `AH_GPU_MIN_FREE_MIB`
(`SweepConfig.share_env`) to `run_job.sh`, which starts a job only on a GPU whose every compute process is a job of this
checkout (cwd under the repo root or one of the data dirs its top-level links point to, and `AH_ROOT` set to it; another
project of the same unix user is refused; a snapshot's own SONIC job running under its `runs/` or `submodules/` link
counts as the snapshot's job), below the cap
and the memory floor; anything else is exit 3 = busy, backed off for `busy_retry_s`. `--set jobs_per_gpu=1` = idle GPUs only
(also when the shell exported `AH_GPU_SHARE`). A code snapshot is its own checkout: its jobs pack with each other only.
Co-tenancy is measured: the `sim_baseline_14` regression from the frozen code took 538 s alone and 752 / 765 s with two jobs
on one GPU (`m4_plan.yaml packed_slowdown: 1.41`), with identical outcomes per clip (mean mpjpe_l 21.226 mm, 0 falls).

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
`snapshot_code.sh` copies `src/`, `configs/`, `scripts/`, `tests/`, `schemas/` and `pyproject.toml` into `.snapshots/m4_<hash>/`
(`<hash>` over every copied file, so a change in any of them gives a new name) and links the data dirs back. It builds in
`m4_<hash>.partial.<pid>/` (removed on failure), writes `SNAPSHOT.json` last (`id`, `hash`, `trees`, `parent_git_sha` /
`parent_git_dirty` = the repo's HEAD and dirty flag at snapshot time, `created_utc`) and renames it into place; an existing
`m4_<hash>/` is reused only when complete and unmodified, anything else there is refused. The snapshot's own
`scripts/eval/run_m4_benchmarks.sh` sets `AH_ROOT` + `PYTHONPATH` to it (every launcher and worker imports the frozen copy;
run manifests stay `runs/...`-relative) and exports `AH_CODE_SNAPSHOT` (the id). Run manifests record it as `code_snapshot`
(`null` outside a snapshot), with the recorded parent `git_sha` / `git_dirty` instead of git's answer for the parent's
current worktree.

**Failure modes (119-style, `failure_modes.py`, rules `configs/experiments/failure_modes.yaml`).** One label per run, first match
wins: success / infrastructure / out_of_workspace (API-2's 037 refusal before anything moves; still a TARGET_UNREACHABLE result,
success = false) / perception (`PERCEPTION_FAILED`) / fall / timeout / approach (closed-loop walk-up stopped outside the reach
box) / generation (no clip) / ik (plan rejected: outside the reachable set from the measured stance, beyond IK reach, contorted
posture, predicted contact error) / executed misses: contact (hand < 30 mm, no press) or the DOMINANT term of API-2's error
split at contact: generation (plan error `predicted_error_mm`), tracking (`tracking_err_mm`, SONIC joint tracking) or drift
(`drift_mm`). Analysis writes `failure_modes.csv` (+ `failure_mode` per run in `runs.csv`) and, per DR, `summary_by_hand.csv`
(the cell's 037 hand; API-2 presses left-hand cells with the right hand today); figures add `failure_modes_dr<dr>` and use
API-2's split in `drift_decomposition`.

The rule table has two versions (`rules_version`): v1, frozen in `failure_modes_v1.yaml`, labelled every M4 analysis; v2
(the live file, thresholds unchanged) adds the `perception` label and the `out_of_reach` reason, which v1 left as `other`.

**Pooled failure report (`failure_report.py`, `scripts/eval/failure_report.py`).** Re-labels the runs of several experiments
from their `_analysis/runs.csv` with v1 and v2. It first checks that v1 reproduces the stored labels, then writes these
outputs to `runs/failure_analysis/`:

* the named share per experiment and pooled, with each copied run counted once;
* a per-arm histogram;
* a threshold sensitivity table (each threshold ×0.75 and ×1.25);
* 119's original executed-miss rule next to the dominant-term rule;
* success vs API-2's `mpjpe_l_mm`, per experiment and within each arm and DR setting;
* a blind-review packet: `review/` holds the plots and no labels, and `review_key.csv` sits outside it.

`score --answers` reports a reviewer's agreement and confusion matrix. Results for E1-E4 and ABL are under "M4 failure modes"
below.

**Statistics.** Analysis and verdicts use the protocol's `statistics` block (bootstrap resamples and seed, Wilson confidence, n >= 50),
which is inside the bundle hash, not `configs/eval_gates.yaml`; a test checks that the two files agree.
| Command (env `.envs/sonic/bin/python`) | What it does |
|---|---|
| `-m agentic_humanoids.eval.sweep plan all --profile smoke [--all-features] [--strict] [--out F]` | dry-run expansion: counts per arm / DR, stated-vs-expanded check, blocked arms, out-of-workspace cells |
| `scripts/eval/run_sweep.sh E1 smoke [--gpus 8,2] [--limit N] [--shard i/n] [--required-only] [--set key=val]` | background sweep (logs `logs/eval_sweep_E1_smoke.log`, worker logs `logs/eval_E1_smoke_L<launch>_jNNN.log`, progress `runs/E1_smoke/status.json`) |
| `-m agentic_humanoids.eval.sweep run E1 --profile tiny --backend stub --launcher inline` | CPU-only synthetic sweep (CI); `--launcher local` = subprocess per job without run_job.sh |
| `-m agentic_humanoids.eval.analysis runs/E1_smoke` | analysis + pre-registered verdict (headline DR on, DR off reported too) |
| `scripts/eval/make_figures.sh runs/E1_smoke [--dr all]` | the six 099 figures + results tables, from the analysis tables only; one set per DR condition (`*_dron`, `*_droff`), E4 heatmaps one per factor level |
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
`_analysis/runs.csv` / `dr_<dr>/summary.csv` only (tracking example: a run's telemetry). Outputs:
* Every output of one DR condition ends in `_dr<dr>`: `success_heatmap_dron.png`, `results_table_dron.{md,tex}`,
  `tracking_example_dron.png` (arm B's first run at that DR; E4 picks `B__..__dron__axiso__sig0`), and so on. `--dr all` therefore
  keeps both conditions, and a single-DR run (`--dr on`, e.g. `E2_m4hr`, `E4_m4hr`: profile `m4hr` is DR on only) writes only its
  own files.
* The success heatmap is never pooled over factor levels. It is drawn once per level of the factors the analysis groups by (the
  factor columns of `dr_<dr>/summary.csv`), named with the run-id tokens of the level: E4 gives `success_heatmap_dr<dr>_ax<axis>_sig<s>`
  (`m4hr`: `_axiso_sig0`, `_sig1`, `_sig2`, `_sig4`, `_sig8`; n = 100 runs each). `_axiso_sig0` is the analysis's baseline level
  (`E4.yaml` `monotonic.baseline_level`, used by `boundary_037.csv`) and is shared by both noise series. Every level's figure has
  the same arm columns. Experiments without grouping factors (E1, E3, ABL; E2 pools `candidate_index` like its summary) get one
  `success_heatmap_dr<dr>`. Only factors registered in `expand.FACTOR_ABBREV` (their run-id token) are recognised, so a new group
  factor must be added there, or the heatmap pools its levels; a unit test checks the `analysis.group_factors` of every
  experiment in the protocol.
* Heatmap titles are wrapped to the figure width (constrained layout keeps title, panels, colour bar and footer apart), so the
  one-arm (E2) and two-arm (E3, E4, ABL) figures are not clipped.

**Regression** (issue 100): to refresh a fixture value,
re-measure it and edit `configs/eval_regression.yaml` (expected value + source); skipped checks are reported as skipped, never as passes.
`offline_baseline_14` is a METRIC-CODE regression only (it re-reads the recording that defined its expected value); adapter/tracking
regressions are caught by `sim_baseline_14` (the 14 clips re-tracked in Isaac; measured 21.226 mm, 0 falls vs 21.23 expected) and the
`no_height_fix` mutation makes the suite fail (measured: 14/14 falls).

## M4 headline runs (E1-E4, ABL)

One launch from code snapshot `m4_908ee7322708` (protocol bundle `8486c72e342eddea`, protocol status draft), 0 crashes and 0
missing runs in every experiment. Success = API-2's live contact detector (headline); the offline geometric press check is
reported next to it in every `report.md` and gives the same verdicts in E1-E4.

| Exp (issue, hypothesis) | Arms | Profile, runs | Pre-registered verdict (DR on) | Headline numbers (DR on) |
|---|---|---|---|---|
| E1 (146, H1) | A, Ab, B, BS | `m4r5`: 14 right-hand cells x 5 seeds x DR on/off, 560 | supported | success A 0/70, Ab 29/70, B 35/70, BS 60/70; world EE error at contact, paired B - A: median -542 mm [-557, -524] |
| E3 (147, H3) | B (from E1), G | `m4r5`, 280 | success non-inferiority supported; naturalness not supported | B 35/70 vs G 28/70, diff +0.10 [-0.057, 0.257] |
| E2 (151, H2) | H (all 8 candidates of a unit) | `m4hr`: 10 right-hand cells x 5 seeds, DR on, 400 | not supported | at K = 8: random feasible pick 0.423 vs pre-IK contact-error ranking (`score_s2`) 0.400, diff -0.023 [-0.099, 0.051] |
| E4 (096, H4) | A, B | `m4hr`, isotropic sigma 0/1/2/4/8 cm, motion bank, 500 | inconclusive (A is 0/50 at every sigma, so its trend is undefined) | B 0.58 / 0.42 / 0.28 / 0.20 / 0.08, Spearman rho -0.37, permutation p 1e-4; B >= A at every sigma |
| ABL (118) | B (from E1), D | `m4r5` on the 10 smoke cells, 200 | descriptive | B 23/50 vs D 21/50, paired diff -0.04 [-0.14, 0.06]; D: 9/50 PERCEPTION_FAILED with DR on, 1/50 with DR off |

**Reading E1 / E4.** The walk-up arm A presses from about 0.6 m short of its standoff (above), while B, BS, D and G stand in
place at the standoff (`press_button_stand`). B - A therefore mixes stance with the loop; B - Ab isolates re-grounding (E1, DR on:
+8.6 points) and BS - B the arm servo (+35.7 points); standing instead of walking, open loop (Ab - A), is +41.4 points. The
post hoc E1W (below) closes the loop after the walk-up.

**E1W (post hoc, descriptive; 146).** Bw (C3) and BSw (C3+S2) send arm A's walk-up request closed loop on E1's 70 DR-on units
and A's stored candidate sets; A, B and BS are E1's runs, copied (350 runs, 0 errors, snapshot `m4_83fb07d6c2de` = E1's plus
eval-only files).

| arm | success (Wilson 95 %) | walk stop from standoff, median | refused before the reach | success of executed reaches |
|---|---|---|---|---|
| A (open-loop walk-up) | 0/70 [0, 0.052] | 0.597 m | 0 | 0/70 |
| Bw (walk-up, C3) | 26/70 [0.268, 0.489] | 0.076 m | 20 | 26/50 |
| BSw (walk-up, C3+S2) | 48/70 [0.570, 0.782] | 0.072 m | 15 | 48/55 |
| B / BS (stand, from E1) | 35/70 / 60/70 | - | 9 / 9 | 35/61 / 60/61 |

* Closing the loop partly recovers the walk-up: re-planned walks (2-4 per executed run) stop a median 7 cm from the standoff, and paired
  success vs A is +0.371 [0.257, 0.486] (Bw) and +0.686 [0.571, 0.800] (BSw).
* Walking up first still costs 13-17 points vs pressing in place: Bw - B -0.129 [-0.243, -0.014], BSw - BS -0.171
  [-0.314, -0.029]. Most of it is plans refused after the walk (18 Bw and 12 BSw units executed standing but were refused
  after walking), led by `TARGET_CORRECTION_TOO_LARGE`: the needed IK correction lands just over the orchestrator's
  0.25 m cap (`ik_max_correction_m`; 0.25-0.35 m in these runs).
* The walk-up takes 29.6 s of simulated time to the press (median) vs 7.5 s standing.

Outputs: `runs/E1W_m4hr/_analysis/`, `runs/E1W_m4hr/_figures/`, and new-run-only v2 failure labels and timing in
`runs/failure_analysis_E1W/`, `runs/timing_analysis_E1W/`.

```bash
scripts/eval/run_m4_benchmarks.sh --variant right --seeds 5 --gpus <ids> [CAND E1 E3 E2 E4 ABL]   # GPU, idle GPUs only, from a code snapshot
.envs/sonic/bin/python -m agentic_humanoids.eval.analysis runs/E1_m4r5 [--out <dir>]                # CPU; -> runs/E1_m4r5/_analysis/
scripts/eval/make_figures.sh runs/E1_m4r5 --dr on                                                  # CPU; -> runs/E1_m4r5/_figures/*_dron.*
```
Outputs per experiment: `_analysis/{report.md, verdict.json, analysis.json, runs.csv, failure_modes.csv, success_definitions.csv}`
(+ `selection.csv` for E2, `monotonicity.csv` for E4), figures and `results_table_dr<dr>.{md,tex}` in `_figures/` (E4: one heatmap
per sigma level).

### M4 failure modes

`scripts/eval/failure_report.py build` over E1-E4 and ABL: 1,700 distinct runs (E3's and ABL's arm B are copies of E1's B
and are counted once), 1,098 failures. A failure excludes successes and the 19 out-of-workspace refusals. Re-labelling with
v1 reproduces all 1,940 stored labels.

* **Named share.** Pooled: v1 95.6 %, v2 100 %. Per experiment, v1 ranges from 83.5 % (ABL) to 100 % (E4).
  * v1's 48 `other` runs: 10 `PERCEPTION_FAILED` (ABL, arm D) and 38 `out_of_reach`.
  * The 38 `out_of_reach` runs come from three stored API-1 candidate sets, all with generation seed 1. Every arm that
    replays one of these sets fails in the same way: 18 runs in E1, 16 in E2 and 4 in ABL's arm D.
  * API-1's reachable-set gate placed these requests 0.1-8.6 mm outside the right arm's workspace. API-2's own 037 check,
    which queries a different point (example: (0.373, -0.165, 1.0) vs API-1's (0.400, -0.161, 1.0)), had passed with a
    1.1-4.7 cm margin. Near the workspace boundary the two gates disagree (Known limits).
* **Categories (v2, pooled):**

  | Category | Share of failures |
  |---|---|
  | tracking | 46.4 % |
  | drift | 33.8 % |
  | generation | 10.8 % |
  | ik | 7.9 % |
  | perception | 0.9 % |
  | contact | 0.1 % |

* **Threshold sensitivity.** Scaling one threshold by 0.75 or 1.25 changes at most 9 labels (0.8 %). The change comes from
  `contact_mm` at 37.5 mm, which moves 8 tracking runs and 1 generation run to contact. The other thresholds only change
  the `_small` suffix of rule ids.
* **119's original executed-miss rule.** It agrees with the dominant-term rule on 559 of 883 executed misses (63.3 %).
  * 267 runs that the dominant-term rule calls drift, 119's rule calls tracking. All of them are arm A, the open-loop
    walk-up (117 in E1, 150 in E4).
  * In those runs the pelvis is off by a median 588 mm (10th-90th percentile 382-687 mm), and the pelvis-frame hand error
    is a median 85 mm, above 119's 50 mm bar.
  * This is why v1 replaced 119's rule.
* **Success vs MPJPE-L.**
  * Pooled over arms, failures track the body less closely: point-biserial r = -0.36 [-0.40, -0.33]; mean 14.8 mm vs
    12.7 mm.
  * Within one arm and DR setting, r is near 0 for most arms, and the intervals include 0. The pooled value mostly
    reflects which arm ran.
  * The exceptions are IK-only G (r = -0.40 with DR off, -0.46 with DR on), B with DR off (-0.34) and E4's B (-0.19).
* **Open.**
  * Blind review: a person who has not seen the labels needs to label the 24 sampled failures in
    `runs/failure_analysis/review/`.
  * Case-study renders: these need a free GPU for MuJoCo EGL.

### M4 execution time

`scripts/eval/timing_report.py build` (`timing_report.py`) covers the same 1,700 distinct runs and writes
`runs/timing_analysis/`.

* **Robot time.** Simulated seconds from the start of the run (50 Hz recorder).
  * Standing arms press after a median of 7.3-8.0 s (successful runs; 10th-90th percentile about 6.1-10.0 s). The IK-only
    arm G presses after 8.4 s.
  * The open-loop walk-up arm A reaches its "at contact" row after 15.9 s and never presses.
  * Across target cells, the per-cell median time to press stays within 6.1-12.3 s.
* **Wall time per run.** These are packed (two jobs per GPU, about 1.4x a single-tenant run).
  * Median 88-97 s for the standing arms, 68-70 s for G, 141-144 s for A, and 116-119 s for D.
  * D takes about 28 s more than B per run. API-2 records no separate perception time, so this extra cost is measured but
    not attributed to a stage.
* **Generation.** The sweeps replayed stored candidate sets, so per-run generation time is a cache read.
  * API-1's live single-tenant latency on E2's schedule (ddim100/scaled) is a median 47.5 / 79.2 / 82.8 s at
    K = 1 / 4 / 8 (`runs/gen_latency/e2_scaled_k*/`).
* **Not in the hashed protocol.** Adding execution time to the protocol's `metrics.report` lists is a protocol amendment,
  left to the protocol freeze.

### Results write-up (`results_doc.py`)

The "Pre-registered benchmark" section of `docs/results.md` is generated: its template
`docs/results_data/benchmark.md.in` holds no typed numbers, only placeholders resolved against a tracked snapshot of the
analysis outputs (`docs/results_data/`, listed in `MANIFEST.json` with a sha16 and source path per file). `runs/` is not
tracked, so the snapshot is what makes the doc reproducible from the repository. Config: `configs/eval/results_doc.yaml`.

* **Placeholders.** `{{summary:<file>#<key>|<fmt>}}`: JSON keys are dotted paths (`E1/verdict.json#median_ci.0|.1f`);
  CSV files take a row selector that must match exactly one row (`E1/dr_on/summary.csv[arm=B]#successes|d`), and
  `<column>.<i>` indexes a `lo;hi` cell. `{{lit:<text>}}` marks a deliberate literal (counted by the check).
* **Check** (`scripts/dev/trace_numbers.py`, exit 1 on any problem): every placeholder resolves, no table body cell holds
  a hand-typed number, the doc matches a fresh render, and every snapshot file matches its manifest hash.
* Current state: 327 placeholders, 0 literals, 0 hand-typed table numbers; 57 snapshot files (about 260 KB with the template). The verdicts are
  rendered from `verdict.json`, so they follow the protocol status (draft until the freeze).

```bash
.envs/sonic/bin/python scripts/eval/results_doc.py snapshot   # after re-running analyses / failure_report / timing_report
.envs/sonic/bin/python scripts/eval/results_doc.py render     # template -> docs/results.md section
.envs/sonic/bin/python scripts/dev/trace_numbers.py           # -> "... 0 unresolved, 0 hand-typed table numbers, up to date; ... -> OK"
```

| File | Purpose |
|---|---|
| `telemetry.py` | `Telemetry` dataclass; loaders for the sim layout (`runs/sim/*/telemetry.npz`), the foundation layout (`schemas.telemetry`), API-2's recorder (`<run>/orchestrator/telemetry.npz`, bodies by numpy FK, reference at the measured pelvis) and the compat SONIC recording (`traj.npz`, split per motion, joints re-ordered to MuJoCo order) |
| `metrics.py` | 088 `tracking_metrics`, 089 `ee_metrics`, 090 `stability_metrics`, 091 `jitter_metrics`, T1 `reference_quality`, press `contact_stability_metrics`, `evaluate_run`, `flatten_metrics`, `telemetry_row`, `to_execution_metrics` |
| `api2_telemetry.py` | amendment 3: `run_telemetry_metrics(run_dir)` (`tel_*` + the unprefixed `UNPREFIXED` columns `jitter_rms_jerk` and `ref_max_joint_speed_rad_s` of one API-2 run), `enrich_rows` (analysis, offline; also fills a missing unprefixed column from its `tel_` twin) |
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
| `candidate_cache.py` | amendments 2-3: `nominal_request(..., skill)`, `nominal_request_for(cell_id, generation_seed, *, k=8, skill='press_button_stand', fixed_settings=None, orch_cfg=None, mode='live')`, `entry_dir`, `entry_status` (states incl. `stale`; returns `config_hash`), `units_for`, `CachedApi1Client` (stored API-1 sets per (cell, seed, skill), shared by all generated-motion arms) |
| `m4_plan.py` | M4 launch stages (CAND first), run counts, API-1 requests and wall-time estimate (`stages`, `sweep_pairs`, `candidate_units`, `estimate`, `makespan`, `profiles_for`; CLI) |
| `arms.py` | 097: `ArmConfig`, `load_arms`, `blocked_reason` (feature probes, no imports) |
| `expand.py` | 094 step 1: `RunSpec`, `Plan`, `expand`, `shard`, `make_run_id` |
| `sweep_config.py` | `SweepConfig` (`configs/experiments/sweep.yaml`), `runs_root` |
| `rundir.py` | run-dir lifecycle: `start_run` (manifest provenance: `git_sha`, `git_dirty`, `code_snapshot`, `submodule_shas`, `versions`), `finish_run`, `completed_ok`, `reset_partial`, `rebuild_index`, `status_counts`; restart safety: `claim_run`, `release_claim`, `live_claims`, `register_worker`, `live_workers` |
| `worker.py` | one job in one process: resume, claim, timeout (`RunTimeout`, a `TimeoutError`), re-run-on-excludable, classification (`execute_one`, `run_job`, `process_seed`) |
| `launcher.py` | GPU fan-out: `fan_out` (slots `(gpu, k)`, `jobs_per_gpu`), `RunJobLauncher` (run_job.sh, env incl. `AH_GPU_SHARE`), `LocalLauncher`; `LaunchResult.pid`, `JobOutcome.slot` |
| `sweep.py` | CLI `plan / run / worker / status`, `run_sweep`, `build_jobs`, `next_launch`, orphan wait/refuse |
| `noise_study.py` | 096 checks: `monotonicity` (success vs sigma per series), `boundary_vs_037`, `grid_neighbours` |
| `backends/` | `base.py` (contract, registry), `stub.py`, `execute_skill_backend.py` (API-2), `orchestrator_adapter.py`, `track_motion.py` (054) |
| `noise.py` | 095: `NoiseSpec`, `apply_target_noise`, `apply_depth_noise`, `apply_extrinsic_noise`, `rng_for` (pairing) |
| `selection_replay.py` | 151: best-of-K replay (`select`, `replay`, `selection_summary`, `paired_selector_diff`, `spearman`, `score_correlations`) |
| `verdicts.py` | 117 decision rules H1-H4 (`verdict_h1..h4`, `apply_verdict`, `permutation_p_spearman`) |
| `analysis.py` | 098 on a sweep dir: DR split (headline first), all pairs, exclusions, out-of-workspace, plan vs results, motion provenance, verdict (+ amendment-3 refusals), `report.md`; CLI |
| `figures/` | 099: `style.py` (palette, deterministic save, `wrap_title`, `footer`), `plots.py` (7 figures: success heatmap, EE-error CDF, drift decomposition, latency stack, success vs noise, tracking example, failure modes; + `results_table_dr<dr>.{md,tex}`, every output per DR condition; the tracking example reads API-2's `<run>/orchestrator/telemetry.npz`, the heatmap the profile's grid, one map per factor level), CLI `python -m agentic_humanoids.eval.figures` |
| `regression.py` | 100: checks + `report.{json,md}`; CLI `python -m agentic_humanoids.eval.regression [--quick] [--mutate no_height_fix] [--launch-sim GPU]` |
| `failure_modes.py` | 119-style failure labels (`classify`, `label_rows`, `failure_table`); rules in `configs/experiments/failure_modes.yaml` (v2) and `failure_modes_v1.yaml` (frozen v1) |
| `failure_report.py` | pooled failure report: `read_runs_csv`, `named_share`, `threshold_sensitivity`, `spec_rule_agreement`, `review_sample`, `score_review`, `success_metric_correlation`; CLI `scripts/eval/failure_report.py` |
| `figures/review.py` | `review_panel`: the four-plot blind-review panel of one run's telemetry |
| `timing_report.py` | execution time: `run_times` (robot time to contact / press, recording length, API-2 wall timings), `quantiles`, `time_table`, `latency_table` (API-1 latency study); CLI `scripts/eval/timing_report.py` |
| `press_verify.py` | press-success verification of API-2 runs from the recorded telemetry (`verify_press`, `verify_rows`, `max_run`); thresholds in `configs/experiments/press_verify.yaml` |
| `post_hoc.py` | post hoc experiment registry (`load_post_hoc`, `post_hoc_entry`, `post_hoc_arm_dirs`, `post_hoc_files_hash`, `post_hoc_record`); `configs/experiments/post_hoc/registry.yaml` |
| `surface_press.py` | `score_surface_press`, `SurfacePressResult` (fixed-hand surface press, section below) |
| `results_doc.py` | results write-up: `snapshot` (analysis outputs -> `docs/results_data/` + manifest), `render` / `resolve` / `parse_placeholder` (placeholders), `bare_table_numbers`, `splice` / `section_text` (generated doc sections), `check`; CLI `scripts/eval/results_doc.py`, check `scripts/dev/trace_numbers.py` |
| `sort_benchmark.py` | Sort MVP benchmark (M11): `SortBenchmarkCfg` / `load_sort_benchmark_config` (`configs/experiments/sort_mvp.yaml`), `expected_run_ids`, `launch_commands`, `condition_dirs`, `dedup_rows`, `load_condition`, `recoveries`, `usage_summary`, `condition_summary`, `benchmark`, `num_stats` (re-exports `snapshot_deviations`, `row_deviations`); CLI `scripts/eval/sort_benchmark.py` |
| `sort_benchmark_checks.py` | protocol checks of the sort benchmark: `snapshot_deviations` (config_snapshot.json vs protocol), `row_deviations` (what one row shows: video, agent provider, perception), `snapshot_covers` (did the latest snapshot's launch run this episode), `episode_models` (per-turn model from loop.json) |
| `sort_benchmark_report.py` | markdown of the sort benchmark: `benchmark_markdown`, `headline_row`, `protocol_check`, `deviating_row`, `condition_section`, `HEADER`, `DEVIATING_HEADER` |
| `../../../scripts/eval/run_m4_benchmarks.sh` | the M4 benchmark driver: CAND (alias E2C) -> E1 -> E3 -> E2 -> E4 -> ABL, plus the opt-in post hoc stage E1W (sweep + analysis + figures), packed, background, `logs/eval_m4_driver.log` |
| `../../../scripts/eval/regression_sim.py` | sim part of 100 (Isaac, run through run_job.sh): 14 DC clips with / without the 0.035 m ground fix |

## Sort MVP benchmark (M11)

Pre-registered protocol `configs/experiments/sort_mvp.yaml` (validated by `SortBenchmarkCfg`): task `t200_sort`, 6 layouts x
3 seeds per condition, `gt` perception and the attachment grasp disclosed, video on, stall guard 900 s. Conditions:
`scripted` (no LLM) and `loop_live` (`sort_run.py --agent claude_cli`) are ready, each with its exact launch command per
layout (one Isaac process per layout, output `runs/orchestrator/sort/mvp_<condition>_L<layout>/`); `plan_replay` and
`plan_live` are listed as blocked until G1 (agent semantics merge).

`benchmark(cfg, root, patterns)` reads the run directories of every condition and, per condition:
* merges the per-layout directories and dedups by run id (the last row wins: a TIMEOUT row followed by a resumed row keeps
  the resumed one; TIMEOUT rows read, superseded and final are counted). A final TIMEOUT is a failed, unscored episode;
* checks every episode against the protocol (`sort_benchmark_checks`): its directory's `config_snapshot.json` (CPU fake,
  video off, another agent or task, config overrides; applies to every episode of the directory) and its own row
  (`video: null` = no video recorded, another `agent.provider`, another `perception`). **An episode with any deviation is
  not in the headline metrics**: it is listed separately with its deviations (`deviating`, `deviating_summary`; the
  "Deviating episodes" table of the markdown), and its cell counts as a failure in the missing-or-deviating column;
* **snapshot coverage**: `sort_run.py` rewrites `config_snapshot.json` on every launch, `--resume` relaunches included,
  so it describes only the latest launch. An episode whose run directory `<dir>/<run_id>/` was last written before the
  snapshot ran in an earlier launch (flags not on record); one without a run directory cannot be dated. Both are kept in
  the headline (nothing contradicts the protocol) but flagged: `snapshot_coverage` per directory, "snapshot may not
  cover k of N" in the headline's protocol-check cell. File modification times, preserved by `rsync -a`;
* full-sort success with the Wilson 95 % CI (`orchestrator.metrics.wilson_ci`, as `sort_run.sort_summary`), also with the
  missing and deviating cells counted as failures; mean cubes correct and its histogram (`unscored` = timeouts); success
  per layout; per-skill success; failure taxonomy (episode labels, their stage, ErrorCodes and failure modes of the failed
  skill calls); falls; wall time;
* agent conditions: tool calls and failed calls per episode, ErrorCodes of the failed calls, recoveries (a failed skill call
  later followed by a success of the same skill on the same object), loop status / stop reason, the model that answered
  (`loop.json` `turn_usage[].model`, which `claude_cli` reads from the CLI's `modelUsage`; the row's `agent.model` is the
  *configured* model, None = CLI default, used only when no per-turn model exists; otherwise "not recorded"), and the
  provider usage from `<run_id>/loop.json`: tokens and the provider-reported cost per episode and per turn
  (`LoopResult.turn_usage`, recorded since M11; older loop.json files give "not recorded", never an estimate). The headline
  token and cost cells read `mean (n/N)`: n episodes recorded it, N episodes are in the headline;
* the missing cells and the rows outside the protocol, listed by run id.

Requested from the orchestrator (`scripts/orchestrator/sort_run.py`, not edited here): see "Requests from other modules"
in `src/agentic_humanoids/orchestrator/README.md` (one snapshot per launch, a launch id per row, the CLI-reported model
in the row).

```bash
.envs/sonic/bin/python scripts/eval/sort_benchmark.py --print-commands     # pre-registered launch commands, one per layout
.envs/sonic/bin/python scripts/eval/sort_benchmark.py                      # -> runs/orchestrator/sort/sort_mvp_benchmark.{json,md}
.envs/sonic/bin/python scripts/eval/sort_benchmark.py --glob 'scripted=runs/orchestrator/sort/base_v2_L*'   # other run dirs
```
`--glob` patterns are relative to `--root` or absolute. `--print-commands` prints a shell script (blocked conditions as
`#` lines; an unknown condition name exits with the list); every command gets the same `--gpu`, and each needs its own
idle GPU, so substitute one per line.
Tests: `tests/unit/test_sort_benchmark.py`.

## Definitions (SONIC code lines read in this repo)
* `mpjpe_g`: per-body world distance, mean over the 14 bodies (`smpl_eval.py:71`). `mpjpe_l`: after subtracting the pelvis (body 0) from both sets, translation only (`:77-81`).
  `mpjpe_pa`: Procrustes with scale (`:98-118`, bit-identical to `smpl_sim.p_mpjpe` on identical arrays).
* An API-2 analysis row has two MPJPE-L columns:
  * `mpjpe_l_mm` is API-2's own value (`ExecutionResult.metrics`, from `tracking.telemetry.mpjpe_l` on the tracker's record),
    the 088 metric. It follows SONIC's definition above: robot bodies vs the reference bodies at the reference's own root
    (`motion_command.body_pos_w`, the array SONIC's eval reads), with the pelvis translation removed. Its rows are the motion
    rows of every reference segment of the run (holds, walks and the reach); each segment's lead-in blend and end-hold pad,
    and terminated rows, are left out.
  * `tel_mpjpe_l_mm` comes from API-2's recorder, which stores no reference root and no reference cursor. The reference is
    posed at the robot's measured pelvis pose, and every row before the first termination counts. It is the pelvis-frame
    joint-position error.
  * Reports: API-2's `mpjpe_l_mm` is in the `report` lists of `E1.yaml`, `E3.yaml` and the post hoc `E1W.yaml`, and so in
    the paired tables of their `report.md`. No report uses `tel_mpjpe_l_mm`; it is only in `runs.csv`. E6 and R153
    (`track_motion` backend) report that backend's own `mpjpe_l_mm`: this module's 088 metric on the tracker's telemetry,
    which records the reference root.
  * E1 (all 510 runs with telemetry; a CPU rebuild of the tracker's reference reproduces API-2's value to <= 0.01 mm, its
    rounding, and the `tel_` value exactly): API-2's value is higher in every run, by a median 3.22 mm (range 0.57 to 10.94).
    Each cause measured on its own (medians):
    * The pelvis orientation error, which the `tel_` column leaves out: +2.86 mm (same rows). The reference pelvis stays
      nearly upright (median tilt 0.03 deg) while the robot's tilts (median 1.22 deg), with a median 0.68 deg of yaw
      mismatch. The error is mostly in the legs (72 % of it in the median run) and largest at the ankles (+8.5 / +9.2 mm,
      left / right).
    * The lead-in and end-hold rows, which the `tel_` column includes (median 121 of 900 rows): +0.27 mm (same reference).
    * Nothing else: both columns use the same 14 bodies, units (mm) and row timing. The `tel_` bodies come from FK and
      API-2's from Isaac: FK reproduces the Isaac wrist positions the recorder stores to 0.036 mm (max over every row of the
      510 runs), and the FK-based rebuild above matches API-2's value to its 2-dp rounding.
  * The same two causes apply to `tel_mpjpe_l_<subset>`, `_median` and `_max`. `tel_mpjpe_pa*` is rotation invariant, so it
    differs only by the rows. `tel_vel_dist*` and `tel_accel_dist*` differ in another way (see `vel_dist` below).
* Subsets `vr_3points`, `legs`, `other_upper_bodies`, `foot` are computed inside the subset, so the subset's first body is its root (`vr_3points` is torso-relative): `im_eval_callback.py:553-640`.
* `vel_dist` / `accel_dist`: mean-over-bodies norm of the 1st / 2nd difference of (robot - reference), mm per frame / frame^2; the per-run value is the sum divided by the frame count N (SONIC's convention, copied).
  They use world positions with no root subtraction (`smpl_eval.py:74-75`, before the root subtraction at `:77-78`).
  * In the `tel_` columns the reference moves with the robot's measured pelvis. They leave out the robot-vs-reference pelvis
    velocity and acceleration error (translation and rotation) and pick up the robot's own pelvis motion on the bodies that
    do not move with it (the knees and feet of a standing robot), so they can be lower or higher than SONIC's values.
  * E1 medians (510 runs, same rows, differences across a tracker segment start left out), `tel_` vs the reference at its own
    root: `vel_dist` 0.58 vs 0.62 mm/frame (arm A, which walks up open loop: 0.64 vs 1.49), `accel_dist` 0.34 vs 0.28
    mm/frame^2. Per body, `tel_` is lower at the pelvis, hips and torso and higher at the knees and ankles. The stored `tel_`
    columns also keep the differences across segment starts (medians 0.61 and 0.41).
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
.envs/sonic/bin/python -m pytest tests/unit/test_code_snapshot.py -q   # snapshot_code.sh on a scratch repo + provenance readers
.envs/sonic/bin/python scripts/eval/m4_metrics.py       # numbers in runs/eval/m4/results.json (+ a regression note)
```

## Known limits
* GPU packing (2 sweep jobs per GPU) makes each run 1.41x slower (measured on `sim_baseline_14`, outcomes identical per clip),
  so per-run wall times from a packed sweep are not single-tenant latencies; report latency from unpacked runs.
* Generated motion exists for right-hand stand targets only (API-2's `Api1Source`); the `all` grid variant is refused at preflight
  until API-2 serves left-hand API-1 clips (an open request to the orchestrator). E4 runs on the motion bank (override).
* API-2 telemetry has no reference root: `tel_*` tracking / hand columns are pelvis-frame (local) only; world-frame EE error and
  drift come from API-2's own metrics and the true-target recompute, and SONIC's `mpjpe_l` comes from API-2's `mpjpe_l_mm`
  (Definitions). If the recorder (orchestrator `save_telemetry`) also stored the tracker's reference root, cursor and segment
  table (proposed), the `tel_` tracking columns could use SONIC's definition.
* E2: API-2 maps `candidate_index` i to the stored clip whose `provenance.api1_candidate.index` is i
  (`regrounding.candidate_match: api1_index`). API-1 stores no file for a candidate it drops, so that run ends
  `NO_FEASIBLE_CANDIDATE` (`candidate_missing`), a task failure under the exclusion rule, not a missing run.
  `entry_status` reports sets with fewer than K files.
* Arms E, F and M (agent-selected and VLM-xyz target sources) are refused by the sweep backend until their executors expose the
  switches; I, J, K and L were not scheduled in the M4 launch. With DR on, every startup DR term is re-drawn at each reset from the
  run's sim seed (`dr_per_reset`), so no run uses the per-process startup draw (`process_seed`).
* The true-target EE recompute needs `runtime.sim.recorder` and API-2's `contact_step`; API-2 picks that step as the closest tip-to-REQUEST-target
  step in a window, so under noise "at contact" is API-2's definition.
* `aggregate.py` expects `manifest.json / result.json / metrics.json` per run dir (field lookup rules in its docstring); no parquet output (no pyarrow in the trajgen env).
* Press normal from the compat data is a proxy (reference hand motion), not the real button normal; T1 lateral/penetration gates need a real `target_world` and button geometry and are `NOT_EVALUATED` otherwise.
* Foot-sole-at-z=0 (T1) is not implemented (needs the ankle-to-sole offset); contact metrics 093 (forces, unintended contacts) are not implemented here: `unintended_contacts` must be supplied by the sim detector.
* Two reachability gates disagree near the workspace boundary: API-2's 037 check (`orchestrator.regrounding.workspace_verdict`)
  and API-1's reachable-set gate (`motiongen.api.check_reachability`) query different points. In M4 three stored candidate
  sets (generation seed 1) passed API-2's check with a 1.1-4.7 cm margin and were refused by API-1 (0.1-8.6 mm outside),
  costing 38 runs (labelled `ik`, M4 failure modes). Aligning the two gates is an open request to the orchestrator and
  motiongen modules.

## Per-cell API-1 table (ticket P2, `per_cell.py`)

One record per API-1 request: **request** (`refused` with code and reason / `reference` / `failed`) -> **source** (`live`,
`cache`, `bank`, `refusal`) and seconds -> **tracking** (SONIC in Isaac: tracked, fell) -> **contact** (press: the button
detector's contact rule; pick: attached, lifted, picked = the pick detector's success). Inputs, all named in
`configs/experiments/per_cell_table.yaml`:

* press grid: the API-1 press generation benchmark rows (`runs/bench/generation/v1` + `v1_s2`, `motiongen.bench`). Each valid
  reference is tracked by `track_press_reference`: reset at the nominal spawn, settle, button face placed
  `button_face_offset_m` (0.1545 m = `reach.palm_to_patch_m` - `press.penetration_m`) ahead of the requested palm point in the
  measured robot_base frame, reference handed to SONIC **as API-1 returned it** (`align=False`, no re-grounding, no IK
  correction, no servo). That isolates the API-1 reference; API-2's closed loop is measured in the benchmark (E1);
* pick grids, tracked: `scripts/orchestrator/pick_run.py` rows (API-2 pick, API-1 reference from the pick bank, attachment grasp);
* pick generation grid: the live pick benchmark rows (kinematic only, not tracked);
* gaps: one API-1 request per skill the proposal names that API-1 does not generate (sit, reach, kick_ball, squat, punch).

`cell_summary` gives one row per cell, `timing_split` separates fresh generation from cache and bank hits and refusals.
Run: `scripts/eval/per_cell_table.py --stage track-press | gaps | table` (module docstring of the script). Results:
[docs/results.md](../../../docs/results.md#per-cell-api-1-table-ticket-p2).

## Public interface (main entry points)

| Module | Public names |
|---|---|
| `metrics` | `evaluate_run`, `flatten_metrics`, `to_execution_metrics`, `tracking_per_frame`, `tracking_metrics`, `ee_metrics`, `stability_metrics`, `jitter_metrics`, `jitter_ratio`, `max_joint_speed`, `reference_quality`, `contact_stability_metrics`, `telemetry_row`, `phase_masks`, `contact_row`, `estimate_press_normal`, `p_mpjpe` |
| `stats` | `wilson_interval`, `bootstrap_ci`, `cluster_bootstrap_ci`, `paired_compare`, `paired_proportion_diff`, `summarize`, `rule_of_three_upper` |
| `gates` | `evaluate_gates`, `tier_verdicts`, `GateResult` |
| `telemetry` | `Telemetry`, `load_telemetry`, `load_compat_traj`, `from_arrays`, `is_api2_layout`, `synthetic_telemetry`, `synthetic_api2_arrays` |
| `aggregate` | `load_experiment`, `summarize_rows`, `paired_table`, `failure_histogram`, `write_outputs` |
| `sweep` | `build_jobs`, `run_sweep`, `plan_summary`, `reuse_completed`, `default_exp_dir`, `next_launch` (CLI: `python -m agentic_humanoids.eval.sweep plan / run / worker / status`) |
| `analysis` | `analyze(exp_dir, exp_id=None, *, out_dir=None, ...)`, `success_definitions` (CLI: `python -m agentic_humanoids.eval.analysis <exp_dir> [--exp E] [--out DIR]`) |
| `backends` | `ArmBackend`, `RunOutcome`, `REGISTRY` (`stub`, `execute_skill`, `track_motion`), `get_backend`, `error_info` |
| `per_cell` | `load_per_cell_config`, `track_press_reference`, `press_face_robot_base`, `motion_to_world`, `press_records`, `pick_tracked_records`, `pick_bench_records`, `gap_record`, `cell_summary`, `timing_split`, `markdown_report` (ticket P2; CLI `scripts/eval/per_cell_table.py`) |
| `sort_benchmark` | `load_sort_benchmark_config`, `benchmark(cfg, root, patterns)`, `condition_summary`, `launch_commands` (CLI `scripts/eval/sort_benchmark.py`; markdown in `sort_benchmark_report.benchmark_markdown`; protocol checks in `sort_benchmark_checks`) |
| `protocol` | `Protocol`, `HypothesisCfg`, `ExperimentCfg`, `Cell`, `CellsFile`, `load_protocol`, `load_cells`, `load_experiment_cfg`, `bundle_hash` (pre-registration, `configs/experiments/protocol_v1.yaml`) |

## Tests

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_eval_*.py
```
Files: `test_eval_metrics.py`, `test_eval_stats.py`, `test_eval_gates.py`, `test_eval_aggregate.py`, `test_eval_sweep.py`,
`test_eval_protocol.py`, `test_eval_backends.py`, `test_eval_results_doc.py`, `test_eval_fall_consistency.py` and the M4
analysis tests (`test_eval_m4_*.py`, `test_eval_post_hoc_e1w.py`, `test_eval_noise_selection_verdicts.py`, ...).

## Fixed-hand surface press

`surface_press.score_surface_press` scores a complete single-patch trial from timestamped digital contact samples. Supply fixture-specific contact dwell, release dwell and maximum sampling gap in seconds. It returns passed, failed or unscored and the observed event start times. It measures the patch signal only. Fixture acquisition, hand attribution and run alignment belong to the calling runtime.

## Extending this module

* **Metric.** Add a function to `metrics.py` (or a new small file) taking a `Telemetry` and returning a flat dict of named
  floats with units in the key (`*_mm`, `*_s`); wire it into `evaluate_run` / `flatten_metrics` so it reaches the per-run row.
  Thresholds and window sizes go in a sub-model of `config.py` backed by `configs/eval_gates.yaml`, never inline. Add a
  docstring example on `synthetic_telemetry()` and a test in `tests/unit/test_eval_metrics.py`.
* **Gate.** Add an entry under `gates:` in `configs/eval_gates.yaml` (`id`, `tier` T1/T2/T3, `metric` = a flat row column,
  `op`, `gate`, optional `goal`, `stat`, `applies` / `exclude` / `requires`, `min_n`, `provisional`). No code change is needed
  unless a new `op` or `stat` is required (`gates.check_op` / the reducer in `gates.py`); test it in `tests/unit/test_eval_gates.py`.
* **Arm backend.** Subclass `backends/base.ArmBackend` (`process_key`, `preflight`, `setup`, `run -> RunOutcome`, `close`),
  register it in `backends/base.REGISTRY` (or pass a `module:Class` entry, see `load_entry`), and test it in
  `tests/unit/test_eval_backends.py`. Task failures are `RunOutcome`s with an error code, never exceptions.
* **Arm / experiment.** Add `configs/experiments/ablations/<arm>.yaml` (`ArmConfig`) and `configs/experiments/<E>.yaml`
  (`ExperimentCfg`). Files read by `protocol_files` are part of the pre-registration bundle hash; an experiment designed after
  results were seen goes in `configs/experiments/post_hoc/` instead (section Post hoc experiments). Check counts with
  `python -m agentic_humanoids.eval.sweep plan <E> --profile smoke --strict`.
* **Failure mode.** Add a rule to `configs/experiments/failure_modes.yaml` (v2); never edit the frozen `failure_modes_v1.yaml`.
* **Per-cell grid.** Add a source to `configs/experiments/per_cell_table.yaml` and a `*_records` function in `per_cell.py`
  returning the common record keys (`grid`, `cell_id`, `request`, `source`, `gen_s`, `tracked`, `fell`, `contact`, `outcome`);
  `cell_summary`, `timing_split` and `markdown_report` need no change. Test it in `tests/unit/test_eval_per_cell.py`.
* **Figure.** Add a `fig_*(adir, out, dr)` to `figures/plots.py` returning paths or `"skipped: reason"`, and register it in `FIGURES`.
