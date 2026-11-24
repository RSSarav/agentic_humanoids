# eval: metrics, statistics, gates, experiment protocol, sweep runner, figures, regression

> Interface as of this snapshot. This module is still being extended; the docstrings carry runnable examples.

`src/agentic_humanoids/eval/`. **Env:** any (pure numpy + pydantic + pyyaml; scipy only for an optional Wilcoxon
p). Figures need matplotlib (`sonic`). The package itself uses no GPU. The **sweep runner** launches worker
processes, one GPU each, through the job runner, and they call the executors (API-2 or the SONIC tracker).

## Purpose

This module turns telemetry and run directories into metrics, confidence intervals, gate verdicts, figures and
tables. It also runs the pre-registered experiments (E1-E6, R153 and ablations) reproducibly and restart-safely.

## How it works

```
configs/experiments/protocol_v1.yaml + cells_button_v1.yaml + E*.yaml + ablations/*.yaml + sweep.yaml
 -> expand.expand(exp, profile) -> Plan{runs: [RunSpec], out_of_workspace, blocked_required, not_run}
 -> sweep.run_sweep: refuse blocked arms, resume, group runs by process key (DR, encoder), fan out jobs
    (one GPU each), worker: claim run -> backend.run under timeout -> classify -> result/metrics/manifest
 -> analysis.analyze(exp_dir) -> _analysis/{runs.csv, dr_on|dr_off/{summary,paired,failures}, verdict.json, report.md}
 -> figures.make_all -> _figures/*.png|pdf + results_table.{md,tex}
```

* **Pairing:** arms are compared on identical `(cell or sample, generation_seed)` within one DR condition.
  `sim_seed` = 1000 + generation seed in every arm.
* **Restart safety:** workers register in `_workers/` and claim each run exclusively (`_claims/`, `O_EXCL`). A
  restarted sweep waits for live workers or refuses.
* **Run status:** `ok` means completed, and a task failure such as ROBOT_FELL is a completed run with
  `success=false`. `error` means infrastructure. SIM_ERROR / SERVICE_UNAVAILABLE after one re-run are
  `excluded`. A crash rate above 10 % replaces the verdict with `STOP`.
* **Statistics:** Wilson 95 % intervals for rates; percentile bootstrap (10 000 resamples, fixed seed) for
  medians; cluster bootstrap; paired differences with Wilcoxon p. Task claims need n >= 50.

## Public interface

| File | Main entry points |
|---|---|
| `telemetry.py` | `Telemetry`; loaders for the sim layout, the `telemetry/1` layout, API-2's run recorder (`<run>/orchestrator/telemetry.npz`; bodies from forward kinematics, reference at the measured pelvis) and SONIC's `traj.npz` (`load_compat_traj`) |
| `api2_telemetry.py` | `run_telemetry_metrics(run_dir)`: tracking, hand-at-contact, stability, jitter and press-contact-stability columns (`tel_*`) of one API-2 run |
| `metrics.py` | `evaluate_run(tel, *, contact_frame=None, side="right", target_world=None, press_normal=None, ...) -> dict`, `tracking_metrics` (mpjpe_g/l/pa), `ee_metrics`, `stability_metrics`, `jitter_metrics`, `flatten_metrics`, `to_execution_metrics` |
| `stats.py` | `wilson_interval`, `bootstrap_ci`, `cluster_bootstrap_ci`, `summarize`, `paired_compare`, `paired_proportion_diff` |
| `gates.py` | `evaluate_gates(rows)`, `tier_verdicts` (T1 reference quality, T2 tracking quality, T3 task success) |
| `protocol.py`, `arms.py`, `expand.py` | protocol, cells and arm configs; `RunSpec`, `Plan`, `expand` |
| `motion_provenance.py`, `candidate_cache.py` | which motion an arm executes (`effective_motion`: generated / bank / IK); stored API-1 candidate sets per (cell, seed, skill), replayed to every arm that uses generated motion |
| `reconcile.py` | plan vs results: every planned run is ok / failed / excluded / missing; the analysis refuses a claim when too many are missing |
| `sweep.py` | `run_sweep(exp, profile, *, backend=None, launcher="runjob", exp_dir=None, gpus=None, limit=None, ...)`; CLI `plan / run / worker / status` |
| `backends/` | `stub` (synthetic), `execute_skill` (API-2), `track_motion` (SONIC tracker); add one by subclassing `ArmBackend` |
| `analysis.py`, `verdicts.py`, `figures/` | analysis and the pre-registered H1-H4 rules; six figures plus results tables |
| `regression.py` | benchmark regression suite (`--quick`, `--mutate no_height_fix`, `--launch-sim GPU`) |

End-effector decomposition (exact): `e_world = drift + local + gen`, where `drift = pelvis_rob - pelvis_ref`,
`local = (p_rob - pelvis_rob) - (p_ref - pelvis_ref)` and `gen = p_ref - target`. A fall is pelvis z < 0.45 m or
tilt > 45 deg for more than 0.2 s.

```python
from agentic_humanoids.eval.sweep import run_sweep
from agentic_humanoids.eval.analysis import analyze
st = run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir="runs/e3_stub", quiet=True)
st["counts"]                                    # {'ok': 16, 'pending': 0}
analyze("runs/e3_stub")["verdict"]["hypothesis"]  # 'H3'  (SYNTHETIC numbers: stub backend)
```

Commands (env `.envs/sonic/bin/python`): `-m agentic_humanoids.eval.sweep plan all --profile smoke` (dry-run
expansion), `scripts/eval/run_sweep.sh E1 smoke [--gpus 0,1] [--limit N]` (background sweep),
`-m agentic_humanoids.eval.analysis runs/E1_smoke`, `scripts/eval/make_figures.sh runs/E1_smoke`,
`scripts/eval/run_regression.sh [--quick] [--mutate no_height_fix]`.

## Configs read

`configs/eval_gates.yaml` (thresholds, T1/T2/T3 gates), `configs/experiments/` (`protocol_v1.yaml`,
`cells_button_v1.yaml`, `E1-E4.yaml`, `E6.yaml`, `R153.yaml`, `ABL.yaml`, `ablations/`, `noise/`, `sweep.yaml`),
`configs/eval_regression.yaml`. No number is hard-coded.

## Tests

```bash
.envs/sonic/bin/python -m pytest tests/unit/test_eval_*.py tests/contract/test_eval_regression.py \
  --doctest-modules src/agentic_humanoids/eval -q          # also in trajgen, except the figure tests
```

## Limitations

* The headline experiments (E1-E4, E6, R153) are being run as of this snapshot. Their results are not in
  [results.md](../results.md) yet.
* SONIC's startup DR is drawn per worker process unless the tracker's `dr_per_reset` is used. Each job records
  its `process_seed`.
* Under target noise, "at contact" uses API-2's definition: the step closest to the requested target.
* T1 foot-sole-at-z=0 and the manipulation contact metrics (forces, unintended contacts) are not implemented here.
  `unintended_contacts` must come from the sim detector.
* `offline_baseline_14` in the regression suite checks the metric code only. Adapter and tracking regressions are
  caught by `sim_baseline_14`, which re-tracks the 14 clips in Isaac.
