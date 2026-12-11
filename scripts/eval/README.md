# `scripts/eval/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `build_protocol_cells.py` | Build the explicit benchmark cell lists (issue 084 step 2; protocol amendment 2) from the issue-037 reachability model. |
| `derive_snapshot.sh` | Derive a code snapshot from an EARLIER one: the base snapshot's code trees plus ONLY the listed repository paths. New runs then |
| `dryrun_m4.sh` | End-to-end dry run of the M4 experiment infrastructure (issues 084/094/097/098/099/100) with the STUB backend: |
| `dryrun_restart.sh` | Restart-safety dry run of the sweep runner (issue 094) through the REAL scripts/remote/clifford/run_job.sh: a stub sweep |
| `failure_report.py` | Pooled failure-mode report (issue 119) over the M4 experiments, plus the blind manual-review packet and its scoring. |
| `m4_metrics.py` | Phase-4 M4 regression: reproduce the known compat numbers with the eval module and gate the compat clips. |
| `m4_tables.py` | Compact markdown tables of one analysed sweep (``<exp_dir>/_analysis``) for the M4 results notes. |
| `make_figures.sh` | Regenerate the issue-099 figures + results tables of one sweep from its analysis tables (no simulation, CPU only). |
| `native_vs_dc_tracking.py` | Ticket 063: SONIC tracking of native (mocap-derived) vs DreamControl references, one metric implementation. |
| `per_cell_table.py` | Ticket P2: per-cell API-1 table (request -> refusal or valid reference -> SONIC tracking in Isaac -> contact outcome). |
| `precompute_candidates.py` | Precompute the API-1 candidate sets of every generated-motion arm (protocol amendment 3): one live diffusion request |
| `precompute_e2_candidates.py` | Former E2-only candidate precompute (protocol amendment 2), kept so recorded commands still work. |
| `regression_sim.py` | Simulator part of the issue-100 regression suite: re-track the 14 DreamControl baseline clips with SONIC in Isaac. |
| `results_doc.py` | Results write-up: snapshot the analysis outputs into the tracked data root, render the generated doc sections from |
| `retarget_study_subsets.py` | E6 / R153 retarget-study records re-summarised on the subsets the protocol needs (CPU, read-only on the records). |
| `run_m4_benchmarks.sh` | M4 headline benchmarks (protocol v1 + amendments 1-3): CAND -> E1 -> E3 -> E2 -> E4 -> ABL, each sweep through the sweep |
| `run_regression.sh` | Benchmark regression suite (issue 100). Writes runs/regression/<UTC stamp>/report.{json,md}; exit 0 pass / 1 fail. |
| `run_sweep.sh` | Start (or resume) an experiment sweep in the background (issue 094). The launcher itself runs on the CPU; it fans the |
| `snapshot_code.sh` | Freeze the code for a benchmark: copy src/, configs/, scripts/, tests/, schemas/ and pyproject.toml into |
| `sort_benchmark.py` | Sort MVP benchmark (plan M11): merge the per-layout sort runs of every condition and write the pre-registered table. |
| `timing_report.py` | Execution-time report (issue 155, part c) over analysed button experiments: robot time and compute time per arm and per |
