# `scripts/dreamcontrol/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `omnicontrol_launcher.py` | Runs TrajGen's OmniControl sampler (sample.generate) without SMPL files. |
| `run_trajgen_task.sh` | Runs the DreamControl reference-trajectory pipeline for one task inside a |
| `smoke_test_task.py` | Builds one DreamControl G1 task in Isaac Lab and steps it with zero actions. |
| `smoke_test_tasks.sh` | Smoke-tests DreamControl's default G1 tasks in Isaac Sim 4.5 (one process per |
| `stage_trajgen_workspace.sh` | Stages an isolated working copy of DreamControl/TrajGen for a generation run. |
| `summarize_trajectories.py` | Summarizes and sanity-checks DreamControl G1 reference trajectories. |
