# `scripts/ops/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `gpu9_guard.sh` | RL-priority guard for GPU 9: only while a process of the user's `rl_tacmap` project is running, stop THIS project's |
| `run_gaps_overnight.sh` | Runs the unattended gap-closing session in rounds (each round = one `claude -p` call, resuming the same conversation). |
