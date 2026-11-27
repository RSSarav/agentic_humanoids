# `scripts/sonic/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `run_sonic_eval.sh` | Runs the pretrained SONIC controller headless in Isaac Lab (Isaac Sim 5.1) |
| `run_sonic_eval_record.sh` | Same as scripts/sonic/run_sonic_eval.sh (same flags, GPU pinning, lock-file handling), but launches SONIC's |
| `sonic_eval_record.py` | Run SONIC's ``gear_sonic/eval_agent_trl.py`` unmodified, recording per-step trajectories to an ``.npz``. |
