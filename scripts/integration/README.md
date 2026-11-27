# `scripts/integration/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `run_open_loop_button.sh` | Issue 060.1 (provisional): open-loop DreamControl -> pretrained SONIC -> button wall, success measured. |
