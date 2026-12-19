# `scripts/env/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `common.sh` | Shared constants and helpers for the environment install scripts. |
| `host_env.sh` | Shell counterpart of agentic_humanoids.common.gpu: export the shared-host env vars for ONE GPU. |
| `install_ah_package.sh` | Editable install of the project package (`agentic_humanoids`) into one or more envs, with --no-deps so no other |
| `install_dreamcontrol_env.sh` | Builds the `dreamcontrol` environment: Python 3.10, Isaac Sim 4.5.0 and |
| `install_sim_robot_env.sh` | Builds what the sim robot behind the real UI (scripts/real/sim/sim_ui.sh) needs on a new x86 Linux machine with an |
| `install_sonic_env.sh` | Builds the `sonic` environment: Python 3.11, Isaac Sim 5.1, Isaac Lab 2.3.2 |
| `install_trajgen_env.sh` | Builds the `trajgen` environment for DreamControl reference-trajectory |
| `tmpdir.sh` | ah_job_tmpdir ROOT: print (and create) the TMPDIR for a job of the checkout at ROOT. Source this file; do not run it. |
| `constraints/` | see `constraints/README.md` |
