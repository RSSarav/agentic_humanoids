# `scripts/deploy/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `common.sh` | Shared by the scripts in this directory. Source it; do not run it. |
| `preflight.sh` | Read-only check that this machine can run SONIC's deployment binary. Installs and changes nothing. |
| `publish_reference.py` | Stream a reference to SONIC's deployment binary: a held pose, or one CanonicalMotion played on Enter. |
| `record_state.py` | Record the robot state SONIC's deployment binary publishes while it runs. Read-only: nothing is sent. |
| `run_sonic.sh` | Run SONIC's deployment binary with the released checkpoint through upstream's deploy.sh, after |
| `setup_sonic.sh` | One-time setup of SONIC's deployment stack on an Ubuntu machine with an NVIDIA GPU, up to a built binary and |
