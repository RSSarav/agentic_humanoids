# `scripts/demo/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `build_demo.py` | Assemble a demo video from EXISTING clips + title cards + measured numbers, driven by a storyboard YAML (issue 120). |
| `rerender_v1.sh` | Re-render the two press clips of demo v1 at 640x480 per panel from EXISTING telemetry (kinematic MuJoCo EGL replay of |
