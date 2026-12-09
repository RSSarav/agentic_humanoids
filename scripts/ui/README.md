# `scripts/ui/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `probe_world_camera.py` | M0c probe: can a headless world-fixed RGB camera record the robot while SONIC tracks a ~30 s clip, and at what cost? Wave 2: `--preset tabletop` + condition `vid:2r` measures the run-video defaults (world + close-up, 1280x720, 25 fps, banner) against the in-process baseline `ref:0g`. |
