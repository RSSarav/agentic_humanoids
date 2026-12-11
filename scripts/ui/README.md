# `scripts/ui/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `serve.py` | Serve the agent UI for one run (replay: ticket M8; live: ticket M9): same as `python -m agentic_humanoids.ui`. |
| `run_episode.py` | Write a UI run folder: a CPU demo episode (ticket M8) or a live agent sort in Isaac that the UI can watch (ticket M9, `--isaac`; `--steps-probe N` measures sim steps/s with the StateSampler on vs off). |
| `measure_live.py` | Measure a live UI server (ticket M9) as a headless browser would see it: emit-to-browser latency of every event, the live camera stream's frame rate and frame age, and (`--replay-check`) whether a fetched run replays the same way. |
| `probe_world_camera.py` | M0c probe: can a headless world-fixed RGB camera record the robot while SONIC tracks a ~30 s clip, and at what cost? Wave 2: `--preset tabletop` + condition `vid:2r` measures the run-video defaults (world + close-up, 1280x720, 25 fps, banner) against the in-process baseline `ref:0g`. |
| `sim3d_snapshot.py` | PNG proof of what the UI's 3D view draws (offscreen MuJoCo EGL, same model / FK as the page): the Inspire-hand G1 and, with `--lowstate`, a recorded real `rt/lowstate` sample posed on it next to what the real page drew before (Dex3 G1, q = 0). |
| `measure_closeup.py` | Measure a recorded close-up: cube sizes in pixels (colour mask, component nearest each cube's projected telemetry position) and the held cube's path and projected image box. CPU only; thresholds in the `closeup_measure` block of `configs/ui.yaml`. |
