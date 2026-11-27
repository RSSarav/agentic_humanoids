# `scripts/perception/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `capture_rtx_frames.py` | Capture Isaac RTX torso-camera frames of the button scene while SONIC stands (perception spike, 018.1 RTX). |
| `capture_tabletop_frames.py` | Capture Isaac RTX torso-camera frames of seeded tabletop layouts while SONIC stands (issue 071). |
| `eval_calib_pelvis.py` | 068 waist-yaw calibration check + C3p pelvis-estimator errors on RTX frames (file-in/file-out). |
| `eval_hse_interop.py` | Teammate-API interop measurements on EXISTING captured Isaac RTX frames (CPU only, file-in/file-out). |
| `eval_tabletop.py` | 071 evaluation: tabletop localization of every frame by every backend variant vs the GT rule (file-in/file-out). |
| `make_m3b_clip.py` | Build the M3B demo clip: per captured frame, the Isaac RTX torso-camera view and the MuJoCo twin view with the |
| `make_m3b_report.py` | Collect the M3B numbers into ``<run>/m3b_numbers.json`` and ``<run>/m3b_numbers.md``. CPU only. |
| `make_tabletop_report.py` | Markdown tables of the 071 tabletop, 068 waist-yaw and C3p pelvis-estimator numbers (from the eval JSON files). |
| `render_twin_frames.py` | Render the MuJoCo EGL twin of every captured frame (018.2) and compare its depth with the RTX depth. |
| `run_external_grounder.py` | Run a ``Grounder`` (teammate-API Protocol; ours or theirs) through our pipeline on saved frames (file-in/file-out, CPU |
| `run_m3b.sh` | M3B perception spike, end to end, on ONE idle GPU (re-run command of internal/results/phase3_M3B_completed.md): |
| `run_m3b_tabletop.sh` | 071 tabletop localization + 068 waist-yaw calibration + C3p pelvis estimator, end to end on ONE idle GPU |
