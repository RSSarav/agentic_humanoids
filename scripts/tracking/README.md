# `scripts/tracking/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `build_study_inputs.py` | Build the paired inputs of the E6 (SMPL encoder) and R153 (native 29-DOF retarget) tracking studies (trajgen env, GPU). |
| `make_clips.py` | Render a demo clip (MuJoCo EGL, headless, small) from a tracker telemetry ``.npz``. |
| `metrics_from_telemetry.py` | Issue 056 acceptance demo: compute the M4 metrics of 088 (tracking), 089 (end effector) and 090 (fall / stability) |
| `run_final_validation.sh` | Full M2D validation on the final code in ONE GPU job: every sim stage fresh through pytest (no reuse; each stage |
| `run_remaining_stages.sh` | Run several validate_tracking.py stages one after another in ONE GPU job (Isaac launches once per stage). |
| `run_retarget_studies.py` | Run the E6 (SMPL encoder) and R153 (native 29-DOF retarget) tracking studies in SONIC (sonic env, one GPU per worker). |
| `run_retarget_studies.sh` | One GPU job running the E6/R153 study workers of ONE DR condition sequentially (one SONIC process at a time): |
| `smpl_positive_control.py` | Positive control for the SMPL-encoder path (E6 / issue 148): SONIC's OWN paired sample (robot clip + SMPL record, |
| `validate_tracking.py` | GPU validation of the SONIC closed-loop runtime (M2D: issues 136/051/053/054/017/016/056/058/137/138). |
