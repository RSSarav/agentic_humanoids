# `scripts/motiongen/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `bank_eval.py` | Issue 135 acceptance numbers: bank-mode latency + kinematic target error inside the grid hull, cache-hit latency. |
| `bench_generation.py` | Issue 049: generation benchmark over configs/motiongen/bench.yaml (trajgen env, one GPU, models loaded once). |
| `build_bank.py` | Issue 135: build the precomputed motion bank from a 049 benchmark run (any env with numpy; no GPU). |
| `calib_report.py` | Issue 031.2 results document from a calib_study run dir (CPU, any env). |
| `calib_study.py` | Issue 031.2: where does DreamControl's target hint put the robot hand? Grid sweep, map fit, held-out A/B, report. |
| `calibrate_hint.py` | Provisional hint -> robot-hand calibration for one button skill (trajgen env, one GPU). Not the 031.2 study. |
| `determinism_probe.py` | Locate GPU nondeterminism in live generation (047.1): run each stage twice on identical inputs in ONE process. |
| `exp_latency_sweep.py` | Issue 033.2: generation latency vs accuracy sweep over (respacing x guide-schedule variant). trajgen env, one GPU. |
| `latency_sonic.py` | Issue 033.2 (optional part): downstream check of the latency study's saved API-1 motions with pretrained SONIC. |
| `latency_study.py` | Issue 033.2 full latency study: sampling configs measured AFTER retarget + IK in robot space (trajgen env, one GPU). |
| `m2a_report.py` | Assemble internal/results/phase1_M2A_completed.md from the measured artifacts (CPU, any env with numpy): |
| `pick_experiments.py` | Pick generation experiments (issues 038/039/040) in ONE warm trajgen process (one GPU): calibration probe, benchmark |
| `pick_report.py` | Per-sample CSVs + markdown tables for the pick experiments (CPU, any env; reads the run of pick_experiments.py). |
| `probe_free_motion.py` | M0e probe: free-text OmniControl quality (text only, no hint) -> retarget -> adapter -> SONIC -> contact sheet. |
| `ref_generate.py` | Upstream reference run for the sampler-equivalence test (032.2). |
| `refine_equivalence_probe.py` | 032.3 stand-refine equivalence probe: ours vs the verbatim upstream script vs the shipped file (trajgen env). |
| `render_candidates.py` | Render saved pipeline candidates (from run_button_pipeline.py) to a small mp4 (sonic env, MuJoCo EGL, headless). |
| `render_m2a.py` | Render API-1 results (CanonicalMotion motion.npz from generate_motion) side by side; sonic env, MuJoCo EGL, headless; frames labelled `REFERENCE MOTION PREVIEW - not simulated`. |
| `render_pick_clip.py` | Render pick API-1 results side by side (sonic env, MuJoCo EGL, headless; small mp4); frames labelled `REFERENCE MOTION PREVIEW - not simulated`. |
| `run_button_pipeline.py` | Run the button pipeline (032.3) for one target and save candidates + a JSON summary. Trajgen env, one GPU. |
| `run_generate.py` | Run the API-1 library ``generate_motion`` for one or more button targets (trajgen env, one GPU) and print a summary. |
| `smoke_retarget.py` | Smoke/regression helper: retarget + refine the upstream reference samples (no diffusion). Usage: |
