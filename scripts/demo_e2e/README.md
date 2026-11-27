# `scripts/demo_e2e/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `api1_request.py` | Send ONE API-1 ``generate_motion`` request (stand-in-place button press) and print a compact JSON summary. |
| `build_e2e_demo.py` | Build the end-to-end presentation video ``internal/results/demo_e2e.mp4`` from a storyboard YAML (``configs/demo_e2e.yaml``). |
| `build_stage_clip.py` | One demo clip of a recorded end-to-end run: the simulated robot + button, with a side panel naming the pipeline stage. |
| `build_stage_clip_v2.py` | Demo clip v2 of one recorded end-to-end run (``run_e2e.py`` output): replay + torso camera + 8-stage panel. |
| `contact_check_analyze.py` | Contact check (CPU): who pushes the button cap in the recorded Isaac run, and why the MuJoCo replay looks short. |
| `demo_camera.py` | Demo torso-camera overlay (``configs/demo/*.yaml``) and a button-visibility check over a recorded run (CPU). |
| `eval_hsv_ransac.py` | Button 3D error of the ``hsv_ransac`` backend vs ground truth on saved Isaac RTX torso-camera frames (CPU). |
| `render_stages.py` | Render the per-stage visuals of one end-to-end demo run (``scripts/demo_e2e/run_e2e.py`` output) into ``<run>/stages/``. |
| `run_e2e.py` | One end-to-end API-3 run for the presentation demo, with every stage's artifacts captured (sonic env, one GPU, bwrap). |
| `run_e2e.sh` | End-to-end demo run on ONE idle GPU: API-1 service (trajgen, live diffusion) + API-3 run in Isaac Lab (sonic, RTX camera, |
