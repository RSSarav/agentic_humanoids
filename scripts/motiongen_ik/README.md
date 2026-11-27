# `scripts/motiongen_ik/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `build_workspace.py` | Build + persist the G1-29 arm reachability maps (issue 037) into assets/workspace/. |
| `eval_reachable_grid.py` | G2A check: kinematic target error after the 130 arm IK over the 037 reachable button set. CPU only (trajgen or sonic env). |
| `exp_ik_correct.py` | Displacement sweep of the target-correcting arm IK (issue 130) on real DreamControl button clips. |
| `exp_radius_sonic.py` | Issue 130 radius experiment: does SONIC still track an arm-IK-corrected reference, per correction size? (decides |
| `gen_reachable_grid.py` | Generate stand-in-place button references for every reachable benchmark cell (G2A input). Trajgen env, one GPU. |
| `reachable_set_report.py` | Reachable-set artifact (issue 037): JSON grid + small plot under runs/ik/. CPU only (trajgen or sonic env). |
| `render_ik_demo.py` | Demo clip for the target-correcting arm IK (phase1 M2A): one stand-in-place Button_Press reach, 4 different targets. |
| `workspace_report.py` | Reachability report for the button task (issue 037): which of the proposal's targets are reachable (G1-29, kinematic only). |
