# `scripts/orchestrator/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `ah.sh` | Manual invocation (issue 077): thin wrapper around `python -m agentic_humanoids.orchestrator.cli` in the sonic env. |
| `analyze_approach_arm.py` | Approach-arm diagnostics of walk-up press runs (API-2 run directories with ``telemetry.npz`` + ``result.json``). |
| `analyze_handoff.py` | Segment hand-off diagnostics of button-press runs (``run_button_experiment.py`` directories: ``rows.jsonl`` + |
| `build_press_bank.py` | Build the stand-in-place press bank used by the orchestrator (trajgen env: DreamControl pickles need jax/torch). |
| `diag_c3p_landmarks.py` | C3p landmark diagnostics: why does perception's pelvis estimator see no landmark (DR on, left-hand cells)? |
| `pick_compare.py` | Old-vs-new table for pick run roots (rows.jsonl + per-run result.json / plan.json / telemetry.npz of pick_run.py). |
| `pick_ground_workspace.py` | 062 evidence: how low can the palm go from the generated crouches with the waist fixed (G1 29-DoF, 27 + zeros)? |
| `pick_render_clip.py` | DEBUG ONLY: kinematic MuJoCo replay of executed pick / place runs side by side (any task id, `pick/` + `place/` cells, the run's `config_snapshot.json` overrides); every frame labelled `KINEMATIC REPLAY - no physics`. The run's real video is `<run>/video/` (Isaac RTX). |
| `pick_report.py` | Markdown tables from pick run directories (rows.jsonl + summary.json written by scripts/orchestrator/pick_run.py). |
| `pick_run.py` | Seeded pick / place runs through SONIC (061 tabletop side pick, 062 ground pick, 082 NL pick via API-3, 083 ball-to-basket, M0b t_sort_probe); records every cell's Isaac RTX video into `<out>/<run_id>/video/` (`--no-video` off; RTX needs `AH_ISOLATE=bwrap`). |
| `pick_walk_calibration.py` | Measured SONIC walk displacements per walk-bank prefix (clip, stop frame), from executed approach logs. |
| `sort_reach_map.py` | M0a probe (kinematic, CPU): where can 3 buckets stand so the robot places a held 6 cm cube into each from ONE stance? |
| `probe_runtime.py` | Smoke probe of the orchestrator runtime (sonic env, one GPU): stand, place a button in front, plan a stand-in-place |
| `render_press_clip.py` | DEBUG ONLY: MuJoCo kinematic replay of orchestrator run directories (``telemetry.npz``) side by side, labelled `KINEMATIC REPLAY - no physics`. |
| `render_play_motion_clip.py` | DEBUG ONLY: MuJoCo kinematic replay of ``play_motion`` runs side by side, labelled `KINEMATIC REPLAY - no physics` (the runs' own videos: `<out>/video/`). |
| `run_button_experiment.py` | Closed- vs open-loop button presses through API-2 (``execute_skill``) on SONIC + Isaac Lab (sonic env, one GPU). |
| `run_checks_gpu.sh` | GPU checks of the orchestrator on ONE GPU (launch via scripts/remote/clifford/run_job.sh): |
| `run_m2e_m3d.sh` | Orchestrator GPU experiments, sequential on ONE GPU (launch via scripts/remote/clifford/run_job.sh): |
| `render_nl_demo.py` | One demo mp4 from a ``run_nl_demo.py`` output directory: title cards + each case's Isaac RTX video (`<case>/video/world_camera.mp4`); labelled MuJoCo replay only for cases recorded without it (`--replay` forces it). |
| `run_nl_button.py` | API-3 natural-language button press (issue 081) over seeded button positions (sonic env, one GPU). |
| `run_full_pipeline.sh` | The whole pipeline live on ONE idle GPU: Claude agent -> live-camera perception -> API-1 live generation -> API-2 -> SONIC. |
| `run_nl_demo.py` | End-to-end skills demo through API-3 (sonic env, one GPU): typed instruction -> agent -> perception -> API-2 -> SONIC; records each case's Isaac RTX video (`<case>/video/`, `--no-video` off). |
| `run_play_motion.py` | ``play_motion`` (issue 155) over SONIC example clips x seeds through API-2 ``execute_skill`` (sonic env, one GPU); Isaac RTX video per run in `<out>/video/<clip>_s<seed>/` (`--no-video` off). |
| `smoke_api1_live.sh` | Live API-1 check of the reach escalation path: start the API-1 service (trajgen env, live diffusion) and run the |
| `smoke_execute_skill.py` | Script-only API-2 smoke test (060.2 acceptance call; no CLI, no agent): runs ``execute_skill`` and checks the result schema. |
| `smoke_stream1.py` | Smoke runs of the API-2 / API-3 switches added in stream 1 (sonic env, one GPU, one Isaac process per group). |
| `summarize_runs.py` | Print markdown tables from orchestrator experiment ``summary.json`` files (run_button_experiment / run_nl_button). |
| `free_motion_run.py` | `free_motion` (M3) Isaac validation (sonic env, one GPU): `validation.prompts` x `validation.seeds` through API-2 -> API-1 HTTP -> SONIC; survival, root-relative MPJPE, Isaac RTX video per prompt for `video_seeds`, one live-agent run (`--agent claude_cli`); writes `rows.jsonl`, `summary.json`, `agent/loop.json`. |
| `run_free_motion.sh` | Launcher for `free_motion_run.py`: starts the API-1 server on the GPU, waits for health, warms up (K = 1 request), runs the Isaac job on the same GPU (`AH_GPU_SHARE`, `AH_ISOLATE=bwrap`), stops the server. Usage `run_free_motion.sh <gpu> <port>`, output `FM_OUT`. |
| `wrist_effort_probe.py` | Why a wrist joint stops short in Isaac: per-step reference / SONIC action / PD target / measured angle / torque of the six wrist joints during `rotate_wrist` calls, the asset's limits and gains, and a verdict per call (`policy_target`, `effort_limit`, `joint_limit`, `tracking`). Physics only (any cluster). |
