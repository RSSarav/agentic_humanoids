# `scripts/sim/`

Entry-point scripts (run from the repository root). Long output goes to `logs/`; GPU jobs go through `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <command...>`.

This README is drafted from each file's own docstring or header comment (`scripts/dev/draft_dir_readmes.py`).

| File | Purpose (from the file) |
|---|---|
| `analyze_m3a.py` | Analyze the M3A smoke runs under runs/sim/scenes_m3a/ -> summary JSON + compact table on stdout. |
| `build_dex3_link_hulls.py` | Cache the per-link Dex3 hand collision hulls (wrist_yaw_link frame) of SONIC's G1 asset. |
| `build_hand_geometry.py` | Cache the merged-hand collision vertices (wrist_yaw_link frame) for both hands. |
| `contact_probe_sim.py` | Contact-rule sim probe (Isaac Lab, headless, ONE GPU): who really pushes the button cap? |
| `make_m3a_configs.py` | Write the M3A smoke-run JSON configs (scene runs + button-tier probe runs) from configs/sim/m3a_smoke.yaml. |
| `measure_kick_placements.py` | Measure the kick-ball placement on every imported Kick clip (runs/import_dc/Kick/*.npz) -> min/median/max table. |
| `prepare_open_loop_clips.py` | Convert DreamControl Button_Press clips -> SONIC motion-lib PKL + per-clip button targets. |
| `render_m3a_clip.py` | Render internal/results/phase3_M3A_completed.mp4 from the M3A scene runs (MuJoCo EGL kinematic replay). |
| `reverify_press_contact.py` | Re-verify recorded button presses with the offline (geometric) contact verifier (CPU, sonic env). |
| `run_m3a_smoke.sh` | M3A scene smoke runs: one headless Isaac launch per run (SONIC robot + task scene + scripted probes), then the |
| `run_sim_eval.sh` | Run pretrained SONIC (unmodified submodule) headless in Isaac Lab with the button-wall scene and |
| `smoke_test_isaacsim.py` | Headless Isaac Sim boot test for a single, pre-selected GPU. |
| `summarize_open_loop.py` | Replay the detector over a recorded open-loop run and print/write the per-clip table. |
