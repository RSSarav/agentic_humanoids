# `scripts/real/`

Entry points for the physical G1 (module `real`, see `src/agentic_humanoids/real/README.md`). Walkthroughs:
`docs/real_robot.md` (standing press) and `docs/inspire_hands.md` (Inspire hands).

| Path | What it does |
|---|---|
| `g1_task.sh` | Workstation orchestrator for the standing press: check, setup, capture, plan, push, go, synthetic, review |
| `plan_task.py` | Server-side planning entry used by `g1_task.sh` |
| `ui_run.py` | One run of the live real-robot UI (`python -m agentic_humanoids.ui --real`): capture (rs_stream + `g1_task.sh capture-lowstate`) -> plan with UI events -> sim gate -> approval -> push / stream; `--dry-run`, `--action stand|raise_right_arm`, `--approval on|off`; a question about the scene is answered first with perception primitives (`real.ask`, `--ask on|off`, `--grounder`, `--sensor-cards`); `--init`: the read-only init checklist (`real.init_check`, checks concurrent); `--bringup`: the Init button (`real.robot_init`); `--init`, `--bringup` and `--action stand` run under asyncio (one ssh link to the robot, SIGTERM cancels cleanly, logs `bringup.log` + `commands.jsonl` in the run folder) (docs/real_robot.md "Live UI") |
| `build_dc_stand_bank.py` | Builds the standing-press motion bank (`runs/motiongen/bank/dc_real_v1`) |
| `plan_ground_pick.py` | Ground pick plan (SONIC walk + DreamControl top-grasp crouch, feet planted) for a given grasp point or `--in-place`; used by `g1_task.sh ground plan` |
| `build_ground_pick.py` | Dumps DreamControl's ground-pick pickles to `.npz` (`runs/real/dc_ground_npz`); used by `g1_task.sh ground setup` |
| `sim_gate.sh`, `sim_gate_eval.py` | Sim-to-sim gate of an exported SONIC folder before it goes to the robot |
| `sim_planner_probe.sh`, `sim_planner_probe_eval.py` | Sim-to-sim probe of the SONIC planner explore moves (turn in place, squat + hold, release, walk after a turn) with the robot's `sonic_planner.py`; reports the sim's ground-truth yaw / position / pelvis height per step |
| `sim_stream_probe.sh` | Sim-to-sim probe of task-loop streamed motions (e.g. a trimmed DreamControl walk): stand, then `stream_motion.py --manager` each exported reference folder; reports the sim's pelvis displacement, turn, min pelvis z and fall per motion (`probe.json`) |
| `hand_task.sh` | Inspire hands: `net`, `probe`, `status`, `wiggle`, `move`, `clear`, `calibrate`, `grasp` |
| `robot/` | Scripts that run on or next to the robot: capture (`capture.sh`, `capture_rgbd.py`, `capture_lowstate.py`, `cam_stream.py`: live view + `/color.jpg`, `/color.mjpg`, `/rgbd.npz`), `run_real.sh`, and the Inspire hand tool `inspire_hand.py` plus its fake hand `inspire_hand_sim.py` |
| `sim/` | `headless_sim.py`: headless gear_sonic MuJoCo loop for sim-to-sim tests (upstream untouched) |
| `deploy_patches/` | Local patches for a gear_sonic_deploy copy (never a submodule): soft stop, start pose, history padding; `apply_all.sh` applies them |
