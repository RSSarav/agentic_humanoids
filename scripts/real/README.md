# `scripts/real/`

Entry points for the physical G1 (module `real`, see `src/agentic_humanoids/real/README.md`). Walkthroughs:
`docs/real_robot.md` (standing press) and `docs/inspire_hands.md` (Inspire hands).

| Path | What it does |
|---|---|
| `g1_task.sh` | Workstation orchestrator for the standing press: check, setup, capture, plan, push, go, synthetic, review |
| `plan_task.py` | Server-side planning entry used by `g1_task.sh` |
| `build_dc_stand_bank.py` | Builds the standing-press motion bank (`runs/motiongen/bank/dc_real_v1`) |
| `plan_ground_pick.py` | Ground pick plan (SONIC walk + DreamControl top-grasp crouch, feet planted) for a given grasp point or `--in-place`; used by `g1_task.sh ground plan` |
| `build_ground_pick.py` | Dumps DreamControl's ground-pick pickles to `.npz` (`runs/real/dc_ground_npz`); used by `g1_task.sh ground setup` |
| `sim_gate.sh`, `sim_gate_eval.py` | Sim-to-sim gate of an exported SONIC folder before it goes to the robot; also scores the touch in the world from the sim's true state (`sim_gate.touch_gate`) |
| `touch_sim.py` | Touch bench: one MuJoCo session (deploy binary in zmq_manager mode), a suite of virtual box placements from `configs/real/touch_bench.yaml` (`stand`, `stand_wide`, `walk`), each planned with the real press planner, streamed, scored (`real.touch_eval`); `--set key=value` config overrides, `--iterations N` per-target learning; writes `trial_<k>/result.json` + `summary.json` |
| `plan_push_chair.py` | Plans a chair push from one capture (`real.push_chair`): `push/{plan.json, walk.json, upper_body.json, seen.png}`; run through `g1_task.sh chair plan` |
| `push_sim.py` | Chair push bench: the `touch_sim.py` session plus a physical chair (`headless_sim.py --scene-objects`), suites in `push_chair.sim.suites`, each trial planned with `push_chair.plan_push` from the chair's true pose and scored with `real.sim_objects.score_push`. Not run yet |
| `push_render.py` | Video and still strip of a `push_sim.py` run from its true logs (`<run>/video/`); needs mujoco + EGL and ffmpeg |
| `fit_touch_model.py` | Fits `executor.aim_model` (affine feed-forward correction of the touch error) from touch bench results; `--write` puts it in `configs/real/g1_real.yaml` |
| `twin_refine.py` | Sim twin: subtracts a plan's sim-gate touch error from its aim and re-plans the press from the same geometry (`AH_TWIN=1 g1_task.sh plan ...` gates again) |
| `make_plan_graph.py` | `runs/real/plan_graph.html`: every robot run's agent plan (skills, order, reasoning) and every touch-bench trial's steps, each with the stages it went through and their numbers (`real.plan_graph`); `--fetch` copies the bench results from the planning machine first; `--serve --fetch` = live page on http://127.0.0.1:8765 (re-reads every 5 s, pulls the bench every 30 s) |
| `hand_task.sh` | Inspire hands: `net`, `probe`, `status`, `wiggle`, `move`, `clear`, `calibrate`, `grasp` |
| `robot/` | Scripts that run on or next to the robot: capture (`capture.sh`, `capture_rgbd.py`, `capture_lowstate.py`, `cam_stream.py`), `run_real.sh`, the Inspire hand tool `inspire_hand.py` plus its fake hand `inspire_hand_sim.py`, `stream_motion.py` (stream a reference into the running controller; `--servo servo.json` runs `reach_servo.py`, the proprioceptive reach correction, which needs `g1_kinematics.py` next to it; `g1_task.sh setup` copies both) |
| `sim/` | `headless_sim.py`: headless gear_sonic MuJoCo loop for sim-to-sim tests (upstream untouched); optional free objects (`--scene-objects`, `--object-log`, `--object-place`) |
| `deploy_patches/` | Local patches for a gear_sonic_deploy copy (never a submodule): soft stop, start pose, history padding; `apply_all.sh` applies them |

Touch bench (planning machine, repo root; one idle GPU, ~1 min per trial):
```bash
$AH_PY scripts/real/touch_sim.py --suite stand --n 12 --out runs/real/touch_bench/stand_base
$AH_PY scripts/real/touch_sim.py --suite stand --n 12 --set executor.approach.enabled=true --out runs/real/touch_bench/stand_approach
$AH_PY scripts/real/fit_touch_model.py runs/real/touch_bench/stand_approach --write
```
