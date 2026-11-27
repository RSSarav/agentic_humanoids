# Presenting the project: commands, expected output, talk track

Everything below runs from the repository root. Paths are repo-relative. Times and outputs were measured on the
project's GPU server (RTX 3090s, shared with other jobs), so treat them as typical, not guaranteed. The videos,
results files and run directories below are git-ignored outputs: they exist in the working copy that produced them,
not in a fresh clone.

**Never open a viewer on the server.** Everything is headless; copy the `.mp4` files to your own machine to play them.

## (a) Show: no GPU needed

| what | command | measured | expected output |
|---|---|---|---|
| **the demo video** | copy `demo_e2e_clip.mp4` (produced by `scripts/demo_e2e/build_stage_clip.py`, see *rebuild the demo video* in (b)) to your machine (e.g. VS Code explorer → right-click → Download) and play it | - | 49 s, 1280x720, 0.7 MB: the recorded run's robot + button (MuJoCo replay of the Isaac telemetry, button close-up inset) with a side panel naming the current pipeline stage (8 stages) |
| the clip's stage timeline (no rendering) | `CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python scripts/demo_e2e/build_stage_clip.py --timeline-only` | **1 s** | `{"duration_s": 49.32, "frames": 1233, "timeline": [[0.0, "1 Instruction", ...], [7.2, "4 Approach walk(s)", "walk 1 of 3"], ...]}` |
| the earlier long video | `demo_e2e.mp4`, produced by `.envs/sonic/bin/python scripts/demo_e2e/build_e2e_demo.py` (last row of this table) | - | 4 min 2 s, 1280x720, 6.87 MB |
| the earlier short montage | `demo_v1.mp4`, produced by `.envs/sonic/bin/python scripts/demo/build_demo.py --config configs/demo_v1.yaml` | - | 104 s |
| per-milestone clips | `ls internal/results/*_completed.mp4` | instant | 13 clips (M1, M1_compare, M2A, M2A_ik, M2A_pick, M2B, M2C, M2D, M2D_chain, M2E, M3A, M3B, M3D) |
| this run's numbers | `python3 -m json.tool runs/demo/e2e/20261123T193008Z/stages/numbers.json` | instant | `"status": "SUCCEEDED"`, `"max_travel_mm": 10.0`, `"hand_err_contact_mm": 16.2`, `"walks": 3`, `"api1_k": 8` ... |
| the run's TaskResult | `python3 -c "import json; r=json.load(open('runs/demo/e2e/20261123T193008Z/attempt0_seed0/result.json')); print(r['status'], r['decisions'][0]['skill_id'], {k: round(v, 1) for k, v in r['timings'].items() if v})"` | instant | `SUCCEEDED press_button {'perception_s': 4.6, 'llm_s': 0.3, 'generation_s': 105.0, 'execution_s': 216.5, 'total_s': 327.3}` |
| key results tables | `grep -A8 "^\| scenario \| condition \| pressed" docs/results.md` | instant | walk-up C1 **0/18**, C3 **15/18**, C3+S2 **16/18**; stand C1b 3/15, C3 5/15, C3+S2 **15/15** |
| repo layout | `find src/agentic_humanoids -maxdepth 1 -mindepth 1 -type d -not -name __pycache__ \| sort` and `ls scripts configs` | instant | 12 module packages: adapter, agent, common, eval, frames, motiongen, orchestrator, perception, render, schemas, sim, tracking |
| quick CPU tests | `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .envs/sonic/bin/python -m pytest -o addopts="" -q -p no:cacheprovider tests/unit/test_demo_e2e.py tests/unit/test_orchestrator_*.py` | **82 s** | `152 passed` |
| all CPU unit tests (sonic env) | `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 .envs/sonic/bin/python -m pytest -m "not sim and not gpu" tests/unit -o addopts="--strict-markers -ra" -p no:cacheprovider` | **5 min 28 s** | 1298 passed, 16 skipped (trajgen-only tests), 0 failed |
| API-2 offline validation (no simulator) | `scripts/orchestrator/ah.sh run-skill --skill press_button_stand --target 0.5 -0.2 1.0 --dry-run` | **0.5 s** | `{"status":"VALID","skill":"press_button_stand","exit_code":0,"simulator_started":false}` |
| replayed agent, whole golden set | `.envs/sonic/bin/python scripts/agent/run_demo.py` (also rewrites the M3C results summary) | **5 s** | `...; 101 cases, 0 mismatches` |
| API-1, bank-only (in-process, CPU) | `CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python scripts/demo_e2e/api1_request.py --transport library --mode bank_only --target 0.30 -0.20 1.0` | **1.2 s** (request 0.74 s) | `{"state": "SUCCEEDED", "source": "bank", "selected_index": 0, ... "selected_err_mm": 0.0 ...}` |
| rebuild the earlier long video from the saved run | `.envs/sonic/bin/python scripts/demo_e2e/build_e2e_demo.py` (`--check` = storyboard + number provenance only, 0.2 s) | **55 s** | last line `{"video": ".../demo_e2e.mp4", "duration_s": 242.48, "mb": 6.87, "segments": 19, "checks": {... all true}}` |

## (b) Live: one idle GPU

Check `nvidia-smi` first and pick an idle GPU (`<gpu>` below). `scripts/remote/clifford/run_job.sh` refuses a busy GPU,
runs the job in the background and ends the log with `[run_job] EXIT_CODE=<n>`. Wait for it with
`until grep -q EXIT_CODE <log>; do sleep 10; done` and read results with `tail`/`grep`, never by opening the log.
Isaac RTX cameras need `AH_ISOLATE=bwrap` (a one-GPU namespace).

| what | command | measured wall | expected output |
|---|---|---|---|
| **API-1 live generation over HTTP** (start, submit, fetch, stop) | `services/motiongen_server/start_server.sh <gpu> 8799` → `curl -s http://127.0.0.1:8799/healthz` (wait for `"ready": true`) → `.envs/sonic/bin/python scripts/demo_e2e/api1_request.py --transport http --url http://127.0.0.1:8799 --mode live --k 8 --target 0.30 -0.20 1.0` → `services/motiongen_server/stop_server.sh 8799` | ready **22 s**; first request **252 s** (incl. ~145 s one-time JAX compile); warm K = 8 request **105 s** | `{"state": "SUCCEEDED", "source": "live", "n_candidates": 8, "valid": 7, "selected_pre_ik_err_mm": 30.6, "selected_err_mm": 0.0, ...}` |
| **API-2 `execute_skill`**, stand-in-place button press (bank clip, C3+S2) | `scripts/remote/clifford/run_job.sh <gpu> logs/demo_api2.log scripts/orchestrator/ah.sh run-skill --skill press_button_stand --target 0.47 -0.2 1.0 --out runs/demo/api2` | **2 min 33 s** (94 s in the API) | `{"status":"SUCCEEDED","error":null,"success":true,"condition":"C3+S2","ee_err_world_mm_at_contact":24.45,"exit_code":0,"out":"runs/demo/api2/<id>"}` |
| **API-3 `execute_instruction`**, end to end (gt perception, bank clips, walk-up) | `scripts/remote/clifford/run_job.sh <gpu> logs/demo_api3.log scripts/orchestrator/ah.sh run-instruction "Press the elevator button" --case-id direct_001 --button 1.6 -0.1 1.0 --out runs/demo/api3` | **3 min 47 s** (180 s in the API; 3 walks) | `{"status":"SUCCEEDED","error":null,"decisions":["press_button"],"exit_code":0,"out":"runs/demo/api3"}`; `runs/demo/api3/result.json`: cap travel 10.0 mm, hand error 21.8 mm |
| **The full demo run**: API-1 service + RTX perception + live generation + API-3 | `nohup scripts/demo_e2e/run_e2e.sh <gpu> > logs/demo_e2e_launcher.log 2>&1 &` then `tail -5 logs/demo_e2e_launcher.log` | **11 min 7 s** (service 22 s, cold warm-up 252 s, Isaac launch 45 s, API-3 337 s) | `{"event": "attempt", ... "status": "SUCCEEDED", ... "travel": 10.0, "err": 16.23}` ... `E2E_EXIT=0` |
| perception capture with Isaac RTX (5 capture cases, all backends' inputs) | `AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/demo_rtx.log .envs/sonic/bin/python -m pytest -o addopts="" tests/sim/test_perception_rtx.py -m sim -q -p no:cacheprovider` | **69 s** | `7 passed in 68.33s` then `[run_job] EXIT_CODE=0` |
| **rebuild the demo video** from the saved run (MuJoCo EGL) | `scripts/remote/clifford/run_job.sh <gpu> logs/demo_clip.log .envs/sonic/bin/python scripts/demo_e2e/build_stage_clip.py --run runs/demo/e2e/20261123T193008Z` | **23 s** | one JSON line `{"video": ".../demo_e2e_clip.mp4", "duration_s": 49.32, "frames": 1233, "mb": 0.7, ..., "still": "runs/demo/e2e_clip_still.png"}` |
| stage visuals of a run (MuJoCo EGL) | `scripts/remote/clifford/run_job.sh <gpu> logs/demo_render.log .envs/sonic/bin/python scripts/demo_e2e/render_stages.py --run runs/demo/e2e/<stamp> --parts candidates ik execution` | **about 50 s** | three JSON lines (`candidates` 8 panels, `ik`, `execution` with segments approach0..2, reach) |

In the full demo run the RTX frame + oracle backend took 4.56 s (PERCEIVE state, including a 0.1 s render hold; backend 12 ms).

A short live sequence that fits in a talk: start `run_e2e.sh` at the beginning (it needs ~11 min), show `demo_e2e_clip.mp4` while it runs,
then `tail -5 logs/demo_e2e_launcher.log` and open the new `runs/demo/e2e/<stamp>/summary.json` at the end.

## (c) Talk track for `demo_e2e_clip.mp4` (the 8 pipeline stages)

The clip is one recorded run (`runs/demo/e2e/20261123T193008Z`): stages 1-3 are short holds on the robot standing at spawn,
execution plays in real time with the label switching at the logged segment boundaries, and it ends on the result. Pause
where you need more time. The stage order is the order the run executed: the reach is generated after the walk-up.

| video time | stage (panel line) | say | proposal phase / milestone |
|---|---|---|---|
| 0:00-0:02 | 1 Instruction ("Press the elevator button") | Language in, whole-body motion out, simulation only. One fresh run made for this talk, default condition C3+S2. | Phase 3, M3D (API-3) |
| 0:02-0:05 | 2 Perception (button found at (1.60, -0.10, 1.00) m) | The robot's own torso camera in Isaac RTX: RGB, depth, segmentation. The configured backend localizes the button to 0.4 mm; OWLv2 + SAM 2.1 on the same frame also 0.4 mm. | Phase 3, M3B (perception) |
| 0:05-0:07 | 3 Agent decision (agent: press_button(button_1)) | The agent is replayed: a pre-built tool call. It picks the skill and the object; the numbers come from perception, never from the model. | Phase 3, M3C (agent) |
| 0:07-0:28 | 4 Approach walk(s) (walk 1/2/3 of 3; stopped, pelvis re-measured) | SONIC walks the robot up in three walks; after each stop the pelvis is measured and the next walk is re-aimed. | Phase 2, M2D + M2E (SONIC, API-2) |
| 0:28-0:31 | 5 Motion generation (DreamControl: 8 candidates, best selected) | The simulator holds while API-1 generates the reach live (about 105 s wall on a shared GPU): 8 DreamControl diffusion candidates, all feasible, ranked; the best is 31 mm off before API-1's IK and exact after. | Phase 1, M2A + M2C (generation, API-1) |
| 0:31-0:33 | 6 Re-ground + arm IK (pelvis re-measured, reach re-planned) | Placed where the robot really stands the clip would be 60 mm off; the arm IK and a straight press stroke bring the prediction to 5 mm. | Phase 2, M2E (re-grounding) |
| 0:33-0:47 | 7 Reach + press (reaching; pressed: cap travel 10 mm) | SONIC tracks the reach with the arm servo; the cap goes in at 0:35 (close-up; the yellow dot is the Isaac fingertip, whose hand is longer than the MuJoCo mesh). 10 mm travel, hand 16 mm from the target. | Phase 2, M2D + M2E |
| 0:47-0:49 | 8 Result (SUCCEEDED) | TaskResult SUCCEEDED. Wall times: perception 4.6 s, generation about 105 s, execution about 217 s. | Phase 3, M3D |

## (d) Honest limitations (say these)

- **Simulation only.** Isaac Lab + pretrained SONIC, domain randomisation off in the demo; no hardware, no sim-to-real.
- **Replayed agent.** The tool calls are pre-built outputs; there is no live LLM, so agent results test the pipeline, not a model.
- **Attachment grasp.** SONIC's G1 asset has fixed Dex3 fingers; picks weld the object to the palm. Pick footage is generation only.
- **Perception tier.** The demo run used the `oracle` backend (renderer segmentation + sensor depth) as configured; the learned
  hybrid matches it on this frame, but learned monocular depth is off by ~0.2-0.5 m. Most closed-loop numbers use simulator poses.
- **Reach limits.** Buttons above about 1.25 m are marginal (the reach escalates to a larger IK radius / API-1; 1.33 m missed once);
  a button ~0.4 m to the side still fails because the walk clips only walk forward; right arm only.
- **Small n.** Grid results are n = 15-18 per condition and API-3 n = 10: pipeline checks, not benchmark claims. The E1-E4 benchmark,
  E6 (SMPL encoder) and R153 (retarget robustness) are running or pending; picking execution with SONIC has not been run.
- **Wall times** are from a shared server; live diffusion (K = 8) takes ~1.5-2 min warm and ~4 min on the first request.

## Where the measurements come from
All times above were measured for this sheet on one shared RTX 3090 server: the full demo run (`runs/demo/e2e/20261123T193008Z`,
`logs/demo_e2e_launcher.log`), `logs/demo_e2e_api2.log`, `logs/demo_e2e_api3.log`, `logs/demo_e2e_rtx_test.log`,
`logs/demo_e2e_cpu_tests_sonic.log`, `logs/demo_e2e_cpu_tests_quick.log`, `logs/demo_e2e_build.log`. API-2, API-3, the RTX test and
the stage renders shared one GPU with each other (`AH_GPU_SHARE=2`), so they may run somewhat faster alone.
