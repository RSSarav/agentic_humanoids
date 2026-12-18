# Developer guide

The full technical overview: environments, how to run each component, milestone results and the working rules. For a short introduction, see the [README](../README.md).

The system grounds natural-language instructions in a scene, generates or retrieves G1 references, and tracks them with pretrained SONIC in Isaac Lab. API-3 supports replay, keyword-based testing and a live Claude provider. In the recorded live demo the agent used simulator ground truth, API-1 generated the button reaches, and named gestures used stored clips.

The deployment publisher can send references to the onboard G1 decoder. See the [proposal audit](proposal_audit.md) for the hardware branch and remaining physical tests.

```
instruction + perception (gt | oracle | learned | hybrid) ──► agent ──► grounded skill + target
                                                                                       │
   eval ◄── Isaac Lab + SONIC (closed-loop re-grounding, arm IK/servo) ◄── adapter ◄── motiongen (API-1)
                     API-2 execute_skill            API-3 execute_instruction
```

Documentation starts at [docs/index.md](index.md); measured results are in
[docs/results.md](results.md); architecture, design choices and work in progress are in
[docs/architecture.md](architecture.md).

> `assets/`, `submodules/`, `.envs/`, `runs/` and `logs/` are not in git (see `.gitignore`); a clone builds or
> fetches them as described in [docs/getting_started.md](getting_started.md).

## Layout

| Path | What it holds |
|---|---|
| `src/agentic_humanoids/<module>/` | the shared package: pure Python (pydantic v2 + numpy), installed editable into every env; one README per module |
| `services/motiongen_server/` | API-1 localhost HTTP job service (trajgen env, one GPU) |
| `configs/` | every tunable number (YAML); `configs/versions.yaml` = env / pin / checkpoint manifest |
| `scripts/` | runnable entry points by area; `scripts/remote/clifford/` = host setup + the GPU job runner `run_job.sh` |
| `scripts/setup/` | `check_setup.sh` (read-only setup check), `check_doc_paths.py` (guide path check) |
| `scripts/ah` | one entry point: `setup` (runs `check_setup.sh`), `test` (`scripts/ci/run_checks.sh`), `smoke <gpu> [--tasks]` (Isaac boot -> `SMOKE_OK`, DreamControl tasks -> `TASK_SMOKE_OK`), `sim-test <gpu>`; `AH_DRY_RUN=1` prints the commands |
| `tests/{unit,contract,gpu,sim}/` | pytest; markers `sim`, `gpu`, `llm` (never selected), `slow` |
| `schemas/json/` | exported JSON schemas of the API models |
| `docs/` | documentation: getting started, APIs, architecture, one page per module, measured results, reproduction guide |
| `submodules/` | upstream clones at pinned commits (`scripts/remote/clifford/submodules.pins`); never modified |
| `assets/` | OmniControl checkpoint, GloVe vectors, arm-workspace maps (not in git) |

Modules: [common](../src/agentic_humanoids/common/README.md) ·
[schemas](../src/agentic_humanoids/schemas/README.md) · [frames](../src/agentic_humanoids/frames/README.md) ·
[render](../src/agentic_humanoids/render/README.md) · [sim](../src/agentic_humanoids/sim/README.md) ·
[adapter](../src/agentic_humanoids/adapter/README.md) · [motiongen](../src/agentic_humanoids/motiongen/README.md) ·
[skills](../src/agentic_humanoids/skills/README.md) · [tracking](../src/agentic_humanoids/tracking/README.md) · [orchestrator](../src/agentic_humanoids/orchestrator/README.md) ·
[perception](../src/agentic_humanoids/perception/README.md) · [agent](../src/agentic_humanoids/agent/README.md) ·
[eval](../src/agentic_humanoids/eval/README.md) · [deploy](../src/agentic_humanoids/deploy/README.md) ·
[real](../src/agentic_humanoids/real/README.md) ·
[ui](../src/agentic_humanoids/ui/README.md)

## Environments

There are three uv virtualenvs under `.envs/`. They are built on each host and never copied or merged. Data
crosses between envs only as CanonicalMotion `.npz` + JSON. Exact versions, git pins and checkpoint SHA-256
are in `configs/versions.yaml`.

| Env | Python | Main packages (from `configs/versions.yaml`) | Used for |
|---|---|---|---|
| `trajgen` | 3.10.22 (uv-managed) | torch 2.8.0+cu126, jax 0.6.2, pyroki @388e43e, clip-anytorch 2.6.0 | OmniControl diffusion, PyRoki retarget + arm IK, API-1 service |
| `sonic` | 3.11.18 | isaacsim 5.1.0.0, isaaclab 2.3.2.post1, torch 2.7.0, gear_sonic 0.1.0, mujoco 4.0.1, transformers 5.17.0 | Isaac Lab + SONIC, scenes, perception, orchestrator, agent replay, eval, MuJoCo EGL rendering |
| `dreamcontrol` | 3.10 (Isaac Sim 4.5) | not built by default | reading upstream DreamControl RL envs only; agents avoid it |

Upstream pins are DreamControl `ec28b50` and GR00T-WholeBodyControl (SONIC) `1e1ec4f`. The SONIC checkpoint is
`sonic_release/last.pt` from HF `nvidia/GEAR-SONIC`.

## Quickstart (from the repo root, on a host where the envs exist)

```bash
scripts/setup/check_setup.sh                                   # read-only: tools, pins, envs, checkpoints, GPUs, CPU tests -> SETUP_CHECK: PASS
python3 scripts/tools/versions_manifest.py --check --fast      # envs + pins + checkpoint sizes vs configs/versions.yaml (drop --fast to hash)
scripts/ci/run_checks.sh -p "tests/unit/test_errors.py tests/unit/test_motion.py tests/unit/test_frames.py tests/unit/test_schemas.py tests/unit/test_common_infra.py"
CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q tests/unit/test_agent_golden.py      # replayed agent, 101 golden cases
CUDA_VISIBLE_DEVICES= scripts/orchestrator/ah.sh run-skill --skill press_button_stand --target 0.5 -0.2 1.0 --dry-run   # API-2 request validation
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv                          # pick an idle GPU G (never GPUs other jobs use)
scripts/remote/clifford/run_job.sh G logs/smoke_sonic.log .envs/sonic/bin/python scripts/sim/smoke_test_isaacsim.py \
    --experience .envs/sonic/lib/python3.11/site-packages/isaaclab/apps/isaaclab.python.headless.kit       # -> SMOKE_OK in the log
scripts/remote/clifford/run_job.sh G logs/orch_cli_nl.log scripts/orchestrator/ah.sh run-instruction "Press the elevator button" \
    --case-id direct_001 --button 1.6 0.1 1.0 --out runs/orchestrator/cli_instruction                    # API-3 end to end in Isaac
```

The first six commands were run from a clean shell (`env -i`) for this README. Their logs are
`logs/readme_quickstart*.log` and `logs/check_setup.log`. The last two are GPU jobs and were not re-run for
the README. The Isaac smoke run printed `SMOKE_OK` on the GPU host, and the API-3 command is the re-run line of
the M3D milestone run. `run_job.sh`
refuses a busy GPU and ends its log with `[run_job] EXIT_CODE=<n>`.

**Building a fresh host** (envs, upstream clones, checkpoints, perception models, known fixes) is covered in
[docs/reproduce.md](reproduce.md). In short:
`UV_PYTHON_PREFERENCE=only-managed scripts/remote/clifford/02_setup_envs.sh all`, then `scripts/setup/check_setup.sh`.

## Components: how to run each one

Run every command from the repo root. `G` is an idle GPU index (check `nvidia-smi` first). GPU work always goes
through the job runner, which refuses a busy GPU and ends its log with `[run_job] EXIT_CODE=<n>`. On a shared host,
put `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2` in front of CPU commands. The CPU commands below were run for this
section (durations from a loaded host). The GPU commands were checked with `--help` / `--dry-run`, or are the lines
that produced the measured results. Experiments read local data that a fresh clone builds first
([getting_started §3](getting_started.md#3-local-data-some-modules-read-built-from-the-submodules)).

| Component | What it does | Env | Config | Docs |
|---|---|---|---|---|
| Setup | builds `.envs/trajgen` and `.envs/sonic`, checks pins and checkpoints | system `python3` + uv | `configs/versions.yaml` | [getting_started](getting_started.md) |
| Foundation | errors, logging, config loader, run manifests; `CanonicalMotion` and API models; frames | any | `configs/<group>/*.yaml` (loader) | [common](modules/common.md), [schemas](modules/schemas.md), [frames](modules/frames.md) |
| Adapter | DreamControl 27-DoF pkl -> `CanonicalMotion` (+0.035 m, once) -> SONIC motion library | trajgen (import), any | `configs/adapter/adapter.yaml` | [adapter](modules/adapter.md) |
| Motiongen | target-conditioned generation, ranking, cache/bank; button and pick skills | trajgen + GPU (bank: CPU) | `configs/motiongen/*.yaml`, `configs/skills.yaml` | [motiongen](modules/motiongen.md) |
| IK + reachability | reachability maps, target-correcting arm IK | any, CPU | `configs/motiongen/ik.yaml` | [motiongen_ik](modules/motiongen_ik.md) |
| API-1 service | localhost HTTP job server + `MotionGenClient` | server: trajgen + GPU; client: any | `configs/motiongen_service.yaml` | [motiongen_service](modules/motiongen_service.md) |
| Tracking | `SonicTracker`: SONIC in Isaac Lab, hot-swapped references, guards, telemetry | sonic + GPU | `configs/tracking.yaml` | [tracking](modules/tracking.md) |
| Sim | scenes, button wall, attachment grasp, detectors, ground truth | sonic (pure parts: any) | `configs/sim/*.yaml`, `configs/scenes/button.yaml` | [sim](modules/sim.md) |
| Render | MuJoCo EGL kinematic replay to small mp4 clips | sonic + GPU (EGL) | `configs/render.yaml` | [render](modules/render.md) |
| Perception | torso RGB-D -> `SceneGraph`; backends `gt`, `oracle`, `learned`, `hybrid` | sonic (core: any) | `configs/perception.yaml` | [perception](modules/perception.md) |
| Agent | replay or live LLM agent: tools, parsing, validation, grounding | any, CPU | `configs/agent/agent.yaml`, `configs/skills.yaml` (`agent` + `semantics`) | [agent](modules/agent.md) |
| Orchestrator | API-2 `execute_skill`, API-3 `execute_instruction`, `ah.sh` CLI | sonic + GPU (fake runtime: CPU) | `configs/orchestrator.yaml`, `configs/orchestrator_retry.yaml` | [orchestrator](modules/orchestrator.md) |
| Eval | metrics, protocol, sweep runner, analysis and aggregation, figures, regression | any (sweep workers: GPU) | `configs/experiments/`, `configs/eval_gates.yaml`, `configs/eval_regression.yaml` | [eval](modules/eval.md) |
| Deploy | reference stream to SONIC's deployment binary (ZMQ protocol v1) and a read-only recorder of its state; not run against the binary yet | any, CPU | `configs/deploy.yaml`, `configs/deploy_recorder.yaml` | [deploy](modules/deploy.md) |
| Real robot | one head-camera capture + instruction -> checked SONIC reference folder for a standing press (planned offline, sim2sim gate); Inspire hand bring-up and grasp tools | planning: CPU (Python 3.10+); sim gate: GPU; hand tools: Python 3.8+ stdlib | `configs/real/g1_real.yaml`, `configs/real/hosts.example.env` | [real](modules/real.md), [real_robot](real_robot.md), [inspire_hands](inspire_hands.md) |
| GPU job runner | one idle GPU per job, headless env, log + exit code; opt-in sharing | shell | env vars | [getting_started §4](getting_started.md#4-running-on-a-gpu) |
| Demo video | joins existing clips, title cards and cited numbers into one mp4 | sonic, CPU | `configs/demo_v1.yaml` | docstring of `scripts/demo/build_demo.py` |

**Setup** (30-60 min, no GPU, idempotent; `FORCE=1` rebuilds an env):
```bash
UV_PYTHON_PREFERENCE=only-managed scripts/remote/clifford/02_setup_envs.sh all      # or: trajgen | sonic
scripts/setup/check_setup.sh                                                         # -> SETUP_CHECK: PASS (about 1 min)
.envs/sonic/bin/python -m pytest -q tests/unit/test_setup_scripts.py tests/unit/test_versions_manifest.py
```

**Foundation** (common, schemas, frames; library only, the API is on the module pages):
```bash
for e in trajgen sonic; do .envs/$e/bin/python scripts/tools/export_json_schemas.py --check; done   # schemas/json/ matches the models: OK twice
.envs/sonic/bin/python -m pytest -q tests/unit/test_errors.py tests/unit/test_common_infra.py tests/unit/test_motion.py tests/unit/test_schemas.py \
  tests/unit/test_frames.py --doctest-modules src/agentic_humanoids/common src/agentic_humanoids/schemas src/agentic_humanoids/frames
```

**Adapter** (bulk import; Kick, Sit and Pick work the same way):
```bash
JAX_PLATFORMS=cpu .envs/trajgen/bin/python -m agentic_humanoids.adapter.import_dc \
  submodules/DreamControl/TrajGen/sample/Button_Press_sim2 runs/import_dc/Button_Press --task Button_Press    # 96/96 imported, ~5 s
JAX_PLATFORMS=cpu .envs/trajgen/bin/python -m pytest -q tests/unit/test_adapter_*.py --doctest-modules src/agentic_humanoids/adapter
```

**Motiongen** (live generation needs the OmniControl checkpoint; the first request in a process compiles JAX for 2-3 min,
then a K=8 request takes about 2 min). The pick bank used below is built on a GPU by `scripts/motiongen/pick_experiments.py`.
```bash
.envs/sonic/bin/python -m agentic_humanoids.motiongen.registry       # skill ids + status (pick_* experimental; kick_ball, sit: no generator)
scripts/remote/clifford/run_job.sh G logs/motiongen_demo.log .envs/trajgen/bin/python scripts/motiongen/run_generate.py \
  --skill press_button_stand --target 0.30 0.20 1.1                    # -> runs/motiongen/requests/<id>/{motion.npz,result.json}
.envs/sonic/bin/python -c "from agentic_humanoids.motiongen.api import generate_motion as g; r = g({'skill_id': 'pick_top_table', \
  'target': {'position': [0.31, -0.13, 0.92], 'frame': 'robot_base', 'frame_pose_world': {'pos': [0, 0, 0]}}, \
  'options': {'mode': 'bank_only'}}); print(r.state.value, r.provenance.extra['source'])"     # CPU -> SUCCEEDED bank
.envs/sonic/bin/python -m pytest -q -m "not gpu" tests/unit/test_motiongen_*.py                # ~2 min
```

**IK + reachability** (maps in `assets/workspace/` are built on first use, about 1 min each on CPU):
```bash
.envs/sonic/bin/python -c "from agentic_humanoids.motiongen.ik.reachable_set import button_reachability as b; \
  print(b([0.30, 0.2, 1.1]).reason, b([0.30, 0.0, 1.4]).reason)"      # robot_base targets -> ok out_of_reach
JAX_PLATFORMS=cpu .envs/trajgen/bin/python -m pytest -q tests/unit/test_motiongen_ik.py tests/unit/test_motiongen_ik_api.py \
  --doctest-modules src/agentic_humanoids/motiongen/ik
```

**API-1 service** (from Python: `MotionGenClient("http://127.0.0.1:8765").generate_motion(req)`, see [apis.md](apis.md#api-1-generate_motion)):
```bash
services/motiongen_server/start_server.sh G 8765          # trajgen + 1 GPU; log logs/api1_server_8765.log
curl -s http://127.0.0.1:8765/healthz                      # "ready": true once the models are loaded
.envs/sonic/bin/python services/motiongen_server/smoke.py --url http://127.0.0.1:8765 --target 0.30 -0.15 1.0 \
  --k 4 --respacing ddim50 > logs/api1_smoke.log 2>&1      # client-side acceptance run (minutes)
services/motiongen_server/stop_server.sh 8765
.envs/sonic/bin/python services/motiongen_server/app.py --backend fake --port 0 --ready-file runs/motiongen/server/fake.json   # CPU fake server
.envs/sonic/bin/python -m pytest -q -m "not gpu" tests/unit/test_motiongen_api_*.py tests/contract/test_api1_contract.py \
  --doctest-modules src/agentic_humanoids/motiongen/service                                    # ~45 s
```

**Tracking** (one `SonicTracker` per process; the Python API is on the module page):
```bash
scripts/remote/clifford/run_job.sh G logs/tracking_validate_main.log .envs/sonic/bin/python \
  scripts/tracking/validate_tracking.py --stage main        # one Isaac launch per stage -> runs/tracking/validation/<stage>.json
.envs/sonic/bin/python scripts/tracking/metrics_from_telemetry.py runs/tracking/g2d/A/telemetry.npz   # metrics of a saved run (stage g2d --tag A), CPU
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_tracking_*.py --doctest-modules src/agentic_humanoids/tracking
```

**Sim** (scene spec + ground truth on CPU; the smoke runs need `runs/import_dc/{Kick,Sit}`):
```bash
.envs/sonic/bin/python -c "from agentic_humanoids.sim.scenes import build_scene; from agentic_humanoids.sim.ground_truth import \
  compute_ground_truth; from agentic_humanoids.frames import Pose; gt = compute_ground_truth(build_scene('tabletop', seed=0), {}, \
  Pose([0, 0, 0.79])); print(gt.to_scene_graph(exclude_classes=('table',)).ids())"      # -> ['mug_red', 'box_blue', 'ball_green']
scripts/remote/clifford/run_job.sh G logs/sim_m3a_smoke.log scripts/sim/run_m3a_smoke.sh   # 8 Isaac launches: scenes, grasp, detectors (~17 min)
.envs/sonic/bin/python -m pytest -q tests/unit/test_sim_detector_placement.py tests/unit/test_detector_pick_basket.py \
  tests/unit/test_detector_kick_sit.py tests/unit/test_grasp_attach.py tests/unit/test_scene_specs.py --doctest-modules src/agentic_humanoids/sim
```

**Render** (the job runner sets `MUJOCO_GL=egl`):
```bash
scripts/remote/clifford/run_job.sh G logs/render_clip.log .envs/sonic/bin/python services/motiongen_server/render_result.py \
  --out runs/render/clip.mp4 --label press runs/motiongen/requests/<id>/motion.npz      # any CanonicalMotion .npz -> mp4
scripts/remote/clifford/run_job.sh G logs/render_press.log .envs/sonic/bin/python scripts/orchestrator/render_press_clip.py \
  --runs runs/orchestrator/cli/<id>:press --out runs/render/press.mp4                    # replay of an API-2 run's telemetry
.envs/sonic/bin/python -m pytest -q tests/unit/test_render_math.py --doctest-modules src/agentic_humanoids/render   # CPU part
scripts/remote/clifford/run_job.sh G logs/render_tests.log env MUJOCO_EGL_DEVICE_ID=0 .envs/sonic/bin/python -m pytest \
  tests/unit/test_render_math.py tests/unit/test_render_smoke.py -p no:cacheprovider    # EGL part
```

**Perception** (`learned` / `hybrid` need the Hugging Face models from [getting_started §2](getting_started.md#2-external-assets-a-clone-must-fetch)):
```bash
scripts/perception/run_m3b.sh G      # Isaac RTX torso camera (bwrap) + MuJoCo twin + every backend + numbers (~8 min) -> runs/perception/m3b
.envs/sonic/bin/python -m agentic_humanoids.perception --perception oracle --frames runs/perception/m3b/rtx/frames \
  --out runs/perception/oracle       # one backend on captured frames: PerceptionResult JSON per frame + summary.json (seconds)
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_perception_*.py --doctest-modules src/agentic_humanoids/perception
```

**Agent** (no LLM, no network):
```bash
.envs/sonic/bin/python scripts/agent/run_demo.py      # 10 representative cases + all 101 golden cases -> "101 cases, 0 mismatches" (~5 s)
.envs/sonic/bin/python -m pytest -q tests/unit/test_agent_*.py --doctest-modules src/agentic_humanoids/agent
```

**Orchestrator** (prints one JSON line; exit 0 SUCCEEDED, 1 TASK_FAILED, 2 validation, 3 ERROR, 4 ABORTED,
5 NEEDS_CLARIFICATION, 6 unavailable; real runs need the press banks from getting_started §3):
```bash
scripts/orchestrator/ah.sh run-skill --skill press_button_stand --target 0.5 -0.2 1.0 --dry-run    # -> {"status":"VALID",...}, no simulator
scripts/remote/clifford/run_job.sh G logs/orch_cli.log scripts/orchestrator/ah.sh run-skill --skill press_button_stand \
  --target 0.5 -0.2 1.0 --out runs/orchestrator/cli       # API-2 in Isaac Lab + SONIC; --condition C3 | C1b | C5 | ...
scripts/remote/clifford/run_job.sh G logs/orch_cli_nl.log scripts/orchestrator/ah.sh run-instruction "Press the elevator button" \
  --case-id direct_001 --button 1.6 0.1 1.0 --out runs/orchestrator/cli_instruction     # API-3, replayed agent
.envs/sonic/bin/python -m pytest -q tests/unit/test_orchestrator_*.py --doctest-modules src/agentic_humanoids/orchestrator   # fake runtime, ~1.5 min
```

**Eval** (the stub backend gives SYNTHETIC outcomes: it checks the plumbing only):
```bash
.envs/sonic/bin/python -m agentic_humanoids.eval.sweep plan all --profile smoke       # expand every experiment, run nothing
.envs/sonic/bin/python -m agentic_humanoids.eval.sweep run E3 --profile tiny --backend stub --launcher inline --exp-dir runs/E3_stub --quiet
.envs/sonic/bin/python -m agentic_humanoids.eval.analysis runs/E3_stub                # -> runs/E3_stub/_analysis/ (verdict.json, report.md)
.envs/sonic/bin/python -m agentic_humanoids.eval.aggregate runs/E3_stub               # -> summary.{csv,md}, paired.csv, failures.csv
scripts/eval/make_figures.sh runs/E3_stub                                             # -> _figures/*_dr{on,off}.png|pdf, results_table_dr{on,off}.{md,tex}
scripts/eval/run_sweep.sh E1 smoke --gpus G       # real sweep in the background, one GPU per worker; progress runs/E1_smoke/status.json
scripts/eval/run_regression.sh --quick            # -> "regression: pass (...)"
.envs/sonic/bin/python -m pytest -q tests/unit/test_eval_*.py tests/contract/test_eval_regression.py --doctest-modules src/agentic_humanoids/eval   # ~2 min
```

**GPU job runner** (exports `CUDA_VISIBLE_DEVICES`, `OMNI_KIT_ACCEPT_EULA`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`,
`MUJOCO_GL=egl`, `TMPDIR=.tmp`; `services/motiongen_server/run_gpu.sh` is a host-neutral alias):
```bash
scripts/remote/clifford/run_job.sh G logs/x.log <command...>              # exit 0 started, 2 usage, 3 GPU busy (refused)
AH_GPU_SHARE=2 scripts/remote/clifford/run_job.sh G logs/a.log <command...>   # opt-in: up to 2 jobs of this checkout per GPU; any other process -> 3
AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh G logs/x.log <command...> # Isaac RTX camera jobs: only that GPU's device node is visible
.envs/sonic/bin/python -m pytest -q tests/unit/test_run_job_share.py
```
With `AH_GPU_SHARE`, at least `AH_GPU_MIN_FREE_MIB` (default 6000) MiB must stay free on the GPU.

**Demo video** (no simulation: it reads the existing milestone clips named in the config, which are not in git):
```bash
.envs/sonic/bin/python scripts/demo/build_demo.py --config configs/demo_v1.yaml --check   # storyboard + number provenance
.envs/sonic/bin/python scripts/demo/build_demo.py --config configs/demo_v1.yaml --plan    # timeline as JSON
.envs/sonic/bin/python scripts/demo/build_demo.py --config configs/demo_v1.yaml > logs/build_demo_v1.log 2>&1   # CPU, ~1 min; writes output.video
scripts/remote/clifford/run_job.sh G logs/rerender_v1.log scripts/demo/rerender_v1.sh   # optional 640x480 re-render of the press clips
.envs/sonic/bin/python -m pytest -q tests/unit/test_demo_build.py
```

## Results so far (measured)

| Milestone | Headline | Details / re-run |
|---|---|---|
| M0 foundation | 227 tests (unit + docstring examples) pass in `trajgen` and `sonic` | [reproduce §7](reproduce.md#7-re-runs-per-stage) |
| M1 render | SONIC-tracked wrist misses the button by 0.70 m from root drift, while the reference wrist comes within 0.062 m | `scripts/render/run_phase0_M1.sh` -> `runs/render/phase0_M1_numbers.json` |
| M2A generation | 81/81 reachable requests succeeded; post-IK contact error max 0.04 mm (stand) | [results: generation](results.md#generation-api-1) |
| M2B adapter | bulk import 98/98 Button, 68/68 Pick, 68/68 Kick, 1/1 Sit | [results: adapter](results.md#adapter) |
| M2C API-1 | HTTP job service + client, 2-3 min per warm job | [results: generation](results.md#generation-api-1) |
| M2D tracking | 14/14 DreamControl clips survive, mean mpjpe_l 21.2 mm; chained kick then press, pressed | [results: tracking](results.md#tracking-sonic-runtime) |
| M2E open loop | 1/6 presses; every miss is root drift | [results: button press](results.md#button-press-open-loop-vs-closed-loop-api-2) |
| M2E API-2 | walk-up 0/18 open loop vs 15/18 C3, 16/18 C3+S2; stand C3 5/15 vs C3+S2 15/15 | [results: button press](results.md#button-press-open-loop-vs-closed-loop-api-2) |
| M3A scenes | 257 unit/doctests passed (39 skipped), 12 sim tests passed | [reproduce §7](reproduce.md#7-re-runs-per-stage) |
| M3B perception | Isaac RTX torso camera + MuJoCo twin, four pluggable backends | [results: perception](results.md#perception) |
| M3C agent | 101 golden cases, 0 pipeline_expect mismatches (replay, no live LLM) | [results: API-3](results.md#natural-language-button-press-api-3) |
| M3D API-3 | "Press the elevator button": 9/10 succeeded with C3+S2 (n = 10, DR off, gt perception: a pipeline check) | [results: API-3](results.md#natural-language-button-press-api-3) |
| M4 infra | metrics reproduce mpjpe_l 21.597 mm (ref 21.6); regression suite catches the no-height-fix mutation (14/14 falls) | `scripts/eval/m4_metrics.py` -> `runs/eval/m4/results.json`; [results: tracking](results.md#tracking-sonic-runtime) |

The pre-registered protocol (E1-E4, E6, R153) is configured in `configs/experiments/` (`protocol_v1.yaml` and one
file per experiment). The benchmark runs (E1-E4 and the pelvis-source ablation) are summarized in the
[eval module README](../src/agentic_humanoids/eval/README.md#m4-headline-runs-e1-e4-abl).

## Working rules (binding for every contributor and agent)

- **Simulation only, headless.** Videos go to files. Long output goes to `logs/` and is read with `tail`/`grep`.
- **One idle GPU per process,** through `scripts/remote/clifford/run_job.sh`. Never touch other users' or other projects' processes.
- **Per module:** code in `src/agentic_humanoids/<module>/`, a `README.md` (purpose, how it works, interface,
  example I/O, env, tests). Every public function/class has a docstring with a runnable sample input and output.
  Tests must pass. Configurable numbers live in `configs/`.
- **Approval:** each module is presented to the user (per-file explanation, decisions, re-run snippet) and is
  marked accepted only after explicit approval.
- **After every milestone:** a short re-run snippet that reproduces the result, plus the numbers
  (summarized in [docs/results.md](results.md)). Demo clips are named `{phase}_{milestone}_completed.mp4` (MuJoCo EGL, small) with a
  sibling `.md`.
- **Phases:** Phase 1 = guided motion synthesis (M2A-M2C), Phase 2 = foundation-controller execution (M2D-M2E),
  Phase 3 = agentic orchestration (M3A-M3D). Foundations are `phase0_M0/M1` and evaluation is `phase4_M4`..
- **Paths:** relative to the repo root in code and docs, never host-specific absolute paths.
