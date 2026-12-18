# Agentic Humanoids: documentation

The simulation runtime executes grounded instructions on a 29-DoF G1 in Isaac Lab. The deployment package streams references and records telemetry. The [real-robot workflow](real_robot.md) exports standing presses for operator playback. See the [original proposal](proposal.md), the [progress report](progress_report.md), the [motion generation options](motion_generation_options.md), the [generalist + sorting MVP plan](plan_generalist_mvp.md) and its [live status](status.md) and the [proposal audit](proposal_audit.md) for measured outcomes.

```
instruction ──► perception ──► agent (replay or live) ──► grounding ──► API-2 execute_skill
 "press the      torso RGB-D     picks skill_id +     scene graph     │ measure pelvis, re-ground target
  button"        camera ->       object_id (never     -> numeric      ▼
                 SceneGraph      numbers)             target          API-1 generate_motion (DreamControl:
                                                                       OmniControl diffusion -> PyRoki retarget
                                                                       -> arm IK -> ranking) or a motion bank
                                                                      │ CanonicalMotion (.npz, 29 joints)
                                                                      ▼
                                                                     adapter (27->29 DoF, ground fix, timing)
                                                                      ▼
                                                                     SONIC whole-body policy in Isaac Lab
                                                                      ▼
                                                                     success detectors + metrics (eval)
```

* **Generation**: DreamControl's OmniControl diffusion model produces human motion conditioned on a target, which is
  retargeted to the G1, then a target-correcting arm IK puts the hand exactly on the target.
* **Execution**: NVIDIA's pretrained GEAR-SONIC policy tracks the reference closed loop in Isaac Lab.
  SONIC (mode 0) has no root-position input, so the robot drifts in the world. The orchestrator handles this by
  measuring the pelvis and re-planning the reach where the robot actually stands ("re-grounding").
* **Agent**: simulation supports replay and live providers. The physical standing-press planner uses keyword matching.
* **Grasping** uses an **attachment abstraction**: SONIC's G1 asset has fixed Dex3 fingers, so the simulator
  welds the object to the palm. Every pick result says so.

## The three APIs

| API | Call | Runs in | Page |
|---|---|---|---|
| API-1 | `generate_motion(MotionRequest) -> MotionResult` (library, localhost HTTP job service, client) | `trajgen` env + 1 GPU (client: any env) | [apis.md](apis.md#api-1-generate_motion) |
| API-2 | `execute_skill(SkillRequest, runtime) -> ExecutionResult` | `sonic` env + 1 GPU (CPU fake runtime for tests) | [apis.md](apis.md#api-2-execute_skill) |
| API-3 | `execute_instruction(instruction, observation, runtime, agent_cfg) -> TaskResult` | `sonic` env + 1 GPU | [apis.md](apis.md#api-3-execute_instruction) |

Errors never cross a module boundary as bare exceptions: they come back as an `ErrorInfo` with one of 14
`ErrorCode`s ([common](modules/common.md#errors)).

## Module map (`src/agentic_humanoids/`)

| Module | What it does | Env |
|---|---|---|
| [common](modules/common.md) | errors, JSONL logging, GPU helpers, YAML config loader, run manifests | any |
| [schemas](modules/schemas.md) | `CanonicalMotion` (the cross-env motion format), API / scene / agent models, G1 joint constants | any |
| [frames](modules/frames.md) | coordinate frames (world, robot_base, pelvis, camera, HumanML3D), wxyz quaternions, `Pose` | any |
| [adapter](modules/adapter.md) | DreamControl 27-DoF -> `CanonicalMotion` -> SONIC motion library; validation, resampling, blending | any (importer: trajgen) |
| [skills](modules/skills.md) | skill catalogue (`configs/skills.yaml` v2): SkillSpec entries, constraint presets, legacy registry view, spec hashes | any |
| [motiongen](modules/motiongen.md) | target-conditioned DreamControl generation, skill registry, ranking, cache/bank (API-1 core) | trajgen + GPU |
| [motiongen/ik](modules/motiongen_ik.md) | reachability maps and the target-correcting arm IK | any (CPU) |
| [motiongen/service](modules/motiongen_service.md) | API-1 service wrapper, HTTP job server (`services/motiongen_server`), client | server: trajgen; client: any |
| [tracking](modules/tracking.md) | SONIC closed-loop runtime in Isaac Lab: hot-swappable references, guards, telemetry | sonic + GPU |
| [sim](modules/sim.md) | task scenes, button wall, attachment grasp, success detectors, ground truth | sonic (pure parts: any) |
| [render](modules/render.md) | MuJoCo EGL offscreen replay to mp4 (kinematic, headless) | sonic + GPU (EGL) |
| [perception](modules/perception.md) | torso RGB-D camera -> 3D targets -> `SceneGraph`, pluggable backends | sonic (core: any) |
| [agent](modules/agent.md) | configurable agent: tools from the registry, parsing, validation, grounding | any (CPU) |
| [orchestrator](modules/orchestrator.md) | re-grounding, API-2, API-3 state machine, retry policy, run reports, CLI | sonic + GPU |
| [eval](modules/eval.md) | metrics, statistics, gates, experiment protocol and sweep runner, figures, regression | any |
| [deploy](modules/deploy.md) | ZMQ reference publisher and read-only controller telemetry recorder | any (CPU) |
| [ui](modules/ui.md) | agent UI: replay a run's events in the browser (chat cards per tool call, "why?", detector chips, 2D scene, video) | sonic (fastapi, uvicorn) |
| [library](modules/library.md) | skill library: `library/*.yaml` catalogue (sensors, perception), `@register(entry_id, backend)` registry, Claude tools derived from it, provenance | any (CPU) |
| [taskloop](modules/taskloop.md) | generic task loop for any typed task on the real G1: plan graph + static check, fixed Claude tool catalogue, gates (verifier rule), retry guard, HERO correction window, track interfaces + fakes | any (CPU) |
| [real](modules/real.md) | camera and low-state capture, bank-based standing press, SONIC folder export and sim-to-sim checks ; Inspire hand bring-up tools (`scripts/real/hand_task.sh`, [inspire_hands.md](inspire_hands.md)) | planning on CPU, simulator on GPU; hand tools: Python 3.8+ stdlib |

Other top-level folders: `configs/` (every tunable number), `services/motiongen_server/` (API-1 launcher),
`scripts/` (experiments, setup, demos), `tests/{unit,contract,gpu,sim}/`, `schemas/json/` (exported JSON Schemas).

## Where to start

1. [getting_started.md](getting_started.md): build the two Python environments, fetch the external assets, run
   the CPU tests and a first smoke run. [reproduce.md](reproduce.md) has the full version.
2. [apis.md](apis.md): the three entry points with runnable examples.
3. [architecture.md](architecture.md): how the processes and modules fit together.
   - **Learning the code?** Start with the [learning map](architecture.md#12-learning-map-where-to-read-first). It is
     a "where to read first" route through every pipeline stage, with 1-3 files and functions per stage.
   - **Architecture v2 (in progress):** [architecture.md §11](architecture.md#11-architecture-v2-in-progress) shows what
     exists today and what the [generalist + sorting MVP plan](plan_generalist_mvp.md) will add. It also explains how
     perception algorithms are chosen (by configuration, not by the LLM).
4. The module page of whatever you want to change.
5. [results.md](results.md): what has been measured so far and how to re-run it.
6. [real_robot.md](real_robot.md): planning one task for the real G1 and running it yourself on the robot.
   For typed tasks on the real robot (Claude + live DreamControl + SONIC + IK, with explore, verify and correction), read
   [real_task_loop.md](real_task_loop.md).
7. [inspire_hands.md](inspire_hands.md): finding, reading, moving and grasping with the G1's Inspire hands.
8. [building_on_the_code.md](building_on_the_code.md): where new code goes and how to extend a module.
9. [safety_feasibility.md](safety_feasibility.md): safety and feasibility notes; [proposal_audit.md](proposal_audit.md): proposal versus measured outcomes.
10. [release_review.md](release_review.md): licences of every dependency, model and dataset, what may be redistributed, a recommended licence and the pre-release checklist (with scan results).

## Conventions used everywhere

* All paths are relative to the repository root, and every command is run from there.
* Joint order: 29 joints in MuJoCo/SDK order (`schemas.g1.G1_JOINT_NAMES`). Isaac Lab order is used only inside
  the tracker.
* Quaternions are **wxyz**. The only xyzw boundary is the SONIC motion-library exporter.
* `CanonicalMotion.root_pos` has the **foot sole at z = 0**. DreamControl's +0.035 m ground fix is applied once, by
  the adapter's importer. Without it, 0 of 14 DreamControl clips survive in SONIC.
* Generated outputs go under `runs/` and logs under `logs/`. Both are git-ignored, as are `assets/` (downloaded
  checkpoints and generated IK maps), `.envs/` and `submodules/` (cloned at pinned commits).
* Simulators run headless. Images and videos come from MuJoCo EGL replays or the Isaac RTX torso camera.

## Status of this documentation

Interfaces are documented **as of this snapshot**. Several modules (adapter, motiongen, tracking, orchestrator,
eval) are still being extended, so check the docstrings, which carry runnable examples, before you rely on a
detail.

More: [architecture.md](architecture.md) (processes, pipeline, frames, data flow, API state machines, design
choices) and [reproduce.md](reproduce.md) (fresh machine to every measured result).

Hardware: [hardware_integration.md](hardware_integration.md) lists the gaps to a real G1 (scoping only).

Presenting the project: [DEMO.md](DEMO.md) (commands with measured times and expected output, talk track for the
end-to-end demo video, limitations).
