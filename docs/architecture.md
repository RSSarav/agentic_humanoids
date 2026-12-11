# Architecture

This page follows the Isaac execution path. The agent provider and perception backend are independently configurable. See [deployment](modules/deploy.md) for the external SONIC stream and [results](results.md) for the backends used in each experiment.

## 1. Processes and environments

The two simulation stacks cannot share a Python environment. Isaac Sim 4.5 (used by DreamControl) is cp310,
Isaac Sim 5.1 (used by SONIC) is cp311, both install a top-level `isaaclab`, and their torch pins conflict. So the
system runs two long-lived roles plus batch helpers:

* **trajgen env** (py3.10) hosts API-1 generation: OmniControl diffusion, PyRoki retarget and refine, IK, ranking.
* **sonic env** (py3.11, Isaac Sim 5.1 / Isaac Lab 2.3.2). Isaac Sim must own the process, so one process holds the
  simulator, SONIC, the scene, live perception, the configured agent and the orchestrator.

Data crosses environments only as **CanonicalMotion `.npz` + JSON**.

```mermaid
flowchart LR
  subgraph TG["trajgen env (py3.10, torch + JAX, 1 GPU)"]
    SVC["API-1 job service (stdlib HTTP, 127.0.0.1)<br/>services/motiongen_server/app.py"]
    JOBS["FIFO jobs, one worker, deadlines, cancel<br/>motiongen/service/jobs.py"]
    LIB["generate_motion library<br/>motiongen/api.py"]
    SVC --> JOBS --> LIB
  end
  subgraph SO["sonic env (py3.11, Isaac Sim 5.1 + Isaac Lab 2.3.2, 1 GPU, one process)"]
    API3["API-3 execute_instruction + state machine"]
    AGT["agent (replay, mock or Claude)"]
    API2["API-2 execute_skill (re-grounding, IK, servo)"]
    BANK["bank_only / cache path of API-1 (in-process)"]
    CLI["API-1 HTTP client"]
    TRK["SonicTracker: frozen SONIC, hot-swap references"]
    SCN["button wall, props, detectors, attachment grasp"]
    PER["live perception (RTX torso camera)"]
    API3 --> AGT
    API3 --> PER
    API3 --> API2
    API2 --> BANK
    API2 --> CLI
    API2 --> TRK
    TRK --> SCN
  end
  subgraph PB["perception batch (separate sonic-env process)"]
    PCLI["python -m agentic_humanoids.perception"]
  end
  subgraph EVP["eval sweep -> one worker process per GPU"]
    SWP["sweep runner, workers, analysis"]
    RJ["GPU job runner (refuses busy GPUs)"]
    SWP --> RJ
  end
  RND["render: MuJoCo EGL kinematic replay"]
  FILES[("runs/: CanonicalMotion .npz + JSON,<br/>telemetry.npz, result.json")]
  CLI -- "POST /v1/motions:generate, GET /v1/jobs/id, GET motion.npz" --> SVC
  LIB -- "motion.npz + result.json" --> FILES
  API2 -- "run dir per call" --> FILES
  PCLI -- "PerceptionResult JSON per frame" --> FILES
  RJ -- "launches API-2 / tracker workers" --> API2
  FILES -- "telemetry.npz" --> RND
```

* The API-1 transport is the standard library's `ThreadingHTTPServer`, not FastAPI, which is not installed in the
  trajgen env.
* The orchestrator reaches API-1 in-process with `mode: bank_only` by default. That path uses the precomputed bank
  re-targeted by IK, needs no diffusion, and runs in the sonic env. With `api1.transport: http` + `mode: live` it
  calls the HTTP service instead.
* Perception runs either live inside the sim process (Isaac RTX torso camera) or as a file-in/file-out batch
  process, the mode used for backend comparisons.
* Every GPU process goes through the job runner: one GPU per process, busy GPUs refused, headless. RTX rendering
  runs in a one-GPU bubblewrap namespace (`AH_ISOLATE=bwrap`). Videos are MuJoCo EGL replays of recorded states.

## 2. End-to-end pipeline (one natural-language button press)

```mermaid
flowchart TD
  I["natural-language instruction"] --> OBS["observe: robot state + torso camera frame"]
  OBS --> P["perceive: backend gt / oracle / hybrid / learned -> SceneGraph (robot_base)"]
  P --> D["decide: agent picks skill + object_id"]
  D --> G["ground: scene object -> numeric TargetSpec"]
  G --> V["validate: skill, object, ambiguity, ranges, reachability"]
  V --> W["workspace gate: reachable set (motiongen/ik)"]
  W --> A["approach (walk-up skill only): walk clip to a standoff, repeat"]
  A --> R["re-ground: measure pelvis, express target in it"]
  R --> M["reach reference: DreamControl bank clip or API-1 (best of K)"]
  AD["adapter import: 27 -> 29 DoF, +0.035 m ground fix, phases, validation"] -.-> M
  M --> K["target-correcting 7-DoF arm IK"]
  K --> C["press clip: pre-press point, hold, straight stroke, dwell, retract"]
  C --> T["SONIC hot-swap: 50 Hz, re-anchor, 0.5 s lead-in, no reset"]
  T --> S2["online arm servo (default) or drift warp"]
  S2 --> T
  T --> DET["button detector in the loop (travel >= 5 mm for 3 steps)"]
  DET --> OUT["ExecutionResult -> TaskResult + run directory"]
```

## 3. Component boundaries

| Module | Env / process | Owns | Does not |
|---|---|---|---|
| `schemas`, `frames`, `common` | any | contracts, frame math, errors, config, run manifests | import torch, JAX or Isaac |
| `motiongen` (+ `ik`, `service`) | trajgen (diffusion, retarget); checks, cache, bank, IK: any | skill registry, hints, sampling, ranking, reachability, arm IK, API-1 | run physics |
| `adapter` | any (importer: trajgen) | 27 -> 29 by name, height convention, validators, timing, SONIC export | add the ground fix twice |
| `tracking` | sonic, sim process | SONIC launch (unmodified), reference buffer, 50 Hz clock, guards, telemetry | read root position (SONIC mode 0 cannot) |
| `sim` | sonic | scenes, detectors from simulator state, attachment grasp | claim finger grasps |
| `perception` | sonic (live or batch) | camera and extrinsics, backends, localization, scene graph | depend on one backend downstream |
| `agent` | any (CPU) | tools from the registry, replay provider, parsing, validation, grounding | output numeric targets |
| `orchestrator` | sonic, sim process | re-grounding, approach, press clip, servo/warp, conditions, API-2/3, retries, run reports | modify SONIC |
| `eval` | any; workers in sonic | protocol expansion, sweeps, statistics, figures, regression | hard-code thresholds |
| `render` | sonic (MuJoCo EGL) | kinematic replay videos | re-simulate |

Rules that cut across modules: one `ErrorCode` enum, with errors crossing boundaries as structured objects;
tunable numbers live in `configs/`; `submodules/` is never modified.

## 4. Coordinate frames

* **Quaternions are wxyz everywhere** except at the SONIC motion-library boundary (xyzw, converted in
  `tracking/reference.py` and `adapter/export_sonic.py`).
* **Every target that crosses an API boundary carries `frame` + `frame_pose_world`.** A bare xyz in a non-world
  frame is rejected.
* Human-to-robot scale is not a frame transform. It is a per-skill hint calibration, and the IK post-pass removes
  the residual.

```mermaid
flowchart TD
  WORLD["world: Isaac Lab env origin, z up, x forward at spawn, m"]
  RB["robot_base: yaw-only at pelvis xy, z = 0, captured at request time"]
  PEL["pelvis: full SE(3) of the pelvis link (re-grounding frame)"]
  TOR["torso_link"]
  CAM["camera: OpenCV optical (x right, y down, z forward)"]
  USD["Isaac / USD camera convention (sensor wrapper only)"]
  HAND["hand contact patch: rubber-hand tip"]
  HML["hml3d hint frame: y up, z forward (OmniControl)"]
  REF["reference root: CanonicalMotion root_pos / root_quat (sole at z = 0)"]
  WORLD -- "simulator state (tracking/readout.py)" --> PEL
  WORLD -- "make_robot_base (frames/transforms.py)" --> RB
  PEL -- "waist FK (perception/kinematics.py)" --> TOR
  TOR -- "mount pos + pitch (perception/camera.py)" --> CAM
  CAM -- "cv_from_usd_camera" --> USD
  PEL -- "7-DoF arm FK (motiongen/ik/arm_chain.py)" --> HAND
  RB -- "per-skill hint map (motiongen/hint_frame.py)" --> HML
  PEL -- "re-anchor reference to measured pelvis xy + yaw (tracking/reference.py)" --> REF
```

Camera chain, recomputed for every capture:
`pixel -> camera (K^-1, z-depth) -> torso_link (mount (0.08, 0, 0.42) m, pitch 5 deg) -> pelvis (waist FK) -> world
(simulator pelvis pose, or the perceived pelvis in the C3p ablation) -> robot_base`. The camera is 640x480 with
fx = fy = 615, and the MuJoCo twin uses the same config.

## 5. Data flow

```mermaid
flowchart LR
  INS["instruction: str"] --> AG
  OBS["PerceptionFrame / SceneObservation"] --> PB["PerceptionBackend.observe"]
  PB -- "SceneGraph (robot_base)" --> AG["AgentDriver.run"]
  AG -- "plan steps (skill_id, object_id)" --> GR["ground"]
  GR -- "SkillRequest (TargetSpec)" --> ES["execute_skill"]
  ES -- "MotionRequest" --> GM["generate_motion (library or HTTP job)"]
  GM -- "MotionResult + motion.npz (CanonicalMotion)" --> ES
  ES -- "CanonicalMotion (press clip, IK-corrected)" --> ST["SonicTracker.set_motion"]
  ST -- "50 Hz Isaac Lab-order reference, motion-lib entry (xyzw)" --> SON["SONIC policy (g1 encoder)"]
  SON -- "29 joint targets" --> ISA["Isaac Lab physics + scene"]
  ISA -- "telemetry rows (telemetry/1)" --> TEL["telemetry.npz"]
  ISA -- "cap travel" --> DET["ButtonDetector"]
  TEL --> ES
  DET --> ES
  ES -- "ExecutionResult" --> EI["execute_instruction"]
  EI -- "TaskResult" --> RD[("run dir: result.json, plan.json, scene_graph.json,<br/>state_log.jsonl, telemetry.npz, manifest.json")]
```

## 6. API-2 `execute_skill` flow

The default condition is **C3+S2**. Every named condition (C1, C1b, C2, C3, C3p, C4, C5, ...) can be selected.

```mermaid
flowchart TD
  REQ["SkillRequest"] --> VAL{"validate request + resolve condition"}
  VAL -- "INVALID_REQUEST / UNKNOWN_SKILL / condition_mismatch" --> ERR["status ERROR"]
  VAL --> TGT["resolve target: frame -> world button face, press direction"]
  TGT --> WS{"workspace verdict"}
  WS -- "out_of_workspace: TARGET_UNREACHABLE, nothing moves" --> ERR
  WS --> AP{"walk-up skill?"}
  AP -- "yes" --> WALK["approach loop: walk clip, double-support stop, at most 4 walks"]
  WALK --> RG
  AP -- "no" --> RG["re-ground: pose_source gt / perception / nominal"]
  RG --> PLAN{"plan reach: bank at 25 cm IK radius, then 0.30 m, then API-1"}
  PLAN -- "beyond reach / contorted IK / predicted error > 30 mm" --> ERR
  PLAN --> CLIP["press clip: pre-press 6 cm out, hold 0.9 s, stroke 0.15 m/s, dwell 0.3-0.5 s"]
  CLIP --> EXE["hot-swap into SonicTracker, 50 Hz, detector + guards in the loop"]
  EXE -- "every 0.3 s during the hold (C3+S2)" --> SERVO["arm servo: re-measure pelvis + hand bias, re-solve press"]
  SERVO --> EXE
  EXE -- "every 0.5 s (C2)" --> WARP["drift warp: arm re-IK or heading"]
  WARP --> EXE
  EXE -- "guard: fall / NaN / limit" --> ABT["status ABORTED"]
  EXE --> MET["metrics + error split: generation / tracking / drift"]
  MET -- "pressed" --> OK["status SUCCEEDED"]
  MET -- "no press" --> TF["status TASK_FAILED"]
```

Every result carries an error split in `provenance.extra.error_split_mm`. **generation** is the predicted contact
error of the plan. **tracking** compares the hand tip from the measured joints with the hand tip from the
reference joints, in the pelvis frame. **drift** compares the pelvis at contact with the pelvis the plan assumed.

## 7. API-3 state machine

```mermaid
stateDiagram-v2
  [*] --> OBSERVE
  OBSERVE --> PERCEIVE
  PERCEIVE --> DECIDE
  DECIDE --> GROUND
  DECIDE --> NEEDS_CLARIFICATION : ask_clarification
  GROUND --> VALIDATE
  VALIDATE --> EXECUTE_SKILL
  EXECUTE_SKILL --> VERIFY
  VERIFY --> GROUND : more plan steps
  VERIFY --> DONE
  DONE --> [*]
  NEEDS_CLARIFICATION --> [*]
  ABORTED --> [*]
  ERROR --> [*]
  note right of ERROR
    every non-terminal state can go to ABORTED (cancel, ROBOT_FELL)
    or ERROR (state timeout, system error); retries stay in the same state
  end note
```

Terminal mapping: DONE -> `SUCCEEDED`, or `TASK_FAILED` if the executed step failed. TARGET_UNREACHABLE ->
`TASK_FAILED`. ROBOT_FELL -> `ABORTED`. AMBIGUOUS_INSTRUCTION -> `NEEDS_CLARIFICATION`. System errors -> `ERROR`.
The retry policy is in `configs/orchestrator_retry.yaml`, and the per-state timeouts are `state_timeouts_s` in
`configs/orchestrator.yaml`. Every transition is a row in `state_log.jsonl`.

## 8. API-1 job lifecycle and the SONIC hot-swap

```mermaid
stateDiagram-v2
  [*] --> QUEUED : POST accepted (HTTP 202)
  QUEUED --> RUNNING : the single worker takes the job (FIFO, one GPU)
  QUEUED --> CANCELLED : DELETE /v1/jobs/id
  QUEUED --> TIMED_OUT : watchdog, deadline passed
  RUNNING --> SUCCEEDED : motion.npz + result.json written
  RUNNING --> FAILED : GENERATION_FAILED, NO_FEASIBLE_CANDIDATE, INTERNAL
  RUNNING --> CANCELLED : DELETE, worker stops at the next stage boundary
  RUNNING --> TIMED_OUT : watchdog, worker stops at the next stage boundary
  SUCCEEDED --> [*]
  FAILED --> [*]
  CANCELLED --> [*]
  TIMED_OUT --> [*]
```

Validation, skill lookup and the reachability pre-flight run synchronously at POST: a bad request gets HTTP 422
and never becomes a job. Measured: the server was ready 17-20 s after a cold start. A K = 4 stand job took 294.5 s
the first time (including the JAX compile) and 150.6 s warm.

**SONIC hot-swap.** The motion library holds one entry. `set_motion` replaces it and points the command cursor at
frame 0 **without resetting the robot**, so segments chain: approach walks, then the reach, then servo or warp
re-solves. SONIC runs unmodified. Measured: our loop's actions equal SONIC's own eval loop (max difference 0.0),
and two processes with the same seed produce bitwise-identical telemetry.

```mermaid
sequenceDiagram
  participant O as orchestrator (execute_skill)
  participant T as SonicTracker
  participant R as tracking.reference
  participant L as SONIC motion library + command
  participant P as SONIC policy (frozen)
  participant E as Isaac Lab env + scene
  O->>T: set_motion(CanonicalMotion), no reset
  T->>R: resample to 50 Hz, check sole-at-0 height
  T->>R: re-anchor to measured pelvis xy + yaw, 0.5 s lead-in, end hold >= 2 s
  R-->>T: Reference (Isaac Lab joint order)
  T->>L: replace the single entry, cursor to frame 0
  loop every step (50 Hz) until the reference and its hold end
    T->>P: act_inference(observations)
    P-->>T: action (29 joint targets)
    T->>E: env.step(action)
    E-->>T: joints, 14 bodies, hands, contacts, button
    T->>T: guards (fall, NaN, limit, timeout), telemetry row
    T->>O: step callbacks (ButtonDetector, arm servo or drift warp)
    O-->>T: optional new reference, again no reset
  end
  T-->>O: segment summary + telemetry
```

## 9. Design choices that differ from the original plan

| Original plan | Implemented |
|---|---|
| API-1 service on FastAPI + uvicorn | stdlib `ThreadingHTTPServer`, same endpoints and JSON |
| no Isaac RTX; depth from a ray-cast camera, RGB from a MuJoCo twin | **Isaac RTX torso camera is primary** (it works on NVIDIA driver 570); the MuJoCo twin is fallback and cross-check |
| re-ground = regenerate a stand-in-place reach with DreamControl per request | default source = nearest clip of the DreamControl stand-in-place bank + IK; escalation to a 0.30 m radius, then API-1 |
| the press is DreamControl's reach as generated | the clip gives posture and timing; the press is an IK pre-press point, a 0.9 s hold and a straight 0.15 m/s stroke |
| C3 (re-ground + IK) is the method | API default is **C3+S2** (online arm servo); C3 stays the pre-registered condition |
| agent tools `select_skill`, `ask_clarification` | adds `plan_sequence` (multi-step) and `report_infeasible` |

### How it works: the closed agent tool loop (M0f)

Plan mode (section 7) asks the model once for a whole plan. Loop mode, prototyped on CPU in `agent/loop.py`, lets it
act one tool call at a time and react to each result:

```
AgentLoop.run(instruction, env)
  scene = env.perceive()                                   # first user message: instruction + scene graph
  loop: budget check (max_tool_calls, max_consecutive_failures, wall_s; configs/agent/loop.yaml)
        tools = derive_tools(registry, scene)              # perceive, get_state, pick_side_table(object_id ∈ graspables),
                                                           #   place(object_id ∈ containers), done, report_infeasible
        reply = provider.complete(messages, tools)         # mock_loop | claude_cli (claude -p --json-schema) | replay
        validate the call against its JSON schema          # an unknown id is rejected, never corrected
        result = env.run_skill(...) | env.perceive() | env.get_state()
        messages += [assistant tool call, tool result]     # deterministic JSON, so a run replays from a cassette
```

The agent decides *what* and *on which object id*; the `ToolEnv` decides *how* (today the pure-Python
`FakeSortExecutor`; from M4/M6 the orchestrator's executors with perception chosen by `perception.backend`). Tool
argument enums come from the registry (`accepts_classes`) and the current scene, so the model can only name objects
perception reported. Read first: `agent/loop.py`, then `agent/tools.py::derive_tools`, then
`tests/unit/test_agent_loop_fake.py`.

### How it works: the sort benchmark (M11)

The protocol is data: `configs/experiments/sort_mvp.yaml` fixes the task, the cells (6 layouts × 3 seeds), the
conditions with their launch command per layout, and the output directories. The aggregation reads only what the runs
wrote; it never re-simulates:

```
sort_run.py (one Isaac process per layout)  ->  <runs_root>/<out_prefix>_L<layout>/
    rows.jsonl (one row per episode; TIMEOUT rows from the stall guard), config_snapshot.json, <run_id>/loop.json (agent)
eval.sort_benchmark.benchmark(cfg)          ->  per condition: merge dirs, dedup by run id (last row wins),
    protocol check per episode (eval.sort_benchmark_checks: snapshot + the row itself; deviating episodes are
    excluded from the headline and listed; snapshot coverage flagged), Wilson CI, cubes correct, failure taxonomy,
    tool calls, recoveries, model per turn, usage per turn (LoopResult.turn_usage: tokens + the provider-reported
    cost, mean (n/N) in the headline), missing cells
eval.sort_benchmark_report                  ->  <runs_root>/sort_mvp_benchmark.{json,md}
```

The per-turn cost and model come from the agent side: `claude_cli` reads the CLI's `usage` and `total_cost_usd` into
`Usage.cost_usd` and the model it ran (`modelUsage`) into `LLMResponse.model`, and `AgentLoop` keeps one `TurnUsage` per
reply in `LoopResult` (written as `loop.json`). Read first: `eval/sort_benchmark.py::condition_summary`, then
`tests/unit/test_sort_benchmark.py`.

## 10. Planned / in progress

* The pick-specific runtime executes pick and place through simulated attachment. Physical grasp and release remain open.
* Approach robustness: the walk bank only walks forward, so buttons 0.3-0.4 m to the side are not reached.
* E1–E4 have published [results](results.md). E6 and R153 are separate studies.
* An HTTP wrapper for execution (API-2 and API-3 are in-process only) and receding-horizon regeneration during the
  reach: not started.
* The generalist refactor and the sort MVP: see [section 11](#11-architecture-v2-in-progress).

## 11. Architecture v2 (in progress)

The plan is in [plan_generalist_mvp.md](plan_generalist_mvp.md): sections 1-4b describe the design and section 5 lists the
tickets. This section tracks **what exists today and what is still planned**. A path marked **(planned)** does not exist
yet. Its ticket creates it, and that ticket also adds a "how it works" note here in the same commit. Until then,
read the code in the "today" column.

### 11.1 Goal

Today a skill is spread over several hard-coded routing tables. In v2 each skill is **one catalogue entry**
(`configs/skills.yaml`, version 2). The entry names its target source, a motion spec (generator, text, constraints,
named profiles), an executor kind, a detector and the agent semantics. Code looks up the entry by name, so
adding a skill means adding YAML. The agent still outputs only a skill id plus arguments, never joint values or
coordinates.

| Concern | Today (read this code) | v2 |
|---|---|---|
| Skill definition | `configs/skills.yaml` version 2 (15 skills incl. M3 `free_motion`; M1 + G1 done): `src/agentic_humanoids/schemas/skill.py`, `src/agentic_humanoids/skills/catalogue.py`; the registry (`src/agentic_humanoids/motiongen/registry.py`) is its legacy view; the agent registry (`load_agent_registry` in `src/agentic_humanoids/agent/semantics.py`) reads its `agent` + `semantics` sections | done (G1): one catalogue incl. semantics |
| API-1 routing | M2 done: `route` + `_generate` in `src/agentic_humanoids/motiongen/api.py`: catalogue spec -> `configs/motiongen/profiles.yaml` pipeline -> reach profile -> profile bundle -> the bundle's generator (`src/agentic_humanoids/motiongen/generators/`) -> `_post` | same (11.4) |
| Hint construction | M1 done: constraint presets in `configs/motiongen/constraint_presets.yaml` built by `src/agentic_humanoids/motiongen/constraints.py`; `TEMPLATES` (`src/agentic_humanoids/motiongen/hints.py`, `src/agentic_humanoids/motiongen/pick/hint_templates.py`) kept as the parity oracle | same; M2 feeds presets to `generators[...]` directly |
| Retarget post-processing | M2 done: `Retargeter` + contact rules (`max_forward_reach`, `nearest_to_constraint`, `none`) in `src/agentic_humanoids/motiongen/retarget.py`, named in profile bundles (`src/agentic_humanoids/motiongen/profiles.py`); `ButtonRetargeter` and `make_pick_postprocess` are thin delegates | same |
| API-2 dispatch | `execute_skill` in `src/agentic_humanoids/orchestrator/execute_skill.py`: registered executor (override layer), then the catalogue `executor.kind` of the skill id (`configs/skills.yaml`; `src/agentic_humanoids/orchestrator/executors/`, M4 + G1: `generated_reach`, `engineered_place`, `walk`, `named_clip`, `ready`, `mechanical`, `walk_bank_step`; M3: `free_motion`), otherwise the press path `_execute_press` | done (G1) |
| Robot/world facts between steps | `WorldState` in `src/agentic_humanoids/schemas/world_state.py`, built from a pick runtime by `world_state` in `src/agentic_humanoids/orchestrator/world.py` (M4; used by the scripted sort); API-3 still grounds each step against the PERCEIVE scene graph | API-3 / the agent loop read and update `WorldState` (M6) |
| Agent loop | API-3 plan mode: one `AgentDriver.run` call returns a whole plan (`src/agentic_humanoids/agent/driver.py`) | closed tool loop `AgentLoop` in `src/agentic_humanoids/agent/loop.py` (planned) by M0f prototype, M6 in API-3 |
| Sort task | `src/agentic_humanoids/sim/detectors/container.py` (`ContainerRestDetector`) and `src/agentic_humanoids/sim/detectors/sort.py` (`SortDetector`); scripted sort `run_scripted_sort` in `src/agentic_humanoids/orchestrator/pick/sort.py` (M5) | the agent loop drives the sort (M6) |
| UI | event stream (M7): `src/agentic_humanoids/common/events.py` (emitter, sinks, `StateSampler`), schema `src/agentic_humanoids/schemas/ui_events.py`, emit points in `AgentLoop`, `SkillToolEnv`, `execute_skill`, the pick runtimes and `RunVideoMixin` | UI server `src/agentic_humanoids/ui/` (planned) by M8 |

```mermaid
flowchart LR
  subgraph TODAY["today: routing by skill id"]
    T1["execute_skill"] --> T2{"skill id in PICK_SKILLS / WALK_SKILLS / play_motion?"}
    T2 -- "pick" --> T3["pick.execute_pick_skill"]
    T2 -- "walk" --> T4["walk.execute_walk_skill"]
    T2 -- "else" --> T5["_run_press"]
  end
  subgraph V2["v2: lookup by catalogue entry (API-1 done in M2; API-2 planned, M4)"]
    V1["execute_skill"] --> V3["catalogue.get(skill)"]
    V3 --> V4["executors by spec.executor.kind"]
    V5["generate_motion"] --> V6["catalogue.get(skill).motion.pipeline"]
    V6 --> V9["profiles.yaml: reach profile -> variant -> bundle"]
    V9 --> V7["generators[bundle.generator]"]
    V7 --> V8["_post: bundle's importer, mirror, IK, validate, gates, rank"]
  end
```

### 11.2 Perception: config chooses the algorithm, not the LLM

The agent never chooses a perception algorithm, today or in v2. The steps that are always needed (depth
back-projection, plane fitting) run every time. Which detector to use is an engineering decision. It is measured
once and set in configuration (`perception.backend` in `configs/pipeline.yaml` for API-3, default `gt`; the batch
default in `configs/perception.yaml` is `oracle`). Read the current code in this order:

1. `src/agentic_humanoids/perception/backends/base.py`: `register_backend` / `make_backend` build a backend from the
   name in the config. `OPTIONAL_BACKENDS` holds the opt-in `hsv_ransac`. `BackendBase.observe_detailed` turns
   per-object estimates into a `SceneGraph` with `build_scene_graph`, and that graph is the only thing downstream sees.
2. `src/agentic_humanoids/perception/backends/sensing.py`: `SensingBackend` is a 2x2 of mask source (renderer
   segmentation, or `OpenVocabDetector` OWLv2 / Grounding DINO + `BoxSegmenter` SAM 2.1) and depth source (simulator
   depth, or Depth Anything V2 `MonoDepth`). `oracle`, `hybrid` and `learned` are cells of that table.
3. `src/agentic_humanoids/perception/localize.py`: `estimate_from_mask` turns mask pixels and depth into 3D points,
   then fits a plane with iterative inlier re-fitting (`fit_plane`), giving the centroid and normal.
4. `src/agentic_humanoids/perception/interop/hsv_ransac.py`: `HsvRansacBackend` uses an HSV colour mask, then sensor
   depth, then a RANSAC plane (`ransac_plane` in `src/agentic_humanoids/perception/plane_ransac.py`). The colour
   name of any mask comes from `color_name` in `src/agentic_humanoids/perception/color.py`.

In v2 the agent decides **what** to look for and **when** to look again. Code decides **how**. The planned perception
tools are agent tools, not catalogue skills: they have no motion, executor or detector. `perceive()` returns the
current backend's scene graph (loop mode, M6, planned). `locate(phrase)` runs an open-vocabulary detector, a SAM
mask and depth to give a 3D point plus a confidence, and `inspect(object_id, question)` asks a VLM a yes/no
question for verification and never returns coordinates. Both arrive with P1 (planned). Every result discloses the
backend that produced it.

### 11.3 How it works: the skill catalogue and constraint presets (M1)

```
configs/skills.yaml (version: 2) ──load_catalogue──▶ Catalogue{id: schemas.skill.SkillSpec}
   press_button:                                          │ legacy_view(spec)
     target:   {kind: point_on_surface, effector, ...}    ▼
     motion:   {text: <verbatim upstream>, preset: wrist_press, hint_box_hml, pipeline: button_approach,
                default_variant: approach, variants: {approach: {}}}
     executor: {kind: generated_reach}   detector: {name: button_pressed}   agent: {enabled: true, ...}
                                                  motiongen.registry.load_registry()  (version-1 fields, unchanged)
configs/motiongen/constraint_presets.yaml                 │ hints.build_hint(spec, target_hml)
   wrist_press:                                           ▼
     t_contact: {affine: [fwd, 70, 20, 1.4, 0.4], round_scope: term, check: [0, 40]}   # 70 + int(20 (z-1.4)/0.4)
     constraints:                                  constraints.build_control(preset, target)
       - {joint: right_wrist, window: [0, 20],   rel: contact}                         -> control (J,196,3),
       - {joint: right_wrist, window: [40, end], rel: contact, offset: {fwd: -0.2}}       joint ids, t_contact
```

A skill is data. The catalogue entry says what the skill targets, how its motion is made, which executor kind runs it
and how the agent sees it. Its spatial hint is a named preset: each constraint holds one joint at the target (plus an
offset, a polar elbow offset or a linear ramp, in robot axes `fwd`/`left`/`up`) over a frame window, absolute or
relative to the contact frame, and the contact frame is a constant or an affine function of one target coordinate.
`build_control` evaluates each value with the same floating-point operations in the same order as the old template
functions, so the 11 presets reproduce the 11 templates bit for bit over the upstream grids
(`tests/unit/test_motiongen_constraints_parity.py`). The old registry object is derived (`legacy_view`), field for
field equal to the version-1 file (`tests/unit/test_skill_catalogue.py`), so nothing downstream changed. What did
change: the catalogue and preset file bytes are part of `motiongen.api.config_hash` and `Registry.version`, so API-1
config hashes and cache keys changed once, and every precomputed eval candidate set made before M1 is reported stale
(`eval.candidate_cache.entry_status`) and must be regenerated. The pick hint numbers now come from the presets;
`pick.yaml` `hint_templates` only feeds the oracle template functions. Read first: `src/agentic_humanoids/schemas/skill.py`, then
`src/agentic_humanoids/skills/catalogue.py` (`legacy_view`), then `src/agentic_humanoids/motiongen/constraints.py`.

### 11.4 How it works: profile bundles, the neutral Retargeter and MotionGenerator (M2)

```
MotionRequest{skill_id, target, options.variant}
  │ api.route
  ▼
configs/skills.yaml  pick_side_table.motion.pipeline = pick_side
configs/motiongen/profiles.yaml
  pipelines:  pick_side: {reach: stance_search, variants: {stand: pick_side_stand, approach: pick_side_approach}}
  bundles:    pick_side_stand: {generator: dreamcontrol, variant: stand, retarget: stand,
                                contact_rule: nearest_to_constraint, pick_profile: side_stand, refine: prepend_blend,
                                ik: arm_carry, import_task: Pick, hint_map: pick_profile, sampling: pick_profile,
                                extra: pick_grasp, config: motiongen_pick, bank: pick}
  │ reach profile -> (variant, 037 verdict); bundle -> every step below by NAME (profiles.resolve(kind, name))
  ▼
mode: bank_only -> bank profile | cache_first -> key(skill:bundle, target mm, seed, K, params, spec_hash, config) | live:
  generators.get_generator(bundle.generator).generate(GenerationJob) -> {"candidates", "timings", "meta"}
     DreamControlGenerator: hint_map -> constraint preset -> OmniControl -> Retargeter.solve + contact_rule -> refine
  -> api._post(to_motion = import_task, ik_cfg/ik_fn = ik profile, extra = extra profile) -> rank -> save
```

Every skill runs this one path; no code in `motiongen` branches on a skill id, and
`tests/unit/test_no_legacy_routing.py` fails if a routing table comes back (the orchestrator's `PICK_SKILLS`,
`WALK_SKILLS` and `EXECUTABLE_SKILLS` are allow-listed until M4). A profile kind is a registry of named functions
(`profiles.register_<kind>`): contact rules in `retarget.py`, refines in `generators/dreamcontrol.py`, the rest in
`profile_impls.py` as thin wrappers over the pre-M2 press and pick functions. The retarget solve is shared; only the
post-process differs, and the three contact rules equal the old `_postprocess` / `make_pick_postprocess` /
`make_free_postprocess` bit for bit on stored solve outputs (`tests/unit/test_motiongen_postprocess_parity.py`). The
press freeze windows and filters moved from `motiongen.yaml retarget` into the press bundles' `rule_params`; pick
bundles take theirs from `pick.yaml` (`profiles.rule_params`).

`DreamControlGenerator` has two implementations, chosen by `generator_impl`: `legacy` (default) delegates to the
pre-refactor `ButtonEngine` / `PickEngine`, so live generation is unchanged; `generic` is the profile-driven path. They
agree exactly on CPU with stored sampler and solve outputs (`tests/unit/test_motiongen_generator_equivalence.py`); the
GPU gate `tests/gpu/test_generator_parity.py` is written and not yet run, and the engines are deleted only after it
passes. A new skill that reuses existing profiles is YAML only, and a new generator (Kimodo, M12) is
`register_generator` plus a bundle that names it (`tests/contract/test_generate_motion_generic.py` runs press, pick
and a YAML-only skill on the CPU `FakeGenerator`). What changed for stored results: `profiles.yaml` bytes enter
`config_hash`, so API-1 config hashes changed once and eval candidate sets made before M2 are reported stale; the
cache key now holds the skill's `spec_hash` instead of the whole-catalogue version (pre-M2 cache entries miss once);
bank entries are keyed `<skill>:<bundle>` (old keys still read; `scripts/tools/rekey_bank.py`). Read first:
`configs/motiongen/profiles.yaml`, then `src/agentic_humanoids/motiongen/profiles.py`, then `api.route` / `api._generate`,
then `src/agentic_humanoids/motiongen/generators/`.

M2 review follow-ups (how they work): `load_profiles()` also rejects a bundle whose `generator` is not registered,
whose `retarget` weight set is missing from `motiongen.yaml retarget.weights_*`, or whose `variant` is not a key of
`generation.ik_postpass`, so such a typo fails at load time rather than on the first request. The cache key (with
`spec_hash`) also records `constraint_presets.yaml preset_impl`, so switching the hint builder to `legacy` never serves
a cached entry built by the other one. `options.variant` is now checked for presses too (`unknown_variant`; before M2
the press path ignored it). The `FakeGenerator` reads its ground offset (`retarget.ground_offset_m`) and contact window
(`fake_generator.contact_window_frames`) from `motiongen.yaml`. The GPU gate fails without the pre-refactor capture
(`AH_M2_PARITY_REF`), asserts the 81 reachable press-grid requests, and compares the grid with a pre-refactor grid
capture when `AH_M2_PARITY_GRID_REF` is given (`--capture-grid`).

### 11.5 How it works: free_motion, a target-free DC-SONIC skill (M3)

```
Claude (loop tool)  free_motion(text="a person waves with the right hand")      configs/skills.yaml semantics.arguments.text
  │ SkillToolEnv.run_skill -> API-2 SkillRequest(skill_id=free_motion, options={"text": ...})
  ▼
orchestrator/executors/free_motion.py   (executor kind free_motion; configs/orchestrator_free_motion.yaml)
  │ API-1 over HTTP: MotionRequest(skill_id=free_motion, text=..., target=None, options.pelvis_pose_world)
  ▼
motiongen.api.route -> check_text_and_target (catalogue target.kind none + motion.text_mode free) -> pipelines.free
  -> bundle free {contact_rule: none, refine: none, ik: none, import_task: Free, hint_map: none, reach: none}
  -> DreamControlGenerator._free: OmniControl(text, hints=None) -> Retargeter(hint_abs=None) + rule none (ground shift,
     nominal middle contact frame) -> adapter task Free -> validate -> rank (no contact terms) -> motion.npz
  ▼
SONIC tracks it from the current pose (align to the measured pelvis, lead-in, hold); fall_guard: success = reference
finished and no SONIC termination; metrics include root-relative MPJPE of the segment
```

The skill is data plus one executor: a catalogue entry (`target.kind: none`, `motion.text_mode: free`,
`pipeline: free`, `executor.kind: free_motion`, `detector: fall_guard`), a profiles bundle that reuses M2's `none`
contact rule, `ik_none`, `reach_none` and the M0e probe recipe (approach retarget weights, per-frame ground shift, no
refine), and the adapter's `Free` import task (added by an adapter-owned commit; the contact frame and target of a free
motion are nominal). API-1 decides "target-free" from the catalogue, never from a skill id, so a second text-only skill
is YAML only. Claude produces only the text, never joint values or coordinates; the prompt is written like a HumanML3D
caption. Prompt fidelity (whether the motion matches the text) is not measured; M0e found 36/40 text-only motions
tracked without a fall, which is why the skill ships `experimental` with `fall_guard` and is a loop tool only when a
deployment lists it in `configs/agent/loop.yaml tools.skills`.

### 11.6 How it works: the per-cell API-1 table (P2)

```
press bench rows (results.csv, one per cell x seed) ──┐            pick_run.py rows (API-2 pick, bank reference) ──┐
  SUCCEEDED -> motion.npz (robot_base)                │            live pick bench rows (kinematic)                 │
  track_press_reference(sim, motion, target, arm):    │            gap requests (sit, reach, kick_ball, squat, punch)│
    reset nominal spawn -> settle -> button face =    │                                                             │
    target + 0.1545 m along +x (robot_base) ->        ├──> records: request -> source / seconds -> tracked / fell -> contact
    sim.execute(reference as returned, align=False)   │     cell_summary (one row per cell), timing_split (live / cache / bank / refusal)
    -> ButtonDetector (contact rule), hand-tip gap    ┘     markdown_report -> runs/eval/p2_per_cell/per_cell.md
```

`src/agentic_humanoids/eval/per_cell.py` holds the joins and the tracking routine; it works on any `SimRuntime`, so the
same code runs on the kinematic fake (unit tests) and on `IsaacButtonRuntime` (GPU). The press references are tracked open
loop exactly as API-1 returned them, so the table measures the reference, not API-2's re-grounding. Read first:
`scripts/eval/per_cell_table.py` (stages), then `track_press_reference` and `press_records`. Settings:
`configs/experiments/per_cell_table.yaml`.

### 11.7 How it works: the Kimodo generator stub (M12)

A generator is chosen by name: a `profiles.yaml` bundle says `generator: <name>`, `api._live` asks
`generators.get_generator(name)` for an instance and calls `generate(GenerationJob)`, and `api._post` post-processes
the candidates the same way for every generator. `generators/kimodo.py` registers `kimodo` this way as a stub (being registered is also what lets a bundle name it
past the load-time generator check above). No
Kimodo repo or API has been given to the project, so the stub calls nothing. `generate` and `load` raise
`GENERATION_FAILED` (`retryable = false`, `detail.reason = "not_implemented"`, `detail.needed` = what is needed from
Kimodo). API-1 returns that error as a `FAILED` result, and `api._post` never runs. No bundle names `kimodo` yet.
`tests/unit/test_generator_registry.py` registers a second generator and points the press bundle at it with YAML
alone. The request runs through import, IK, validation and ranking, and `api.py` does not change. The open questions
and the two API-1 differences a 29-DoF, 30 Hz output would hit are in `docs/modules/motiongen.md`, "Kimodo generator
(M12)". Read first: `src/agentic_humanoids/motiongen/generators/__init__.py`, then `generators/kimodo.py`.

### 11.8 How it works: one skill catalogue for the agent and the dispatch (G1)

`configs/skills.yaml` is the only place a skill is declared. One entry carries generation (`motion`), the executor kind
API-2 runs (`executor.kind` + `params`), the detector, the agent's tool text and p0 switch (`agent.description`,
`agent.enabled`) and the agent's planning semantics (`semantics`: `accepts_classes`, `requires` / `effects` in the
top-level `predicates` vocabulary, tool `arguments`). Two readers derive their views from it and nothing else:

```
configs/skills.yaml ──load_catalogue──► agent.semantics.load_agent_registry ──► plan tools / loop tools (Claude)
                    └──────────────────► orchestrator.executors.load_executors_config ──► kind_for_skill ──► execute_skill
```

The former `configs/skill_semantics.yaml` (agent semantics, ANDed with the catalogue's flag) and
`configs/orchestrator_executors.yaml` (id -> kind map, ready numbers) are gone. `place`, `return_to_ready` and
`shift_stance` became catalogue entries; `rotate_wrist` / `shift_stance` dispatch through the kinds `mechanical` /
`walk_bank_step` instead of import-time override registrations. `tests/unit/test_skill_catalogue_single_source.py`
compares the agent view, every plan/loop tool text (the Isaac sort profile included) and every dispatch outcome with a
frozen snapshot of main before G1 (`tests/fixtures/agent/g1_main_snapshot.json`); the only differences are the
documented ones in `src/agentic_humanoids/orchestrator/README.md` ("Which file decides the executor").

Unblocking the agent for the sort (G1 acceptance) changes no catalogue text either: a deployment lists in
`configs/agent/agent.yaml` overrides the `planned` skills it runs (`executable_skills`) and the scene classes it adds
(`extra_accepts`); "the cubes" in the instruction is a collective reference, so validation keeps every id. With
`configs/pipeline_sort.yaml` (`task: sort`) the replayed case `sort_001` is one 6-step `plan_sequence` that validates
and runs through API-3 on the pick runtime (`tests/unit/test_agent_sort_plan.py`).

### 11.9 How it works: watching a live sort (M9)

The episode and the UI never share a process or a socket. The episode (`scripts/ui/run_episode.py --isaac`, the agent
sort of `sort_run.py` with an `EventEmitter` and a `StateSampler` attached through `orchestrator.events.attach_events`)
only appends to files in its run folder: `events.jsonl` (one line per agent decision, skill start / result, detector
verdict, flushed per line), `state.jsonl` (pelvis and object poses at 10 Hz of sim time) and, from the run video's writer
threads, `video/frames/<camera>/f<step>.jpg` plus `video/index.jsonl`. The UI server (`ui.server.create_app(run,
live=True)`) tails those files: one `LiveRun` reads only the appended bytes every `live.poll_s` and pushes new events
and state rows to every open WebSocket; `/live/mjpeg/<camera>` sends the newest frame whose JPEG is complete as an
MJPEG part. The browser reaches the server through `ssh -L`, since the server binds loopback only. So the sim loop pays
only for the sampler's 10 Hz JSON line (the frames are written by the run video anyway), and a finished run folder is
exactly what replay mode reads, which is why a fetched run replays the same events the live page showed.

### 11.10 How it works: the harness page (start a run from the browser)

`python -m agentic_humanoids.ui --harness` adds run control to the live page and nothing to the episode. `POST
/api/start` hands the typed text to `ui.launcher.JobLauncher`, which runs `run_job.sh <gpu> <run>/job.log
run_episode.py --isaac --agent claude_cli --instruction "<text>" --run-name <run>` (GPUs tried in order, a busy GPU is
refused by `run_job.sh`); `ui.harness.Harness` then points the live routes at that folder. The agent loop emits one
`agent_prompt` event before each model request (the messages added since the last request and the tool list when it
changed), so the page shows what Claude is sent, a thinking indicator, its answer, and each skill call labelled as a
perception skill, DC-SONIC motion or IK motion with its measured result. Stop kills the job's process group (the
`setsid` of `run_job.sh`) and the server appends `session_state` + `task_complete` (`stopped`) to `events.jsonl`, as it
does (`job_exited`) for a job that dies without `task_complete`.

### 11.11 How it works: live DreamControl in the sort and the agent's text (wave6)

The sort's only DC-SONIC motion is the pick reach (approach and `shift_stance` steps are recorded walk-bank clips,
`place` / `return_to_ready` engineered IK references). Its source is `configs/orchestrator_pick.yaml` `motion_source`:
the pick bank by default (`mode: bank_only`), or DreamControl generating now through the API-1 service
(`mode: live`, or `cache_first` = exact-match cache hit at once, miss = live; `transport: http`). Claude's text reaches
the sampler along one path:

```
Claude tool call pick_side_table(object_id, motion_prompt="a person stands in place, reaches out ...")
  └─ agent.tools.derive_tools: argument from configs/skills.yaml semantics.arguments (offered when tools.motion_prompt;
     the sort sets it when the pick is generated live: sort.agent.motion_prompt auto)
     └─ SkillToolEnv.run_skill -> SkillRequest.options["motion_prompt"]                    (skill_start event: options)
        └─ orchestrator.pick.motion_source.PickMotionSource: validate (motiongen.prompt rules), send as
           MotionRequest.options.prompt; per-request timing; generation_status events (requested / done / failed)
           └─ API-1 (services/motiongen_server) -> DreamControlGenerator -> PickEngine.run(text=...) replaces the pick
              profile's text in OmniControl; the hint from the target is unchanged
              └─ MotionResult.provenance.prompt (the text sampled), extra.source (live / cache / bank), extra.prompt_source
                 └─ ExecutionResult.provenance.extra.api1 {source, text, prompt_source, fallback, calls} + extra.motion_prompt
                    {prompt, applied, reason} -> tool result motion {...}, skill_result.why motion_* , sort step rows
```

No silent fallback: `motion_source.fallback: none` (default) fails a pick whose live request failed;
`fallback: bank_only` re-requests once from the bank on the listed error codes and records `extra.api1.fallback`, and the
agent sees `motion.fallback_after` and `prompt_applied: false`. A prompt with a bank-only source is not sent and is
recorded as not applied. Per-skill `num_candidates` / `timeout_s` (`motion_source.per_skill`) keep a live pick small (K=2)
on a loaded GPU. Measured latency and the acceptance run: `src/agentic_humanoids/orchestrator/pick/README.md`, "Live
DreamControl and the agent's motion_prompt".

## 12. Learning map: where to read first

This is a route through the code in pipeline order. For each stage, read the files in the order given, with the
question in the right-hand column in mind. Every path and function below was checked against the code on this
branch. Rows marked (planned) name where the v2 code will go. To run the whole route on CPU first, use the doctest
of `src/agentic_humanoids/orchestrator/pipeline.py`. It builds the pipeline on the kinematic fake with the replayed
agent and `gt` perception, then runs one instruction through API-3:

```bash
.envs/sonic/bin/python -m pytest -q --doctest-modules src/agentic_humanoids/orchestrator/pipeline.py
```

| # | Stage | Read in order (file: function) | What to look for |
|---|---|---|---|
| 1 | Instruction in | `src/agentic_humanoids/orchestrator/pipeline.py`: `build_pipeline`; then `src/agentic_humanoids/orchestrator/cli.py`: `_parser` | `build_pipeline` reads three independent switches from `configs/pipeline.yaml` (agent provider, perception backend, motion source). The CLI `run-instruction` subcommand accepts only the replay provider. |
| 2 | Perception | `src/agentic_humanoids/orchestrator/execute_instruction.py`: `GTButtonPerceiver.perceive`; `src/agentic_humanoids/orchestrator/live_perception.py`: `LivePerceiver`; `src/agentic_humanoids/perception/backends/base.py`: `make_backend` | `gt` builds the scene graph from simulator state. A live backend grabs a torso-camera frame and runs the configured backend through `BackendPerceiver`. Either way the output is a `SceneGraph` in `robot_base` (details in 11.2). |
| 3 | Agent | `src/agentic_humanoids/agent/driver.py`: `AgentDriver.run`; `src/agentic_humanoids/agent/tools.py`: `build_tools`; `src/agentic_humanoids/agent/validation.py`: `validate_plan` | Tools are generated from the registry and the scene's object ids (enums). The provider answer is parsed (with a repair round) and then validated symbolically. The agent outputs ids, never numbers. |
| 3v2 | Agent (v2) | `src/agentic_humanoids/agent/loop.py`: `AgentLoop.run`, `derive_tools` (planned) by M0f/M6 | A tool loop with a budget: each tool call is gated by predicates, grounded and executed, and the result goes back to the model. |
| 4 | API-3 | `src/agentic_humanoids/orchestrator/execute_instruction.py`: `execute_instruction`; `src/agentic_humanoids/orchestrator/state_machine.py`: `TRANSITIONS`; `src/agentic_humanoids/agent/grounding.py`: `ground` | The states OBSERVE → PERCEIVE → DECIDE → GROUND → VALIDATE → EXECUTE_SKILL → VERIFY, with retries via `run_with_retry`. `ground` turns `(skill_id, object_id)` into a numeric `SkillRequest` from the scene graph. |
| 5 | API-2 | `src/agentic_humanoids/orchestrator/execute_skill.py`: `execute_skill`, then `_run_press`; `src/agentic_humanoids/orchestrator/regrounding.py`: `ReGrounder.plan` / `plan_press_reach`; `src/agentic_humanoids/orchestrator/pick/execute.py`: `execute_pick_skill` | First the dispatch order (registered executor, then the executor kind, then the press path). Then the press: workspace verdict, approach walks, a pelvis measurement, a reach planned in the **measured** pelvis frame, and `sim.execute` with the `ArmServo` callback. |
| 5v2 | API-2 (v2) | `src/agentic_humanoids/orchestrator/executors/` (M4) | Executor kinds (`generated_reach`, `engineered_place`, `walk`, `named_clip`, `ready`; `grasp` and `free_motion` planned) replace the skill-id tables. |
| 6 | Motion source choice | `src/agentic_humanoids/orchestrator/execute_skill.py`: `_select_source_raw`; `src/agentic_humanoids/orchestrator/sources.py`: `Api1Source` | `regrounding.motion_source` = `auto` / `bank` / `ik` / `api1`. `auto` uses the press bank and escalates to API-1. `Api1Source` calls the HTTP service through a client. |
| 7 | API-1 entry | `src/agentic_humanoids/motiongen/api.py`: `generate_motion`, then `route` and `_generate`; `configs/motiongen/profiles.yaml`; `src/agentic_humanoids/motiongen/service/server.py`: `ServiceApp.submit` | The routing is data (11.4): catalogue pipeline -> reach profile -> profile bundle; then a reachability pre-flight and the modes `live` / `cache_first` / `bank_only`. The HTTP server validates at POST and queues one job per GPU. |
| 8 | API-1 hints | `src/agentic_humanoids/motiongen/hint_frame.py`: `to_hint_frame`; `src/agentic_humanoids/motiongen/hints.py`: `build_hint`, `TEMPLATES` | Robot target → per-skill human map → HumanML3D axes (`hml = (y, z, x)`). A template places the wrist (or foot, or pelvis) at the target on contact frames. |
| 8v2 | API-1 hints (v2) | `src/agentic_humanoids/motiongen/constraints.py`: `build_control` (planned) by M1 | The same arrays built from YAML constraints in `fwd`/`left`/`up` axes, with a parity test against `TEMPLATES`. |
| 9 | API-1 sampler | `src/agentic_humanoids/motiongen/pipelines/button.py`: `ButtonEngine.run`; `src/agentic_humanoids/motiongen/sampler.py`: `OmniControlSampler.sample` | `run` shows the whole order: hint frame, hint, K samples, retarget, refine. The sampler takes K texts plus hints (or `None`) and returns HumanML3D joint positions. |
| 9v2 | API-1 generators (v2) | `src/agentic_humanoids/motiongen/generators/__init__.py`: `get_generator`; `generators/base.py`: `GenerationJob`, `MotionGenerator`; `generators/dreamcontrol.py`: `DreamControlGenerator._generic`; `generators/fake.py`: `FakeGenerator` (M2) | The `MotionGenerator` protocol: a job in, K candidate dicts out. `_generic` shows the profile-driven order (hint map, sample, `Retargeter.solve` + contact rule, refine profile); `_legacy` still calls the engines of row 9 until the GPU parity gate passes. |
| 10 | API-1 retarget | `src/agentic_humanoids/motiongen/upstream_adapted/button_retarget.py`: `ButtonRetargeter.retarget`, `_postprocess`; `src/agentic_humanoids/motiongen/pick/retarget.py`: `make_pick_postprocess` | The PyRoki/JAX solve to 27 DoF is shared by all skills. Grab-frame detection and filters are the per-skill part, and picks replace them through the `postprocess` hook. |
| 10v2 | API-1 retarget (v2) | `src/agentic_humanoids/motiongen/retarget.py`: `Retargeter.solve`, `make_postprocess`, `rule_max_forward_reach`, `rule_nearest_to_constraint`; `src/agentic_humanoids/motiongen/profiles.py`: `resolve`, `rule_params` (M2) | The same solve for every skill; the contact rule (and its filters, from the bundle) is the per-skill part. |
| 11 | API-1 refine | `src/agentic_humanoids/motiongen/upstream_adapted/button_refine.py`: `refine_approach`, `refine_stand`; `src/agentic_humanoids/motiongen/pick/refine.py`: `refine_pick` | Upstream-style refinement (hold/blend prepend, grounding, stand optimisation) runs before the motion is imported. |
| 12 | API-1 IK + ranking | `src/agentic_humanoids/motiongen/api.py`: `_post`; `src/agentic_humanoids/motiongen/ik/correct.py`: `correct_motion`; `src/agentic_humanoids/motiongen/ranking.py`: `rank` | Each candidate is imported, mirrored for the left hand, IK-corrected so the tip hits the target at `contact_frame`, then validated. `rank` gates and scores the K candidates (`NO_FEASIBLE_CANDIDATE` when all fail). |
| 13 | Adapter | `src/agentic_humanoids/motiongen/convert.py`: `candidate_to_motion`; `src/agentic_humanoids/adapter/import_dc.py`: `import_dc_dict`; `src/agentic_humanoids/adapter/strict.py`: `enforce_strict` | 27 → 29 by name (`map_27_to_29`, waist roll/pitch = 0). The single +0.035 m fix (`reground`) is applied here. `enforce_strict` is the waist gate the SONIC exporter applies to every motion. |
| 14 | SONIC tracker | `src/agentic_humanoids/orchestrator/isaac_runtime.py`: `IsaacButtonRuntime.execute`; `src/agentic_humanoids/tracking/sonic_tracker.py`: `SonicTracker.set_reference`, `step`; `src/agentic_humanoids/tracking/reference.py`: `align_to_pose`, `blend_in` | The hot-swap without reset: resample to 50 Hz, re-anchor to the measured pelvis xy/yaw, a lead-in from the measured pose, an end hold. `step` runs the guards and the step callbacks (detector, servo). |
| 15 | Detectors | `src/agentic_humanoids/sim/detector.py`: `ButtonDetector.update`; `src/agentic_humanoids/sim/detectors/pick.py`: `PickDetector.update`; `src/agentic_humanoids/sim/grasp.py`: `AttachGrasp.update` | Success is computed from simulator state each step (cap travel plus hand contact force, lift height). The attachment grasp welds the object to the palm, and every pick result discloses this. |
| 15v2 | Detectors (v2) | `src/agentic_humanoids/sim/detectors/container.py`, `src/agentic_humanoids/sim/detectors/sort.py` (planned) by M5 | Per-container placement and a per-cube sort verdict. |
| 16 | Eval | `src/agentic_humanoids/eval/metrics.py`: `evaluate_run`; `src/agentic_humanoids/eval/stats.py`: `wilson_interval`; `src/agentic_humanoids/eval/sweep.py`: `run_sweep` | Metrics are computed from saved telemetry (no re-simulation). Success rates are reported with Wilson intervals, and the sweep launches one GPU worker per process through the job runner. |
| 16v2 | Eval (v2) | `src/agentic_humanoids/eval/sort_benchmark.py`: `benchmark`, `condition_summary`; `configs/experiments/sort_mvp.yaml`; CLI `scripts/eval/sort_benchmark.py` | The pre-registered sort benchmark (6 layouts × 3 seeds per condition): merges the per-layout run dirs, dedups by run id, Wilson CIs, failure taxonomy, agent tool calls / recoveries / per-turn Claude cost. |

Tests to read next to each stage: `tests/unit/test_agent_grounding_driver.py` (3, 4), `tests/unit/test_orchestrator_execute_skill.py`
and `tests/unit/test_orchestrator_regrounding.py` (5), `tests/unit/test_motiongen_hints.py` (8),
`tests/contract/test_api1_contract.py` (7), `tests/unit/test_adapter_strict.py` (13), `tests/unit/test_perception_backends.py` (2).

### How it works: camera-only grounding of the sort (P1)

`scripts/orchestrator/sort_run.py --agent claude_cli --perception <backend>` puts the sort's live camera on the robot
(`configs/orchestrator_pick.yaml` `sort.perception.set`: the real G1 head D435 mount, `camera_preset=g1_head_d435`). The
agent's `perceive()` goes to `orchestrator.pick.instruction.SortCameraPerceiver`: it grabs an Isaac RTX frame and runs
`perception.localize_tabletop` with the configured backend. Every cube is its own object `cube_<colour>`, with the
colour read from its mask. The buckets come from the scene layout because they are outside the camera's view. The
scene graph's `reachable` uses the same approach-inclusive band as the gt perceiver. `SkillToolEnv` then targets each object skill at the
**perceived** world position, and with `sort.perception.target_yaw` the pick also gets the perceived box yaw
(`target_yaw_rad`). A cube the camera did not see fails with `PERCEPTION_FAILED`; the code never falls back to
simulator truth. The pick reports `target_error_mm`, which the run rows keep for evaluation only. The loop also offers
`locate(phrase)` and `inspect(object_id, question)`
(`perception.tools`, `configs/perception.yaml` `tools`): the model says what to look for, configuration picks the
grounder and the VLM. With `--perception gt` (default) nothing changes. Still privileged in a camera sort: the
buckets' poses (layout), the attachment grasp, and the held cube's pose that `place` reads while releasing. Measured
with `hsv_ransac` (seed 0, P1 + posture fix): L0 2 / 3, L1 0 / 3 (fall on the first pick), L2 2 / 3; details in
`src/agentic_humanoids/perception/README.md`.
