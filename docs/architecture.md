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

## 10. Planned / in progress

* The pick-specific runtime executes pick and place through simulated attachment. Physical grasp and release remain open.
* Approach robustness: the walk bank only walks forward, so buttons 0.3-0.4 m to the side are not reached.
* E1–E4 have published [results](results.md). E6 and R153 are separate studies.
* An HTTP wrapper for execution (API-2 and API-3 are in-process only) and receding-horizon regeneration during the
  reach: not started.
