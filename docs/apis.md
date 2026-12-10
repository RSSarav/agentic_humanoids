# The three APIs

All request and response models live in `agentic_humanoids.schemas` (pydantic v2, `schema_version="1"`). They
reject unknown keys and NaN/Inf. JSON Schemas are exported to `schemas/json/*.json`. No API raises across its
boundary: a failure is a result with a status and an `ErrorInfo {code, message, detail, retryable, stage}`.
Signatures below were read from this snapshot with `inspect.signature`.

Error codes (`agentic_humanoids.common.errors.ErrorCode`): `INVALID_REQUEST, UNKNOWN_SKILL, TARGET_UNREACHABLE,
GENERATION_FAILED, NO_FEASIBLE_CANDIDATE, TIMEOUT, SERVICE_UNAVAILABLE, TRACKING_FAULT, ROBOT_FELL, SIM_ERROR,
PERCEPTION_FAILED, AGENT_INVALID_OUTPUT, AMBIGUOUS_INSTRUCTION, INTERNAL`.

## Shared request pieces

`TargetSpec(position: [x, y, z], frame="world" | "robot_base" | "pelvis" | "camera", frame_pose_world: PoseModel | None,
approach_normal: [3] | None)`. A non-world target needs `frame_pose_world`, the pose of that frame in the world.
`PoseModel(pos: [3], quat_wxyz: [4] = [1, 0, 0, 0])`. `robot_base` is a yaw-only frame at the pelvis xy (z = 0),
captured at request time.

## API-1 `generate_motion`

Turns a skill and a target into one validated G1-29 `CanonicalMotion` plus K ranked candidates. Generation runs
in `.envs/trajgen` on one GPU. Other envs use the HTTP client.

```python
# library (trajgen): agentic_humanoids.motiongen.api
load_models(cfg: dict | None = None, *, eager: bool = True) -> LoadedModels            # once per process
generate_motion(req: MotionRequest | dict, *, models: LoadedModels | None = None, cfg: dict | None = None) -> MotionResult
route(req: MotionRequest, cfg: dict | None = None, spec=None) -> Route   # M2: skill -> pipeline -> variant -> profile bundle; no model (spec: a resolved registry spec, default looked up from req.skill_id)
request_reachability(req: MotionRequest, cfg: dict | None = None) -> dict   # 037 pre-flight of the bundle's reach profile
# generators (M2): agentic_humanoids.motiongen.generators
get_generator(name: str, models=None, cfg=None) -> MotionGenerator ; register_generator(name, factory, *, override=False)
MotionGenerator.generate(job: GenerationJob, *, stage_hook=None) -> {"candidates": [...], "timings": {...}, "meta": {...}}
# service-grade wrapper (trajgen; backend "fake" runs on CPU in any env): agentic_humanoids.motiongen.service.api
load_models(backend: str = "real", *, warmup: bool = False, backend_obj=None, deterministic: bool = False) -> LoadedModels
generate_motion(req: MotionRequest | dict | str | bytes, *, models=None, cancel: CancelToken | None = None, cfg=None, out_dir=None, job_id=None,
                queue_s=None, remote=False) -> MotionResult        # + request validation, deadline, cancellation
preflight(req: MotionRequest) -> ErrorInfo | None                    # frame resolution + reachability gate, ms
# HTTP client (any env with httpx): agentic_humanoids.motiongen.service.client
MotionGenClient(base_url=None, timeout_s=None, poll_s=None, *, connect_timeout_s=None, download_dir=None, transport=None, cfg=None)
  .generate_motion(req, *, timeout_s=None, download=True) -> MotionResult      # blocking, polls the job
  .submit(req) -> str | MotionResult ; .wait(job_id, *, timeout_s=None, request_id="unknown", download=True) -> MotionResult
  .status(job_id) ; .cancel(job_id) ; .health() ; .skills()
generate_motion(req, *, client=None, base_url=None, timeout_s=None) -> MotionResult     # module-level shortcut
local_motion_path(result: MotionResult) -> Path | None
```

`MotionRequest` fields: `skill_id` (`press_button_stand` = stand-in-place reach, the main mode; `press_button` =
walk up then press; pick skills and `free_motion` are experimental), `target: TargetSpec | None` (required for every
skill except target-free ones: INVALID_REQUEST `missing_target`), `text: str | None` (M3: the prompt of a
`text_mode: free` skill, i.e. `free_motion`, at most `generation.free_text.max_chars` = 200 characters; other skills
refuse it with `text_not_accepted`; `free_motion` refuses a target with `target_not_accepted`), `slow_down_factor` 1..3 (1),
`num_candidates` K 1..32 (8), `seed` (None -> 0), `timeout_s`, `end_effector` (`right_rubber_hand` /
`left_rubber_hand`, default chosen by side: right for robot_base y <= 0, left (mirrored generation) for y > 0),
`initial_q` (29), `options`:
`mode` (`live` | `cache_first` | `bank_only`), `sampling` (e.g. `{"respacing": "ddim50"}`), `ik_postpass`,
`save_candidates`, `variant` (a variant of the skill's pipeline: `stand` | `approach` | `auto` for
`pick_side_table`; omitted = the catalogue default), `robot_base_pose_world` / `pelvis_pose_world` (needed for `world` /
`camera` targets), `out_dir` (in-process only), `prompt` (text that replaces the skill's own in the diffusion
sampler while the target still sets the spatial hint; press skills, `live` / `cache_first` only, limits in
`configs/motiongen/prompt.yaml`; recorded in `provenance.prompt`, `extra.prompt_source` = `request | skill`).

Target-free request (M3), e.g. `{"skill_id": "free_motion", "text": "a person waves with the right hand",
"num_candidates": 4, "seed": 0, "options": {"pelvis_pose_world": {...}}}`: the `free` bundle generates from the text
alone (DreamControl text-only OmniControl, no hint, no reach gate, no IK), imports with the adapter task `Free`, ranks
on validation and smoothness only (no contact terms) and places the motion at the given robot pose (default the world
origin). `bank_only` is refused (`no_bank`); `cache_first` is keyed by the text.

Routing (M2) is data: the skill's catalogue `motion.pipeline` names an entry of `configs/motiongen/profiles.yaml`, whose
reach profile picks the variant, and the variant names a *profile bundle* (generator, contact rule, refine, IK,
importer, hint map, sampling, extra gates, config, bank). Every skill runs the same `generate_motion` path; a skill
without a pipeline entry answers INVALID_REQUEST `detail.reason = "no_pipeline"` (the API-1 service validator answers the
same case with `skill_not_generatable`). `options.variant` is validated for every skill, presses included: a variant
the skill's pipeline does not have (e.g. `press_button` with `variant: "stand"`) answers INVALID_REQUEST
`unknown_variant`; `auto` or no variant lets the reach profile decide. Before M2 the press path ignored
`options.variant`. See
[modules/motiongen](modules/motiongen.md#how-it-works).

`MotionResult` fields: `request_id`, `job_id`, `state` (`QUEUED RUNNING SUCCEEDED FAILED CANCELLED TIMED_OUT`),
`motion_path` (CanonicalMotion `.npz`: 29 joints MuJoCo order, sole-grounded, wxyz, 20 fps, placed in **world**
with the request's robot_base pose), `selected_index`, `candidates[CandidateInfo(index, valid, score (lower is
better), ee_error_mm (FK contact error after IK), rejection_reasons, metrics)]`, `error`, `timings`, `provenance`
(`extra.source` = `live | cache | bank | none`, `extra.stage_timings`, reachability, arm, sampling, `variant`,
`bundle`, `generator` `{name, impl}` for live results; pick bundles add `profile`, `kind`, `grasp_mode = "attach"`).

| Error | When | Retryable |
|---|---|---|
| INVALID_REQUEST | schema or field error (`detail.errors[].loc`), bad options, `world`/`camera` target without a robot pose, unknown variant (`unknown_variant`), skill without a generation pipeline (`no_pipeline`) | no |
| UNKNOWN_SKILL | skill id or alias not in `configs/skills.yaml` | no |
| TARGET_UNREACHABLE | reachability gate of the bundle's reach profile (press: target and target + 2 cm press depth), answered in milliseconds; `detail = {reason, margin_m, arm, variant, bundle}` (+ `profile` for picks) | no |
| GENERATION_FAILED | exception in sample / retarget / refine (`detail.substage`), no candidates, or a generator output that breaks the candidate contract (`detail.reason = "bad_candidates"`) | yes |
| NO_FEASIBLE_CANDIDATE | every candidate rejected (`detail.reasons` per candidate) | yes |
| TIMEOUT / SERVICE_UNAVAILABLE / INTERNAL | deadline passed (state `TIMED_OUT`) / cannot connect or queue full / bug | yes / yes / no |

HTTP endpoints (`services/motiongen_server`, binds loopback only): `POST /v1/motions:generate` -> 202 `{job_id, request_id, state, links}`
or 422/413/503 `{error, result}`; `GET /v1/jobs/{id}`; `GET /v1/jobs/{id}/motion.npz`; `DELETE /v1/jobs/{id}`
(cancel); `GET /v1/skills`; `GET /healthz`. Details: [motiongen_service](modules/motiongen_service.md).

Example (CPU, any env; the fake backend replaces diffusion and retarget but runs the real post-processing):

```python
from agentic_humanoids.motiongen.service.api import generate_motion, load_models
res = generate_motion({"skill_id": "press_button_stand", "seed": 0, "num_candidates": 2,
                       "target": {"position": [0.30, -0.15, 1.0], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}},
                      models=load_models("fake"), out_dir="runs/api1_fake")
res.state.value, res.selected_index, [c.valid for c in res.candidates]    # ('SUCCEEDED', 1, [True, True])
```

Real generation (one GPU; the first request in a process compiles JAX for about 2-3 min): `load_models()` then
`generate_motion(req, models=models)`, or start the server and call `MotionGenClient().generate_motion(req)` from
the `sonic` env. Measured latency for one live K=8 request is in [results.md](results.md#generation-api-1).

## API-2 `execute_skill`

Executes one skill in Isaac Lab with SONIC, closed loop: it measures the pelvis, re-plans the reach in that frame,
corrects the arm with IK and tracks. Runs in `.envs/sonic`. The real runtime needs one GPU.

```python
# agentic_humanoids.orchestrator.execute_skill
execute_skill(req: SkillRequest, runtime: OrchestratorRuntime, *, closed_loop: bool | None = None,
              run_dir: str | Path | None = None, condition: str | None = None) -> ExecutionResult
OrchestratorRuntime.from_config(cfg=None, *, sim=None, tracker_overrides: dict | None = None,
                                api1_client=None, runs_dir=None) -> OrchestratorRuntime   # Isaac + SONIC + button wall
```

`SkillRequest` fields: `skill_id`, `target: TargetSpec | None`, `object_id`, `slow_down_factor` (1.0),
`num_candidates` (8), `seed`, `closed_loop` (True), `timeout_s`, `options` (`condition`, `motion_source`
(`auto | bank | api1 | ik`), `candidate_index`, `target_noise`, `target_source`, `motion_prompt` (the agent's text for
the motion generator, forwarded to API-1 `options.prompt` when the motion source generates live; the result's
`extra.motion_prompt` says whether it was applied; press skills and, since wave6, `pick_side_table` / `pick_ground`, where
the pick's `motion_source` decides: `extra.api1.source` / `.text` / `.fallback`)). Skills without a target read their
parameters from `options`: `play_motion` `{"clip"}`, `rotate_wrist` `{"side", "axis", "angle_deg" | "target_deg"}`
(no reset; see [orchestrator](modules/orchestrator.md)).
`condition` selects a named experiment preset. The default is **C3+S2**: re-ground on the simulator pelvis, then
arm IK, then an online arm servo during the pre-press hold. Other presets: `C3` (plan once), `C1`/`C1b` (open
loop), `C2` (drift warp), `C4`, `C5`, `C3p` (see [orchestrator](modules/orchestrator.md)).

`ExecutionResult` fields: `status` (`SUCCEEDED` = detector success | `TASK_FAILED` = executed, no press |
`ABORTED` = a guard fired (`ROBOT_FELL` / tracking fault) | `ERROR` = could not execute), `metrics` (`success, mpjpe_l_mm, mpjpe_g_mm,
ee_err_world_mm_at_contact, ee_err_pelvis_mm, min_ee_target_dist_mm, fell, duration_s, tracking_err_mm,
drift_mm, predicted_error_mm, ...`), `motion_path`, `telemetry_path`, `run_dir`, `error`, `retries`, `timings`,
`provenance.extra` (`condition`, `workspace`, `escalation`, `error_split_mm`, ...). A target outside the reachable
set returns `TARGET_UNREACHABLE` with `reason: out_of_workspace` before anything moves.

```python
from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime, execute_skill
from agentic_humanoids.schemas import SkillRequest
orch = OrchestratorRuntime.from_config(tracker_overrides={"gpu": 0})        # one GPU, about 40 s
orch.sim.reset(seed=0); orch.sim.hold(1.0)
res = execute_skill(SkillRequest(skill_id="press_button", seed=42, target={"position": [1.6, 0.1, 1.0],
                    "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}), orch)
res.status.value, res.metrics["success"], res.provenance.extra["condition"]   # e.g. ('SUCCEEDED', True, 'C3+S2')
```

CPU version for tests: `orchestrator.fakes.make_fake_runtime()` instead of `from_config` (see
[getting_started](getting_started.md#5-first-smoke-run)). CLI: `scripts/orchestrator/ah.sh run-skill --skill
press_button --target 1.6 0.1 1.0 [--condition C3] [--dry-run]` prints exactly one JSON line. Exit codes: 0
SUCCEEDED, 1 TASK_FAILED, 2 validation, 3 ERROR, 4 ABORTED, 5 NEEDS_CLARIFICATION, 6 unavailable.

## API-3 `execute_instruction`

Natural-language task. The state machine runs OBSERVE -> PERCEIVE -> DECIDE (agent; **replayed** by default) -> GROUND ->
VALIDATE -> EXECUTE_SKILL (API-2) -> VERIFY -> DONE. It has per-state timeouts, cancellation and a retry policy.
Runs in `.envs/sonic`.

```python
# agentic_humanoids.orchestrator.execute_instruction
execute_instruction(instruction: str, observation: SceneGraph | None, runtime: InstructionRuntime,
                    agent_cfg: AgentCallConfig | dict | None = None, *, cancel: CancelToken | None = None,
                    run_dir: str | Path | None = None, seed: int | None = 0) -> TaskResult
InstructionRuntime.from_orchestrator(orch, *, runs_dir=None, retry: RetryPolicy | None = None, condition: str | None = None,
                                     perceiver: Perceiver | None = None)
AgentCallConfig(provider="replay", provider_kwargs={}, case_id=None, scene_id=None, cassette=None, golden_dir=None,
                perception_tier="gt")
```

`provider` is a name in `agent.llm.registry` (`replay`, `mock`, `claude`) or an import path
`"package.module:factory"`; `provider_kwargs` go to its factory. `claude` calls a live model over the Anthropic Messages
API (`agent.llm.claude`, extra `[llm]`). The whole pipeline can be wired from one config instead
(`orchestrator.pipeline`, `configs/pipeline.yaml`): agent provider, perception backend (`gt` or a live-camera backend)
and motion source (bank, IK or live API-1).

`observation=None` means the runtime's perceiver builds the `SceneGraph`. The default tier is `gt` (simulator
poses), and a live Isaac RTX camera perceiver is available (`orchestrator.live_perception`). `case_id` selects
the pre-built agent output from the golden set in `tests/data/agent_golden/`.

`TaskResult` fields: `instruction`, `status` (`SUCCEEDED | TASK_FAILED | NEEDS_CLARIFICATION | ABORTED |
ERROR`), `decisions[AgentDecision(skill_id, object_id, motion, slow_down_factor, rationale)]` (`motion`: the clip of a
`play_motion` step, else null),
`grounded_targets[GroundedTarget(object_id, target)]`, `step_results[ExecutionResult]`, `clarification`,
`timings` (`perception_s, llm_s, generation_s, execution_s, total_s`), `errors` (every retried error, with
`detail.attempt`), `provenance.extra` (`agent_source`: `"replay (pre-built outputs)"` or `"<provider> (live)"`,
`mode`, assumptions); `provenance.provider` names the agent provider.

Retry policy (`configs/orchestrator_retry.yaml`): regenerate with a new seed on GENERATION_FAILED /
NO_FEASIBLE_CANDIDATE (3 attempts); retry TIMEOUT once (2 attempts); back off (1, 2, 4 s) on SERVICE_UNAVAILABLE; recapture once on PERCEPTION_FAILED; ask the
agent again once on AGENT_INVALID_OUTPUT. A fall or tracking fault aborts with no retry. AMBIGUOUS_INSTRUCTION
becomes NEEDS_CLARIFICATION. `benchmark_mode: true` turns all retries off.

```python
from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction
rt = InstructionRuntime.from_orchestrator(orch)                         # orch from the API-2 example
task = execute_instruction("Press the elevator button", None, rt, {"case_id": "direct_001"})
task.status.value, [d.skill_id for d in task.decisions]                 # ('SUCCEEDED', ['press_button'])
```

CLI: `scripts/orchestrator/ah.sh run-instruction "Press the elevator button" --case-id direct_001 --button 1.6 0.1 1.0`
(other flags: `--cassette`, `--provider` (default `replay`), `--seed`, `--out`, `--gpu`, `--condition`, `--set a.b=v`).
