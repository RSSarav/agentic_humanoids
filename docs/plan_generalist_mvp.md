# Implementation plan: a generalist skill pipeline, the 3-cube colour sort, and a CaP-X-style UI

**Base plan:** the risk-first proposal, which two of the three judges picked. It runs cheap go/no-go probes first, then a refactor that is not allowed to change today's outputs, then a UI built so it can replay recorded runs on the laptop.

**What it borrows from the other two:**
- From the mvp-first proposal: a separate UI process, the small `_run_place` change, a baseline cube pick before any refactor, a scripted sort before the LLM sort, a return-to-ready step between skills, and Wilson confidence intervals with partial credit.
- From the generalist-first proposal: named profile registries, constraints written in robot axes (`fwd`/`left`/`up`), a CI grep that fails if the old routing tables come back, the catalogue merge, `FakeGenerator`, cache keys from a spec hash, a learning map in the docs, and a "why?" toggle in the UI.

**Facts I re-checked against the code and corrected** (in `agentic_humanoids_old`, read-only):
- **Prompts.** Every prompt in this plan is copied from `configs/skills.yaml` / `configs/motiongen/pick.yaml`:
  - `press_button`: "a person walks towards elevator, presses elevator button" (`text_control_example.py:946`)
  - `press_button_stand`: "a person stands in place, presses elevator button" (`:1020`)
  - `pick_side_table` (registry prompt, walk-up): "a person walks to cup, grabs the cup from side and lifts up" (`:1176`)
  - pick profile `side_stand` (stand in place): "a person stands in place, grabs the cup from side and lifts up" (`:1254`)

  All three proposals had invented "verbatim" prompts. I removed them.
- **Pick contact frame (`t_contact`).** `pick_side_table` has two variants (`pick.yaml:10-12`):
  - `side_stand` uses the template `wrist_lift_stand`: **constant t_contact 30**, wrist held for 40 frames, a 0.15 m lift ramp over the last 20 frames, elbow offset 0.26 m at 45°, pelvis at y 0.95.
  - `side_approach` uses `wrist_hold_lift` (`hints.py:137-150`): **t = int(50 + (z−1)·10/0.2)** (truncated), wrist on [t, t+20), elbow = wrist − 0.26·(cos45°, 0, sin45°) on [t, t+20), and wrist +0.2 m up from t+40.

  One judge said "pick t_contact is const 30 and not z-affine". That is true only for `side_stand`; the affine form is correct for `side_approach`.
- **Press contact frame.** `press_button` uses t = 70 + int(20·(z−1.4)/0.4), written below as an explicit affine with `num`/`den`. The proposals' "scale 50, base 70" was ambiguous and is gone.
- **Skill count.** `configs/skills.yaml` has **10** skills, not 9: press_button, press_button_stand, reach, kick_ball, sit, pick_side_table, pick_top_table, pick_ground, play_motion, walk_to. `place` is not one of them; `pick/instruction.agent_registry` patches it in at runtime.
- **Templates.** There are 11 hint templates: 8 in `hints.TEMPLATES` (including pelvis_squat, pelvis_squat_short, wrist_punch) and 3 in `PICK_TEMPLATES`. Squat and punch have templates but **no** registry entries.
- **Forced replay provider.** It is in `orchestrator/pick/instruction.py:209-222`, not in `pipeline.py`.
- **Planner ONNX.** Nothing in `src/` or `configs/` references `planner_sonic.onnx` or `onnxruntime`. Walking in Isaac with it is entirely new work.
- **Existing docs.** `docs/architecture.md` and `docs/building_on_the_code.md` already exist. The architecture update goes into them, not into a new `architecture_v2.md`.

---

## 1. Architecture overview

```
 laptop browser ──ssh -L 8200──▶ ui server (sonic env, own process) ◀─ tails ─ runs/ui/<run>/{events.jsonl,state.jsonl,frames/}
                                                                                         ▲ emit (EventSink, no ui import)
 instruction ─▶ API-3 execute_instruction(mode=plan|loop)                                │
                 PERCEIVE (gt|oracle|learned backends) ─▶ WorldState                     │
                 AgentLoop (Claude tool_use) ─ tool: pick(cube_red) ─▶ ToolEnv ──────────┤
                      ToolEnv: catalogue.get(skill) → predicate gate → grounding         │
                               → executors[spec.executor.kind].run(req, spec, rt, ws)    │
   executor kinds: generated_reach | engineered_place | grasp | walk | named_clip | free_motion
                     │ API-1 HTTP (JSON)                                   │ CanonicalMotion npz+json
                     ▼                                                     ▼
   trajgen env: generate_motion(req) → spec → generators[spec.motion.generator].generate(job)
                → _post (import via import_task profile, mirror, IK profile, validate, rank, cache by spec_hash)
     DreamControlGenerator: hint_frame(+hint_map) → constraints.build_control → OmniControlSampler(hints|None)
                            → Retargeter.solve → postprocess(contact_rule, filters, freeze) → refine profile → Candidates
   sonic env: SonicTracker.set_reference/chain_reference; add_step_callback → StateSampler, detectors
```

Claude only ever produces a skill id plus arguments (an object id, or a short text for `free_motion`). It never produces joint values. A skill is a catalogue entry. All task-specific behaviour lives in **named profiles** (contact rules, refines, IK, reach, import tasks, hint maps) that YAML refers to by name. After the migration there is no `if skill_id == ...` anywhere.

### Key interfaces

```python
# schemas/skill.py  (pure pydantic, importable from both envs; JSON golden schemas/json/skill_spec.json)
Axis = Literal["fwd", "left", "up"]
class Constraint(AHModel):
    joint: Literal["pelvis","right_wrist","left_wrist","right_elbow","left_elbow","right_foot","left_foot"]
    window: tuple[int, int | Literal["end"]]              # [start, end)
    rel: Literal["abs", "contact"] = "abs"                # window offsets relative to t_contact
    pos: Literal["target"] | dict[Axis, float] = "target" # dict = absolute per-axis value
    offset: dict[Axis, float] = {}
    offset_polar: tuple[float, float, Axis, Axis] | None = None   # (r, deg, a1, a2): parity for the elbow cos/sin offset
    ramp: dict[Axis, tuple[float, float, int]] = {}       # linear offset on the last n frames of the window (lift ramp)
    space: Literal["semantic", "generator"] = "semantic"  # 'generator' = legacy HumanML3D absolute values (pelvis y=0.95)
class TContact(AHModel):
    const: int | None = None
    affine: tuple[Axis, float, float, float, float] | None = None  # (coord, base, num, c0, den): base + num*(c - c0)/den
    rounding: Literal["trunc", "round"] = "trunc"
    clip: tuple[int, int] | None = None
class MotionSpec(AHModel):
    generator: str = "dreamcontrol"; text: str | None; text_mode: Literal["fixed", "free"] = "fixed"
    t_contact: TContact | None = None; constraints: list[Constraint] | PresetRef = []
    profiles: MotionProfiles     # retarget, contact_rule, filters, freeze_for, refine, ik, reach, import_task, hint_map
    variants: dict[str, "MotionSpec"] = {}   # stand/approach overrides (keeps pick/press variants as data)
class SkillSpec(AHModel):
    id: str; status: Literal["supported","experimental","planned"]; target: TargetSource
    motion: MotionSpec | None; executor: ExecutorRef; detector: DetectorRef | None
    semantics: AgentSemantics; agent: AgentExposure

# skills/catalogue.py (new module)
def load_catalogue(path: Path | None = None) -> Catalogue          # validates profile/executor/detector names lazily
def spec_hash(spec: SkillSpec, variant: str | None = None) -> str
def legacy_view(spec: SkillSpec) -> registry.SkillSpec             # old callers unchanged during migration

# motiongen/constraints.py
def build_control(cs: list[Constraint], tc: TContact | None, target_gen: np.ndarray | None,
                  axis_map: AxisMap, n_frames: int = 196) -> tuple[np.ndarray, np.ndarray, int | None]

# motiongen/retarget.py (moved from upstream_adapted/button_retarget.py; same JAX call, so no recompile)
class Retargeter:
    def retarget(self, motion_xyz, hint_abs: np.ndarray | None, weights: str, postprocess: Postprocess) -> list[RetargetOut]
def make_postprocess(rule: str, *, effector: str, freeze_for: int, search: tuple[int,int] | None,
                     filters: list[dict], targets_gen: np.ndarray | None) -> Postprocess
# rules: nearest_to_constraint (pick rule), max_forward_reach (press parity), none (free motion); ground shift always

# motiongen/profiles.py: register_contact_rule / register_filter / register_refine
#   (prepend_blend, press_approach, press_stand) / register_ik (none, arm_target, arm_carry)
#   / register_reach (none, press_depth, stance_search) / register_import_task (Button_Press, Pick, Free)
#   numbers in configs/motiongen/profiles.yaml

# motiongen/generators/base.py
class GenerationJob(AHModel): text: str; constraints: list[Constraint]; t_contact: TContact | None
    target_rb: Vec3 | None; profiles: MotionProfiles; k: int; seed: int; sampling: dict; skill_id: str
class Candidate(AHModel): q27: NDArray; root_pos: NDArray; root_quat_wxyz: NDArray; fps: float
    contact_frame: int | None; phases: list[Phase]; reject_reasons: list[str]; provenance: dict
class MotionGenerator(Protocol):
    name: str
    def caps(self) -> GeneratorCaps: ...          # max_frames 196, fps 20, text_only True
    def load(self, cfg: dict) -> None: ...
    def generate(self, job: GenerationJob) -> list[Candidate]: ...
# DreamControlGenerator, FakeGenerator (CPU), KimodoGenerator (later)

# orchestrator/executors/__init__.py (skill_executors.py stays as an override layer)
@dataclass
class ExecutorKind:
    name: str; needs_target: bool
    validate: Callable[[SkillRequest, SkillSpec, WorldState], ErrorInfo | None]
    run: Callable[[SkillRequest, SkillSpec, OrchestratorRuntime, WorldState], ExecutionResult]
def register_executor_kind(k: ExecutorKind, *, override: bool = False) -> None

# schemas/world_state.py
class WorldState(AHModel): holding: str | None; robot_pose_world: Pose; scene: SceneGraph
    scene_version: int; last_reference_id: str | None; facts: list[str]

# common/events.py
class EventSink(Protocol):
    def emit(self, ev: UIEvent) -> None: ...
# NullSink, JsonlSink(run_dir), FanoutSink; StateSampler(run_dir, hz) registered via add_step_callback / _after_step

# agent/loop.py
class AgentLoop:
    def run(self, instruction: str, env: ToolEnv, budget: LoopBudget, sink: EventSink) -> AgentResult
def derive_tools(cat: Catalogue, scene: SceneGraph, ws: WorldState) -> list[ToolSpec]
```

### Declarative catalogue example (`configs/skills.yaml`, version 2)

```yaml
version: 2
skills:
  press_button:                               # parity: must reproduce hints._wrist_press bit-exactly
    status: supported
    target: {source: object, classes: [button], point: surface_center}
    motion:
      generator: dreamcontrol
      text: "a person walks towards elevator, presses elevator button"   # text_control_example.py:946
      t_contact: {affine: [up, 70, 20, 1.4, 0.4], rounding: trunc}       # 70 + int(20*(z-1.4)/0.4), z = HML height
      constraints:
        - {joint: right_wrist, window: [0, 20],    rel: contact, pos: target}
        - {joint: right_wrist, window: [40, end],  rel: contact, pos: target, offset: {fwd: -0.2}}  # hml z -= 0.2
      profiles: {retarget: approach, freeze_for: 20, contact_rule: max_forward_reach,
                 filters: [{heading_max_deg: 45}, {forward_margin_m: 0.15}],
                 refine: press_approach, ik: arm_target, reach: press_depth,
                 import_task: Button_Press, hint_map: press_button}
    executor: {kind: generated_reach, params: {reground: true, servo: arm}}
    detector: {name: button_pressed}
    semantics: {requires: [standing, hand_free], effects: ["pressed($obj)"]}
    agent: {enabled: true, description: "Walk up to and press a wall button with the right hand."}

  pick_side_table:                            # cube pick in the sort (class graspable)
    status: supported
    target: {source: object, classes: [graspable], point: grasp_point}
    motion:
      generator: dreamcontrol
      text: "a person walks to cup, grabs the cup from side and lifts up"      # text_control_example.py:1176
      default_variant: auto                   # stand if the stand reach gate passes, else approach
      variants:
        stand:                                # = pick.yaml profile side_stand / template wrist_lift_stand
          text: "a person stands in place, grabs the cup from side and lifts up" # text_control_example.py:1254
          t_contact: {const: 30}
          constraints:
            - {joint: right_wrist, window: [0, 40],   rel: contact, pos: target, ramp: {up: [0.0, 0.15, 20]}}
            - {joint: right_wrist, window: [40, end], rel: contact, pos: target, offset: {up: 0.15}}
            - {joint: right_elbow, window: [0, 20],   rel: contact, pos: target, offset_polar: [-0.26, 45, left, fwd]}
            - {joint: pelvis, window: [0, end], space: generator, pos: {left: 0.0, up: 0.95, fwd: 0.0}}
          profiles: {retarget: stand, freeze_for: 10, contact_rule: nearest_to_constraint, search: [0, 140],
                     refine: prepend_blend, ik: arm_carry, reach: stance_search, import_task: Pick, hint_map: side_stand}
        approach:                             # = side_approach / wrist_hold_lift
          t_contact: {affine: [up, 50, 10, 1.0, 0.2], rounding: trunc}         # int(50 + (z-1)*10/0.2)
          constraints:
            - {joint: right_wrist, window: [0, 20],   rel: contact, pos: target}
            - {joint: right_elbow, window: [0, 20],   rel: contact, pos: target, offset_polar: [-0.26, 45, left, fwd]}
            - {joint: right_wrist, window: [40, end], rel: contact, pos: target, offset: {up: 0.2}}
          profiles: {retarget: approach, freeze_for: 10, contact_rule: nearest_to_constraint, search: [0, 140],
                     refine: prepend_blend, ik: arm_carry, reach: stance_search, import_task: Pick, hint_map: side_approach}
    executor: {kind: generated_reach, params: {grasp: close_at_contact, approach: walk_bank}}
    detector: {name: lifted}
    semantics: {requires: [hand_free, "visible($obj)"], effects: ["holding($obj)"]}
    agent: {enabled: true, description: "Pick up a small object from the table with the right hand (attachment grasp).",
            args: {object_id: {accepts: [graspable]}}}

  place:                                      # engineered for now; a generated place comes later (M14)
    status: experimental
    target: {source: object, classes: [container], point: opening_center}
    executor: {kind: engineered_place, params_ref: orchestrator_pick.place}   # fallback closest_reachable
    detector: {name: in_container, params: {object: $held, container: $obj}}
    semantics: {requires: ["holding($any)"], effects: ["in($held,$obj)", "!holding($held)", hand_free]}
    agent: {enabled: true, description: "Put the held object into a container.", args: {object_id: {accepts: [container]}}}

  grasp_open:  {status: supported, target: {source: none}, executor: {kind: grasp, params: {cmd: open}},  agent: {enabled: false}}
  grasp_close: {status: supported, target: {source: none}, executor: {kind: grasp, params: {cmd: close}}, agent: {enabled: false}}
  # sim: AttachGrasp attach/detach; real: one fixed Inspire pose via the deploy hand_task (no dexterous planning)

  walk_to:
    status: experimental                      # Isaac backend needs M10; real/MuJoCo gate uses the ZMQ planner today
    target: {source: object, point: standoff, params: {standoff_m: 0.45}}
    executor: {kind: walk, params: {backend: planner_onnx, fallback: walk_bank, real: zmq_hook}}
    semantics: {effects: ["reachable($obj)"]}
    agent: {enabled: false}                   # turned on per profile once M10 measures it

  free_motion:
    status: experimental
    target: {source: none}
    motion:
      generator: dreamcontrol
      text_mode: free                         # text comes from the tool arg; no upstream prompt
      constraints: []
      profiles: {retarget: stand, freeze_for: 0, contact_rule: none, refine: prepend_blend,
                 ik: none, reach: none, import_task: Free}
    executor: {kind: free_motion, params: {max_duration_s: 9.8}}   # 196 frames at 20 Hz
    detector: {name: fall_guard}
    agent: {enabled: false, description: "A short whole-body motion described in plain English. No objects.",
            args: {text: {type: string, maxLength: 120}}}
```

The constraint YAML above is my translation of the existing templates. Whether it is right is decided by the M1 parity test (`np.array_equal` against `TEMPLATES[name]`), not by this document. The `fwd`/`left`/`up` axes are mapped to HumanML3D by `DreamControlGenerator`: `left`→x (with the sign the template uses), `up`→y, `fwd`→z. M1 pins this mapping, including the order of floating-point operations.

---

## 2. What stays, what is refactored, what is deleted

**Stays as it is** (reused):
- **Hint tail:** `hints._normalise`, the mask and the box check, plus the `build_hint` tail. `hints.denormalize_hint`. `sampler.OmniControlSampler`, which already accepts `hints=None`.
- **Shared post-processing:** `api._post` and its hooks. `ranking.py`, which skips a term when no candidate has it. `ik/correct.py`.
- **Execution:** `adapter/*` (except one new import task, requested in the adapter README). `tracking/sonic_tracker.py` with `set_reference`, `chain_reference` and `add_step_callback`.
- **Pick and place:** `orchestrator/pick/execute._run_pick`, `pick/place_search.py`, `orchestrator/approach.WalkBank`, `orchestrator/left_hand.py`.
- **Sim:** `sim/grasp.py`, `sim/grasp_isaac.py`, `sim/detectors/{basket,pick}.py`. `sim/scenes/base.py` and `ball_basket.basket_object`.
- **Agent:** `agent/predicates.py` and `agent/grounding.py`. The plan mode of API-3, including its golden replay cases.
- **Real-robot side:** `real/viewer*.py` (the teammate's static viewer).

**Refactored:**

| File | Change |
|---|---|
| `configs/skills.yaml` | v2 schema (above). Skill ids unchanged. |
| `motiongen/registry.py` | Reads through `skills.legacy_view`. The `variant` Literal is replaced by the spec's `variants`. |
| `motiongen/hints.py` | `build_hint` builds from constraints or a preset. `TEMPLATES` stays only as the test oracle. |
| `motiongen/pick/hint_templates.py` | Kept only as the oracle; its numbers move into `skills.yaml` and `configs/motiongen/constraint_presets.yaml`. |
| `upstream_adapted/button_retarget.py` → `motiongen/retarget.py` | Split into solve + `make_postprocess`. Adds a guard for `hint_abs=None`. The old `_postprocess` becomes the `max_forward_reach` rule plus the approach filters. |
| `motiongen/pick/retarget.py` | Becomes the `nearest_to_constraint` rule. |
| `upstream_adapted/button_refine.py` and `motiongen/pick/refine.py` | Wrapped as refine profiles `press_approach`, `press_stand`, `prepend_blend`. |
| `motiongen/api.py` | One path: spec → reach profile → generator → `_post`. |
| `motiongen/cache.py` | Keyed by `spec_hash`, plus a one-time script that re-keys the bank. |
| `motiongen/service/validation.py` | `skill_variant()` reads the spec. |
| `schemas/api.py` | `MotionRequest.target: TargetSpec \| None`. JSON goldens regenerated. |
| `orchestrator/execute_skill.py` | Looks up the catalogue, then the executor kind. |
| `orchestrator/pick/execute.py` | `_run_place` moves to `executors/place.py`. Adds `_container_aabb` (fallback order: `extras['containers'][object_id]` → `basket_inner_aabb` → target ±0.1 m) and `_held_radius` (`primitive_extents/2`, replacing 0.05). |
| `orchestrator/pick/runtime.py` | `_basket_det` becomes a dict of detectors. A single key keeps today's behaviour, so the t083 doctests stay unchanged. Gets a StateSampler hook. |
| `orchestrator/execute_instruction.py` | Adds `mode=loop`. The transcript is streamed instead of written at the end. |
| `orchestrator/state_machine.py` | New edge VERIFY → PERCEIVE (loop mode). |
| `orchestrator/pipeline.py` | Gains `task: button \| pick \| sort`. |
| `orchestrator/pick/instruction.py` | The forced `ReplayProvider` and the `place` patch are removed. |
| `agent/tools.py` | Adds `derive_tools`. |
| `agent/llm/claude.py` | Content-block messages, optional images, a streaming callback. Model id moves to `configs/agent`. |
| `agent/validation.py` | Loop mode skips the ambiguity stage and never rewrites ids. |
| `agent/semantics.py` | Reads the merged catalogue. |
| `configs/agent/agent.yaml` | Synonyms `cube: [cube, block]`, `bucket: [bucket, bin, basket]`. |
| `render/scene.py` | `set_object(..., quat=None)`. Request goes in the render README; render-module commit. |
| `render/core.load_telemetry` | Accepts the `time_s`/`robot_q` keys as aliases. |
| `real/claude_agent.py` | Optional JSON-action-per-turn adapter on top of the shared tool catalogue. The teammate's code path is kept. |

**Deleted (only after the parity gates pass):**
- `api.SKILL_VARIANT` (`api.py:69`), `pipelines/button.VARIANT_SKILL` and `ButtonEngine`, `pipelines/__init__.PIPELINE_IDS`, `pick/pipeline.PickEngine`. Their behaviour moves into `DreamControlGenerator`.
- The `PICK_SKILLS` routing in `motiongen/api.py` and the tuple in `orchestrator/pick/__init__.py`. `walk.WALK_SKILLS`, `execute_skill.EXECUTABLE_SKILLS`, the `_known_skills` literal set, and the `skills:` → profile map in `configs/orchestrator_pick.yaml:16-19`.
- `configs/skill_semantics.yaml` is merged into `skills.yaml`, which removes the AND-veto. This is done in its own ticket (G1) by the agent lane. Done (G1): `skills.yaml` also carries the executor kind API-2 dispatches on (`configs/orchestrator_executors.yaml` removed); the rest of the G1 row is done too: `orchestrator/pick/instruction.py` uses the call's provider and no place patch (`executable_skills=[place]` in the agent config instead; place keeps status planned so the tool texts are unchanged), `task: sort` in `pipeline.py` with `configs/pipeline_sort.yaml` (`max_steps=10` there; the default stays 6 so the recorded cassettes keep their bytes), synonyms `cube` / `bucket`, a collective-reference rule in `agent/validation.py`, and golden case `sort_001` (6 steps, ids intact; `tests/unit/test_agent_sort_plan.py`).
- CI guard: `tests/unit/test_no_legacy_routing.py` greps `src/` for `SKILL_VARIANT|VARIANT_SKILL|PIPELINE_IDS|PICK_SKILLS|WALK_SKILLS|EXECUTABLE_SKILLS` and requires zero hits.

---

## 3. Sorting MVP flow

1. **Start.** The user types "sort the cubes into the buckets by colour" in the UI (`POST /api/start {instruction, task: sort, provider, seed, layout}`). The server launches `scripts/ui/run_episode.py` through `run_job.sh` on an idle GPU. On the CLI the same script runs through `ah_remote.sh`.
2. **Build.** `build_pipeline(task=sort)` creates:
   - an `IsaacPickRuntime` on the `sort_bins` scene: a table, cubes `cube_red`, `cube_green` and `cube_blue` (6 cm boxes in the side-grasp strip `strip_x` 0.045-0.075, at least 0.23 m apart), and buckets `bucket_<c>` from `basket_object(..., object_id=...)` with class `bucket`, placed where the M0a reach map says. `extras.containers[id] = {inner_aabb, color}`.
   - `PickRuntime` in `extra['pick']`, the gt perceiver, and the provider set in `configs/pipeline_sort.yaml`.
   - the event sink `runtime.extra['events'] = FanoutSink(JsonlSink(runs/ui/<run>))`.
   - a `SortDetector` whose `target_of` comes from colour, computed by the script and never by the agent.
3. **Perceive.** The `gt` backend returns a SceneGraph with distinct ids and `color_name`. It initialises the WorldState and emits `perception_result`.
4. **Decide.**
   - Plan mode (first agent milestone): one `plan_sequence` of 6 steps, with `max_steps` raised to 10.
   - Loop mode (M6): Claude gets the per-skill tools `perceive()`, `get_state()`, `pick_side_table(object_id ∈ graspables)`, `place(object_id ∈ containers)`, `done(summary)`, `report_infeasible(reason)`. Hidden in the sort profile until they are measured: `walk_to` and `free_motion`.
5. **`pick_side_table(cube_red)`.**
   - The predicate gate checks `hand_free` and `visible`. Grounding produces a TargetSpec.
   - The `generated_reach` executor then:
     1. approaches with the WalkBank if needed;
     2. measures the pelvis and re-grounds;
     3. calls API-1. Bank or cache is tried first; otherwise the `DreamControlGenerator` constraints, then K candidates, then ranking;
     4. hands the result to SONIC through `chain_reference`;
     5. closes the attachment grasp inside the grasp window.
   - PickDetector emits `detector_status`. The StateSampler writes `state.jsonl` at 10 Hz.
6. **Result.** Effects are applied to the WorldState (`holding = cube_red`) and the scene is re-perceived. The tool result goes back to the agent: `{status, error_code, holding, scene, detectors, grasp_mode: attach}`.
7. **`place(bucket_red)`.**
   - The gate checks `holding(*)` and the reach model. If the bucket is out of reach it returns `TARGET_UNREACHABLE` with the hint "walk_to first" (only once M10 exists).
   - `engineered_place` then:
     1. resolves the opening with `_container_aabb(bucket_red)`;
     2. sets the radius to the cube's half-extent;
     3. tries the ordered release heights, then `closest_reachable`;
     4. runs an IK carry from `last_reference` and releases;
     5. runs `ContainerDetector(cube_red, bucket_red)`;
     6. finishes with a **return_to_ready** stand blend, so the next pick starts from the stand pose.
8. **Repeat** for green and blue. Failures come back to Claude as error tool results, and Claude may retry (the retry policy reseeds), reorder or give up. Budget (`configs/agent/loop.yaml`): `max_tool_calls` 30, `max_consecutive_failures` 3, `wall_s` 1800.
9. **Done.** After `done()` or the budget runs out, the robot settles for 2 s and the SortDetector gives a verdict for each cube (correct bucket / wrong bucket / dropped / still held), `n_sorted/3`, and success = 3/3. This is emitted as `task_complete` and written into `TaskResult.metrics['sort']`. The run folder holds `events.jsonl`, `state.jsonl`, per-step telemetry `.npz` and an mp4. `ah_remote.sh fetch runs/ui/` brings it to the laptop for replay.

---

## 4. UI design

**Stack:**
- Backend: FastAPI + uvicorn, one WebSocket per session, MJPEG video. Dependencies `fastapi`, `uvicorn`, `pillow` added to the sonic env through `install_sonic_env.sh`.
- Frontend: vanilla HTML/JS/CSS with no build step (`ui/static/`), so every line is readable.
- React/Vite only if the UI outgrows this; CaP-X's `web-ui/` is the reference for that.

**Process model (from mvp-first):**
- The UI server is its **own process**. The Isaac episode process emits to files and nothing in it imports `ui`.
- This keeps Isaac on its main thread, keeps the one-tracker-per-process rule, and keeps the envs separate.
- Live mode tails the growing files. Replay mode plays them back on the recorded timestamps at a chosen speed.
- Browser commands (stop, inject a prompt, pause each turn) go back to the episode through `runs/ui/<run>/control.jsonl`, which the episode polls between tool calls. Stop also sends SIGTERM through the job runner.

**Event schema** (`schemas/ui_events.py`, a discriminated union with a golden in `schemas/json/ui_events.json`). Every event carries `{run_id, seq, t_wall, t_sim, kind}`.

| Event | Fields | Notes |
|---|---|---|
| `session_state` | state | |
| `agent_text` | turn, text, thinking? | |
| `tool_call_start` | call_id, skill, args, catalogue_ref | |
| `tool_call_result` | call_id, status, error_code?, summary, duration_s, why{executor_kind, profiles, files} | |
| `perception_result` | backend, objects[{id, class, color, xyz}], image? | |
| `generation_status` | skill, stage, elapsed_s | API-1 takes minutes, so the UI must show it |
| `motion_progress` | skill, source (bank/cache/generated/engineered/planner), frame, n_frames, phase | |
| `detector_status` | name, subject, passed\|null, value, thresholds | |
| `task_complete` | success, per_object, metrics, grasp_mode | |
| `error` | code, message, recoverable | |

Robot state goes to `state.jsonl` at 10 Hz (`q[29]`, root, object poses, attached), not into the event stream.

**Panels:**
- **Header:** run picker (live and recorded), instruction box with Start/Stop, provider, a status pill with step counter, a "pause each tool call" toggle, a live/replay badge, and a "sim time ×N" badge (the sim runs about 3× slower than real time; more with rendering).
- **Left 45%, chat:**
  - the user message, Claude's streamed text with a collapsible "thinking" section;
  - one card per tool call: skill and args, a spinner, then the status chip and ErrorCode. Expanding a card shows the trace: generation stages, motion source and rank, the predicate check, perception thumbnail, and that step's detectors;
  - the attachment-grasp disclosure badge on every pick/place;
  - a **"why?" toggle** showing which catalogue entry, executor kind, profiles and source files handled the call (this is the learning hook);
  - an inject box for when the run is paused.
- **Right top, third-person video:** `<img src=/video/<run>.mjpg>` with the current skill and phase overlaid and a progress bar. Sources are set by `configs/ui.yaml video.source`:
  - (a) `mujoco_egl` (`fallback_source`): the server renders `state.jsonl` with `render.scene.Scene` (G1, table, cubes, buckets; fixed world camera from config) at 10 fps, 640×480, labelled "MuJoCo replica of Isaac state";
  - (b) `isaac_rtx`, the default since M0c (`sim.cameras`): a world-fixed CameraCfg added by an app hook, moved to `eye + env origin` after launch, writing JPEGs to `frames/` every N = 5 steps with rendering gated to capture steps. M0c on clifford (driver 570.133.07, bwrap): gating cuts the camera cost from 26-35 % of sim steps/s (ungated: Isaac renders every step) to a median of 8 % at N = 5 (6-18 % over 3 interleaved rounds, paired with an in-process never-rendered baseline), about 30 ms per captured frame. Hosts where RTX segfaults (595.91) use `fallback_source`;
  - (c) `replay_mp4`.
- **Right bottom, evaluation:**
  - per-pair chips (cube_red → bucket_red: pending / in / wrong / dropped) and a 3×3 cube × bucket grid;
  - per-step pick/container detector results;
  - counters: tool calls, failures, wall time, sim time;
  - a **top-down 2D canvas** of cubes, buckets and the robot, drawn from `state.jsonl`, so the demo still shows motion if video fails;
  - the final `task_complete` card.

**From the cluster to the laptop:** the episode process (GPU node) writes `runs/ui/<run>/`; the UI server on the same node reads it; the laptop runs `ssh -L 8200:localhost:8200 <cluster>` (add `-J` if there is a login node) and opens http://localhost:8200. One port carries REST, the WebSocket and MJPEG. For offline use, `ah_remote.sh fetch` copies `runs/ui/` (already its default) and `python -m agentic_humanoids.ui --replay runs/ui/<run>` runs on the laptop with no GPU. Isaac's livestream or GUI is never used.

## 4b. Perception: intent-level tools, algorithms chosen by configuration (decided December 9)

The LLM does not pick perception algorithms. Depth projection and RANSAC plane fitting are always-needed steps, not
choices, and "which detector works here" is an engineering decision that is measured once and fixed in
`configs/perception.yaml` (`perception.backend`: `gt`, `oracle`, `learned` = OWLv2 or Grounding DINO box + SAM 2.1 mask
+ depth, `hybrid`, `hsv_ransac`). The agent decides **what** to look for and **when** to look again; code decides **how**.

| Agent tool | Inside (fixed by config) | When the agent uses it |
|---|---|---|
| `perceive()` | backend → SceneGraph (id, class, colour, xyz, reachable) | start of the task, after each skill, after a failure |
| `locate(phrase)` (with P1) | open-vocabulary detector for the phrase → SAM mask → depth → 3D point + confidence | an object the scene graph lacks ("the small red block") |
| `inspect(object_id, question)` (with P1) | VLM on the image crop, yes/no + reason | verification ("is cube_red inside bucket_red?"); never a source of coordinates |

Same pattern as HomeBody: the model points or names; segmentation plus depth produce the 3D target. The MVP runs with
`gt` and says so in every result; `locate`/`inspect` arrive with the camera-only grounding milestone (P1).

---

## 5. Milestones / tickets

**Parallel lanes.** Each lane owns its files, so independent agents can work at the same time without conflicts:
- **A, motiongen** (trajgen env): `motiongen/**`, `configs/motiongen/**`.
- **B, orchestrator/sim:** `orchestrator/**` except agent wiring, `sim/**`, `configs/orchestrator_pick.yaml`, `configs/sim/**`.
- **C, agent:** `agent/**`, `configs/agent/**`, `orchestrator/execute_instruction.py`, `state_machine.py`, `pipeline.py`.
- **D, UI/events:** `ui/**`, `schemas/ui_events.py`, `common/events.py`, `configs/ui.yaml`, `scripts/ui/**`.
- **P, probes:** scripts only, plus the config blocks named per ticket.

**Shared hot spots, serialized:**
- `configs/skills.yaml`: only M1 rewrites it. Later tickets add entries in small commits after M1 has merged.
- `schemas/`: M1 (`skill.py`), M3 (`api.py`) and M7 (`ui_events.py`) touch different files.

Every ticket ends with:
- docstrings with runnable examples;
- the module README updated, plus `docs/modules/<m>.md` if the interface changed;
- a **"how it works" note appended to `docs/architecture.md`** in the same commit (docs updated as the architecture changes);
- a narrated diff summary for the user.

| ID | Lane | Title | Files | Acceptance (measured) | CPU/GPU | Depends | Parallel with |
|---|---|---|---|---|---|---|---|
| M0 | docs | Architecture-v2 section and learning map | `docs/architecture.md`, `docs/building_on_the_code.md`, `docs/index.md` | Every named path exists or is marked (planned). Includes a "where to read first" route. | CPU | – | all |
| M0a | P | Reach map for 3 buckets (kinematic) | `scripts/orchestrator/sort_reach_map.py`, `configs/sim/scenes/sort_bins.yaml` (draft layouts), `orchestrator/pick/README.md` | Grid of bucket centres (floor; raised 0.3/0.5 m; arc) × {right, left hand} through `place_search.closest_reachable_release`. Table + PNG of predicted cube-centre-in-opening. Records decision A (3/3 reachable from one stance) or B (walking needed). Laptop, under 10 min. | CPU | – | all |
| M0b | P | Baseline cube pick → place on today's code | `configs/orchestrator_pick.yaml` (`cube_*` objects, task `t_sort_probe`), `orchestrator/pick/execute.py` (only `_held_radius`) | 3 cubes × 3 seeds, each pick → place into the single existing basket. Reports PickDetector and BasketDetector rates, `release_from_centre_mm`, failure modes. Go if pick ≥ 6/9; otherwise tune size or spacing. Gives the p_cube³ ceiling. | GPU | – | M0a, M0c-f, M1 |
| M0c | P | Headless world camera during SONIC tracking | `sim/cameras/world_camera.py`, `scripts/ui/probe_world_camera.py`, `configs/ui.yaml` | One 30 s tracked clip, camera every N = 5 and N = 10 steps vs camera off: steps/s for each, driver version, whether bwrap was needed. Sets the default `video.source`. | GPU | – | all |
| M0d | P | planner_sonic.onnx rollout | `orchestrator/walk_sim.py`, `scripts/orchestrator/probe_planner_walk.py`, `configs/walk.yaml` (sim block), `install_sonic_env.sh` (onnxruntime) | CPU rollout to a CanonicalMotion (30 → 50 Hz, wxyz) for 0.5 m lateral, 90° turn and 1 m forward, then tracked in Isaac, each with and without an attached cube, 3 seeds. Reports xy/yaw error, falls, cube retention. Go if yaw < 15° and xy < 0.15 m after re-perception. | GPU | (M0a only tells whether it is needed) | all |
| M0e | P | Free-text OmniControl quality | `scripts/motiongen/probe_free_motion.py`, `configs/motiongen/free_motion_probe.yaml`; the `hint_abs=None` guard as a one-line patch in `button_retarget.py` (M2 moves it) | 20 prompts × K = 4: adapter-valid rate, rate of tracking without a SONIC fall, and a 20-render contact sheet. If survival < 70%, `free_motion` ships experimental with `fall_guard` and stays hidden from the agent. | GPU | – | all except M2 (shared file: M0e merges first) |
| M0f | C | CPU tool-loop prototype | `agent/loop.py`, `agent/tools.py` (`derive_tools`), `tests/unit/test_agent_loop_fake.py`, `tests/fixtures/agent/` | A mock provider solves the 3-cube sort against a `FakeSortExecutor`; an injected place failure is retried or reported; ids are never rewritten; the budget stops runaway loops. One manual live run (`llm` marker) is recorded as a cassette. | CPU | – | all |
| M1 | A | SkillSpec v2 + catalogue + generic constraint builder | `schemas/skill.py`, `schemas/json/skill_spec.json`, `skills/{__init__,catalogue}.py`, `skills/README.md`, `configs/skills.yaml`, `configs/motiongen/constraint_presets.yaml`, `motiongen/constraints.py`, `motiongen/hints.py`, `motiongen/registry.py`, `tests/unit/test_skill_catalogue.py`, `tests/unit/test_motiongen_constraints_parity.py` | `legacy_view(spec) ==` old SkillSpec for all 10 skills. Parity: `np.array_equal` of control, joint_ids and t_contact against `TEMPLATES[name]` for all 11 templates over the upstream grids (trunc vs round+clip kept). `test_motiongen_hints*.py` unchanged and green. Upstream-prompt grep test green. CPU suites pass in both envs. | CPU | M0 | M0a-f, M4 |
| M2 | A | Neutral Retargeter + profile registries + MotionGenerator | `motiongen/retarget.py`, `motiongen/profiles.py`, `configs/motiongen/profiles.yaml`, `motiongen/generators/{base,dreamcontrol,fake}.py`, `motiongen/api.py`, `motiongen/cache.py`, `motiongen/service/validation.py`, `scripts/tools/rekey_bank.py`, `tests/unit/test_motiongen_postprocess_parity.py`, `tests/contract/test_generate_motion_generic.py`, `tests/gpu/test_generator_parity.py`, `tests/unit/test_no_legacy_routing.py`, `docs/modules/motiongen.md`, `docs/apis.md` | CPU: postprocess on stored solve outputs equals the old `_postprocess` and `make_pick_postprocess` exactly; FakeGenerator contract tests for press, pick and a constraint-only skill; legacy-routing grep finds 0 hits. GPU: press_button, press_button_stand, pick_side_table (stand + approach) and pick_ground at K = 8 with fixed seeds give candidates with max \|Δq\| = 0 against a pre-refactor capture; the 81-request press grid gives the same accepted count. | GPU | M1, M0e | M4, M5, M6, M7 |
| M3 | A + adapter request | free_motion end to end | `schemas/api.py` (target optional) + goldens, `motiongen/api.py`, `adapter/README.md` (request "Free" import task; adapter-owned commit), `orchestrator/executors/free_motion.py`, `skills.yaml` entry, `tests/contract/test_free_motion.py` | CPU: FakeGenerator gives a valid CanonicalMotion from a request with no target. GPU: 5 prompts × 3 seeds through API-1 HTTP → SONIC; reports survival rate and root-relative MPJPE; renders. | GPU | M2, M4 | M5, M6 |
| M4 | B | Executor-kind registry + WorldState + grasp kind | `orchestrator/executors/{__init__,generated_reach,place,grasp,walk,named_clip}.py`, `schemas/world_state.py`, `orchestrator/execute_skill.py`, `orchestrator/skill_executors.py`, `orchestrator/pick/__init__.py`, `orchestrator/walk.py`, `orchestrator/README.md`, `docs/modules/orchestrator.md` | All orchestrator unit tests and doctests green on the kinematic fake. `register_skill_executor` override semantics tested. UNKNOWN_SKILL vs not-executable unchanged for the old ids. Plan-mode golden cases unchanged. GPU: replay case multi_006 (pick → place) still succeeds, 3 runs. | CPU (+1 GPU check) | M1 (reads the catalogue through `legacy_view`) | M2, M0* |
| M5 | B | Sort scene, multi-container place, detectors, return_to_ready | `orchestrator/pick/scenes.py` (`sort_scene`), `configs/orchestrator_pick.yaml` (`buckets` from M0a, `t200_sort`), `orchestrator/executors/place.py` (`_container_aabb`, `_held_radius`, return_to_ready), `orchestrator/pick/runtime.py` (dict of detectors, StateSampler hook point), `orchestrator/pick/fakes.py`, `sim/detectors/{container,sort}.py`, `configs/sim/detectors.yaml`, `tests/unit/test_sort_detector.py`, `tests/unit/test_pick_sort_scene.py`, `sim/README.md`, `docs/modules/sim.md` | CPU: SortDetector on synthetic poses (all correct, swapped, on the rim, dropped, still held); scripted 3 × (pick, place) on the kinematic fake gives n_correct = 3; t083 doctests unchanged. GPU: scripted 6-step sort (no LLM) on **6 layouts × 3 seeds = 18 episodes**; reports full-sort success with Wilson 95% CI, mean cubes correct, per-skill success, failure histogram. | GPU | M0a, M0b, M4 | M2, M3, M6-dev, M7 |
| G1 | C | Merge skill_semantics into the catalogue; unblock the agent | `agent/semantics.py`, `configs/skill_semantics.yaml` (removed), `configs/agent/agent.yaml` (synonyms, max_steps 10), `agent/validation.py`, `orchestrator/pick/instruction.py` (remove the forced ReplayProvider and the place patch), `orchestrator/pipeline.py` (`task: sort`), `configs/pipeline_sort.yaml`, `tests/unit/test_agent_sort_plan.py`, `agent/README.md` | Replay cassette `sort_001` validates 6 steps with ids intact. Existing golden cases unchanged except where documented (cassette hashes regenerated on purpose). | CPU | M1, M4 | M2, M5 |
| M6 | C | Loop mode in API-3 with live Claude | `orchestrator/execute_instruction.py`, `orchestrator/state_machine.py`, `agent/loop.py`, `agent/llm/claude.py`, `agent/llm/base.py`, `configs/agent/loop.yaml`, `configs/agent/prompts/loop_v1.md`, `tests/unit/test_agent_loop_replay.py`, `docs/apis.md` | CPU: a replay cassette completes the kinematic-fake sort, and a forced place failure leads to re-perceive and retry. GPU: 18 episodes in plan mode with replay, 18 in plan mode with live Claude, 18 in loop mode with live Claude (gt perception, disclosed). Reports success, n_sorted, tool calls, tokens and wall time next to M5. | GPU | M0f, G1, M5 | M3, M7, M8 |
| M7 | D | Event schema + sinks + emit points | `schemas/ui_events.py`, `schemas/json/ui_events.json`, `common/events.py`, emit calls in `agent/loop.py`, `executors/*`, `pick/runtime.py` (StateSampler), `tests/unit/test_ui_events.py` | A kinematic-fake sort writes `events.jsonl` that validates against the schema. Invariants: every start has a result; `task_complete` is last. Without a sink there are no extra file writes; the existing suite runtime is reported before and after. | CPU | schema can start at M0; emit points after M4/M0f | M2, M5 |
| M8 | D | UI server + vanilla frontend + replay | `ui/{__init__,__main__,server,tail,replay,frames}.py`, `ui/static/{index.html,app.js,style.css}`, `ui/README.md`, `configs/ui.yaml`, `scripts/ui/{serve,run_episode,render_run_video}.py`, `install_sonic_env.sh`, `docs/modules/ui.md`, `tests/unit/test_ui_server.py` | Laptop: `--replay <fixture run>` serves the page with chat cards, status, detector chips, 2D canvas and "why?" toggle. A TestClient WebSocket receives events in seq order. A reconnect with `resume_from` resumes correctly. | CPU | M7 (can start on a hand-written fixture `events.jsonl`) | everything not in D |
| M9 | D | Live mode on the cluster | `ui/server.py`, `ui/frames.py`, `scripts/ui/run_episode.py`, `render/scene.py` (quat; render-module commit, request in its README), `render/core.py` (key aliases), `docs/getting_started.md` | A live-Claude sort is watched from a laptop browser over `ssh -L`. Measured: emit-to-browser latency, video fps, sim steps/s with the StateSampler on vs off (target ≤ 5% slowdown). The fetched run replays the same way on the laptop. | GPU | M8, M6, M0c | M3, M10 |
| M10 | B | walk_to in Isaac (only if M0a says B, or for the far layout) | `orchestrator/walk_sim.py`, `orchestrator/executors/walk.py`, `configs/walk.yaml`, `configs/sim/scenes/sort_bins_far.yaml`, `tests/gpu/test_walk_sim.py` | 10 goals each at 0.5-1.5 m and ±90°: final xy/yaw error and fall rate. Carrying while walking: retention over 10 runs. Far-layout sort: 18 episodes. | GPU | M0d go, M4, M6 | M3, M9 |
| M11 | eval | Sort MVP benchmark | `configs/experiments/sort_mvp.yaml`, `scripts/eval/sort_benchmark.py`, `docs/results.md` | Pre-registered: 6 layouts × 3 seeds per condition (scripted, plan + replay, plan + live, loop + live). Reports Wilson CIs, mean cubes correct, ErrorCode taxonomy, wall time. Failures stated plainly. Demo video from a UI replay. | GPU | M5, M6, M9 | M12, M14 |
| M12 | A | Kimodo generator | `motiongen/generators/kimodo.py` (stub returning NOT_IMPLEMENTED until the API is known), `tests/unit/test_generator_registry.py`, `scripts/env/install_kimodo_env.sh` (later) | A registry test shows a second generator plugs in without touching `api._post`. Once real: the same pick and free_motion entries with `generator: kimodo` on the M11 protocol. | CPU → GPU | M2 | all |
| M14 | A | New skills as pure data | `configs/skills.yaml`, `configs/motiongen/constraint_presets.yaml`, tests | Squat, punch (templates exist, no entries yet), a generated place (wrist over the opening + open_at_contact), a tabletop downward press. The diff touches only configs and tests. Each skill generated and tracked on the cluster with detector outcomes reported. | GPU | M3, M5 | M11 |
| A-fixes | B + C + D | Wave-2 leftovers (scope from the `docs/status.md` row) | `configs/ui.yaml` (close-up preset, `closeup_measure`), `sim/cameras/overlay.py`, `scripts/ui/measure_closeup.py`, `agent/{semantics,tools}.py`, `configs/skill_semantics.yaml`, `configs/orchestrator_rotate_wrist.yaml` (`probe`), `scripts/orchestrator/wrist_effort_probe.py`, `real/gripper.py` (docstrings), tests | (1) Close-up: in an Isaac `t_sort_probe` run every strip cube measures >= 80 px (`measure_closeup.py`, logged), the basket and the held cube stay in frame, and the held cube stays below a 3-line banner (test checks the measured held path); the banner wraps inside each 1280 px panel. (2) `rotate_wrist` takes an absolute `target_deg` in the agent tool. (3) The wrist-pitch stop is explained from a logged probe whose verdicts are the logged ones. (4) `render_smoke` and `walk drive_stops_early` no longer fail in the full CPU suite, and `render_smoke` passes once with `MUJOCO_GL=egl` (logged). (5) `real/gripper.py` documented without code changes. | GPU (clifford for video) | M0b, wave 2 `rotate_wrist` | M-tickets |

**Critical path to a measured LLM sort:** M0a + M0b → M4 → M5 → G1 → M6 → M11.

**Running in parallel with it:** the M1 → M2 → M3 generalisation (lane A), and the M7 → M8 UI work (lane D, which replays fixtures on the laptop).

---

## 6. Remaining original-proposal items in the schedule

`docs/progress_report.md` (next-step order) lists four open items. Each is placed below.

| Item | Ticket | Where in the schedule |
|---|---|---|
| Supervised physical standing press with measured contact, synchronized telemetry and latency (PT-04/05/07) | P3a (lane real, `real/`, `scripts/real/`, `docs/real_robot.md`) | Any time. Hardware only, no conflict with the lanes above. Starts right away. |
| Camera-only grounding repeat on unseen placements, several seeds | P1 (perception lane): multi-instance ids `cls_color` in learned/hsv_ransac and tabletop `reachable`, requested in `perception/README.md` and done by that module; then the sort and press repeated with `oracle` and `learned` | After M6. Centroid error p50/p95 and sort success reported next to gt. |
| Inspire hands in a physical pick (EX-04), then ground pick into a basket (EX-05) | P3b: `grasp` executor kind with the real backend (one fixed close pose via `hand_task`), then EX-04/EX-05 | After M4, because it needs the grasp executor kind. |
| Paired sim/hardware benchmark (EX-06) and paper | P3c + P4 | After P3a/b and M11. |
| Per-cell API-1 table (request → refusal → valid reference → tracking → contact), generation timing separated from cache/bank hits, benchmark asset-fingerprint recovery or recorded amendment, sit/reach gaps | P2 (`scripts/eval/per_cell_table.py`, `docs/results.md`) | After M2. Needs the generic path so that reach, squat and punch are entries. |
| VLM input: torso/third-person image blocks in the loop | part of P1, `agent/llm/claude.py` | After M6. |
| Release: licence and weights review, demo video, paper | P4 | After M11 and P3. |

`docs/progress_report.md` is updated with measured numbers as each of these lands.

---

## 7. Risks and fallbacks

1. **Bucket reach from one stance.** The config says the right hand reaches the basket side only at z ≥ 0.8 m (`orchestrator_pick.yaml:202-204`). M0a decides how to handle it. Fallbacks in order: left hand for left buckets (`left_hand.py`), raised stands, a reported 2-bucket sub-MVP, walking (M10).
2. **Cube grasp with fixed fingers.** The attachment grasp needs the hand within 4 cm, the side-grasp strip is 4.5-7.5 cm, and neighbours must be 0.23 m apart. M0b measures it. Fallbacks: the proven `box_blue` footprint (6 × 6 × 10 cm), wider spacing, or the top pick. Every result discloses `grasp_mode = attach`.
3. **Success compounds.** Full-sort success is about p_cube³. Partial credit and the full-sort rate are both reported; neither is hidden.
4. **Chained skills without a reset.** The second pick starts from the post-place arm pose. The return_to_ready blend in place handles it; M5 measures the effect.
5. **Parity of the refactor.** Risks: trunc vs round, float operation order in ramps, and the `sum != 0` mask that drops points. Mitigations: TEMPLATES stay as oracles and `preset_impl: legacy` stays selectable until parity passes; each constraint point gets an INVALID_REQUEST guard; press and pick stay as named profiles so E1 numbers can be reproduced. GPU parity can only be checked on the cluster; CPU fixtures catch most problems first.
6. **Changing `skills.yaml` changes the registry sha and `config_hash`.** Every cache entry misses once. Skill ids are kept and `rekey_bank.py` re-keys the bank.
7. **JAX recompile (2-4 min)** if the solve call changes. Keep the signature and still pass the unused `pick_point`.
8. **API-1 latency** (minutes per live request). Bank and cache first, prewarmed generators, `generation_status` events in the UI.
9. **RTX rendering.** It depends on the driver (segfaults on 595.91), needs bwrap, and Kit may hang on close. MuJoCo EGL is the default; the 2D canvas works with no rendering at all.
10. **Slow-motion live video.** Shown honestly with a sim-time badge; replay plays at sim time.
11. **Planner ONNX walking** may drift, and SONIC does not track root position. Re-perceive after every walk. Carrying while walking is untested, so measure it (M0d) and walk only empty-handed if retention is poor. Not on the MVP path unless M0a returns B.
12. **free_motion quality.** M0e gates it. If it fails: experimental label + `fall_guard`, hidden from the agent, `play_motion` clips as the safer alternative.
13. **Live LLM nondeterminism and cost.** Replay cassettes, a tool-call budget, a deterministic scripted planner behind the same ToolEnv for demos, and plan mode kept for the goldens.
14. **Same-colour cube and bucket confuse HSV perception.** The MVP uses gt and discloses it. Multi-instance perception is a perception-module request (P1).
15. **Rule 6 (other modules).** The adapter "Free" task, render quat and aliases, perception multi-instance and any tracking change each go in as a README request plus a separate commit by the owning module.

---

## 8. Questions that need the user

1. **Bucket placement.** For the MVP, may the buckets sit on low stands in an arc that both hands can reach, with left-hand placing allowed? Or must they be on the floor, which probably requires walking (M10) before a 3-bucket sort works?
2. **First live demo.** Is the one-shot 6-step plan (faster to measured numbers) acceptable, with the closed tool loop following? Or must the closed perceive → pick → place loop be in it?
3. **LLM access in sim.** Anthropic API (needs a key on the cluster; native tool_use), or the teammate's `claude -p` path (one JSON action per turn, no native tool calls)?
4. **Video.** Is a "MuJoCo replica of Isaac state", in slow motion with real-time replay afterwards, acceptable as the first third-person view, with Isaac RTX only on driver-570 nodes?
5. **Kimodo.** Do you have its repo or API, and does it output robot joints or a human skeleton? This decides whether it needs the PyRoki retarget. Is an interface plus stub enough for now?
6. **Inspire close.** A single fixed close pose, or a few named fixed poses (pinch, power)?
7. **Learning.** Do you want to implement some tickets yourself with review? Good candidates: M1 (write the constraint lists and let the parity test check them), M8 (the vanilla JS UI) or the SortDetector in M5. Or should I write the code and end each ticket with a narrated diff and a "how it works" section in `docs/architecture.md`?
