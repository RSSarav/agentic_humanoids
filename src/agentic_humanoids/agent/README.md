# Agent providers, tool calls and grounding

Replay and mock providers run offline. The optional `claude` provider needs network access, an Anthropic API key and the `llm` extra (`pip install -e '.[llm]'`, i.e. `anthropic`). Results record the provider used. See the [agent guide](../../../docs/modules/agent.md) and [separate replay and live evaluations](../../../docs/results.md).

## What it does
instruction + `SceneGraph` -> tools generated from the registry -> prompt (`configs/agent/prompts/v1.md`) -> provider call (`replay` by default; `mock`, live `claude` or a registered provider) -> schema-enforced parse (one repair round) -> normalised `list[Subgoal]` -> validation by symbolic execution -> `AgentResult` (plan | clarification | infeasible | typed error). The LLM picks `skill_id` + `object_id`; **numeric targets come from `ground()` (perception), never from the LLM.** left/right are from the robot's viewpoint (left = +y in `robot_base`).

## Files
| File | Role |
|---|---|
| `config.py` | `AgentConfig` / `load_agent_config()` from `configs/agent/agent.yaml` |
| `motions.py` | clip catalogue for `play_motion` (`configs/agent/motions.yaml`): `clip_names()`, `describe_clips()` (155) |
| `semantics.py` | `load_agent_registry(profile, skills_path=None)`: the agent's skill view, read from the catalogue `configs/skills.yaml` alone (ticket G1): `agent.description` / `agent.enabled` and `semantics` (requires/effects/accepts_classes, and `arguments` for object-less parametric skills such as `rotate_wrist`: `AgentSkill.takes_arguments`), predicates from the top-level `predicates`; profiles `p0` / `all_skills` (argument skills are loop tools, hidden from both plan profiles unless a deployment sets `agent_enabled`); no fallback list (a missing catalogue raises) |
| `lexicon.py` | tokenising, class/colour/spatial word matching (`tokenize`, `resolve_spatial`, `candidates_for`) driven by `class_synonyms`, `colors`, `spatial_words`, `ignore_phrases` in `agent.yaml` |
| `predicates.py` | closed predicate vocabulary + `SymbolicState` |
| `tools.py` | `build_tools(registry, scene_graph, provider_format)` (072): `plan_sequence`, `select_skill`, `ask_clarification`, `report_infeasible`; neutral/OpenAI/Anthropic dicts; `plan_sequence` steps get an optional `motion` field (clip enum + descriptions) only while a `named_clip` skill is visible |
| `models.py` | `Subgoal` (`step_id, skill_id, object_id, motion, slow_down_factor, depends_on, rationale`), `PlanSequenceCall`, extended clarification/infeasible calls, `Plan`, `AgentResult`, `FailureRecord` |
| `llm/` | `base.py`: `LLMClient` protocol, `LLMResponse`, `ToolCall`, `Usage`, `ReplayMiss`, `request_key`; `replay.py`: `ReplayProvider` (by case id, by sha256 cassette), `RecordingProvider`, `write_cassette`/`read_cassette`; `mock.py`: `MockProvider` (test double) (073); `claude.py`: `ClaudeProvider` (live, Anthropic Messages API; default model `claude-fable-5-2`, effort `high`); `registry.py`: `register_provider`, `available_providers`, `make_provider` (built in: `claude`, `claude_cli`, `mock`, `mock_loop`, `replay`, or an import path `package.module:factory`) |
| `planner.py` | prompt building, `parse_response`, repair messages, proposal-format export (074) |
| `grounding.py` | `ground(step, scene_graph, frame_pose_world=None, *, observation, coordinate_source, llm_xyz, held_object_id, perception_tier, seed)` -> `GroundResult` (`.request: SkillRequest` or `.error`) (075); `robot_base_pose_world(observation)`; a step with `motion` becomes `SkillRequest(skill_id, options={"clip": motion}, target=None)` |
| `validation.py` | `validate_plan` (076): skill -> object (or clip, for `play_motion`) -> ambiguity -> ranges -> preconditions -> reachability |
| `driver.py` | `AgentDriver(provider, registry=None, cfg=None, reachability=None).run(instruction, scene_graph, *, robot_state, case_id, scene_id, turn, user_reply, previous_question, failures, replans_used)` -> `AgentResult` |
| `loop.py`, `loop_config.py` | **Closed tool loop (M0f)**: `AgentLoop(provider, registry=None, cfg=None, *, clock, observer, events=None).run(instruction, env, budget=None, events=None) -> LoopResult` (UI events, M7: `session_state`, `user_message`, `agent_prompt` (what is sent to the model each turn: new messages + the tool list when it changed; `prompt_event_fields`), `agent_text`, `tool_call_start` with `attempt` / `retry_of`, `tool_call_result`, `error`, `task_complete` last; see `common/events.py`); `ToolEnv` protocol (`perceive()`, `get_state()`, `run_skill(skill_id, object_id) -> ToolResult`; optional `perception_info()` names the perception backend for UI events, else `unknown`); budget and tool profile from `configs/agent/loop.yaml` |
| `fake_sort.py` | `FakeSortExecutor`: pure-Python 3-cube colour-sort world implementing `ToolEnv` (`perception_info()` -> backend `gt`; cubes, buckets, holding; `rotate_wrist(side, axis, angle_deg | target_deg)` with the real skill's argument check, clamp and success rule, arguments recorded verbatim in `received_args`), `InjectedFailure`, `verdict()`. The robot-backed `ToolEnv` is `orchestrator.agent_env.SkillToolEnv` |
| `llm/mock_loop.py`, `llm/claude_cli.py` | loop providers: `SortPolicyProvider` (`mock_loop`, deterministic test double; `wrist={...}` makes it call `rotate_wrist` once per held object before the place and the negated angle after it; `objects`, `any_container`) and `ClaudeCliProvider` (`claude_cli`, live model through the local `claude -p --json-schema`, no API key) |
| `fixtures.py`, `pipeline.py`, `scoring.py` | golden set loader, dry-run task pipeline with a spy executor, minimal scorer (145) |

## Example
```python
from agentic_humanoids.agent import AgentDriver, GoldenSet, ReplayProvider
gs = GoldenSet.load(); c = gs.get("spatial_001")           # "Press the left button"
res = AgentDriver(ReplayProvider(store=gs)).run(c.instruction, gs.scene(c), case_id=c.case_id)
res.status.value, [(d.skill_id, d.object_id) for d in res.decisions]   # ('PLAN', [('press_button', 'button_1')])
```
Errors are typed (`AGENT_INVALID_OUTPUT`, `AMBIGUOUS_INSTRUCTION`, `TARGET_UNREACHABLE`, `UNKNOWN_SKILL`, plus `TIMEOUT`, `SERVICE_UNAVAILABLE`, `PERCEPTION_FAILED`, `INVALID_REQUEST`, `INTERNAL`); `run` never raises.
Reachability is an injected callback `AgentDriver(provider, reachability=lambda skill_id, scene_object: bool | None)` (issue 037 later; default = the scene graph's `reachable` flag).

## Policies
* Ambiguity: `ambiguity_policy: ask` (default) -> `CLARIFICATION` + `AMBIGUOUS_INSTRUCTION`; `pick_nearest` -> nearest candidate chosen and an assumption recorded (`AgentResult.assumptions`, `TaskResult.provenance.extra["assumptions"]`).
* Replan: at most `max_replans` (1) per task, only if a failed step is retryable; the model gets a structured `FailureRecord`. `AgentDriver.run(..., failures=[...], replans_used=n)`.
* Plan-only: a plan whose skill is not executable today (`place`, `return_to_ready`, `shift_stance` are catalogue entries with status `planned`; `kick_ball`/`sit` are unsupported) validates and grounds but the dry-run pipeline does not execute it, unless the deployment runs the skill (`executable_skills`, below).
* Collective reference (validation stage 4): when a clause names the object's class in the plural (the class or a `class_synonyms` word + a `plural_suffixes` ending: "the cubes", "the bins") and the plan runs the step's skill on every matching object, the step is not ambiguous and its id is kept as written (also under `pick_nearest`). A plural with only some of the objects, or a singular, is still ambiguous.

## Deployment settings and the sort plan (ticket G1)
A deployment changes what the agent may do through `configs/agent/agent.yaml` keys, applied by `AgentDriver` with `AgentRegistry.for_deployment(executable_skills, extra_accepts)`; the catalogue and every text the agent sees stay as they are:
* `executable_skills`: `planned` catalogue skills this deployment runs (the orchestrator has their executor kind). `AgentSkill.executable` becomes True (`deployment_executable`); the status ("Status: planned." in the tools), description and semantics are unchanged. Unknown or `unsupported` ids raise.
* `extra_accepts`: scene classes a deployment adds to a skill's `accepts_classes` (the same idea as `configs/agent/loop.yaml` `tools.extra_accepts` for the loop tools); the plan catalogue text of that deployment lists them.
* The sort (`configs/pipeline_sort.yaml` `agent.overrides`): `registry_profile=all_skills`, `max_steps=10` (the default stays 6), `executable_skills=[place]`, `extra_accepts={pick_side_table: [cube], place: [bucket]}`. With it, "Sort the cubes into the buckets by colour." is one 6-step `plan_sequence` (pick / place per cube) that validates with every id intact and executes. The golden case `sort_001` (scene `sort_bins`: the gt scene graph of the `t200_sort` scene, layout 0) carries the same list in `agent_overrides` (`GoldenCase.agent_overrides`, applied by `run_case`), and its request is in `cassettes/provider_contract.jsonl`; `tests/unit/test_agent_sort_plan.py` replays it by case and by hash.

## play_motion (155): object-less skill, clip named in `motion`
`play_motion` (`target_kind: named_clip` in `skills.yaml`, `accepts_classes: []`, `requires: [standing]`, no effects, status `experimental`) plays one of the 13 shipped SONIC clips. The model emits `{"skill_id": "play_motion", "object_id": null, "motion": "<clip>"}` in `plan_sequence`; never coordinates. Rules:
* `motion` must be in `configs/agent/motions.yaml` (equal to `list_example_clips()`, checked by a test when the clips exist), `object_id` must be null. Missing/unknown clip, an object, or `motion` on any other skill is rejected with `AGENT_INVALID_OUTPUT` (causes `missing_motion`, `unknown_motion`, `unexpected_object_id`, `motion_not_applicable`); a stray `motion` is never silently ignored.
* Clip choice (also in the schema text): the unmirrored clip unless the user names the other side (`_M` = mirrored); "lunge" -> `forward_lunge_R_001__A359_M` because no unmirrored forward lunge ships; "tired ..." selects the tired clips. A request that fits several motions ("do some exercise") is a clarification (`underspecified_skill`), not a guess.
* `select_skill` does not offer `play_motion` (it has no `motion` field); use `plan_sequence`. Without `play_motion` visible the tool schema has no `motion` field.
* The dry-run pipeline treats it as executable (registry status experimental) and records `TaskOutcome.grounded_motions` (`{step_id: clip}`); `pipeline_expect.grounded_motions` checks it.

## motion_prompt: the agent writes the text DreamControl generates from
Off by default (`motion_prompt_skills: []` in `configs/agent/agent.yaml`: tool schemas and recorded cassettes unchanged).
With a skill listed, e.g. `--set motion_prompt_skills=[press_button_stand]`, `plan_sequence` steps gain an optional
`motion_prompt` (max `motion_prompt_max_chars`): one caption-style sentence on HOW to move ("a person stands in place,
gently touches a small object with the right hand"). The target position still comes from the scene object; the schema
text tells the model never to write coordinates. `validate_plan` rejects it on a skill that is not listed, or when it is
empty, too long or not printable (`AGENT_INVALID_OUTPUT`, causes `motion_prompt_not_applicable`, `bad_motion_prompt`).
`ground()` puts it in `SkillRequest.options["motion_prompt"]`; API-2 forwards it to API-1 `options.prompt`
(`orchestrator.sources.with_motion_prompt`), which needs live generation (`motion.source=api1`). The generated motion is
always the stand-in-place reach, so the schema text tells the model to start with "a person stands in place" and never
describe walking (a "walks forward" caption made the generated hand miss by 34 cm in the first full-pipeline run). An
API-3 retry of the step drops the prompt and regenerates from the skill's text. `select_skill` has no such field.

## rotate_wrist (wave2): object-less loop tool with semantic arguments
`rotate_wrist` turns one wrist joint; the motion is built mechanically by `orchestrator.wrist` (current pose held, one
joint on a minimum-jerk profile, SONIC tracking, no reset, clamped to the joint limits). The agent chooses only
**semantic parameters**, never joint trajectories:
`rotate_wrist(side: "left"|"right", axis: "roll"|"pitch"|"yaw", angle_deg | target_deg: -180..180)`: exactly one of
`angle_deg` (relative to the current angle) or `target_deg` (absolute joint angle, 0 = the joint's zero pose).
The schema (enums, bounds, descriptions) is the `semantics.arguments` block of `rotate_wrist` in `configs/skills.yaml`; `derive_tools`
copies it into the loop tool with `required` = the semantics `arguments_required` (`[side, axis]`), no `object_id`.
"Exactly one of" is not in the schema (provider tool schemas reject a top-level `oneOf`); the skill checks it
(`orchestrator.wrist.parse_rotate_wrist`) and a call with both or neither fails with `INVALID_REQUEST`
(`missing_angle`). A call outside the schema (`angle_deg: 400`, `side: "up"`, an unknown key) is rejected with
`AGENT_INVALID_OUTPUT` before the environment sees it. `ToolEnv.run_skill` gets
`run_skill("rotate_wrist", None, {"side": ..., "axis": ..., "angle_deg" | "target_deg": ...})`; object skills are still called with two
arguments. Semantics: `requires: [standing]`, no effects, so `holding($obj)` survives it (pick -> rotate_wrist -> place
validates). Results: the call is `ok` only when the requested angle is reached within the skill's tolerance; a request
the joint limit cuts short is `ok: false` with `TARGET_UNREACHABLE`, and `data.wrist` reports `start_deg`,
`measured_final_deg`, `requested_target_deg` and `limits_deg` (and `data.state.wrist_deg` the current angles once a wrist
has turned), so the model can choose a smaller angle near a limit, or an absolute `target_deg` inside `limits_deg`
(e.g. after `+90` roll, a second `+90` is cut at the 111 deg limit; `target_deg: 100` succeeds). Who executes the call:
* `FakeSortExecutor` (CPU) applies the real planning rule (`orchestrator.wrist.plan_wrist_command`, configured
  `limit_margin_deg`, `success_tol_deg`) and tracks perfectly.
* `orchestrator.agent_env.SkillToolEnv` turns each call into one API-2 `execute_skill` on the simulated robot
  (Isaac: `scripts/orchestrator/rotate_wrist_run.py --only agent`, see `orchestrator/README.md`).

Rules:
* Loop mode only by default: add it to `configs/agent/loop.yaml` `tools.skills`, e.g.
  `run_loop_fake.py --set "tools.skills=[pick_side_table,place,rotate_wrist]"`. The default list stays
  `[pick_side_table, place]` so the recorded live cassette (`tests/fixtures/agent/loop_sort_claude_cli.jsonl`, hashed
  over the tool list) still replays.
* Plan mode: `plan_sequence` has no argument field, so argument skills are left out of `build_tools` and the prompt
  catalogue, and the `all_skills` profile does not enable them. If a deployment sets `agent_enabled`, `validate_plan`
  accepts a step with `object_id` and `motion` null (`unexpected_object_id` otherwise); grounding such a step into a
  `SkillRequest` needs the arguments, which only the loop carries (M6).
* `SortPolicyProvider(wrist={...})` turns before each place and, by default (`wrist_return`), turns back after it
  (negated `angle_deg`, or `target_deg: 0` for an absolute turn);
  `objects=[...]` limits which graspables it handles and `any_container=True` uses the first container when none has the
  object's colour (the single orange basket of the Isaac `t_sort_probe` scene).
* Tests: `tests/unit/test_agent_rotate_wrist.py` (semantics, schema bounds, mock-provider loop pick -> rotate_wrist ->
  place -> rotate back for 3 cubes, relative and absolute, a limit-cut turn failing with the reached / limit angles,
  `target_deg` avoiding that limit, both / neither angle refused, rejected out-of-schema calls, plan validation); `tests/unit/test_orchestrator_agent_env.py` (the API-2-backed `ToolEnv`).

## Object-skill options and stance tools (M6): the agent chooses the "how"
A skill's "how" is a tool argument the model chooses, never a rule inside the executor. The catalogue's
`semantics.arguments` on an **object** skill are optional options (`AgentSkill.option_arguments`; `arguments_required` is refused
there): `pick_side_table(object_id, hand?: left|right)`, `place(object_id, release_height_m?: 0.02..0.8,
release_point?: auto|center|toward_hand|near_edge)`. `derive_tools` adds them next to `object_id` only with
`tools.skill_options: true` (default false, so the recorded M0f cassette keeps its tool list); `AgentLoop` passes them
to `ToolEnv.run_skill(skill, object_id, options)` and `SkillToolEnv` forwards them as `SkillRequest.options`.
Two object-less tools: `return_to_ready()` (arms back to the ready posture) and `shift_stance(dx_m: 0..0.25,
dy_m: -0.2..0.2, dyaw_deg: -30..30)` (one step from the recorded forward walk bank, `orchestrator/pick/shift_stance.py`;
no backward step, < 4 cm not stepped, sideways / yaw approximate: the result reports the measured move as
`shift_measured_dx_m / _dy_m / _yaw_deg`). Tool results carry measured values only (`still_holding`,
`release_measured_from_centre_mm`, `container_reason`, `hand`, ...) and `error_detail` (e.g. a place that refuses to
release off the opening: `reason: out_of_reach`, `err_xy_mm`, `still_holding: true`). The Isaac sort profile is
`configs/orchestrator_pick.yaml` `sort.agent` (`loop_set` + `notes`; `orchestrator.pick.sort.run_agent_sort`).
Tests: `tests/unit/test_agent_skill_options.py`, `tests/unit/test_agent_sort.py`.

**`motion_prompt` loop argument (wave6).** The generated target skills (`press_button`, `press_button_stand`,
`pick_side_table`, `pick_ground`) declare an optional `motion_prompt` in `semantics.arguments` (string, <= 200
characters = API-1's `configs/motiongen/prompt.yaml` limit; the catalogue's skills with it are exactly that file's
allow-list, `tests/unit/test_skill_catalogue_single_source.py`). `derive_tools` offers it only with
`tools.motion_prompt: true` (default false, independent of `skill_options`, so recorded cassettes and the Isaac sort
tool texts are unchanged); the Isaac sort turns it on when the pick is generated live (`sort.agent.motion_prompt:
auto`). The argument description tells the model to write one caption-style sentence on HOW to move ("a person stands in
place, reaches out with the right hand and grabs the cup from the side"); the skill sends it to DreamControl and the
tool result's `motion` says what text DreamControl got (`motion.text`) and whether it was the model's
(`motion.prompt_applied`). `free_motion` needs no such argument: its `text` is already the whole prompt.

## free_motion (M3): object-less loop tool with a text argument
`free_motion(text: string, 1..120 characters)` asks API-1 for a whole-body motion from the text alone (DreamControl
text-only, no target) and tracks it with SONIC (`orchestrator/executors/free_motion.py`). The model writes the text like
a HumanML3D caption ("a person waves with the right hand"); it never writes joint values or coordinates. Semantics:
`requires: [standing]`, no effects, `agent_enabled: false` (a loop tool only when `tools.skills` lists it, e.g.
`--set "tools.skills=[pick_side_table,place,free_motion]"`). The `maxLength` in `configs/skills.yaml` (`free_motion.semantics.arguments.text`) is the
only text bound on the agent side; API-1 has its own ceiling (`generation.free_text.max_chars`). Tests:
`tests/contract/test_free_motion.py` (tool schema derived from the semantics).

## Auto-approach (`walk_to`)
`walk_to` (`configs/skills.yaml` `semantics`: `requires: [standing, visible($obj)]`, `effects: [reachable($obj)]`) is off in p0
(`skills.yaml` `agent.enabled: false`); a deployment enables it (`real.runtime.agent_registry` when
`walk.enabled`). With `auto_approach: true` (`configs/agent/agent.yaml`) validation stage 5b (`insert_approach`) puts an
enabled `reachable($obj)` provider before any step whose object the reachability callback marks out of reach, and the
later reachability stage skips steps an earlier walk made reachable. Nothing changes when no such skill is enabled.

## Golden fixtures (`tests/data/agent_golden/`)
`scenes/*.scene_graph.json`, `cases/<case_id>.json` (120 cases; one JSON per file; `expected` separate from `replay_response`; `registry_profile`; `pipeline_expect`; fault-injection cases), `registry_profiles.yaml`, `cassettes/provider_contract.jsonl` (hash cassette), `golden_tools/*.json`, plus `tests/data/agent_golden.jsonl` index.
Regenerate: `scripts/agent/gen_golden.py`, then `scripts/agent/record_cassette.py`, `scripts/agent/gen_tool_goldens.py`.
Caution: `gen_golden.py` rewrites `cases/` and `scenes/` from scratch but does not author `attr_013`, `multi_006` and the scene `table_red_ball_basket` (and their index lines in `agent_golden.jsonl`); after running it, restore those from git or they are lost.

## Run
```
.envs/sonic/bin/python -m pytest tests/unit/test_agent_*.py --doctest-modules src/agentic_humanoids/agent -q
.envs/trajgen/bin/python -m pytest tests/unit/test_agent_*.py --doctest-modules src/agentic_humanoids/agent -q
.envs/sonic/bin/python scripts/agent/run_demo.py      # prints "wrote <path>; <n> cases, <bad> mismatches"; writes the table to internal/results/ (git-ignored)
```

## Configs read
`configs/agent/agent.yaml` (`registry_profile`, `ambiguity_policy`, `coordinate_source`, `expose_select_skill`, `max_steps`, `max_replans`, `repair_rounds`, `temperature`, `model`, `prompt_path`, `min_visible_fraction`, `spatial_tolerance_m`, `unknown_reachability`, `auto_approach`, `motion_prompt_skills`, `executable_skills`, `extra_accepts`, `blocked_classes`, lexicon lists incl. `class_synonyms` / `plural_suffixes`, `paths`), `configs/agent/prompts/v1.md`, `configs/agent/motions.yaml`, `configs/agent/loop.yaml` + `configs/agent/prompts/loop_v1.md` (loop mode), `configs/skills.yaml` (`agent`, `semantics`, `predicates`). (`configs/agent/example.yaml` is a template stub, not read by the module.)
Provider choice for API-3 is not in `agent.yaml`: it is `AgentCallConfig.provider` / `provider_kwargs` in `src/agentic_humanoids/orchestrator/execute_instruction.py`, built with `make_provider`.

## Closed tool loop (M0f, CPU prototype)
Plan mode asks the model once for a whole plan. Loop mode lets it act one tool call at a time and see each result:
`perceive()`, `get_state()`, one tool per skill in `loop.yaml tools.skills` (`pick_side_table(object_id)`,
`place(object_id)`), `done(summary)`, `report_infeasible(reason)`. `tools.derive_tools(registry, scene_graph, cfg)`
builds them each turn: a skill tool's `object_id` enum is the scene objects whose class the skill accepts
(`configs/skills.yaml` `semantics.accepts_classes` + `extra_accepts` `cube`/`bucket` in `loop.yaml`; G1 kept it, since folding them into `accepts_classes` would change the plan-mode catalogue text and the recorded plan cassettes). Every call is
validated against its schema before it runs: an id outside the enum is rejected with `AGENT_INVALID_OUTPUT` and never
corrected. Stop conditions: `done`, `report_infeasible`, `max_tool_calls` (30), `max_consecutive_failures` (3; a reply
without a tool call counts), `wall_s` (1800), or a provider error (`LoopResult.status = provider_error`).
```
.envs/sonic/bin/python scripts/agent/run_loop_fake.py --provider mock_loop --inject-place-failure bucket_green
python scripts/agent/run_loop_fake.py --provider claude_cli --inject-place-failure bucket_green \
    --record tests/fixtures/agent/loop_sort_claude_cli.jsonl        # live; needs a Claude Code CLI with --json-schema
.envs/sonic/bin/python scripts/agent/run_loop_fake.py --provider replay \
    --cassette tests/fixtures/agent/loop_sort_claude_cli.jsonl --inject-place-failure bucket_green
```
The recorded live run (`tests/fixtures/agent/loop_sort_claude_cli.meta.json`): CLI default model `claude-haiku-5-5`,
place into `bucket_green` failed once on purpose; the model called `get_state`, retried, and finished: `done`,
9 tool calls, 1 failure, 3/3 sorted, 26.44 s, 0.0081 USD. The cluster's `claude` CLI (0.2.29) has no `--json-schema`;
record on a machine with Claude Code 2.x, or set `claude_cli.use_json_schema: false`. Each cassette line's response
carries `"model"` (added to this cassette from its meta's `models`; `RecordingProvider` writes it for new recordings), so a
replay reports the recorded model (`LLMResponse.model`, `tool_call_start.model`) instead of the request placeholder.
Not wired into API-3 yet (M6); `ClaudeProvider` (API) does not map `tool` messages yet (M6).

## Perception tools `locate` / `inspect` (P1)
`LoopToolsConfig.perception_tools` (`configs/agent/loop.yaml` `tools.perception_tools`, default `[]`; the Isaac sort sets
`[locate,inspect]` in `sort.agent.loop_set`) adds `locate(phrase)` and `inspect(object_id, question)`
(`tools.perception_tool_specs`). The loop offers a tool only when the environment serves it
(`env.perception_tool_names()`, e.g. `SkillToolEnv` with a camera perceiver; the gt perceiver has no camera, so gt runs
see the same tool list as before). A successful `locate` adds its object to the loop's scene graph, so the object's id
appears in the skills' enums. No tool takes a coordinate, and `inspect` never returns one. `ClaudeCliProvider.ask_image(png, question)`
sends one image to `claude -p` as a base64 content block (`--input-format stream-json`) and returns yes / no / unsure
+ reason (`INSPECT_SCHEMA`); the orchestrator wires it as the `inspect` VLM.

## Robot sensor tools (`tools.sensor_tools`)

`LoopToolsConfig.sensor_tools` (default `[]`, so the snapshot tool lists are unchanged) lists sensors of
`library/sensors.yaml`; `tools.sensor_tool_specs` makes one `read_<name>` tool each (`speaker` keeps its name: output
only), with the config's description and arguments verbatim. The loop offers only those the environment serves
(`env.sensor_tool_names()`) and dispatches them to `env.read_sensor(name, args)`; their UI `tool_kind` is `perception`.
wave6: `verify_placed(object_id, container_id)` is the third perception tool (`tools.perception_tools`, offered when the
environment lists it: `SkillToolEnv` with the workspace camera). Its description tells the model how the check works
(fixed camera above the robot, colour pixels -> opening / floor / object points -> `inside` / `not_inside` / `unsure`)
and that it also runs after every place (`camera_check` in the place result). The loop's `perceive` result carries
`perception: {backend, algorithm}` when the environment has `perception_info()`.

**Usage and cost per turn (M11).** `Usage` carries `input_tokens` (cache reads and writes included),
`output_tokens`, the cache breakdown (`cache_read_input_tokens`, `cache_creation_input_tokens`) and `cost_usd`: the cost
the provider itself reports, None when it reports none (it is never estimated from a price table). `claude_cli` fills
it from the CLI's `usage` and `total_cost_usd` (`llm.claude_cli.usage_from_cli`; one `claude -p` = one session = one
turn). `LoopResult.turn_usage` has one `TurnUsage(turn, model, latency_s, n_tool_calls, usage)` per reply and
`LoopResult.usage` is their sum (`Usage.plus`), so the `loop.json` that `orchestrator.pick.sort.run_agent_sort` writes
holds the real per-turn cost; `task_complete.metrics.cost_usd` carries the total when reported. The sort benchmark
(`eval.sort_benchmark`) aggregates it per turn and per episode.

**Model per turn.** `claude_cli` reads the model the CLI actually ran from its JSON `modelUsage`
(`llm.claude_cli.models_from_cli`: every model of the call, the largest reported `costUSD` first, so a helper model
does not hide the one that answered) into `LLMResponse.model`, hence `TurnUsage.model` in `loop.json`; all models of a
call are in `provider.calls[i]["models"]`. Without `modelUsage` the model is the configured `--model`, or "" when none
is configured (it used to fall back to the provider name `claude_cli`, which is not a model). `provider.model` is
unchanged: the configured model, None = the CLI default. The sort benchmark reports the per-turn model. Test:
`tests/unit/test_agent_loop_fake.py` with a recorded reply (`tests/fixtures/agent/claude_cli_reply_recorded.json`,
Claude Code 2.1.336, no `--model`; session ids and timing diagnostics removed).

## Extending this module
* **New LLM provider**: write a class with `name` and `complete(messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None) -> LLMResponse` (see `llm/base.py`, `llm/claude.py`); convert SDK output with `response_from_raw`; raise `AHError` (never a bare exception) for typed failures. Register it with `register_provider(name, factory)` in `llm/registry.py` or pass `"package.module:factory"` as the provider. Keep SDK imports lazy and add the dependency to an optional extra. Add a unit test with a fake SDK client (pattern: `tests/unit/test_agent_live_provider.py`); tests that call a real model must be marked `llm` (never selected).
* **New tool**: add the call model in `models.py` (and `normalise_call`), its schema in `tools.py` (`build_tools`; check with `validate_tool_schemas`), parsing in `planner.py`, then regenerate `tests/data/agent_golden/golden_tools/` with `scripts/agent/gen_tool_goldens.py`. Tools must never carry numeric targets (coordinates come from `ground()`).
* **New skill visible to the agent**: one entry in `configs/skills.yaml`: `agent` (`enabled`, `description`) and `semantics` (`requires`, `effects`, `accepts_classes`, optional `arguments`); new predicates go in the catalogue's top-level `predicates` and in `predicates.py` (`DEFAULT_ARITY`; a test keeps them equal). Add golden cases via `scripts/agent/gen_golden.py`, then re-record the cassette.
* **New object-less parametric skill** (like `rotate_wrist`): `accepts_classes: []` plus an `arguments` block of
  JSON-schema properties in the entry's `semantics` in `configs/skills.yaml` (optional `arguments_required`: the schema's `required`,
  default every argument; keep "one of" rules in the skill, not in the schema), list it in `configs/agent/loop.yaml` `tools.skills`; never
  put coordinates or joint values in the arguments.
* **New `play_motion` clip**: add it to `configs/agent/motions.yaml`; the name must match `tracking.example_clips.list_example_clips()`.
* Contracts: `run` never raises; all errors are `ErrorCode`s; left/right are robot-frame (+y = left).
