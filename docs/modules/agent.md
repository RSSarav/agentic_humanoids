# agent: LLM agent (replayed by default, live Claude opt-in)

> Interface as of this snapshot (the golden fixtures are still being extended).

`src/agentic_humanoids/agent/`. **Env:** pure Python (pydantic v2, pyyaml, jsonschema), tested in trajgen and
sonic. CPU only. The default replay provider needs no network, LLM SDK or API key; the opt-in `claude` provider needs
the `anthropic` package (`pip install -e '.[llm]'`), network access and an Anthropic API key.

## Purpose

The agent maps an instruction plus a `SceneGraph` to a validated plan of subgoals (`skill_id` + `object_id`), a
clarification question, or a typed error. By default the language model is **not called live**: a **replay
provider** returns pre-built tool calls keyed by case id, and results are labelled
`agent_source: "replay (pre-built outputs)"`. Those results show that tools, parsing, validation and grounding work;
they say nothing about how accurate a model is. The provider is pluggable (`agent.llm.registry`): `claude` sends the
same prompt and tools to a live Claude model (`agent.llm.claude.ClaudeProvider`; default `claude-fable-5-2`, effort
`high`, server-side refusal fallback) and its results are labelled `agent_source: "claude (live)"`. A new provider is
a factory returning an object with `name` and `complete(messages, tools, ...) -> LLMResponse`, registered with
`register_provider(name, factory)` or named by import path (`"package.module:factory"`). Built-in names: `replay`,
`mock` (rule-based test double), `claude`. API-3 picks the provider via `AgentCallConfig.provider` /
`provider_kwargs` (orchestrator) and `make_provider`; the label is any non-replay/mock name + `" (live)"`.

## How it works

```
instruction + SceneGraph -> tools generated from the skill registry -> prompt (configs/agent/prompts/v1.md)
 -> provider (replay | claude | registered) -> schema-enforced parse (one repair round) -> list[Subgoal]
 -> validate_plan (skill -> object -> ambiguity -> ranges -> preconditions -> reachability) -> AgentResult
```

* The LLM chooses only `skill_id` and `object_id`. **Numeric targets come from `ground()` (perception), never from
  the model.** Numeric coordinates in a tool call are rejected with `AGENT_INVALID_OUTPUT`.
* Tools: `plan_sequence` (1..N steps), `select_skill` (a 1-step alias), `ask_clarification`, `report_infeasible`.
  They are exported in neutral, OpenAI or Anthropic tool format.
* Ambiguity: same class, then a colour filter, then spatial words (left = +y from the robot's viewpoint, nearest,
  top, ...). The default policy `ask` returns `CLARIFICATION` with `AMBIGUOUS_INSTRUCTION`. The `pick_nearest`
  policy picks the nearest object and records an assumption.
* Replan: at most `max_replans` (1) per task, and only after a retryable step failure.
* The skill registry is read from the catalogue `configs/skills.yaml` alone (ticket G1): `agent.description` (tool
  text), `agent.enabled` (the one p0 switch), `semantics` (requires, effects, accepted classes, tool arguments) and the
  top-level `predicates` vocabulary. `configs/skill_semantics.yaml` is gone; there is no built-in fallback list. Profiles: `p0` (agent-enabled skills: `press_button`, `press_button_stand`, `play_motion`) and
  `all_skills`.
* Deployment settings (G1; `configs/agent/agent.yaml`): `executable_skills` (planned catalogue skills the deployment
  runs, e.g. the sort's `place`; status and tool text unchanged) and `extra_accepts` (classes added to a skill's
  `accepts_classes`), applied by `AgentRegistry.for_deployment`. A clause naming a class in the plural ("the cubes";
  `class_synonyms` + `plural_suffixes`) is a collective reference: a plan acting on every such object is not ambiguous
  and keeps its ids. The sort's plan mode is `configs/pipeline_sort.yaml`; golden case `sort_001` replays its 6 steps.
* `play_motion` (155) takes no object: its step names a SONIC example clip in `motion` (enum from
  `configs/agent/motions.yaml`), `object_id` stays null, and grounding builds
  `SkillRequest(skill_id="play_motion", options={"clip": motion})`. A missing or unknown clip, an object on
  `play_motion`, or `motion` on another skill is `AGENT_INVALID_OUTPUT`.
* `motion_prompt` (off by default; `motion_prompt_skills` in `configs/agent/agent.yaml`): for the listed skills a
  `plan_sequence` step may carry one sentence on how to move. It becomes `SkillRequest.options["motion_prompt"]` and
  replaces the skill's text in DreamControl's live generation; the target position still comes from the scene object.
* `rotate_wrist` (wave2) is an object-less skill with semantic arguments (`configs/skills.yaml` `semantics.arguments`:
  `side` left/right, `axis` roll/pitch/yaw, and exactly one of `angle_deg` (relative) / `target_deg` (absolute joint
  angle), both -180..180; `arguments_required: [side, axis]`, the skill rejects both / neither angle with
  `INVALID_REQUEST`). It is a **loop tool** (`tools.derive_tools`, when
  listed in `configs/agent/loop.yaml` `tools.skills`; not in the default list): the agent never sends joint values, the
  orchestrator (`orchestrator.wrist`) builds the motion. `ToolEnv.run_skill(skill_id, object_id, arguments=None)` gets
  `object_id=None` and the arguments. The call is `ok` only when the requested angle is reached (a limit-cut request
  fails with `TARGET_UNREACHABLE`; the result reports start / reached / limit angles). Robot-backed `ToolEnv`:
  `orchestrator.agent_env.SkillToolEnv` (one API-2 `execute_skill` per tool call). `plan_sequence` cannot carry arguments, so the skill is not in the plan-mode
  tools or the `all_skills` profile; `validate_plan` accepts it (object and motion null) when a deployment enables it.

## Public interface

```python
from agentic_humanoids.agent import AgentDriver, ReplayProvider, GoldenSet, ground, build_tools, validate_plan
AgentDriver(provider, registry=None, cfg=None, reachability=None)        # reachability(skill_id, SceneObject) -> bool | None
  .run(instruction, scene_graph, *, robot_state=None, case_id=None, scene_id=None, turn=0, user_reply=None,
       previous_question=None, failures=None, replans_used=0) -> AgentResult            # never raises
ground(step, scene_graph, frame_pose_world=None, *, observation=None, coordinate_source="perception",
       llm_xyz=None, held_object_id=None, perception_tier="gt", seed=None) -> GroundResult   # .request: SkillRequest | .error
build_tools(registry, scene_graph, provider_format="neutral", *, cfg=None, strict_enums=True)
validate_plan(plan, scene_graph, instruction, registry, cfg, *, robot_state=None, reachability=None) -> ValidationReport
```

Loop mode (M0f, CPU prototype; not wired into API-3 until M6):

```python
from agentic_humanoids.agent.loop import AgentLoop, ToolEnv, LoopResult
from agentic_humanoids.agent.tools import derive_tools
from agentic_humanoids.agent.fake_sort import FakeSortExecutor, InjectedFailure
derive_tools(registry, scene_graph, cfg=None, provider_format="neutral")   # perceive, get_state, <skills>(object_id) or <skill>(**arguments), done, report_infeasible
AgentLoop(provider, registry=None, cfg=None, *, clock=time.monotonic, observer=None, events=None)
  .run(instruction, env: ToolEnv, budget=None, events=None) -> LoopResult   # status done | infeasible | budget_exhausted | provider_error
# ToolEnv: perceive() -> SceneGraph; get_state() -> dict; run_skill(skill_id, object_id, arguments=None) -> ToolResult(ok, error_code, message, data)
# P1 (optional): perception_tool_names() -> ["locate", "inspect"]; locate(phrase) -> ToolResult; inspect(object_id, question) -> ToolResult
# wave6 (optional): "verify_placed" in perception_tool_names(); verify_placed(object_id, container_id) -> ToolResult
#   (data: verdict inside / not_inside / unsure, reason, method, camera, measured opening and point counts)
#   offered when loop tools.perception_tools lists them and the env serves them; ClaudeCliProvider.ask_image(png, question)
env = FakeSortExecutor(failures=[InjectedFailure("place", "bucket_green")])
res = AgentLoop(make_provider("mock_loop")).run("sort the cubes by colour", env)
res.status, env.verdict()["n_sorted"]                            # ('done', 3)
res.usage                     # Usage(input_tokens, output_tokens, cache_read_input_tokens, cache_creation_input_tokens, cost_usd)
res.turn_usage                # [TurnUsage(turn, model, latency_s, n_tool_calls, usage)], one per provider reply
```

`cost_usd` is the cost the provider reports (`claude_cli`: the CLI's `total_cost_usd` per `claude -p` call), None when
the provider reports none; it is never estimated (M11). `TurnUsage.model` is the model that answered that turn as the
provider reported it (`claude_cli`: `llm.claude_cli.models_from_cli`, the CLI's `modelUsage`, the largest reported cost
first; "" when the CLI reports none and no `--model` is configured). `provider.model` stays the configured model
(`claude_cli`: None = the CLI default), so read the model that ran from `loop.json` `turn_usage`, not from the provider.

UI events (M7): with an `EventEmitter` (``events=`` on the loop or on `run`, or the environment's `env.events`) the
loop writes the agentic trace: `session_state` and `user_message` at the start, a `perception_result` for its own
perceive calls (unless the environment emits one, `env.emits_perception`; the backend comes from
`env.perception_info()`, `gt` for `FakeSortExecutor`, `unknown` when the environment has none), `agent_prompt` before every
model request (the messages added since the previous request, each cut to `events.max_prompt_chars`, and the tool list
when it changed: what the harness page shows as "Prompt → Claude"), `agent_text`, `tool_call_start`
(`tool_kind`, `attempt`, `retry_of` = the previous call with the same tool and arguments when it failed, `model` = the
model that wrote the reply, None for a mock or scripted policy) and `tool_call_result`
(`ok` / `failed` / `rejected`, duration, the data the model saw, `why`), `error` for a reply without a tool call or a
provider failure, and `session_state` + `task_complete` (task verdict from `env.verdict()` when present) at the end.
Events the environment emits while a call runs carry that call's `call_id`. Schema: [schemas.md](schemas.md#ui-events-m7).

Providers for the loop: `mock_loop` (deterministic test double), `claude_cli` (local `claude -p` with
`--json-schema`, one tool call per process, no API key) and `replay` with a by-hash cassette recorded through
`RecordingProvider` (`scripts/agent/run_loop_fake.py --record`).

`AgentResult`: `status` (`PLAN | CLARIFICATION | INFEASIBLE | ERROR`), `ok`, `error_code`, `errors[ErrorInfo]`,
`plan.steps[Subgoal(step_id, skill_id, object_id, motion, slow_down_factor, depends_on, rationale)]`, `decisions`,
`assumptions`, and `.to_task_result(instruction, status)`.

```python
gs = GoldenSet.load(); c = gs.get("spatial_001")                 # "Press the left button"
res = AgentDriver(ReplayProvider(store=gs)).run(c.instruction, gs.scene(c), case_id=c.case_id)
res.status.value, [(d.skill_id, d.object_id) for d in res.decisions]     # ('PLAN', [('press_button', 'button_1')])
```

Errors (typed, never raised): `AGENT_INVALID_OUTPUT`, `AMBIGUOUS_INSTRUCTION`, `TARGET_UNREACHABLE`,
`UNKNOWN_SKILL`, `PERCEPTION_FAILED` (for `report_infeasible(no_matching_object)`), `TIMEOUT`,
`SERVICE_UNAVAILABLE`, `INVALID_REQUEST`, `INTERNAL`.

Golden fixtures (`tests/data/agent_golden/`): scenes, 119 cases (one JSON per case, with `expected` kept separate
from `replay_response`, including fault-injection cases), registry profiles, a hash cassette and golden tool files.
Regenerate them with `scripts/agent/gen_golden.py`, then `scripts/agent/record_cassette.py` and
`scripts/agent/gen_tool_goldens.py`.

## Configs read

`configs/agent/agent.yaml` (policies, replans, profiles, lexicon), `configs/agent/prompts/v1.md`, `configs/agent/motions.yaml`,
`configs/agent/loop.yaml` + `configs/agent/prompts/loop_v1.md` (loop budget, tool profile, `claude_cli`, fake sort world), `configs/skills.yaml`
(`agent`, `semantics`, `predicates`).

## Tests

```bash
for e in trajgen sonic; do .envs/$e/bin/python -m pytest tests/unit/test_agent_*.py --doctest-modules src/agentic_humanoids/agent -q; done
.envs/sonic/bin/python scripts/agent/run_demo.py      # decision table of 10 representative cases + whole-set mismatch count (written to internal/results/)
```

## Limitations

* The golden results use the replay provider, so they prove the pipeline, not model accuracy. The live `claude`
  provider has no accuracy benchmark yet (single demo runs only).
* The validator has no distance-band check, so the choice between `press_button` (walk up) and
  `press_button_stand` is made by the model (the fixture).
* `place` is not a registered skill yet, so ball-to-basket validates and grounds as a plan but is not executed
  (status ABORTED, plan_only). `kick_ball` and `sit` have no generator.
* No images are given to the agent; it sees only the scene graph.
* Loop mode is a CPU prototype against a pure-Python world (`FakeSortExecutor`). One live `claude -p` run is recorded
  (`claude-haiku-5-5`: 3/3 sorted after one injected place failure, 9 tool calls); that is one run, not a benchmark.
* `cube` / `bucket` reach the loop tools through `extra_accepts` in `loop.yaml`. G1 kept it: folding them into the
  catalogue's `accepts_classes` would change the plan-mode catalogue text and so the recorded plan cassettes.
