# agent — replayed LLM agent (issues 072-076, 145)

**Env:** pure Python (pydantic v2, pyyaml, jsonschema); tested in `.envs/trajgen` (py3.10) and `.envs/sonic` (py3.11). **CPU only, no GPU, no network, no LLM SDK or API key.**
The agent is assumed to work: it is exercised only through the **replay provider** (pre-built outputs). Results are labelled `agent_source: "replay (pre-built outputs)"`; they prove the pipeline, not model accuracy.

## What it does
instruction + `SceneGraph` -> tools generated from the registry -> prompt (`configs/agent/prompts/v1.md`) -> provider call (replay) -> schema-enforced parse (one repair round) -> normalised `list[Subgoal]` -> validation by symbolic execution -> `AgentResult` (plan | clarification | infeasible | typed error). The LLM picks `skill_id` + `object_id`; **numeric targets come from `ground()` (perception), never from the LLM.** left/right are from the robot's viewpoint (left = +y in `robot_base`).

## Files
| File | Role |
|---|---|
| `config.py` | `AgentConfig` / `load_agent_config()` from `configs/agent/agent.yaml` |
| `semantics.py` | merges `configs/skills.yaml` (motiongen) with `configs/skill_semantics.yaml` (requires/effects/accepts_classes/agent_enabled); profiles `p0` / `all_skills`; built-in fallback list if skills.yaml is absent |
| `predicates.py` | closed predicate vocabulary + `SymbolicState` |
| `tools.py` | `build_tools(registry, scene_graph, provider_format)` (072): `plan_sequence`, `select_skill`, `ask_clarification`, `report_infeasible`; neutral/OpenAI/Anthropic dicts |
| `models.py` | `Subgoal`, `PlanSequenceCall`, extended clarification/infeasible calls, `Plan`, `AgentResult`, `FailureRecord` |
| `llm/` | `LLMClient`, `ReplayProvider` (by case id, by sha256 cassette), `MockProvider` (test double) (073) |
| `planner.py` | prompt building, `parse_response`, repair messages, proposal-format export (074) |
| `grounding.py` | `ground(step, scene_graph, frame_pose_world)` -> `SkillRequest` (075) |
| `validation.py` | `validate_plan` (076): skill -> object -> ambiguity -> ranges -> preconditions -> reachability |
| `driver.py` | `AgentDriver.run(...)` |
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
* Plan-only: a plan whose skill is not executable today (`place` is not in skills.yaml; `kick_ball`/`sit` are unsupported) validates and grounds but the dry-run pipeline does not execute it.

## Golden fixtures (`tests/data/agent_golden/`)
`scenes/*.scene_graph.json`, `cases/<case_id>.json` (101 cases; one JSON per file; `expected` separate from `replay_response`; `registry_profile`; `pipeline_expect`; fault-injection cases), `registry_profiles.yaml`, `cassettes/provider_contract.jsonl` (hash cassette), `golden_tools/*.json`, plus `tests/data/agent_golden.jsonl` index.
Regenerate: `scripts/agent/gen_golden.py`, then `scripts/agent/record_cassette.py`, `scripts/agent/gen_tool_goldens.py`.

## Run
```
.envs/sonic/bin/python -m pytest tests/unit/test_agent_*.py --doctest-modules src/agentic_humanoids/agent -q
.envs/trajgen/bin/python -m pytest tests/unit/test_agent_*.py --doctest-modules src/agentic_humanoids/agent -q
.envs/sonic/bin/python scripts/agent/run_demo.py      # -> "101 cases, 0 mismatches"; also writes the M3C results summary
```
