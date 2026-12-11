# taskloop

Generic task loop for **any typed task** on the real G1 (one flow; not built on the old press pipeline). Claude
orchestrates a fixed tool catalogue; code enforces every limit, retry and approval. DreamControl generates every
motion live (reach, explore postures, walks); small errors are corrected with our own IK at the Inspire palm point.
Every robot motion shows an approval card that is always asked (`details["moves_robot"] = True`, never
auto-approved) and then streams to SONIC; the export joint-limit / speed check is a hard refusal; no sim gate.

This package holds the **interfaces** the parallel tracks implement (perception, motion, robot I/O / loop), the pure
logic they share (plan-graph check, gates, retry guard, HERO window, standoff, explore bounds) and fakes for tests.
Robot I/O is `async` and goes over the run's one `real.robot_link.RobotLink` ssh master, logged by `real.run_log`
(never a subprocess per call).

## Files

| File | Contents |
|---|---|
| `interfaces.py` | the one import point: data types (`TargetObs`, `NotFound`, `RobotStateObs`, `ExploreMove`, `LocationHypothesis`, `ExploreStep`, `WalkSpec`, `DCMotionSpec`, `HandCommand`, `ExportChecks`, `FeasibilityReport`, `GeneratedMotion`, `MonitorBreach`, `ExecutionResult`, `VerifyResult`), pure helpers (`standoff_m`, `hero_decision`, `verify_palm`, `stance_check`), Protocols (`Perceiver`, `StateReader`, `MotionGenerator`, `Executor`, `HandActuator`, `Monitor`, `UserAsker`); re-exports everything below |
| `vocab.py` | closed sets: hands, explore kinds, hand actions, grasp types, motion kinds, sensor kinds, preconditions, gates (`GATES`: C0-C8 + `motion_done` / `explore_found`, each with its deciding sensor) |
| `catalogue.py` | Claude's tool catalogue (`TOOLS`, `claude_tools()`, `validate_tool_call`) |
| `graph.py` | `TaskGraph` / `SubtaskNode` / `RecoveryEdge`, `static_check` |
| `gates.py` | `Vote`, `GateResult`, `decide`, `FailureExplanation`, `RetryGuard`, `GateLog`, `StepFeedback`, `summarize_history` |
| `config.py` | `TaskloopConfig` = `configs/taskloop.yaml` (`load_taskloop_config`) |
| `trace.py` | `emit_plan(em, graph, reason=, accepted=, issues=)` / `emit_stage(em, node_id, attempt, stage, status, numbers=, why=, changed=, approval_id=)`: the `plan_graph` / `plan_stage` events of the UI's Plan panel (`ui/plan_view.py`); no-ops without an emitter, never raise |
| `fakes.py` | scripted fakes of every Protocol (record calls; no robot, camera, GPU or LLM) |
| `stubs.py` | live implementations to be written by the tracks; each raises `NotImplementedError` naming what to reuse |

## Research patterns built in

From the harness report (`internal/reports/Reliable humanoid agent harness.md`, private):

| | Pattern | Where |
|---|---|---|
| R1 | GaP typed plan graph, statically checked; replans re-checked | `graph.TaskGraph`, `static_check`, `TaskGraph.revised`, tool `plan_graph` |
| R2 | BT / GaP split: authored local recovery, Claude at budget exhaustion | `RecoveryEdge(max_times)`, `RetryGuard` (`escalate`) |
| R3 | Inner Monologue: short text state after every step | `StepFeedback.to_text` |
| R4 | HERO error estimation + goal shift (gain 1.6) | `verify_palm`, `hero_decision`, `DCMotionSpec.goal_shift_rb` |
| R5 | Being-0 stance / viewpoint adjustment | `stance_check` (C1), `ExploreMove` |
| R6 | REFLECT structured failure explanation | `FailureExplanation` |
| R7 | Text2Motion / AutoTAMP pre-execution feasibility | `FeasibilityReport`, `MotionGenerator.feasibility` |
| R8 | DoReMi / Code-as-Monitor runtime monitors | `Monitor`, `MonitorBreach`, `monitors` config |
| R9 | KnowNo calibrated escalation | `TargetObs.is_ambiguous`, tool `ask_user`, `UserAsker` |
| R10 | CaP-X context hygiene | fixed `TOOLS`, `Perceiver.visual_diff`, `summarize_history` |
| R11 | Verifier rule: cheapest correct sensor decides, primary FAIL overrides visual success | `GATES[*].deciding_sensor`, `decide` |
| R12 | Retry must change something | `DCMotionSpec.fingerprint`, `RetryGuard` |
| R13 | Log every gate verdict | `GateLog` (`<run>/gate_verdicts.jsonl`) |

## The decision rules (numbers from `configs/taskloop.yaml`)

- **Correction** (C2, palm by FK on measured joints + Inspire palm offset vs the re-located target, `error = palm -
  target`): `< hero.pass_m` (0.02) pass; `< hero.ik_max_m` (0.10) own IK correction with the goal shifted by
  `-shift_gain x error` (1.6); `<= hero.abort_m` (0.15) regenerate DreamControl with the shifted target; above it
  re-perceive and re-approach.
- **Standoff**: half the object's depth along the approach + `palm_clearance_m` + the grasp type's extra, Claude's
  adjustment clipped to `+-claude_adjust_max_m`, clamped to `[min_m, max_m]`.
- **Explore** (object not found): 0 retry the current frame (threshold x `retry_score_scale`, `retry_methods`);
  1 Claude ranks likely locations; 2 one small bounded move toward the best (`ExploreMove.check`), re-locate, update;
  3 walk to a farther viewpoint; 4 ask the user. Caps: `max_moves`, `max_displacement_m`, per-move sizes.
- **Retries**: `max_tries_per_gate`, identical request refused, `identical_failures_escalate` identical failure codes
  -> escalate, `max_replans`, `wall_clock_s`.

## Usage

```python
from agentic_humanoids.taskloop.interfaces import TaskGraph, static_check, claude_tools
from agentic_humanoids.taskloop.config import load_taskloop_config
cfg = load_taskloop_config()
tools = claude_tools()                       # give these to the LLM backend (agent/llm/backends.py)
g = TaskGraph.model_validate(plan_args)      # the plan_graph tool's arguments
issues = static_check(g, known_objects=set(), cfg=cfg)   # [] -> accepted; else return the issues to Claude
```

## What the loop tells the UI (Plan panel)

The live UI's Plan panel (`ui/plan_view.py`) draws each step of the graph, every attempt of it and the stages of each
attempt. It reads:
- `tool_call_start` / `tool_call_result`. Put `node_id` (and, when known, `attempt`) in the tool arguments the loop
  emits; without it the call is matched to the first unfinished node with that tool and object.
- `approval_request` / `approval_result`. Put `node_id` / `attempt` in `details`; otherwise the request is attached to
  the call it belongs to (`call_id`).
- `<run>/gate_verdicts.jsonl` (`GateLog`).
- for full detail, the loop calls `trace.emit_plan` after each accepted (or refused) graph and `trace.emit_stage`
  around each stage. Stage names: `locate`, `explore`, `feasibility`, `generate`, `ik`, `export`, `approval`,
  `stream`, `hand`, `monitor`, `verify`, `ask`. The numbers the panel words are listed in `trace.py`.

`tests/fixtures/ui/taskloop_plan` shows the exact event shapes.

## Extending this module

- A new tool: add it to `catalogue.TOOLS` (and, if it can be a node, to the graph rules in `graph._gives` /
  `static_check`); never let Claude run free code.
- A new gate: add a `GateDef` to `vocab.GATES` with its deciding sensor (R11); log its verdicts with `GateLog`.
- A track implements a Protocol of `interfaces.py` (replace the matching class of `stubs.py`) and tests it against
  the fakes' behaviour; Protocols are `runtime_checkable`.

## Tests

`tests/unit/test_taskloop_interfaces.py`; doctests: `--doctest-modules src/agentic_humanoids/taskloop` (any env with
pydantic + pyyaml).
