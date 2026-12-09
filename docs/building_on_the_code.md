# Building on the existing code (guide for coding agents and new contributors)

Read [`CLAUDE.md`](../CLAUDE.md) first: it holds the repository rules (relative paths, headless-only GPU jobs, the two
environments, and the contracts). This page explains how to **extend** the codebase without breaking it. Each module
README (`src/agentic_humanoids/<module>/README.md`) ends with an "Extending this module" section that covers that
module in detail.

## 1. Orient yourself in five minutes

| Question | Where to look |
|---|---|
| What does the whole system do? | [index.md](index.md), [architecture.md](architecture.md) |
| What are the public entry points? | [apis.md](apis.md) (API-1 `generate_motion`, API-2 `execute_skill`, API-3 `execute_instruction`) |
| What does module X export? | `src/agentic_humanoids/<x>/README.md` (implementation detail) and `docs/modules/<x>.md` (interface) |
| Which numbers are tunable? | `configs/` (see [`configs/README.md`](../configs/README.md); each file names its owning module) |
| What has been measured? | [results.md](results.md), [proposal_audit.md](proposal_audit.md) |
| Real hardware? | [real_robot.md](real_robot.md), [inspire_hands.md](inspire_hands.md), [modules/real.md](modules/real.md), [modules/deploy.md](modules/deploy.md) |
| What work is in flight? | [`docs/New task/README.md`](New%20task/README.md) (skill expansion) and its `PROGRESS.md` / `PRESS_TABLE.md` |

## 2. Where new code goes

- **One package per concern** under `src/agentic_humanoids/<module>/`. Put the code in the module that owns the
  concept (the table in [index.md](index.md#module-map-srcagentic_humanoids) shows the owners). Do not edit another
  module to make yours work: record the request in that module's README instead.
- **Entry-point scripts** go in `scripts/<module>/`. They are thin: they parse flags, load a config and call library
  code. Hardware bring-up scripts live in `scripts/real/robot/` (for example `inspire_hand.py` and `inspire_hand_sim.py`).
- **Tunable numbers** go in `configs/` and are validated by a pydantic model in the owning module. Use
  `agentic_humanoids.common.config.load_config` for loading (it handles includes, `key=value` overrides and env
  interpolation). Never inline a constant.
- **Errors** are returned, not raised across module boundaries: return an `ErrorInfo` with one of the 14 `ErrorCode`s in
  `src/agentic_humanoids/common/errors.py`. Adding a code is an interface change: update the enum docstring, ADR-10 and
  [modules/common.md](modules/common.md).
- **Cross-environment data** (`trajgen` ↔ `sonic`) crosses only as `CanonicalMotion` `.npz` + JSON
  (`src/agentic_humanoids/schemas`). Never pickle torch or jax objects.
- `submodules/` (DreamControl, GR00T-WholeBodyControl) is read-only. Wrap upstream behaviour; don't patch it.

## 3. Common extension recipes

The module READMEs have the details. This is the short version.

| You want to… | Touch | Test with |
|---|---|---|
| Add a skill | `configs/skills.yaml` (registry, the single source of truth) and `configs/skill_semantics.yaml` (agent-facing, owned by `agent`), a hint template / pipeline in `motiongen`, a success detector in `sim`, and the execution path in `orchestrator` if the skill is not a plain reach | `tests/unit` registry and agent tests, then a `sim` test on one GPU |
| Add a perception backend | `src/agentic_humanoids/perception/` and register it under `perception.backend` in `configs/perception.yaml`. Downstream code must stay backend-agnostic | `tests/unit/test_perception*` |
| Add an agent provider or tool | `src/agentic_humanoids/agent/`. Tools derive from the skill registry, and the agent outputs ids only (never numbers) | agent unit tests with replayed outputs. `llm`-marked tests never run in CI |
| Add a metric, gate or sweep | `src/agentic_humanoids/eval/`, `configs/eval_gates.yaml`, `configs/experiments/` | `tests/unit/test_eval*`, `tests/contract/test_eval_regression.py` |
| Add a scene or detector | `src/agentic_humanoids/sim/`, `configs/scenes/`, `configs/sim/` | pure parts in `tests/unit`, runtime in `tests/sim` |
| Add a hardware tool | `scripts/real/robot/` plus library code in `src/agentic_humanoids/real` or `deploy`; document it in [real_robot.md](real_robot.md) | a CPU unit test with a fake transport, as in `tests/unit/test_inspire_hand.py` |
| Change a schema | `src/agentic_humanoids/schemas/`, then regenerate the goldens with `scripts/tools/export_json_schemas.py` | `tests/contract/` |

## 4. Contracts that tests (and reviewers) enforce

- `CanonicalMotion`: 29 joints in MuJoCo/SDK order, radians, world z-up with soles at z = 0, quaternions **wxyz**
  (xyzw only at the SONIC motion-library boundary).
- The +0.035 m ground fix is applied exactly once, at adapter import.
- The adapter rejects non-zero waist roll/pitch unless the `arm_reik` policy is configured.
- Picking is an attachment grasp in simulation (fixed SONIC fingers), and every pick result discloses it. The physical
  Inspire hands are a separate, real-robot path ([inspire_hands.md](inspire_hands.md)).
- SONIC does not track root position: plan reaches in the **measured** pelvis frame (API-2 re-grounding).

## 5. Definition of done (checklist)

1. Code in the owning module, with type hints and small files. Numbers go in `configs/`.
2. Every public function or class has a docstring with a runnable sample input and output. The gate is
   `scripts/dev/check_readmes.py`.
3. Update the module README and, if the interface changed, `docs/modules/<module>.md`. Check doc paths with
   `scripts/dev/check_arch_paths.py`.
4. Tests pass. Use `scripts/ah test` (lint plus CPU tests in both envs; it calls `scripts/ci/run_checks.sh`), and
   `scripts/ah sim-test <gpu>` for runtime changes. GPU work goes only through
   `scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log <cmd>` on an idle GPU.
5. Report measured numbers only, and state failures plainly. When you add a result, add it to
   [results.md](results.md) with the command that reproduces it.

## 6. Keeping the docs in sync

The docs drifted from the code once already. To keep them in sync, update docs **in the same commit** as the code. Before
committing, run:

```bash
python3 scripts/dev/check_readmes.py      # README coverage + docstrings
python3 scripts/dev/check_arch_paths.py   # every documented path exists
```
