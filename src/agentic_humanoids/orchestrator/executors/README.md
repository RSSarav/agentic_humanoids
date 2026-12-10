# `agentic_humanoids.orchestrator.executors`

Executor-kind registry of API-2 (plan M4). `configs/orchestrator_executors.yaml` maps a skill id to an executor KIND
(with params); `execute_skill` / `validate_request` look up the override layer (`orchestrator.skill_executors`) first,
then the kind, then the press path for ids not in the map (registry aliases, `UNKNOWN_SKILL` vs `INVALID_REQUEST`
`skill_not_executable` unchanged). Also holds `return_to_ready` (the `ready` kind) and the container lookup of `place`.

Example:

    >>> from agentic_humanoids.orchestrator.executors import kind_for_skill
    >>> kind_for_skill("pick_side_table")[0].name, kind_for_skill("pick_side_table")[1], kind_for_skill("reach")
    ('generated_reach', {'grasp': True}, None)

Part of the [`orchestrator` module](../README.md) (section "Executor kinds, `return_to_ready`, WorldState").

## Files

| File | Purpose |
|---|---|
| `__init__.py` | `ExecutorKind`, `register_executor_kind(kind, override=False)`, `unregister_executor_kind`, `get_executor_kind`, `executor_kinds`, `kind_for_skill(skill_id, cfg=None)`, `mapped_skills`, `ExecutorsConfig` / `load_executors_config` |
| `builtin.py` | built-in kinds: `generated_reach` (press path, or with `params.grasp` the attachment-grasp pick), `engineered_place`, `walk`, `named_clip`, `ready`, `free_motion` |
| `ready.py` | `return_to_ready`: `ready_reference(...)` (min-jerk arm blend, legs / waist held, root fixed) and `execute_return_to_ready(req, runtime, run_dir=None, cfg=None)`; without an executed reference the pick runtime's pre-pick posture (`sim.settle_motion()`, `execution.settle_pose`: pick-bank frame 0) is the reference (before the wave4 posture fix: standing zeros) |
| `free_motion.py` | M3 `free_motion` (kind `free_motion`): `execute_free_motion(req, runtime, run_dir=None, cfg=None, client=None)` (text -> API-1 text-only motion -> SONIC, `fall_guard`), `validate_free_motion(req)`, `FakeApi1Client` (CPU API-1 with the `FakeGenerator`), `FreeMotionConfig` (`configs/orchestrator_free_motion.yaml`) |
| `place.py` | `container_inner_aabb(req, extras, half_m, floor_z)`: the container a `place` request targets (`extras["containers"][object_id]`, else the 083 basket, else a box around the target; `unknown_container` / `no_container` errors) |

## Environment

sonic env (the kinds call the Isaac / fake runtimes); the registry and config load in any env with pydantic + numpy.

## Configuration

`configs/orchestrator_executors.yaml` (`skills: {id: {kind, params}}`, `ready: {move_s, hold_s, pose, keep_held_arm}`);
`configs/orchestrator_free_motion.yaml` (`free_motion`: API-1 transport, tracking timings, Isaac validation matrix).

## Tests

```bash
OMP_NUM_THREADS=4 PYTHONPATH=src .envs/sonic/bin/python -m pytest -q tests/unit/test_orchestrator_executor_kinds.py tests/unit/test_pick_sort_scene.py tests/contract/test_free_motion.py --doctest-modules src/agentic_humanoids/orchestrator/executors
```
