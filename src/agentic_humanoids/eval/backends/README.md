# `agentic_humanoids.eval.backends`

Arm backends for the sweep runner (issue 094): ``stub`` (synthetic, CI / dry runs), ``execute_skill`` (API-2, skill arms),
``track_motion`` (SONIC tracker, E6 / R153). See :mod:`agentic_humanoids.eval.backends.base` for the contract.

Part of the [`eval` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `base.py` | Arm-backend contract (issue 094 step 2): ``ArmBackend.run(RunSpec, ArmConfig, run_dir) -> RunOutcome``. |
| `execute_skill_backend.py` | ``ExecuteSkillBackend``: runs skill arms through API-2, ``execute_skill(SkillRequest, runtime) -> ExecutionResult`` (060.2). |
| `orchestrator_adapter.py` | Adapter between the sweep's arm configs and the orchestrator's API-2 as built (``orchestrator.execute_skill``). |
| `stub.py` | ``StubBackend`` (issue 094): deterministic SYNTHETIC outcomes for CI and the end-to-end dry run. Nothing is simulated. |
| `track_motion.py` | ``TrackMotionBackend``: tracking-level arms (E6 / issue 148, R153 / issue 153) through ``tracking.SonicTracker`` (054). |

## Environment

`sonic` env (Isaac Sim / GPU-side code); see the files below.

## Tests

- `tests/unit/test_eval_backends.py`
- `tests/unit/test_eval_candidate_staleness.py`
- `tests/unit/test_eval_m4_amendment2.py`
- `tests/unit/test_eval_m4_amendment3.py`
- `tests/unit/test_eval_m4_stream1.py`
- `tests/unit/test_eval_post_hoc_e1w.py`
- `tests/unit/test_eval_sweep.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_eval_backends.py tests/unit/test_eval_candidate_staleness.py tests/unit/test_eval_m4_amendment2.py tests/unit/test_eval_m4_amendment3.py tests/unit/test_eval_m4_stream1.py tests/unit/test_eval_post_hoc_e1w.py
```
