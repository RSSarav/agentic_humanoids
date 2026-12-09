# JSON Schema goldens (contract artifacts, issue 007)

One file per API model, generated from the pydantic models in `src/agentic_humanoids/schemas/` by
`scripts/tools/export_json_schemas.py` (`model_json_schema()`, `indent=2, sort_keys=True`). The list of models is `MODELS` in that script:
`MotionRequest, MotionResult, SkillRequest, ExecutionResult, TaskRequest, TaskResult, SceneGraph, SelectSkillCall,
AskClarificationCall, ReportInfeasibleCall, WorldState, SkillSpec, ConstraintPreset` (`WorldState`: the M4 world-state
model of `schemas/world_state.py`; the last two: the skill catalogue entry of `configs/skills.yaml` version 2 and a
constraint preset of `configs/motiongen/constraint_presets.yaml`, M1), plus `ui_events.json` (the `UIEvent` union of
`schemas/ui_events.py`, `EXTRA` in the script; also checked by `tests/unit/test_ui_events.py::test_golden_matches_schema`).
Do not edit these files by hand.

`tests/unit/test_schemas.py::test_json_schema_golden` runs the exporter with `--check` and fails if a file is missing or differs.

## Regenerate (from the repo root, after an intended schema change)
```bash
.envs/sonic/bin/python scripts/tools/export_json_schemas.py            # rewrites schemas/json/*.json
for e in trajgen sonic; do .envs/$e/bin/python scripts/tools/export_json_schemas.py --check; done   # both must print OK
```
Both envs produce identical bytes (checked with pydantic 2.14.4 in trajgen and 2.11.10 in sonic). If they ever differ, the
golden test fails in one env: pin the generator env and report it in `internal/Docs/memory/foundation.md`.
Review the diff of the regenerated files: it is the API-contract change other modules see.
