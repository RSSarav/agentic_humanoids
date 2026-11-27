# `agentic_humanoids.motiongen.pipelines`

Generation pipelines (one per skill family). Pure-python id table; heavy modules import lazily.

Example:

    >>> sorted(PIPELINE_IDS)
    ['button_approach', 'button_stand', 'pick_ground', 'pick_side', 'pick_top']

Part of the [`motiongen` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `button.py` | Button-press pipeline as a library (issue 032.3): hint -> K samples -> retarget -> filters -> refine -> candidates. |

## Environment

Any env (pure Python / numpy) for the package itself; some files may need more (see below).

## Tests

- `tests/unit/test_motiongen_pipeline_api.py`
- `tests/unit/test_motiongen_pipeline_cpu.py`
- `tests/unit/test_run_button_pipeline_cli.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_motiongen_pipeline_api.py tests/unit/test_motiongen_pipeline_cpu.py tests/unit/test_run_button_pipeline_cli.py
```
