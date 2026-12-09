# `agentic_humanoids.motiongen.pipelines`

Generation engines of the DreamControl generator (one per skill family): `button.py` (press) and
`motiongen.pick.pipeline` (picks). Since M2 no table here routes skills: a skill's catalogue `pipeline` id is resolved by
`configs/motiongen/profiles.yaml` (`agentic_humanoids.motiongen.profiles`). The engines stay as the `legacy`
implementation of `generators.dreamcontrol.DreamControlGenerator` (and the GPU parity oracle) until the M2 GPU parity
gate passes.

Example:

    >>> from agentic_humanoids.motiongen.profiles import load_profiles
    >>> sorted(load_profiles().pipelines)
    ['button_approach', 'button_stand', 'pick_ground', 'pick_side', 'pick_top']
    >>> from agentic_humanoids.motiongen.pipelines.button import press_skill_for
    >>> press_skill_for("stand")
    'press_button_stand'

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
