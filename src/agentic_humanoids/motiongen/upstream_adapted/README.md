# `agentic_humanoids.motiongen.upstream_adapted`

(The package has no docstring.)

Part of the [`motiongen` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `button_refine.py` | Refinement of retargeted button-press motions (hold + blend from the default pose, press-and-retract). |
| `button_retarget.py` | PyRoki retargeting of OmniControl button-press motions to the 27-DoF G1, as an in-process library. |
| `guided_diffusion.py` | Guided, re-spaceable diffusion built on top of the (unmodified) upstream classes. |

## Environment

`trajgen` env (Python 3.10: diffusion, PyRoki/JAX).

## Tests

- `tests/gpu/test_motiongen_pipeline.py`
- `tests/unit/test_motiongen_latency_study.py`
- `tests/unit/test_motiongen_pipeline_cpu.py`
- `tests/unit/test_motiongen_refine_equivalence.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/gpu/test_motiongen_pipeline.py tests/unit/test_motiongen_latency_study.py tests/unit/test_motiongen_pipeline_cpu.py tests/unit/test_motiongen_refine_equivalence.py
```
