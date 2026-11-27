# `agentic_humanoids.perception.models`

Learned perception models (lazy, offline, sonic env): open-vocab detectors, SAM 2.1, monocular metric depth.

Part of the [`perception` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `detector.py` | Open-vocabulary 2D detectors (OWLv2, Grounding DINO) via ``transformers`` (sonic env, lazy, offline). |
| `hub.py` | Model-loading environment for the learned backend: local HF cache, offline mode, device, lazy cache. |
| `mono_depth.py` | Monocular metric depth (Depth Anything V2 Metric-Indoor) via ``transformers`` (sonic env, lazy, offline). |
| `segmenter.py` | Box-prompted segmentation with SAM 2.1 via ``transformers`` (sonic env, lazy, offline). |

## Environment

`sonic` env (Isaac Sim / GPU-side code); see the files below.

## Tests

- `tests/unit/test_perception_contract.py`
- `tests/unit/test_perception_interop.py`
- `tests/unit/test_perception_tabletop.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_perception_contract.py tests/unit/test_perception_interop.py tests/unit/test_perception_tabletop.py
```
