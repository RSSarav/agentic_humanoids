# `agentic_humanoids.perception.backends`

Perception backends (ADR-14): importing this package registers ``gt``, ``oracle``, ``learned``, ``hybrid``.

Example:

    >>> from agentic_humanoids.perception.backends import available_backends
    >>> available_backends()
    ['gt', 'hybrid', 'learned', 'oracle']

Part of the [`perception` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `base.py` | Pluggable perception backends (ADR-14, issue 154): protocol, result type and registry. |
| `gt.py` | ``gt`` backend: simulator object poses, no sensing (reference for errors and for debugging). |
| `sensing.py` | Sensing backends = (mask source) x (depth source), the R5 2x2 factorial (issues 069/070/154). |

## Environment

See the parent module README.

## Tests

- `tests/gpu/test_perception_twin.py`
- `tests/sim/test_perception_rtx.py`
- `tests/unit/test_perception_backends.py`
- `tests/unit/test_perception_contract.py`
- `tests/unit/test_perception_hsv_ransac.py`
- `tests/unit/test_perception_hsv_ransac_steps.py`
- `tests/unit/test_perception_interop.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/gpu/test_perception_twin.py tests/sim/test_perception_rtx.py tests/unit/test_perception_backends.py tests/unit/test_perception_contract.py tests/unit/test_perception_hsv_ransac.py tests/unit/test_perception_hsv_ransac_steps.py
```
