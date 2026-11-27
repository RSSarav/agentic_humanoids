# `agentic_humanoids.perception.capture`

Frame capture: Isaac RTX torso camera during a SONIC stand (primary) and helpers shared with the MuJoCo twin.

Part of the [`perception` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `grid.py` | Button placements for a capture run, expressed in the robot_base frame at capture time. Pure python. |
| `isaac_scene.py` | Isaac-side patches for the RTX perception capture (sonic env, Isaac Lab 2.3.2; no submodule edits). |
| `labels.py` | Map renderer segmentation ids (RTX prim paths / MuJoCo geom names) to our object indices. Pure numpy. |
| `live.py` | Live torso-camera grabs from a running SONIC tracker (sonic env, GPU): one ``PerceptionFrame`` per call. |
| `rtx_capture.py` | Isaac RTX torso-camera capture during a SONIC stand (issue 018.1, RTX variant; sonic env + GPU). |
| `tabletop_capture.py` | Isaac RTX torso-camera capture of seeded tabletop layouts during a SONIC stand (issue 071; sonic env + GPU, bwrap). |

## Environment

`sonic` env (Isaac Sim / GPU-side code); see the files below.

## Tests

- `tests/unit/test_perception_contract.py`
- `tests/unit/test_perception_core.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_perception_contract.py tests/unit/test_perception_core.py
```
