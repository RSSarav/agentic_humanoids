# `agentic_humanoids.sim.scenes`

Task scenes (issues 065, 066, 067.1, 067.2, 160): pure-python specs built from ``configs/sim/scenes/*.yaml``.

``build_scene(name, seed, **kw)`` dispatches to the scene builders; every builder returns a
:class:`~agentic_humanoids.sim.scenes.base.SceneSpec`.

Example:

    >>> from agentic_humanoids.sim.scenes import build_scene, SCENES
    >>> SCENES
    ('tabletop', 'ball_basket', 'kick', 'sit', 'punch')
    >>> build_scene("ball_basket", seed=2).name
    'ball_basket'

Part of the [`sim` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `ball_basket.py` | Ball-and-basket scene (issue 066), "ball on a table first" (user decision). |
| `base.py` | Scene specification shared by every task scene (issues 065, 066, 067.1, 067.2). |
| `kick.py` | Kick scene (issue 067.1): one dynamic ball placed from the reference foot at the kick frame. |
| `punch.py` | Punch scene (issue 160): one pad placed from the reference right-wrist path (face 0.02 m short of the wrist's furthest point); `extras["pad"]` feeds `PunchDetector`. |
| `sit.py` | Sit scene (issue 067.2): a static box chair placed under the reference pelvis of the Sit trajectory. |
| `tabletop.py` | Tabletop manipulation scene (issue 065): a kinematic table + 1-4 dynamic graspable primitives. |

## Environment

Any env (pure Python / numpy) for the package itself; some files may need more (see below).

## Tests

- `tests/unit/test_detector_kick_sit.py`
- `tests/unit/test_sim_punch_scene.py`
- `tests/unit/test_perception_tabletop.py`
- `tests/unit/test_scene_specs.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_detector_kick_sit.py tests/unit/test_perception_tabletop.py tests/unit/test_scene_specs.py tests/unit/test_sim_punch_scene.py
```
