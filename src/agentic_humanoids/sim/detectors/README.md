# `agentic_humanoids.sim.detectors`

Task success detectors from simulator state (ADR-12): pick (086), basket (087), kick (067.1), seated (067.2), squat (161), punch (160), container place and colour sort (M5).

Every detector has ``reset()``, ``update(...)`` (one call per 50 Hz control step) and ``result() -> dict`` with
its thresholds echoed, mirroring the button detector (085, ``agentic_humanoids.sim.detector``).
Thresholds: ``configs/sim/detectors.yaml`` (:class:`DetectorsConfig`). Pure numpy; any env.

Example:

    >>> from agentic_humanoids.sim.detectors import DetectorsConfig, PickDetector, BasketDetector
    >>> cfg = DetectorsConfig.from_yaml()
    >>> PickDetector(cfg.pick, dt_s=cfg.dt_s).result()["success"]
    False

Part of the [`sim` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `basket.py` | Basket placement detector (issue 087). |
| `container.py` | Container place detector (place-fix): object at rest inside the inner volume, shape- and orientation-aware. |
| `sort.py` | Sort detector (plan M5): per object `correct` (at rest inside a container of its colour, the `ContainerRestDetector` inside rule) / `swapped` / `on_rim` / `dropped` / `held` / `moving` / `not_placed`; `n_correct`, `success` = all correct. |
| `config.py` | Configuration of the task detectors (``configs/sim/detectors.yaml``). |
| `kick_sit.py` | Kick (067.1) and seated (067.2) detectors from simulator state. |
| `punch.py` | Punch detector (issue 160): hand inside the pad face rectangle, within 0.03 m of the face, moving into it at >= 1.0 m/s, or the pad pushed >= 0.02 m (proposed thresholds, `configs/sim/detectors.yaml` `punch`). |
| `squat.py` | Squat detector (issue 161) from simulator pelvis height: drop >= 0.15 m below standing (or below a target height), then back within 0.05 m of standing for 0.5 s (proposed thresholds, `configs/sim/detectors.yaml` `squat`). |
| `pick.py` | Picking success detector (issue 086), same ``update`` / ``result`` shape as the button detector (085). |

## Environment

Any env (pure Python / numpy) for the package itself; some files may need more (see below).

## Tests

- `tests/unit/test_detector_kick_sit.py`
- `tests/unit/test_sim_squat_detector.py`
- `tests/unit/test_sim_punch_detector.py`
- `tests/unit/test_detector_pick_basket.py`
- `tests/unit/test_container_detector.py`
- `tests/unit/test_sort_detector.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_detector_kick_sit.py tests/unit/test_detector_pick_basket.py tests/unit/test_container_detector.py tests/unit/test_sort_detector.py tests/unit/test_sim_squat_detector.py tests/unit/test_sim_punch_detector.py
```
