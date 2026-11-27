"""Ticket 090: the reported fall metric (configs/eval_gates.yaml, stability.*) and the runtime fall guard
(configs/tracking.yaml, guards.*) must use the same thresholds, so a run the guard stops as a fall is also counted as a
fall in the results and vice versa. If you change one on purpose, change the other (or make the difference explicit
here and in docs/safety_feasibility.md S-23..S-25 / S-46..S-48)."""
import pytest

SHARED = ("fall_z_m", "fall_tilt_deg", "fall_hold_s")


@pytest.mark.parametrize("name", SHARED)
def test_fall_metric_matches_runtime_guard(name):
    from agentic_humanoids.eval.config import load_eval_config
    from agentic_humanoids.tracking import TrackerConfig

    metric = getattr(load_eval_config().stability, name)
    guard = TrackerConfig.load().guards[name]
    assert metric == pytest.approx(guard), (
        f"{name}: eval stability {metric} != tracking guard {guard}; a fall stopped by the guard would not be "
        f"reported as `fell` (or the reverse). Update both configs, or document the split.")
