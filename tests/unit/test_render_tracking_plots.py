"""Ticket 057: tracking-error series and plot (render.tracking_plots)."""
import importlib.util

import numpy as np
import pytest

if importlib.util.find_spec("mujoco") is None:  # the render package needs mujoco (sonic env)
    pytest.skip("render needs mujoco (sonic env)", allow_module_level=True)

from agentic_humanoids.eval.telemetry import synthetic_telemetry  # noqa: E402
from agentic_humanoids.render.tracking_plots import plot_tracking, tracking_series  # noqa: E402


def test_series_separate_drift_from_pelvis_relative_error():
    tel = synthetic_telemetry(T=10)
    shift = np.array([0.30, -0.40, 0.0])  # robot pelvis + hand displaced 0.5 m in xy, posture unchanged
    tel.root_pos = np.asarray(tel.ref_root_pos, dtype=float) + shift
    tel.body_pos = np.asarray(tel.ref_body_pos, dtype=float) + shift
    tel.q = np.asarray(tel.q_ref, dtype=float) + np.radians(2.0)
    s = tracking_series(tel)
    assert np.allclose(s["drift_mm"], 500.0)
    assert np.allclose(s["hand_err_world_mm"], 500.0)
    assert np.allclose(s["hand_err_pelvis_mm"], 0.0, atol=1e-6)
    assert np.allclose(s["joint_err_deg"], 2.0)


def test_plot_writes_png(tmp_path):
    p = plot_tracking(synthetic_telemetry(T=8), tmp_path / "x.png", title="t")
    assert p.exists() and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
