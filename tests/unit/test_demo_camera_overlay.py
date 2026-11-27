"""Demo camera overlay + visibility check (``scripts/demo_e2e/demo_camera.py``) and the CPU dry run of
``scripts/demo_e2e/run_e2e.py`` (overlay, opt-in backend, perception step images). CPU only.

Run: .envs/sonic/bin/python -m pytest tests/unit/test_demo_camera_overlay.py -q
"""

from __future__ import annotations

import doctest
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "runs/demo/e2e/20261123T193008Z"
OVERLAY = "configs/demo/camera_f420.yaml"


def _load(name: str):
    sys.path.insert(0, str(REPO / "scripts/demo_e2e"))
    spec = importlib.util.spec_from_file_location(name, REPO / f"scripts/demo_e2e/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def dc():
    return _load("demo_camera")


@pytest.fixture(scope="module")
def e2e():
    return _load("run_e2e")


def test_doctests(dc, e2e):
    assert doctest.testmod(dc).failed == 0
    assert doctest.testmod(e2e).failed == 0


def test_overlay_is_demo_only(dc):
    from agentic_humanoids.perception.config import load_perception_config

    ov = dc.load_overlay(OVERLAY)
    c = dc.camera_config(ov["overrides"])
    assert (c.fx, c.fy, c.pitch_deg) == (420.0, 420.0, 10.0) and ov["label"] == "demo camera lens f = 420"
    base = load_perception_config().camera
    assert (base.fx, base.fy, base.pitch_deg) == (615.0, 615.0, 5.0)  # benchmark default unchanged


@pytest.mark.skipif(not (RUN / "summary.json").exists(), reason="example run not present")
def test_f420_keeps_the_cap_in_view_through_every_press(dc):
    ov = dc.load_overlay(OVERLAY)
    st = {s["stage"]: s for s in dc.analyze(RUN, ov["overrides"])["stages"]}
    assert st["capture"]["mean"] == 1.0
    presses = [s for k, s in st.items() if k.startswith("E")]
    assert len(presses) == 4 and all(s["min"] == 1.0 for s in presses)
    base = {s["stage"]: s for s in dc.analyze(RUN, [])["stages"]}
    assert all(s["mean"] < 0.05 for k, s in base.items() if k.startswith("E"))  # f = 615, pitch 5: presses out of view


def test_dry_run_cpu_path(e2e, tmp_path):
    out = tmp_path / "dry"
    rc = e2e.main(["--out", str(out), "--dry-run", "--perception", "hsv_ransac", "--camera-overlay", OVERLAY, "--save-steps"])
    assert rc == 0
    summ = json.loads((out / "summary.json").read_text())
    cam = json.loads((out / "camera.json").read_text())
    assert summ["dry_run"] and summ["scene_graph_ids"] == ["button_1"] and summ["orchestrator"]["api1_mode"] == "live"
    assert cam["camera"]["fx"] == 420.0 and cam["camera"]["pitch_deg"] == 10.0 and cam["perception_backend"] == "hsv_ransac"
    sd = out / "attempt0_dry" / "perception" / "steps_001"
    assert sorted(p.name for p in sd.glob("*.png")) == ["01_rgb.png", "02_detection.png", "03_depth.png", "04_points.png",
                                                       "05_target.png"]  # fmt: skip


def test_unknown_backend_is_refused(e2e, tmp_path):
    with pytest.raises(SystemExit):
        e2e.main(["--out", str(tmp_path / "x"), "--dry-run", "--perception", "nope"])
