"""Demo clip v2 (``scripts/demo_e2e/build_stage_clip_v2.py``): timeline, events, panel / inset layout. CPU only.

Run: .envs/sonic/bin/python -m pytest tests/unit/test_demo_clip_v2.py -q
"""

from __future__ import annotations

import doctest
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "runs/demo/e2e/20261123T193008Z"


@pytest.fixture(scope="module")
def v2():
    sys.path.insert(0, str(REPO / "scripts/demo_e2e"))
    spec = importlib.util.spec_from_file_location("build_stage_clip_v2", REPO / "scripts/demo_e2e/build_stage_clip_v2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_stage_clip_v2"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


INFO = {"instruction": "Press the elevator button", "perception_line": "button at (1.60, -0.10, 1.00) m",
        "decision_line": "press_button(button_1), replayed", "n_walks": 2, "generation_line": "8 candidates",
        "reground_line": "re-planned", "status": "SUCCEEDED"}  # fmt: skip
RUNS = [("start", 0.0, 1.74), ("approach0", 1.74, 9.3), ("settle0", 9.3, 10.62), ("approach1", 10.62, 15.94),
        ("settle1", 15.94, 17.26), ("generation_hold", 17.26, 19.58), ("reach", 19.58, 33.8)]  # fmt: skip
STEPS = [{"caption": c} for c in ("raw", "mask", "depth", "points", "target")]


def test_doctests(v2):
    assert doctest.testmod(v2).failed == 0


def test_eight_stages_in_order_with_five_perception_steps(v2):
    cfg = v2.load_clip_config()
    shots = v2.plan_shots(RUNS, INFO, STEPS, cfg.holds_s)
    stages = [s.stage for s in shots]
    assert sorted(set(stages)) == list(range(8)) and stages == sorted(stages)
    perc = [s for s in shots if s.stage == v2.PERC]
    assert [s.sub for s in perc] == [0, 1, 2, 3, 4] and all(s.hold_s == 1.5 for s in perc)
    assert v2.STAGES == ["Instruction", "Perception", "Agent decision", "Approach walks", "DreamControl generation",
                         "Re-ground + arm IK", "Reach + press", "Result"]  # fmt: skip


def test_real_time_segments_keep_their_duration(v2):
    cfg = v2.load_clip_config()
    frames = v2.expand(v2.plan_shots(RUNS, INFO, STEPS, cfg.holds_s), cfg.fps)
    reach = [f for f in frames if f[1] == v2.REACH]
    assert abs(len(reach) / cfg.fps - (33.8 - 19.58)) < 0.1
    holds = 2.0 + 5 * 1.5 + 2.4 + 2.4 + 3.0
    assert abs(len(frames) / cfg.fps - (holds + 33.8 - 1.74)) < 0.3


def test_layout_boxes_fit(v2):
    cfg = v2.load_clip_config()
    for corner in ("top_right", "top_left"):
        x0, y0, x1, y1 = v2.inset_box(cfg.size, cfg.inset.size, cfg.panel_width, cfg.inset.margin, corner)
        assert 0 <= x0 < x1 <= cfg.size[0] - cfg.panel_width and 0 <= y0 < y1 <= cfg.size[1]
        assert (x1 - x0, y1 - y0) == tuple(cfg.inset.size)
    p = v2.draw_panel(v2.REACH, [("cap travel 9.5 mm, force 2.4 N", "live")] * 8, "SONIC", "Simulation; agent replayed; "
                      "demo camera lens f = 420", (cfg.panel_width, cfg.size[1]))
    assert p.shape == (cfg.size[1], cfg.panel_width, 3)


def test_footer_discloses_demo_lens(v2):
    assert v2.footer_text("Simulation; agent replayed", "demo camera lens f = 420") == \
        "Simulation; agent replayed; demo camera lens f = 420"


def test_events_labelled_by_phase_and_no_look_ahead(v2):
    t = np.arange(100) * 0.02
    ev = v2.label_events([{"start": 10, "end": 20, "max_mm": 10.0, "max_n": 3.0, "phase": "before_stroke"},
                          {"start": 40, "end": 50, "max_mm": 9.0, "max_n": 3.5, "phase": "stroke", "phase_exact": "stroke"},
                          {"start": 60, "end": 61, "max_mm": 1.0, "max_n": 0.2, "phase": "retract"}], t, 5.0)  # fmt: skip
    assert [e["label"] for e in ev] == ["pre-stroke push (unplanned)", "planned stroke", "retract contact"]
    assert [e["counts"] for e in ev] == [True, True, False]
    tr = np.zeros(100)
    tr[40:51] = np.linspace(0, 9.0, 11)
    run = v2.running_events(45, ev, tr, np.zeros(100))
    assert [e["name"] for e in run] == ["E1", "E2"] and run[1]["max_mm"] == pytest.approx(4.5)
    lines = v2.result_lines("SUCCEEDED", ev, 10.0, 3.5, 15)
    assert lines[2] == "pushes >= 5 mm: 1 planned, 1 pre-stroke (unplanned), 0 retract"
    assert lines[3] == "success first triggered by E1, pre-stroke push (unplanned)"


@pytest.mark.skipif(not (RUN / "summary.json").exists(), reason="example run not present")
def test_timeline_only_on_example_run(v2, capsys):
    assert v2.main(["--run", str(RUN), "--timeline-only", "--camera-overlay", "configs/demo/camera_f420.yaml"]) == 0
    rec = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert 45.0 < rec["duration_s"] < 75.0
    assert [e["label"] for e in rec["events"]] == ["pre-stroke push (unplanned)", "pre-stroke push (unplanned)",
                                                   "planned stroke", "retract contact"]  # fmt: skip
    assert rec["events"][2]["link"] == "middle_1" and rec["footer"].endswith("demo camera lens f = 420")
    assert [row[1] for row in rec["timeline"]][:2] == ["1 Instruction", "2 Perception"]
