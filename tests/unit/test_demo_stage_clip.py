"""Stage-timeline logic of the single demo clip (``scripts/demo_e2e/build_stage_clip.py``). CPU only, no rendering.

Run: .envs/sonic/bin/python -m pytest tests/unit/test_demo_stage_clip.py -q
"""

from __future__ import annotations

import doctest
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "runs/demo/e2e/20261123T193008Z"


@pytest.fixture(scope="module")
def bsc():
    spec = importlib.util.spec_from_file_location("build_stage_clip", REPO / "scripts/demo_e2e/build_stage_clip.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_stage_clip"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


INFO = {"instruction": "Press the elevator button", "button_w": [1.6, -0.1, 1.0], "decision": "press_button(button_1)",
        "k": 8, "n_walks": 2, "closed_loop": True, "status": "SUCCEEDED"}  # fmt: skip
RUNS = [("start", 0.0, 1.74), ("approach0", 1.74, 9.3), ("settle0", 9.3, 10.62), ("approach1", 10.62, 15.94),
        ("settle1", 15.94, 17.26), ("generation_hold", 17.26, 19.58), ("reach", 19.58, 33.8)]  # fmt: skip


def test_doctests(bsc):
    assert doctest.testmod(bsc).failed == 0


def test_stages_in_run_order_and_all_present(bsc):
    shots = bsc.plan_shots(RUNS, INFO)
    stages = [s.stage for s in shots]
    assert stages == sorted(stages) and set(stages) == set(range(len(bsc.STAGES)))
    assert [s.hold_s for s in shots[:3]] == [2.4, 2.4, 2.4] and all(s.t0 == 1.74 for s in shots[:3])  # spawn stance
    assert shots[-1].stage == bsc.RESULT and shots[-1].t0 == 33.8 and shots[-1].hold_s == 2.0


def test_execution_plays_in_real_time(bsc):
    frames = bsc.expand(bsc.plan_shots(RUNS, INFO), fps=25)
    holds = 3 * 2.4 + 2.4 + 2.0  # stages 1-3, re-ground, result
    assert len(frames) == pytest.approx((holds + (33.8 - 1.74)) * 25, abs=3)
    play = [t for t, s, _ in frames if s in (bsc.WALK, bsc.GEN, bsc.REACH)]
    assert play == sorted(play) and play[0] == 1.74 and play[-1] == pytest.approx(33.8 - 0.04, abs=0.05)


def test_labels_switch_at_segment_boundaries(bsc):
    frames = bsc.resolve(bsc.expand(bsc.plan_shots(RUNS, INFO), fps=25), lambda t: 0.0 if t < 22.0 else 10.0)
    tl = bsc.timeline(frames, fps=25)
    assert [row[1][0] for row in tl] == ["1", "2", "3", "4", "4", "4", "4", "5", "6", "7", "7", "8"]
    t_walk = next(r[0] for r in tl if r[1].startswith("4"))
    t_gen = next(r[0] for r in tl if r[1].startswith("5"))
    assert t_walk == 7.2 and t_gen == pytest.approx(7.2 + (17.26 - 1.74), abs=0.05)
    assert [r[2] for r in tl if r[1].startswith("7")] == ["reaching for the button", "pressed: cap travel 10 mm"]


@pytest.mark.skipif(not (RUN / "summary.json").exists(), reason="recorded demo run not in this working copy")
def test_recorded_run_segments(bsc):
    data = bsc.load_run(RUN)
    names = [r[0] for r in data["runs"]]
    assert names == ["start", "start", "approach0", "settle0", "approach1", "settle1", "approach2", "settle2",
                     "generation_hold", "reach"]  # fmt: skip
    assert data["info"]["n_walks"] == 3 and data["info"]["status"] == "SUCCEEDED"
