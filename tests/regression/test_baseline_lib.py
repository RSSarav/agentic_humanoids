"""Unit tests (CPU, no Isaac) for scripts/regression/baseline_lib.py and the frozen baseline_14 fixture.

Run: .envs/sonic/bin/python -m pytest tests/regression/test_baseline_lib.py -q
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "scripts/regression"))
import baseline_lib as bl  # noqa: E402

FIXTURE = REPO / "tests/fixtures/baseline_14/metrics.json"


def _eps(mp=lambda c, s: 20.0 + s, success=True, seeds=(0, 1, 2), job="baseline14"):
    return [dict(job=job, clip=c, seed=s, success=success, fell=not success, status="running" if success else "fell",
                 mpjpe_l_mm=mp(c, s), mpjpe_g_mm=100.0, hand_pel_r_mm=15.0, hand_pel_l_mm=16.0)
            for c in bl.DC14 for s in seeds]  # fmt: skip


def test_clip_sets():
    assert len(bl.DC14) == 14 and len(set(bl.DC14)) == 14
    assert set(bl.R2_F29_MPJPE_L_MM) == set(bl.DC14)
    assert set(bl.TIMESCALE_CLIPS) <= set(bl.DC14) and len(bl.TIMESCALE_CLIPS) == 4
    assert sorted({bl.group_of(c) for c in bl.DC14}) == ["Button_Press", "Ground_Pick", "Kick", "Pick", "Sit"]
    # experiment.md 3.1 mean (21.6) is the mean of the per-motion column within rounding
    assert abs(np.mean(list(bl.R2_F29_MPJPE_L_MM.values())) - bl.R2_F29_MEAN_MM) < 0.1


def test_band_floor_and_sigma():
    assert bl.band([10.0])["half_width"] == bl.FLOOR_MM  # one value: sigma 0 -> floor
    b = bl.band([10.0, 14.0, 18.0])  # sample std 4 -> 2 sigma 8
    assert b["half_width"] == pytest.approx(8.0) and b["lo"] == pytest.approx(6.0) and b["hi"] == pytest.approx(22.0)
    assert bl.band([float("nan"), None])["n"] == 0


def test_keep_mask_matches_tracking():
    tel_mod = pytest.importorskip("agentic_humanoids.tracking.telemetry")
    rng = np.random.default_rng(0)
    T = 60
    tel = dict(segment_id=np.r_[np.zeros(30, int), np.ones(30, int)], ref_idx=np.r_[np.arange(30), np.arange(30)],
               terminated=rng.random(T) < 0.1,
               segments=[dict(segment_id=0, n_lead_in=0, n_motion=25), dict(segment_id=1, n_lead_in=5, n_motion=20)])  # fmt: skip
    for skip in (True, False):
        assert np.array_equal(bl.keep_mask(tel, skip), tel_mod._keep_mask(tel, None, skip))


def test_hand_pelvis_error_rotation_invariant():
    T = 4
    yaw = np.pi / 2  # robot and reference both yawed 90 deg: pelvis-frame error unchanged
    q = np.tile([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], (T, 1))
    tel = dict(segment_id=np.zeros(T, int), ref_idx=np.arange(T), terminated=np.zeros(T, bool),
               segments=[dict(segment_id=0, n_lead_in=0, n_motion=T)], robot_root_pos=np.zeros((T, 3)),
               ref_root_pos=np.zeros((T, 3)), robot_root_quat=q, ref_root_quat=q,
               right_hand_pos=np.tile([0.0, 0.30, 0.1], (T, 1)), ref_right_hand_pos=np.tile([0.0, 0.33, 0.1], (T, 1)))  # fmt: skip
    assert bl.hand_pelvis_error_mm(tel, "right") == pytest.approx(30.0)
    tel["terminated"][:] = True
    assert np.isnan(bl.hand_pelvis_error_mm(tel, "right"))


def test_build_and_check():
    fx = bl.build_fixture(_eps(), source_run="x", negative=_eps(success=False, seeds=(0,), job="negative"))
    assert fx["overall"]["success"] == "42/42" and fx["negative_control"]["falls"] == 14
    assert set(fx["groups"]) == {"Pick", "Button_Press", "Kick", "Sit", "Ground_Pick"}
    fresh = [e for e in _eps() if e["seed"] == 1]
    assert bl.check_run(fresh, fx)["pass"]
    # one clip drifts out of its band (+3.5 mm > 3 mm floor) -> that clip fails, mean stays in band
    drift = [dict(e, mpjpe_l_mm=e["mpjpe_l_mm"] + (3.5 if e["clip"] == "dc_Kick_0_n" else 0.0)) for e in fresh]
    r = bl.check_run(drift, fx)
    assert not r["pass"] and [c["name"] for c in r["checks"] if not c["ok"]] == ["dc_Kick_0_n"]
    # the negative control (all falls) must fail every clip
    neg = bl.check_run(_eps(success=False, seeds=(0,), job="negative"), fx)
    assert not neg["pass"] and sum(not c["ok"] for c in neg["checks"]) >= 14
    # a missing clip fails both that clip and the mean
    r = bl.check_run(fresh[1:], fx)
    assert {c["name"] for c in r["checks"] if not c["ok"]} == {fresh[0]["clip"], "mean_14"}


def test_timescale_table_and_plan():
    eps = [dict(job="timescale", clip=c, factor=f, seed=0, success=f < 2, fell=f >= 2, status="running",
                mpjpe_l_mm=20.0, hand_pel_r_mm=10.0, hand_pel_l_mm=11.0) for c in bl.TIMESCALE_CLIPS for f in bl.TIMESCALE_FACTORS]  # fmt: skip
    a, b = bl.timescale_table(eps)
    assert "| 2 | 4 | 4 | 0/4 |" in a and len(b.splitlines()) == 2 + 4
    import run_sonic_baseline as rsb  # Isaac is imported lazily inside main(): safe on CPU

    p = rsb.plan(["baseline14", "negative", "timescale"], [0, 1, 2], list(bl.TIMESCALE_FACTORS))
    assert len(p) == 42 + 14 + 12 and len({e["key"] for e in p}) == len(p)
    assert {e["ground_fix_m"] for e in p if e["job"] == "negative"} == {0.0}


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture not frozen yet")
def test_frozen_fixture_contract():
    """129 acceptance on the stored fixture: 14 motions x 3 seeds, 14/14 survive per seed, mean within 3 mm of 21.6 mm,
    group bands present, negative control recorded with every clip falling."""
    fx = json.loads(FIXTURE.read_text())
    assert fx["schema"] == "baseline_14_fixture/1"
    assert list(fx["motions"]) == list(bl.DC14)
    assert fx["conditions"]["seeds"] == [0, 1, 2]
    for c, m in fx["motions"].items():
        assert m["success"] == "3/3", c
        b = m["mpjpe_l_mm"]
        assert b["n"] == 3 and b["half_width"] >= bl.FLOOR_MM and b["lo"] < b["mean"] < b["hi"], c
    o = fx["overall"]
    assert o["success"] == "42/42"
    assert abs(o["mpjpe_l_mm"]["mean"] - bl.R2_F29_MEAN_MM) <= 3.0
    assert set(fx["groups"]) == {"Pick", "Button_Press", "Kick", "Sit", "Ground_Pick"}
    neg = fx["negative_control"]
    assert neg["n"] == 14 and neg["falls"] == 14
    assert FIXTURE.stat().st_size < 64_000  # metrics only
