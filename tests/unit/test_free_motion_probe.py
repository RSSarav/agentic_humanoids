"""M0e free-text probe: config, sample selection, contact-sheet tiling and the GO rule (CPU, any env)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.motiongen.free_probe import (
    ProbeConfig,
    issue_codes,
    key_frames,
    load_probe_config,
    select_for_tracking,
    summarize,
    tile_sheet,
)

REPO = Path(__file__).resolve().parents[2]


def _rec(p: int, s: int, valid: bool, ne: int = 0, nw: int = 0, path: str | None = "m.npz") -> dict:
    return dict(prompt_idx=p, sample_idx=s, valid=valid, n_errors=ne, n_warnings=nw, motion_path=path,
                error_codes=[] if valid else ["JOINT_LIMIT"])  # fmt: skip


def test_shipped_config_matches_ticket():
    cfg = load_probe_config()
    assert len(cfg.prompts) == 20 and len(set(cfg.prompts)) == 20
    assert cfg.k == 4 and cfg.track.per_prompt >= 1
    assert cfg.decision.go_survival_min == pytest.approx(0.70)
    assert cfg.adapter_kind == "sim"  # no STAND_DRIFT error for motions that move the feet


def test_config_rejects_unknown_keys_and_bad_ground():
    with pytest.raises(Exception):
        ProbeConfig(prompts=["a"], typo_key=1)
    with pytest.raises(Exception):
        ProbeConfig(prompts=["a"], ground="sometimes")
    with pytest.raises(Exception):
        ProbeConfig(prompts=[])


def test_select_valid_first_then_fill_and_every_prompt_covered():
    recs = [_rec(0, 0, False, ne=3), _rec(0, 1, True, nw=2), _rec(0, 2, True, nw=0), _rec(0, 3, False, ne=1),
            _rec(1, 0, False, ne=2), _rec(1, 1, False, ne=1), _rec(1, 2, False, path=None)]  # fmt: skip
    sel = select_for_tracking(recs, 2)
    assert [(r["prompt_idx"], r["sample_idx"]) for r in sel] == [(0, 2), (0, 1), (1, 1), (1, 0)]
    sel3 = select_for_tracking(recs, 3)
    assert (0, 3) in [(r["prompt_idx"], r["sample_idx"]) for r in sel3]  # top-up with the fewest-error invalid
    assert all(r["motion_path"] is not None for r in sel3)


def test_key_frames_and_tile_sheet():
    assert key_frames(1, 3) == [0, 0, 0]
    assert key_frames(10, 2) == [0, 9]
    with pytest.raises(ValueError):
        key_frames(0, 2)
    a = np.full((2, 3, 4, 3), 7, np.uint8)
    s = tile_sheet([a, a, a], label_h=5, pad=1)
    assert s.shape == (3 * (5 + 3 + 1), 2 * (4 + 1), 3)
    assert (s[5:8, 0:4] == 7).all() and (s[0:5] == 255).all()
    with pytest.raises(ValueError):
        tile_sheet([a, np.zeros((2, 3, 5, 3), np.uint8)])


def test_issue_codes():
    v = {"passed": False, "errors": [{"code": "JUMP"}, {"code": "JOINT_VEL"}], "warnings": []}
    assert issue_codes(v) == (["JOINT_VEL", "JUMP"], [])


def test_summarize_rates_and_decision_boundary():
    prompts = ["a", "b"]
    gen = [_rec(p, s, s != 3) for p in range(2) for s in range(4)]
    trk = [dict(prompt_idx=p, sample_idx=s, valid=True, status=st)
           for (p, s), st in zip([(0, 0), (0, 1), (1, 0), (1, 1)], ["ok", "ok", "ok", "fell"])]  # fmt: skip
    s = summarize(gen, trk, prompts, 0.75)
    assert s["adapter_valid"] == {"n": 6, "of": 8, "rate": 0.75}
    assert s["survival"]["rate"] == 0.75 and s["decision"] == "GO"  # boundary is inclusive
    assert summarize(gen, trk, prompts, 0.76)["decision"] == "NO-GO"
    trk[0]["status"] = "fault"  # a fault is not a fall, but not a survival either
    s2 = summarize(gen, trk, prompts, 0.7)
    assert s2["survival"]["n"] == 2 and s2["no_fall"]["n"] == 3
    assert s2["per_prompt"][1]["survived"] == "1/2" and s2["error_code_counts"] == {"JOINT_LIMIT": 2}
    assert summarize(gen, [], prompts, 0.7)["decision"] == "n/a"


def test_script_imports_without_gpu_modules():
    spec = importlib.util.spec_from_file_location("probe_free_motion", REPO / "scripts/motiongen/probe_free_motion.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit):
        mod.main(["--stage", "nope"])
