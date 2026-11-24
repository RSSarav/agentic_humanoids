"""CPU unit tests for the E6 / R153 study aggregation (tracking.studies): per-arm tables, paired comparisons, the
cross-reference hand error and the summary files, on synthetic run records."""
import json

import numpy as np

from agentic_humanoids.tracking import studies as St

CFG = {"dr": ["on"], "noise_levels": ["none", "waist_0.10"], "bootstrap_resamples": 300, "bootstrap_seed": 1}


def _recs():
    r = St.demo_records()
    r.append({**r[0], "arm": "T2", "mpjpe_l_mm": 40.0, "fell": True, "terminated": True})
    r.append({**r[2], "arm": "T2", "mpjpe_l_mm": 41.0})
    r.append({**r[0], "arm": "R27", "noise": "waist_0.10", "mpjpe_l_mm": 30.0})
    r.append({**r[1], "arm": "R29", "sample_id": "s009", "status": "error", "mpjpe_l_mm": None})
    return r


def test_arm_table_counts_and_errors():
    t = St.arm_table(_recs(), "on", "R29", "none", cfg=CFG)
    assert t["n"] == 4 and t["errors"] == 1 and t["falls"] == 0
    t2 = St.arm_table(_recs(), "on", "T2", "none", cfg=CFG)
    assert t2["n"] == 2 and t2["falls"] == 1 and t2["falls_ref_aware"] == 1 and t2["mpjpe_l_mm"]["median"] == 40.5
    kick = [{**St.demo_records()[0], "fell": True, "terminated": False, "status": "running"}]   # 090 rule only (ref tilts too)
    tk = St.arm_table(kick, "on", "R27", "none", cfg=CFG)
    assert tk["falls"] == 1 and tk["falls_ref_aware"] == 0


def test_paired_uses_common_samples_only():
    c = St.paired(_recs(), "on", ("R27", "none"), ("T2", "none"), "mpjpe_l_mm", cfg=CFG)
    assert c["n_pairs"] == 2 and c["median_diff"] == np.median([40.0 - 20.0, 41.0 - 21.0])
    n = St.paired(_recs(), "on", ("R27", "none"), ("R27", "waist_0.10"), "mpjpe_l_mm", cfg=CFG)
    assert n["n_pairs"] == 1 and n["median_diff"] == 10.0


def test_cross_hand_error():
    v = St.cross_hand_error(_recs(), "on", "R29")
    assert len(v) == 4 and np.allclose(v, 30.0)


def test_summarize_writes_files(tmp_path):
    for r in _recs():
        p = tmp_path / "runs" / r["dr"] / r["arm"] / f"{r['sample_id']}_{r['noise']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r))
    res = St.summarize(tmp_path, CFG)
    assert (tmp_path / "summary.json").exists() and "| on | all | R29 | none |" in (tmp_path / "summary.md").read_text()
    assert res["headline"]["on"]["E6"]["T2"]["n"] == 2 and res["headline"]["on"]["R153"]["R29"]["n"] == 4
    f = res["e6_feasibility_rule_148"]["on:T2"]
    assert f["complete_frac"] == 0.5 and not f["works"]
