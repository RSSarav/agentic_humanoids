"""Ticket P2: per-cell API-1 table (eval.per_cell): config identity, record joins, timing split, fake-runtime tracking."""

from __future__ import annotations

import pytest

from agentic_humanoids.eval.per_cell import (
    OUTCOMES, cell_summary, gap_record, load_per_cell_config, markdown_report, pick_bench_records, pick_tracked_records,
    press_records, timing_split, track_press_reference,
)  # fmt: skip


def _gen(rid: str, state: str = "SUCCEEDED", source: str = "live", total: str = "130.0", code: str = "") -> dict:
    return {"cell_id": rid.rsplit("_s", 1)[0], "group": "main", "skill_id": "press_button_stand", "seed": rid[-1], "x": "0.3",
            "y": "-0.2", "z": "1.0", "arm": "right", "state": state, "error_code": code, "error_reason": "out_of_reach" if code else "",
            "source": source, "total_s": total, "wall_s": "0.3", "n_valid": "8", "k": "8", "request_id": rid}


def test_face_offset_matches_orchestrator_press_geometry():
    from agentic_humanoids.orchestrator.config import load_orchestrator_config

    o = load_orchestrator_config()
    c = load_per_cell_config()
    assert c.press.button_face_offset_m == pytest.approx(o.reach.palm_to_patch_m - o.press.penetration_m)


def test_press_records_outcomes():
    gen = [_gen("a_s0"), _gen("a_s1", source="cache", total="0.09"), _gen("b_s0", "FAILED", "none", "", "TARGET_UNREACHABLE"),
           _gen("a_s2"), _gen("c_s0", "FAILED", "none", "", "GENERATION_FAILED")]
    trk = [{"request_id": "a_s0", "status": "ok", "fell": False, "contact": True},
           {"request_id": "a_s1", "status": "ok", "fell": True, "contact": False},
           {"request_id": "a_s2", "status": "TIMEOUT"}]
    recs = {r["request_id"]: r for r in press_records(gen, trk)}
    assert [recs[k]["outcome"] for k in ("a_s0", "a_s1", "b_s0", "a_s2", "c_s0")] == ["contact", "fell", "refused", "timeout",
                                                                                     "no_reference"]
    assert recs["b_s0"]["source"] == "refusal" and recs["c_s0"]["request"] == "failed"
    assert all(r["outcome"] in OUTCOMES for r in recs.values())


def test_pick_tracked_records_refusal_and_attach():
    rows = [{"run_id": "t062_F0", "layout": 0, "seed": 0, "skill_id": "pick_ground", "status": "ERROR", "executed": False,
             "error": "TARGET_UNREACHABLE", "error_reason": "out_of_workspace", "api1": {}},
            {"run_id": "t062_P1_s0", "layout": 1, "seed": 0, "skill_id": "pick_ground", "status": "TASK_FAILED", "executed": True,
             "fell": False, "attached": True, "success": False, "max_lift_m": 0.01, "api1": {"source": "bank"},
             "timings": {"generation_s": 4.0}}]
    a, b = pick_tracked_records("t062", rows)
    assert (a["outcome"], a["source"], a["tracked"], a["cell_id"]) == ("refused", "refusal", False, "t062_F0")
    assert (b["outcome"], b["contact"], b["lifted"], b["gen_s"]) == ("attached_not_picked", True, False, 4.0)


def test_pick_bench_no_feasible_candidate_is_no_reference():
    r = pick_bench_records([{"group": "top_stand", "skill": "pick_top_table", "target": [0.4, -0.15, 0.92], "state": "FAILED",
                             "error": None, "candidates": [{"valid": False, "reasons": ["grasp:not_top"]}], "total_s": 75.0}])[0]
    assert r["request"] == "failed" and r["outcome"] == "no_reference" and "grasp:not_top" in r["refusal"]


def test_timing_split_separates_sources_and_cell_summary():
    recs = press_records([_gen("a_s0"), _gen("a_s1", source="cache", total="0.09")], [])
    recs.append(gap_record("sit", {"state": "FAILED", "error": {"code": "INVALID_REQUEST", "detail": {"reason": "no_pipeline"}}},
                           0.8, [0.3, -0.2, 1.0]))
    t = timing_split(recs)["by_source"]
    assert t["live"]["median"] == 130.0 and t["cache"]["median"] == 0.09 and t["refusal"]["n"] == 1
    cells = {c["cell_id"]: c for c in cell_summary(recs)}
    assert cells["a"]["references"] == 2 and cells["a"]["gen_s_live_median"] == 130.0
    assert cells["gap_sit"]["refused"] == 1
    md = markdown_report(recs)
    assert "press/main" in md and "gaps" in md


def test_track_press_reference_on_the_kinematic_fake():
    from agentic_humanoids.orchestrator.fakes import STAND_Z, KinematicRuntime, synthetic_press_clip

    c = load_per_cell_config().press
    m = synthetic_press_clip((0.45, -0.18, 0.15))
    near = [0.45 - c.button_face_offset_m - 0.012, -0.18, STAND_Z + 0.15]
    far = [0.45 - c.button_face_offset_m + 0.10, -0.18, STAND_Z + 0.15]  # face 10 cm beyond the patch: no press
    r1 = track_press_reference(KinematicRuntime(walk_gain=1.0), m, near, "right", c)
    r2 = track_press_reference(KinematicRuntime(walk_gain=1.0), m, far, "right", c)
    assert r1["contact"] and not r1["fell"] and r1["tip_face_min_mm"] < 20.0
    assert not r2["contact"] and r2["tip_face_min_mm"] > 80.0
