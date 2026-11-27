"""Protocol amendment 3: C3p pilot correction, plan-vs-results reconciliation, API-2 telemetry metrics, generated motion for
every "fresh" arm (shared stored API-1 sets), E6 / R153 sample selection (CPU only; pilot run dirs are read, never written)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.eval.arms import load_arms
from agentic_humanoids.eval.expand import ALL_PRESENT, expand
from agentic_humanoids.eval.protocol import amendment_files_hash, load_experiment_cfg, load_protocol

from _eval_helpers import store_candidate_set

ROOT = Path(__file__).resolve().parents[2]
ARMS = load_arms()
PILOT_D = ROOT / "runs" / "M4_pilot" / "ABL_tiny"
PILOT_RUN = PILOT_D / "D__z0.90_y-0.20_d0.30__g0__droff"


# ---------------------------------------------------------------- 1. amendment record + C3p correction --------------------
def test_amendment3_is_current_and_corrects_the_c3p_statement():
    p = load_protocol()
    a = p.amendments[-1]
    assert p.protocol_version == "1.3" and a["number"] == 3 and a["files_hash"] == amendment_files_hash()
    a1 = next(x for x in p.amendments if x["number"] == 1)["reason"]
    assert "[corrected by amendment 3]" in a1 and "2/8" in a1 and "2/2 DR-off runs fine" not in a1
    corr = a["corrections"][0]
    assert corr["amendment"] == 1 and "2/2 DR-off runs fine" in corr["was"] and "2/4" in corr["now"]
    assert p.stopping_rules.max_missing_fraction == 0.02 and p.stopping_rules.max_provenance_mismatch_fraction == 0.0
    doc = ROOT / "internal" / "results" / "phase4_M4_pilot.md"          # not part of every checkout
    if doc.exists():
        assert "DR off 2/2 pressed" not in doc.read_text()


@pytest.mark.skipif(not PILOT_D.is_dir(), reason="pilot run directories are not part of every checkout")
def test_c3p_correction_matches_the_pilot_runs():
    out = {}
    for d in sorted(PILOT_D.glob("D__*")):
        r = json.loads((d / "result.json").read_text())
        out[d.name] = (r["status"], (r.get("error") or {}).get("code"))
    on = [v for k, v in out.items() if k.endswith("dron")]
    off = {k: v for k, v in out.items() if k.endswith("droff")}
    assert len(out) == 8 and all(v == ("ERROR", "PERCEPTION_FAILED") for v in on)
    assert sorted(k for k, v in off.items() if v[0] == "SUCCEEDED") == ["D__z0.90_y-0.20_d0.30__g0__droff", "D__z0.90_y-0.20_d0.30__g1__droff"]
    assert all(v == ("ERROR", "PERCEPTION_FAILED") for k, v in off.items() if "z1.30" in k)


# ---------------------------------------------------------------- 2. plan vs results -------------------------------------
def _stub_sweep(tmp_path) -> Path:
    from agentic_humanoids.eval.sweep import run_sweep

    d = tmp_path / "E3_tiny"
    run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=d, quiet=True)
    return d


def test_every_planned_run_is_ok_failed_excluded_or_missing_and_missing_runs_refuse_the_claim(tmp_path):
    from agentic_humanoids.eval.analysis import analyze
    from agentic_humanoids.eval.config import StatsCfg

    d = _stub_sweep(tmp_path)
    plan = json.loads((d / "_plan.json").read_text())
    ids = [r["run_id"] for r in plan["runs"]]
    shutil.rmtree(d / ids[0])                                                 # never ran
    man = d / ids[1] / "manifest.json"
    m = json.loads(man.read_text()) | {"status": "running"}                   # started, no final result
    man.write_text(json.dumps(m))
    man2 = d / ids[2] / "manifest.json"
    man2.write_text(json.dumps(json.loads(man2.read_text()) | {"config_hash": "0000000000000000"}))   # stale result
    shutil.copytree(d / ids[3], d / "G__zextra__g9__dron")                    # a directory the plan does not list
    cfg = StatsCfg(bootstrap_resamples=200)
    res = analyze(d, cfg=cfg)
    v, out = res["verdict"], d / "_analysis"
    assert res["counts"]["missing"] == 3 and set(v["missing_runs"]) == set(ids[:3])
    assert v["verdict"].startswith("REFUSED: 3 of 16 planned runs missing") and v["verdict_unrefused"] is not None
    assert v["reconciliation"]["planned"] == 16 and v["reconciliation"]["ok"] == 13 and v["reconciliation"]["unplanned"] == 1
    missing_csv = (out / "missing.csv").read_text()
    assert all(i in missing_csv for i in ids[:3]) and "stale result" in missing_csv and "no run directory" in missing_csv
    n_miss = 0
    for f in out.glob("dr_*/summary.csv"):                                     # the tables count them (both DR conditions)
        summ = f.read_text().splitlines()
        n_miss += sum(int(r.split(",")[summ[0].split(",").index("n_missing")]) for r in summ[1:])
    assert n_miss == 3
    assert "Missing runs (3" in (out / "report.md").read_text() and any("unplanned" in w for w in v["warnings"])
    loose = analyze(d, cfg=cfg, protocol=load_protocol(overrides=["stopping_rules.max_missing_fraction=0.5"]), out_dir=tmp_path / "a2")
    assert not str(loose["verdict"]["verdict"]).startswith("REFUSED") and loose["counts"]["missing"] == 3


def test_no_plan_means_no_claim(tmp_path):
    from agentic_humanoids.eval.analysis import analyze
    from agentic_humanoids.eval.config import StatsCfg

    d = _stub_sweep(tmp_path)
    (d / "_plan.json").unlink()
    v = analyze(d, "E3", cfg=StatsCfg(bootstrap_resamples=200))["verdict"]
    assert v["verdict"].startswith("REFUSED: no _plan.json") and v["reconciliation"]["plan"] == "missing"


# ---------------------------------------------------------------- 3. API-2 telemetry -------------------------------------
def test_api2_layout_synthetic_file_fall_bounce_and_missing_reference(tmp_path):
    from agentic_humanoids.eval.api2_telemetry import run_telemetry_metrics
    from agentic_humanoids.eval.telemetry import load_telemetry, synthetic_api2_arrays

    a = synthetic_api2_arrays(T=100)
    a["root_pos"][70:, 2] = 0.30                                  # pelvis drops at row 70 (t = 1.42 s) and stays down
    a["button_travel"][45:48] = 0.0                               # the press is interrupted: two press episodes
    run = tmp_path / "B__z1.00_y-0.20_d0.30__g0__dron"
    (run / "orchestrator").mkdir(parents=True)
    np.savez(run / "orchestrator" / "telemetry.npz", **a)
    (run / "orchestrator" / "plan.json").write_text(json.dumps({"side": "right"}))
    tel = load_telemetry(run / "orchestrator" / "telemetry.npz")
    assert tel.layout == "api2" and tel.meta["reference_root"] == "robot" and tel.body_pos.shape == (100, 30, 3)
    m = run_telemetry_metrics(run, contact_step=50)
    assert m["tel_fell"] is True and m["tel_fell_int"] == 1 and m["tel_fall_time_s"] == pytest.approx(1.42)
    assert m["tel_press_episodes"] == 2 and m["tel_press_steps"] == 17 and m["tel_press_force_peak_n"] == 2.0
    assert "tel_mpjpe_g_mm" not in m and "tel_root_drift_at_contact_mm" not in m          # degenerate without a reference root
    assert m["tel_mpjpe_l_mm"] == 0.0 and m["jitter_rms_jerk"] == m["tel_jitter_rms_jerk"] and m["tel_local_err_at_contact_mm"] == 0.0
    a.pop("q_ref")
    np.savez(run / "orchestrator" / "telemetry.npz", **a)
    assert "without q_ref" in run_telemetry_metrics(run)["tel_enrich_error"]


def test_telemetry_only_experiment_metrics_reach_the_row_unprefixed(tmp_path):
    """E3 names ``ref_max_joint_speed_rad_s`` (H3 joint-velocity peaks); telemetry stores it as ``tel_...`` only, so it must
    be in UNPREFIXED, and rows recorded before it was added get the twin filled offline without overwriting a value."""
    from agentic_humanoids.eval.api2_telemetry import UNPREFIXED, enrich_rows, run_telemetry_metrics
    from agentic_humanoids.eval.telemetry import synthetic_api2_arrays

    e3 = load_experiment_cfg("E3").metrics
    assert "ref_max_joint_speed_rad_s" in e3["report"] and set(UNPREFIXED) >= {"jitter_rms_jerk", "ref_max_joint_speed_rad_s"}
    run = tmp_path / "B__z1.00_y-0.20_d0.30__g0__dron"
    (run / "orchestrator").mkdir(parents=True)
    np.savez(run / "orchestrator" / "telemetry.npz", **synthetic_api2_arrays(T=60))
    m = run_telemetry_metrics(run, contact_step=30)
    assert all(m[k] is not None and m[k] == m[f"tel_{k}"] for k in UNPREFIXED)
    old = [{"run_id": "a", "run_status": "ok", "tel_telemetry_layout": "api2", "tel_ref_max_joint_speed_rad_s": 2.5},
           {"run_id": "b", "run_status": "ok", "tel_telemetry_layout": "api2", "tel_jitter_rms_jerk": 9.0, "jitter_rms_jerk": 1.0}]
    out = enrich_rows(old, tmp_path)
    assert out[0]["ref_max_joint_speed_rad_s"] == 2.5 and out[1]["jitter_rms_jerk"] == 1.0 and old[0].get("ref_max_joint_speed_rad_s") is None


@pytest.mark.skipif(not PILOT_RUN.is_dir(), reason="pilot run directories are not part of every checkout")
def test_api2_layout_on_a_real_pilot_run_read_only():
    from agentic_humanoids.adapter.fk import BODY_NAMES
    from agentic_humanoids.eval.api2_telemetry import enrich_rows, run_telemetry_metrics
    from agentic_humanoids.eval.telemetry import load_telemetry

    f = PILOT_RUN / "orchestrator" / "telemetry.npz"
    before = {p: p.stat().st_mtime_ns for p in PILOT_RUN.rglob("*")}
    tel = load_telemetry(f)
    raw = np.load(f)
    for i, side in enumerate(("left", "right")):                 # FK of the recorded joints reproduces the recorded wrists
        err = np.linalg.norm(tel.body_pos[:, list(BODY_NAMES).index(f"{side}_wrist_yaw_link")] - raw["wrist_pos"][:, i], axis=1)
        assert err.max() < 5e-4
    met = json.loads((PILOT_RUN / "metrics.json").read_text())
    assert met.get("tel_enrich_error", "").startswith("ValueError: unrecognised telemetry layout")   # what the run recorded then
    m = run_telemetry_metrics(PILOT_RUN)
    assert "tel_enrich_error" not in m and m["tel_telemetry_layout"] == "api2" and m["tel_n_frames"] == len(raw["q"])
    assert 0.0 < m["tel_mpjpe_l_mm"] < 100.0 and m["tel_fell"] is False and m["jitter_rms_jerk"] > 0.0
    assert m["tel_press_travel_max_mm"] == pytest.approx(met["max_travel_mm"], abs=0.01) and m["tel_press_steps"] >= 3
    assert m["tel_press_force_peak_n"] > 0.5 and m["tel_local_err_at_contact_mm"] is not None
    row = enrich_rows([{"run_id": PILOT_RUN.name, "run_status": "ok", "contact_step": met["contact_step"], "tel_enrich_error": "x"}], PILOT_D)[0]
    assert row["tel_source"] == "analysis" and "tel_enrich_error" not in row and row["jitter_rms_jerk"] == m["jitter_rms_jerk"]
    assert {p: p.stat().st_mtime_ns for p in PILOT_RUN.rglob("*")} == before                    # nothing written


# ---------------------------------------------------------------- 4. generated motion for every "fresh" arm --------------
def test_every_fresh_arm_replays_generated_motion_and_bank_use_is_explicit():
    from agentic_humanoids.eval.backends.execute_skill_backend import build_request
    from agentic_humanoids.eval.motion_provenance import effective_motion

    for a in ARMS.values():
        if a.kind == "skill" and a.motion_source == "fresh":
            e = effective_motion(a)
            assert a.candidate_set == "precomputed" and e["source"] == "generated" and e["api2_motion_source"] == "api1", a.arm_id
    assert effective_motion(ARMS["J"])["source"] == "bank" and "motion-bank arm" in effective_motion(ARMS["J"])["reason"]
    e4 = load_experiment_cfg("E4")
    assert {effective_motion(ARMS[x], e4)["source"] for x in ("A", "B")} == {"bank"} and "noisy target" in e4.motion_source_override["reason"]
    for exp in ("E1", "E2", "E3", "ABL"):
        assert load_experiment_cfg(exp).motion_source_override is None
    spec = expand("E1", "tiny", features=ALL_PRESENT, only_arms=["B"]).runs[0]
    req, prov = build_request(spec, ARMS["B"])
    assert req.options["motion_source"] == "api1" and prov["motion"]["skill"] == "press_button_stand"   # never the word "fresh"


def test_one_stored_set_per_cell_seed_skill_is_shared_by_all_arms_and_counted():
    from agentic_humanoids.eval.candidate_cache import nominal_request
    from agentic_humanoids.eval.m4_plan import candidate_units, estimate, load_plan_times

    u = candidate_units("right", 5)
    assert len(u["units"]) == 140 and not u["unservable"]
    keys = {(x["cell"], x["seed"], x["skill"]): x["used_by"] for x in u["units"]}
    h_units = [k for k, v in keys.items() if "E2:H" in v]
    assert len(h_units) == 50 and all({"E1:B", "E1:Ab", "E1:BS"} <= set(keys[k]) for k in h_units)    # H, B, Ab, BS share sets
    assert all(set(v) == {"E1:A"} for k, v in keys.items() if k[2] == "press_button")
    fs = load_protocol().fixed_settings
    w = [nominal_request(0.30, y, 1.0, g, fs, skill="press_button")["target"]["position"] for y in (-0.2, 0.0) for g in (0, 3)]
    assert all(p == [0.2955, -0.2, 1.0] for p in w)                # walk-up: the planned standoff stance, not the spawn
    t = load_plan_times()
    c = estimate("right", 5, gpus=[4, 5, 6, 7, 9], jobs_per_gpu=2)["stages"][0]
    assert c["stage"] == "CAND" and c["executed"] == 140 and c["gpu_h"] == round((140 * t.api1_live_k8_s + 5 * t.api1_first_request_s) / 3600, 2)
    a3 = candidate_units("all", 3)
    assert len(a3["units"]) == 128 and len(a3["unservable"]) == 24 and {x["hand"] for x in a3["unservable"]} == {"left"}


def test_backend_preflight_requires_the_stored_set_and_refuses_left_hand_stand_cells(tmp_path):
    from agentic_humanoids.eval.backends.execute_skill_backend import ExecuteSkillBackend, outcome_from_execution

    runs = expand("E1", "m4a3", features=ALL_PRESENT).runs
    left_b = next(r for r in runs if r.arm == "B" and r.hand == "left")
    left_a = next(r for r in runs if r.arm == "A" and r.cell == left_b.cell and r.generation_seed == left_b.generation_seed)
    right_b = next(r for r in runs if r.arm == "B" and r.hand == "right")
    b = ExecuteSkillBackend({"adapter": "orchestrator", "candidate_cache": str(tmp_path)})
    assert "left-hand cell" in b.preflight(left_b, ARMS["B"])
    assert "precompute_candidates.py" in b.preflight(right_b, ARMS["B"]) and "precompute_candidates.py" in b.preflight(left_a, ARMS["A"])
    store_candidate_set(tmp_path, right_b.cell, right_b.generation_seed)
    store_candidate_set(tmp_path, left_a.cell, left_a.generation_seed, skill="press_button")
    b2 = ExecuteSkillBackend({"adapter": "orchestrator", "candidate_cache": str(tmp_path)})
    assert b2.preflight(right_b, ARMS["B"]) is None and b2.preflight(left_a, ARMS["A"]) is None   # walk-up presses right-handed
    e4 = next(r for r in expand("E4", "m4hr", features=ALL_PRESENT).runs if r.arm == "B")
    assert b2.preflight(e4, ARMS["B"]) is None and b2.motion_for(e4, ARMS["B"])["source"] == "bank"
    o = outcome_from_execution({"status": "SUCCEEDED", "metrics": {}}, None,
                               {"motion": {"source": "generated"}, "candidate_set": {"sha16": "abc", "skill": "press_button_stand",
                                                                                     "request_offset_mm": 3.1, "selected_index": 2}},
                               enrich=False)  # fmt: skip
    assert (o.metrics["motion_source_eval"], o.metrics["cand_set_sha16"], o.metrics["cand_selected_index"]) == ("generated", "abc", 2)


def test_analysis_flags_bank_clips_in_generated_arms_and_set_conflicts():
    from agentic_humanoids.eval.analysis import candidate_set_conflicts, motion_provenance_rows

    ec = load_experiment_cfg("E1")
    rows = [{"run_id": "B1", "run_status": "ok", "arm": "B", "motion_source_api2": "bank:2_0_-33_-83"},
            {"run_id": "B2", "run_status": "ok", "arm": "B", "motion_source_api2": "api1:job#0"},
            {"run_id": "G1", "run_status": "ok", "arm": "G", "motion_source_api2": "ik:min_jerk"},
            {"run_id": "J1", "run_status": "ok", "arm": "J", "motion_source_api2": "api1:job"}]
    got = {r["run_id"]: r["mismatch"] for r in motion_provenance_rows(rows, ec)}
    assert got == {"B1": True, "B2": False, "G1": False, "J1": True}
    same = [{"cell": "c", "generation_seed": 1, "cand_set_skill": "press_button_stand", "cand_set_sha16": "a"}] * 2
    assert candidate_set_conflicts(same) == [] and candidate_set_conflicts(same + [{**same[0], "cand_set_sha16": "b"}]) == ["c__g1__press_button_stand"]


# ---------------------------------------------------------------- 5. E6 / R153 samples -----------------------------------
def test_e6_runs_button_samples_and_excluded_samples_never_run():
    e6 = sorted({r.sample_id for r in expand("E6", "full", features=ALL_PRESENT).runs})
    assert e6 == ["s004", "s005", "s006", "s007", "s014", "s015", "s016", "s017", "s018", "s019"]
    r153 = {r.sample_id for r in expand("R153", "full", features=ALL_PRESENT).runs}
    assert len(r153) == 20 and not r153 & {"s013", "s027"} and "s020" in r153
    manifest = ROOT / "runs" / "retarget_studies" / "inputs" / "manifest.json"
    if manifest.exists():                                          # the listed ids are the DC Button_Press clips and G2A cells
        src = {s["sample_id"]: s["source"] for s in json.loads(manifest.read_text())["samples"]}
        assert all("Button_Press" in src[i] or src[i].startswith("g2a:") for i in e6)
