"""Stream 1 / step 2 (M4 benchmarks): protocol amendment 1 request mapping, spawn perturbation + settle, API-2 fields,
run reuse across experiments, --arms, hard exit, failure modes (119) -- CPU only (orchestrator kinematic fake, stub)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from agentic_humanoids.eval.analysis import analyze
from agentic_humanoids.eval.arms import load_arms
from agentic_humanoids.eval.backends.execute_skill_backend import (
    ExecuteSkillBackend,
    api2_fields,
    build_request,
    request_mapping,
    spawn_for,
)
from agentic_humanoids.eval.config import StatsCfg
from agentic_humanoids.eval.expand import ALL_PRESENT, expand
from agentic_humanoids.eval.failure_modes import classify, failure_table, label_rows, load_failure_rules
from agentic_humanoids.eval.protocol import load_protocol
from agentic_humanoids.eval.rundir import completed_ok, read_json
from agentic_humanoids.eval.sweep import reuse_completed, run_sweep
from agentic_humanoids.eval.worker import execute_one, make_job, run_job_file

from _eval_helpers import store_fake_sets

ARMS = load_arms()
P = load_protocol()
EXCL = P.exclusion_rule
MAP = request_mapping(P.fixed_settings)


def test_amendment1_mapping_matches_orchestrator_reach_constants():
    from agentic_humanoids.orchestrator.config import load_orchestrator_config

    oc = load_orchestrator_config()
    # face = cell + (palm_to_patch - penetration): API-2's 037 query point (contact - palm_to_patch) is exactly the cell
    assert MAP["face_offset_m"] == pytest.approx(oc.reach.palm_to_patch_m - oc.press.penetration_m, abs=1e-9)
    assert MAP["settle_s"] == pytest.approx(oc.regrounding.settle_s)
    assert MAP["jitter_xy_m"] == pytest.approx(oc.experiment.spawn_jitter_xy_m)
    assert MAP["jitter_yaw_rad"] == pytest.approx(oc.experiment.spawn_jitter_yaw_rad)


def test_build_request_face_offset_and_walkup_offset():
    spec = next(r for r in expand("E1", "tiny", features=ALL_PRESENT).runs if r.arm == "A")
    ra, pa = build_request(spec, ARMS["A"], mapping=MAP)
    rb, pb = build_request(spec, ARMS["B"], mapping=MAP)
    assert pb["true_target_robot_base"][0] == pytest.approx(spec.depth + MAP["face_offset_m"])
    assert pa["true_target_robot_base"][0] == pytest.approx(spec.depth + MAP["face_offset_m"] + MAP["walkup_extra_m"])
    assert pa["cell_robot_base"] == pb["cell_robot_base"] == [spec.depth, spec.y, spec.z]
    assert rb.target.position == pb["true_target_robot_base"] and rb.options["condition"] == "C3"
    assert build_request(spec, ARMS["BS"], mapping=MAP)[0].options["condition"] == "C3+S2"
    assert build_request(spec, ARMS["B"])[1]["true_target_robot_base"] == [spec.depth, spec.y, spec.z]   # no mapping: old behaviour


def test_spawn_perturbation_is_paired_and_seed0_nominal():
    assert spawn_for(0, 0.05, 0.1) is None
    for g in (1, 2, 3, 4):
        x, y, yaw = spawn_for(g, 0.05, 0.1)
        assert (x * x + y * y) ** 0.5 <= 0.05 + 1e-12 and abs(yaw) <= 0.1
        assert spawn_for(g, 0.05, 0.1) == (x, y, yaw)            # deterministic: identical in every arm
    assert spawn_for(1, 0.05, 0.1) != spawn_for(2, 0.05, 0.1)


def _orch_backend(fixed=None, cache=None, specs=()):
    pytest.importorskip("agentic_humanoids.orchestrator.fakes")
    if cache is not None:  # amendment 3: generated-motion arms replay stored sets (here: the fake's synthetic press clip)
        store_fake_sets(cache, specs, ARMS)
    b = ExecuteSkillBackend({"entry": "agentic_humanoids.orchestrator.execute_skill:execute_skill",
                             "runtime_factory": "agentic_humanoids.eval.backends.orchestrator_adapter:make_orchestrator_runtime",
                             "adapter": "orchestrator", "runtime": {"fake": True}, "enrich": False,
                             "candidate_cache": str(cache) if cache is not None else "/nonexistent_candidate_cache"},
                            {"fixed_settings": P.fixed_settings if fixed is None else fixed})  # fmt: skip
    b.setup(("off",))
    return b


def test_backend_places_button_at_mapped_face_resets_with_spawn_and_settles(tmp_path):
    spec = next(r for r in expand("E1", "tiny", features=ALL_PRESENT).runs if r.arm == "B" and r.generation_seed == 1)
    b = _orch_backend(cache=tmp_path / "cand", specs=[spec])
    calls = []
    reset0, hold0 = b.runtime.sim.reset, b.runtime.sim.hold
    b.runtime.sim.reset = lambda seed=0, spawn_xy_yaw=None: (calls.append(("reset", seed, spawn_xy_yaw)), reset0(seed, spawn_xy_yaw))[1]
    b.runtime.sim.hold = lambda s, name="hold": (calls.append(("hold", s, name)), hold0(s, name))[1]
    assert execute_one(spec, ARMS["B"], b, tmp_path, EXCL)["status"] == "ok"
    res = read_json(tmp_path / spec.run_id / "result.json")
    m = read_json(tmp_path / spec.run_id / "metrics.json")
    assert res["eval_provenance"]["button"]["button_face_world"][0] == pytest.approx(spec.depth + MAP["face_offset_m"], abs=1e-6)
    assert calls[0] == ("reset", spec.sim_seed, spawn_for(1, MAP["jitter_xy_m"], MAP["jitter_yaw_rad"]))
    assert calls[1][0] == "hold" and calls[1][1] == pytest.approx(MAP["settle_s"]) and calls[1][2] == "settle"
    assert m["spawn_dx_m"] == pytest.approx(spawn_for(1, 0.05, 0.1)[0], abs=1e-5)
    assert m["api2_condition"] == "C3" and "workspace_reachable" in m
    b.close()


def test_api2_fields_extracts_reason_condition_approach():
    d = {"error": {"code": "TARGET_UNREACHABLE", "detail": {"reason": "beyond_ik_reach"}},
         "provenance": {"extra": {"condition": "C1", "motion_source": "bank:x", "escalation": [{"step": 1}],
                                  "approach_final": {"in_reach": False, "standoff_residual_m": 0.3}, "online_correction": "none"}}}
    f = api2_fields(d)
    assert f == {"error_reason": "beyond_ik_reach", "api2_condition": "C1", "motion_source_api2": "bank:x", "escalation_n": 1,
                 "approach_in_reach": False, "approach_residual_m": 0.3, "online_correction": "none"}
    assert api2_fields({}) == {}


def test_reuse_copies_matching_runs_only_and_marks_provenance(tmp_path):
    src, dst = tmp_path / "E1", tmp_path / "E3"
    run_sweep("E1", "tiny", backend="stub", launcher="inline", exp_dir=src, quiet=True)
    e3 = expand("E3", "tiny", features=ALL_PRESENT, backend_override="stub").runs
    got = reuse_completed(dst, e3, ARMS, [src])
    assert {g["arm"] for g in got} == {"B"} and len(got) == sum(1 for r in e3 if r.arm == "B")
    r0 = next(r for r in e3 if r.run_id == got[0]["run_id"])
    man = read_json(dst / r0.run_id / "manifest.json")
    assert completed_ok(dst, r0.run_id, r0.config_hash) and man["reused_from"]["exp_dir"].endswith("E1")
    assert man["config"]["exp"] == "E3" and man["experiment"] == "E3"
    assert reuse_completed(dst, e3, ARMS, [src]) == []                    # already there
    # a changed arm config is never reused
    arms2 = dict(ARMS)
    arms2["B"] = ARMS["B"].model_copy(update={"ik_postpass": "off"})
    assert reuse_completed(tmp_path / "E3b", e3, arms2, [src]) == []


def test_sweep_arms_filter_lists_unselected_optional_arms_as_not_run(tmp_path):
    st = run_sweep("E1", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True, only_arms=["A", "B"])
    plan = read_json(tmp_path / "_plan.json")
    assert {r["arm"] for r in plan["runs"]} == {"A", "B"} and st["counts"]["ok"] == 16
    assert {x["arm"] for x in plan["not_run"]} >= {"Ab", "BS", "C", "D", "I"}


def test_reuse_through_run_sweep_skips_execution(tmp_path):
    src = tmp_path / "E1"
    run_sweep("E1", "tiny", backend="stub", launcher="inline", exp_dir=src, quiet=True, only_arms=["B"])
    st = run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path / "E3", quiet=True, reuse_from=[src])
    assert st["counts"]["ok"] == 16 and st["n_pending_at_start"] == 8       # only G executed


def test_hard_exit_calls_os_exit_after_the_summary(tmp_path, monkeypatch, capsys):
    plan = expand("E3", "tiny", features=ALL_PRESENT, backend_override="stub")
    job = make_job("j", tmp_path, "stub", {"hard_exit": True}, plan.runs[:1], plan.arms, EXCL.model_dump())
    jf = tmp_path / "j.json"
    jf.write_text(json.dumps(job))
    seen = []

    def fake_exit(code):
        seen.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(os, "_exit", fake_exit)
    with pytest.raises(SystemExit):
        run_job_file(jf)
    assert seen == [0] and "worker summary" in capsys.readouterr().out
    job["backend_cfg"] = {}
    jf.write_text(json.dumps(job))
    assert run_job_file(jf) == 0 and seen == [0]


# ---- failure modes (119) -------------------------------------------------------------------------------------------
CASES = [
    ({"success": True}, "success"),
    ({"run_status": "error", "error_code": "INTERNAL"}, "infrastructure"),
    ({"error_code": "TARGET_UNREACHABLE", "error_reason": "out_of_workspace"}, "out_of_workspace"),
    ({"error_code": "ROBOT_FELL", "fell": True}, "fall"),
    ({"error_code": "TIMEOUT"}, "timeout"),
    ({"approach_in_reach": False, "api2_condition": "C3+S2", "drift_mm": 50.0}, "approach"),
    ({"error_code": "GENERATION_FAILED"}, "generation"),
    ({"error_code": "TARGET_UNREACHABLE", "error_reason": "beyond_ik_reach"}, "ik"),
    ({"error_code": "TARGET_UNREACHABLE", "error_reason": "contorted_ik"}, "ik"),
    ({"predicted_error_mm": 45.0, "drift_mm": 10.0, "tracking_err_mm": 10.0}, "generation"),
    ({"approach_in_reach": False, "api2_condition": "C1", "drift_mm": 437.7, "ee_err_pelvis_at_contact_mm": 39.5}, "drift"),
    ({"drift_mm": 15.0, "tracking_err_mm": 110.0, "predicted_error_mm": 4.0}, "tracking"),
    ({"drift_mm": 15.0, "tracking_err_mm": 20.0, "predicted_error_mm": 4.0, "ee_err_world_at_contact_mm": 18.0}, "contact"),
    ({"drift_mm": 45.0, "tracking_err_mm": 30.0, "predicted_error_mm": 4.0, "ee_err_world_at_contact_mm": 60.0}, "drift"),
    ({"drift_mm": 354.0, "tracking_err_mm": 140.0, "ee_err_pelvis_at_contact_mm": 110.0, "api2_condition": "C1"}, "drift"),
    ({}, "other"),
]


@pytest.mark.parametrize("row,label", CASES)
def test_failure_mode_rules_one_case_per_category(row, label):
    assert classify({"success": False, "run_status": "ok", **row})["label"] == label


def test_failure_rule_priority_fall_beats_drift_and_table_sums():
    rows = label_rows([{"run_status": "ok", "arm": "A", "dr": "on", "success": False, "fell": True, "drift_mm": 500.0}]
                      + [{"run_status": "ok", "arm": "A", "dr": "on", "success": False, "approach_in_reach": False, "api2_condition": "C1",
                          "drift_mm": 500.0, "ee_err_pelvis_at_contact_mm": 30.0}]
                      + [{"run_status": "ok", "arm": "A", "dr": "on", "success": True}])  # fmt: skip
    t = failure_table(rows)[0]
    assert rows[0]["failure_mode"] == "fall" and rows[1]["failure_mode"] == "drift"
    assert t["n"] == 3 and t["failures"] == 2 == sum(t[c] for c in load_failure_rules().categories if c != "success")


def test_analysis_writes_failure_modes_and_by_hand(tmp_path):
    run_sweep("E1", "tiny", backend="stub", launcher="inline", exp_dir=tmp_path, quiet=True, only_arms=["A", "B", "BS"])
    res = analyze(tmp_path, cfg=StatsCfg(bootstrap_resamples=200))
    out = tmp_path / "_analysis"
    assert (out / "failure_modes.csv").exists() and (out / "dr_on" / "summary_by_hand.csv").exists()
    assert "failure_mode" in (out / "runs.csv").read_text().splitlines()[0]
    assert "Failure modes" in (out / "report.md").read_text() and res["counts"]["ok"] == 24


def test_new_profiles_expand_to_the_stated_counts():
    for exp, prof in (("E1", "m4"), ("E3", "m4"), ("E2", "m4h"), ("E4", "m4h"), ("ABL", "m4h")):
        p = expand(exp, prof, features=ALL_PRESENT)
        assert p.counts["required"] == p.counts["expected_required"], (exp, prof)
    assert expand("E1", "m4", features=ALL_PRESENT).counts["claim_n_min"] == 63 >= P.statistics.min_n_task_claim
    assert expand("E4", "m4h", features=ALL_PRESENT).counts["claim_n_min"] == 50
    assert len(P.amendments) >= 1 and P.amendments[0]["number"] == 1


def test_tempdir_cleanup_guard():
    assert Path(tempfile.gettempdir()).exists()


# ---- offline press verification (user requirement: only a hand push counts) ----------------------------------------
def _tel(tmp_path, tr, right_tip, side="right"):
    import numpy as np

    d = tmp_path / "run"
    (d / "orchestrator").mkdir(parents=True)
    tips = np.zeros((len(tr), 2, 3))
    tips[:, 1] = right_tip
    tips[:, 0] = [0.2, 0.3, 0.9]
    np.savez(d / "orchestrator" / "telemetry.npz", button_travel=np.asarray(tr, float), hand_tip=tips,
             button_pos=np.array([0.45, -0.2, 1.0]), button_yaw=np.array(0.0))  # fmt: skip
    (d / "orchestrator" / "plan.json").write_text(json.dumps({"side": side}))
    return d


def test_press_verify_hand_at_face_passes_and_far_hand_fails(tmp_path):
    import numpy as np

    from agentic_humanoids.eval.press_verify import verify_press

    tr = np.array([0, 0.006, 0.008, 0.009, 0.009, 0.0])
    at = [[0.45 + t - 0.005, -0.19, 1.0] for t in tr]
    v = verify_press(_tel(tmp_path / "a", tr, at), True)
    assert v["success_contact"] is True and v["contact_run"] == 4 and v["unattributed_travel_steps"] == 0
    far = [[0.45 + t - 0.005, -0.10, 1.0] for t in tr]            # 100 mm off the cap axis (cap radius 40 mm)
    v = verify_press(_tel(tmp_path / "b", tr, far), True)
    assert v["success_contact"] is False and v["unattributed_travel_steps"] == 4 and "without the hand" in v["verify_reason"]
    behind = [[0.45 - 0.05, -0.19, 1.0] for _ in tr]              # hand 5 cm in front of the face while the cap is depressed
    assert verify_press(_tel(tmp_path / "c", tr, behind), True)["success_contact"] is False
    assert verify_press(_tel(tmp_path / "d", tr, at), False)["success_contact"] is False   # never upgrades a detector miss


def test_press_verify_settings_match_the_button_scene():
    import yaml

    from agentic_humanoids.common.config import config_root
    from agentic_humanoids.eval.press_verify import load_press_verify_config

    c = load_press_verify_config()
    b = yaml.safe_load((config_root() / "scenes" / "button.yaml").read_text())
    flat = {}

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                flat.setdefault(k, v)
                walk(v)

    walk(b)
    assert c.press_threshold_m == pytest.approx(flat["press_threshold_m"]) and c.min_consecutive_steps == flat["min_consecutive_steps"]
    assert c.cap_radius_m == pytest.approx(flat["radius_m"])


def test_unverified_press_label_and_success_definitions():
    from agentic_humanoids.eval.analysis import success_definitions

    rows = label_rows([{"run_status": "ok", "arm": "B", "dr": "on", "success": False, "success_detector": True, "success_contact": False},
                       {"run_status": "ok", "arm": "B", "dr": "on", "success": True, "success_detector": True, "success_contact": True}])
    assert [r["failure_mode"] for r in rows] == ["unverified_press", "success"]
    sd = success_definitions(rows, ["dr", "arm"])[0]
    assert (sd["n"], sd["detector"], sd["contact_verified"], sd["detector_only"]) == (2, 2, 1, 1)
