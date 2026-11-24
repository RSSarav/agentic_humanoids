"""Contract/regression tests: eval metrics on the REAL recordings must reproduce the known numbers.

Skipped (not failed) when the recordings are absent. Tolerances are tight on purpose; the measured differences are in
``internal/results/phase4_M4_metrics.md``.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.eval.gates import evaluate_gates
from agentic_humanoids.eval.metrics import (
    ee_metrics,
    evaluate_run,
    flatten_metrics,
    tracking_metrics,
    tracking_per_frame,
)
from agentic_humanoids.eval.telemetry import load_compat_traj, load_telemetry
from agentic_humanoids.schemas.telemetry import TELEMETRY_KEYS, validate_telemetry

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "runs/compat_investigation/experiment"
TRAJ = EXP / "run2_unlocked/traj.npz"
META = EXP / "motions/dc_full29.pkl.meta.npz"
need_compat = pytest.mark.skipif(
    not (TRAJ.exists() and META.exists()), reason="compat recordings not present"
)


@pytest.fixture(scope="module")
def f29():
    tels = load_compat_traj(TRAJ)
    return {k: v for k, v in tels.items() if k.startswith("F29__")}


@need_compat
def test_per_motion_matches_sonic_json_for_all_54():
    am = json.loads((EXP / "run2_unlocked/metrics_eval.json").read_text())["eval/all_metrics_dict"]
    tels = load_compat_traj(TRAJ)
    assert len(tels) == 54
    for i, key in enumerate(am["motion_keys"]):
        pf = tracking_per_frame(tels[key])
        n = len(pf["mpjpe_l"])
        assert pf["mpjpe_l"].mean() == pytest.approx(am["mpjpe_l"][i], abs=1e-3)
        assert pf["mpjpe_g"].mean() == pytest.approx(am["mpjpe_g"][i], abs=1e-3)
        assert pf["mpjpe_l_vr_3points"].mean() == pytest.approx(
            am["mpjpe_l_vr_3points"][i], abs=1e-3
        )
        assert pf["vel_dist"].sum() / n == pytest.approx(am["vel_dist"][i], abs=1e-4)
        assert pf["accel_dist"].sum() / n == pytest.approx(am["accel_dist"][i], abs=1e-4)


@need_compat
def test_fourteen_clip_headline_numbers(f29):
    assert len(f29) == 14
    l = [tracking_metrics(t)["mpjpe_l_mm"] for t in f29.values()]
    g = [tracking_metrics(t)["mpjpe_g_mm"] for t in f29.values()]
    assert np.mean(l) == pytest.approx(21.6, abs=0.05)  # experiment.md 3.1: 21.6 mm
    assert np.mean(g) == pytest.approx(311, abs=0.5)
    meta = np.load(META)
    world, rel = [], []
    for k, t in f29.items():
        base = k.split("__", 1)[1]
        e = ee_metrics(t, int(round(2.5 * int(meta[f"{base}/grab_idx"]))))
        if e["reached_contact"]:
            world.append(e["ee_err_world_at_contact_mm"])
            rel.append(e["ee_err_pelvis_at_contact_mm"])
            assert e["decomposition_residual_mm"] < 1e-6
    assert len(world) == 13  # Sit has no hand target
    assert np.mean(rel) == pytest.approx(24.5, abs=0.05)
    assert np.mean(world) == pytest.approx(334, abs=0.5)
    assert 150 <= min(world) <= 156 and max(world) == pytest.approx(690, abs=0.5)
    assert min(rel) == pytest.approx(5.7, abs=0.1) and max(rel) == pytest.approx(41.0, abs=0.5)


@need_compat
def test_button_press_0_spot_check(f29):
    meta = np.load(META)
    t = f29["F29__dc_Button_Press_0_n"]
    e = ee_metrics(t, int(round(2.5 * int(meta["dc_Button_Press_0_n/grab_idx"]))))
    assert e["ee_err_world_at_contact_mm"] == pytest.approx(690, abs=5)  # issue 089: within 5 mm
    assert e["ee_err_pelvis_at_contact_mm"] == pytest.approx(21.5, abs=5)


@need_compat
def test_no_false_fall_on_motions_sonic_tracked_to_the_end():
    from agentic_humanoids.eval.metrics import stability_metrics

    tels = load_compat_traj(TRAJ)
    fp = [k for k, t in tels.items() if stability_metrics(t)["fell"]]
    assert fp == []  # 0 false positives on all 54 non-terminated motions (issue 090 acceptance)


@need_compat
def test_joint_order_is_mujoco_after_load_and_reference_within_limits(f29):
    from agentic_humanoids.eval.metrics import reference_quality
    from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

    t = next(iter(f29.values()))
    assert t.joint_names == list(G1_JOINT_NAMES)
    assert all(reference_quality(t)["ref_joint_limit_violations"] == 0 for t in f29.values())


@need_compat
def test_gates_run_on_real_clips_without_inventing_task_success(f29):
    meta = np.load(META)
    rows = []
    for k, t in f29.items():
        gi = int(meta[f"{k.split('__', 1)[1]}/grab_idx"])
        rows.append(
            flatten_metrics(
                evaluate_run(t, contact_frame=int(round(2.5 * gi)), estimate_normal=True)
            )
        )
    res = {g.id: g for g in evaluate_gates(rows)}
    assert res["t2.falls"].status == "pass" and res["t2.mpjpe_l_mm"].status == "pass"
    assert (
        res["t3.press_rate"].status == "not_evaluated"
    )  # no detector in the compat runs: never inferred
    assert (
        res["t1.penetration_mm"].status == "not_evaluated"
        and res["t1.hand_lateral_mm"].status == "not_evaluated"
    )


SIM = ROOT / "runs/sim/open_loop_v1/bp_0/telemetry.npz"
TARGETS = ROOT / "runs/sim/clips_v1/targets.json"


@pytest.mark.skipif(not (SIM.exists() and TARGETS.exists()), reason="sim telemetry not present")
def test_sim_layout_reproduces_sim_agents_summary():
    """runs/sim/open_loop_v1/summary.md (bp_0): hand world 72.3 mm, pelvis-rel 19.8 mm, drift at contact 63.3 mm."""
    from agentic_humanoids.frames import quat_to_mat

    tg = json.loads(TARGETS.read_text())["bp_0"]
    tel = load_telemetry(SIM)
    assert tel.layout == "sim" and tel.joint_names is not None
    off = quat_to_mat(np.asarray(tg["wrist_quat_wxyz"])).T @ (
        np.asarray(tg["contact_point"]) - np.asarray(tg["wrist_pos"])
    )
    e = ee_metrics(tel, tg["contact_frame"], side=tg["side"], hand_offset_wrist=off.tolist())
    assert e["ee_err_world_at_contact_mm"] == pytest.approx(72.3, abs=0.1)
    assert e["local_err_at_contact_mm"] == pytest.approx(19.8, abs=0.1)
    assert e["root_drift_at_contact_mm"] == pytest.approx(63.3, abs=0.1)
    assert e["pelvis_frame_rotated"] is True


def test_foundation_layout_roundtrip():
    """A file following schemas.telemetry.TELEMETRY_KEYS (plus the optional body arrays) loads and evaluates."""
    T = 40
    d = {
        k: np.zeros((T,) + v[0], dtype=v[1])
        for k, v in TELEMETRY_KEYS.items()
        if v[3] or k in ("robot_body_pos", "ref_body_pos", "terminated")
    }
    d["time_s"] = np.arange(T) * 0.02
    d["robot_root_quat"][:, 0] = d["ref_root_quat"][:, 0] = 1.0
    d["robot_root_pos"][:, 2] = d["ref_root_pos"][:, 2] = 0.79
    d["robot_body_pos"][:, :, 2] = d["ref_body_pos"][:, :, 2] = 0.5
    assert validate_telemetry(d) == T
    from agentic_humanoids.eval.telemetry import from_arrays

    tel = from_arrays(d, key="f")
    ev = evaluate_run(tel)
    assert (
        tel.layout == "foundation"
        and ev["tracking"]["mpjpe_l_mm"] == 0
        and not ev["stability"]["fell"]
    )


# ---- issue 100: sim re-run check and the no_height_fix mutation (synthetic result files; the real ones come from ----
# ---- scripts/eval/regression_sim.py through run_job.sh) ----------------------------------------------------------------
def test_sim_baseline_check_and_mutation_detection(tmp_path, monkeypatch):
    from agentic_humanoids.eval import regression as rg

    good = {"mode": "baseline", "n": 14, "falls": 0, "mean_mpjpe_l_mm": 21.5}
    bad = {"mode": "no_height_fix", "n": 14, "falls": 14, "mean_mpjpe_l_mm": 80.0}
    (tmp_path / "baseline.json").write_text(json.dumps(good))
    (tmp_path / "no_height_fix.json").write_text(json.dumps(bad))
    cfg = rg.load_regression_config()
    c = dict(cfg.checks["sim_baseline_14"], result=str(tmp_path / "baseline.json"),
             mutation_results={"no_height_fix": str(tmp_path / "no_height_fix.json")})
    cfg.checks["sim_baseline_14"] = c
    monkeypatch.setattr(rg, "load_regression_config", lambda: cfg)
    assert rg.run_checks(["sim_baseline_14"])["status"] == "pass"
    res = rg.run_checks(["sim_baseline_14"], mutate="no_height_fix")
    assert res["status"] == "fail" and res["mutation_detected"] is True
    assert rg.check_sim_baseline_14(c, str(tmp_path / "missing.json"))["status"] == "skipped"
    off = rg.check_offline_baseline_14({"source": "runs/none.npz"})
    assert off["status"] == "skipped"
