"""Unit tests for eval metrics (issues 088-091): synthetic cases with known answers."""

import numpy as np
import pytest

from agentic_humanoids.eval import metrics as M
from agentic_humanoids.eval.config import EeCfg, StabilityCfg
from agentic_humanoids.eval.telemetry import (
    Telemetry,
    _as_sim_dict,
    _mj_perm,
    from_arrays,
    synthetic_telemetry,
)
from agentic_humanoids.frames import quat_from_axis_angle
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, G1_JOINT_NAMES_IL

RW = "right_wrist_yaw_link"


def _quat(axis, ang):
    return quat_from_axis_angle(axis, ang)


# ---- 088 tracking ----------------------------------------------------------------------------------------------------
def test_zero_error_on_identical():
    m = M.tracking_metrics(synthetic_telemetry(T=30))
    assert m["mpjpe_l_mm"] == 0 and m["mpjpe_g_mm"] == 0 and m["mpjpe_pa_mm"] < 1e-6
    assert m["vel_dist_mm_per_frame"] == 0 and m["accel_dist_mm_per_frame2"] == 0


def test_constant_shift_g_only():
    tel = synthetic_telemetry(T=10)
    tel.body_pos[:, :, 0] += 0.010  # every body 10 mm in x
    m = M.tracking_metrics(tel)
    assert m["mpjpe_g_mm"] == pytest.approx(10.0, abs=1e-9)
    assert m["mpjpe_l_mm"] == pytest.approx(0.0, abs=1e-9)
    assert m["mpjpe_pa_mm"] < 1e-6


def test_pa_invariant_to_rotation_and_scale():
    tel = synthetic_telemetry(T=5)
    c = tel.body_pos[:, :1]
    th = 0.6
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    tel.body_pos = 1.3 * (tel.body_pos - c) @ R.T + c + 0.2
    m = M.tracking_metrics(tel)
    assert m["mpjpe_pa_mm"] < 1e-6
    assert m["mpjpe_l_mm"] > 10  # but local error is not rotation invariant


def test_known_single_body_offset_values():
    tel = synthetic_telemetry(T=10)
    tel.body_pos[:, 13, 1] += 0.014  # right wrist 14 mm
    m = M.tracking_metrics(tel)
    assert m["mpjpe_g_mm"] == pytest.approx(14.0 / 14, abs=1e-9)  # mean over 14 bodies
    assert m["mpjpe_l_vr_3points_mm"] == pytest.approx(
        14.0 / 3, abs=1e-9
    )  # torso-rooted subset of 3
    assert m["per_body_mpjpe_l_mm"]["right_wrist_yaw_link"] == pytest.approx(14.0)
    assert m["mpjpe_l_median_mm"] == pytest.approx(1.0) and m["mpjpe_l_max_mm"] == pytest.approx(
        1.0
    )


def test_per_joint_rms_has_29_and_values():
    tel = synthetic_telemetry(T=10)
    tel.q[:, 3] = 0.1
    m = M.tracking_metrics(tel)
    assert len(m["per_joint_rms_rad"]) == 29
    assert m["per_joint_rms_rad"][G1_JOINT_NAMES[3]] == pytest.approx(0.1)
    assert sum(v > 0 for v in m["per_joint_rms_rad"].values()) == 1


def test_valid_mask_and_until_terminated():
    tel = synthetic_telemetry(T=20)
    tel.body_pos[10:, :, 0] += 0.1
    tel.valid[10:] = False
    assert M.tracking_metrics(tel)["mpjpe_g_mm"] == 0
    assert M.tracking_metrics(tel, frames="all")["n_frames"] == 20
    assert M.tracking_metrics(tel, frames="all")["mpjpe_g_mm"] == pytest.approx(50.0)


def test_per_phase_partitions_frames():
    tel = synthetic_telemetry(T=100)
    phases = [
        ("approach", 0, 20),
        ("reach", 20, 40),
        ("contact", 40, 60),
    ]  # at 20 Hz -> 50, 100, 150 frames
    m = M.tracking_metrics(tel, phases=phases, phase_fps=20.0)
    assert sum(p["n_frames"] for p in m["per_phase"].values()) == m["n_frames"] == 100
    assert {k: v["n_frames"] for k, v in m["per_phase"].items()} == {
        "approach": 49,
        "reach": 50,
        "contact": 1,
    }  # frames 1..100


def test_joint_order_permutation():
    assert _mj_perm(list(G1_JOINT_NAMES)) is None
    perm = _mj_perm(list(G1_JOINT_NAMES_IL))
    assert [G1_JOINT_NAMES_IL[i] for i in perm] == list(G1_JOINT_NAMES)
    with pytest.raises(ValueError):
        _mj_perm(["a", "b"])


def test_sim_dict_roundtrip():
    tel = synthetic_telemetry(T=7)
    back = from_arrays(_as_sim_dict(tel))
    assert (
        back.layout == "sim" and back.num_frames == 7 and np.allclose(back.body_pos, tel.body_pos)
    )


def test_api2_mpjpe_l_is_pelvis_frame_not_sonic():
    """API-2's recorder has no reference root, so the api2 row poses the reference at the measured pelvis pose: a pelvis
    tilt with exact joints costs 0 there and every recorder row counts. API-2's own ``mpjpe_l_mm`` is
    ``tracking.telemetry.mpjpe_l`` on the tracker's record (the reference at its own root, translation-only root
    subtraction: SONIC's ``mpjpe_l``): it counts the tilt and leaves out each segment's lead-in and end-hold rows. This
    module's 088 metric gives the same value on those rows when the layout records the reference root; mpjpe_pa ignores
    the tilt."""
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
    from agentic_humanoids.eval.telemetry import SONIC_BODY_NAMES, synthetic_api2_arrays
    from agentic_humanoids.tracking.telemetry import mpjpe_l

    T, th = 20, np.radians(2.0)
    a = synthetic_api2_arrays(T=T)
    a["root_quat"] = np.tile([np.cos(th / 2), 0.0, np.sin(th / 2), 0.0], (T, 1))  # robot pelvis pitched 2 deg
    row = M.telemetry_row(from_arrays(a))
    assert row["mpjpe_l_mm"] == 0.0 and row["n_frames"] == T and row["mpjpe_pa_mm"] == pytest.approx(0.0, abs=1e-6)
    idx = [list(BODY_NAMES).index(n) for n in SONIC_BODY_NAMES]  # 14 bodies in SONIC order
    rob = fk_bodies(a["q"], a["root_pos"], a["root_quat"])[0][:, idx]
    ref = fk_bodies(a["q_ref"], a["root_pos"], np.tile([1.0, 0.0, 0.0, 0.0], (T, 1)))[0][:, idx]  # upright reference root
    rel = ref[0] - ref[0, :1]  # pelvis-relative bodies; the robot's are the same, rotated
    rot = np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]])
    err = rel @ (rot - np.eye(3)).T  # per-body error of a motion row
    want = float(np.linalg.norm(err, axis=1).mean()) * 1000.0
    assert want > 5.0
    # the tracker's record, one segment: rows 0-4 lead-in blend, 5-14 motion, 15-19 end-hold pad; the right wrist is
    # 50 mm off in the lead-in and end-hold rows only
    w = SONIC_BODY_NAMES.index("right_wrist_yaw_link")
    off = np.zeros((T, 14, 3))
    off[:5, w, 0] = off[15:, w, 0] = 0.05
    trk = {"segment_id": np.zeros(T, int), "ref_idx": np.arange(T), "terminated": np.zeros(T, bool), "ref_body_pos": ref,
           "robot_body_pos": rob + off, "segments": [{"segment_id": 0, "n_lead_in": 5, "n_motion": 15}]}
    assert mpjpe_l(trk) == pytest.approx(want, rel=1e-9)  # tilt counted, lead-in and end-hold rows left out
    lead = float(np.linalg.norm(err + off[0], axis=1).mean()) * 1000.0
    assert mpjpe_l(trk, skip_lead_in=False) == pytest.approx((5 * lead + 10 * want) / 15, rel=1e-9) and lead > want
    sonic = synthetic_telemetry(T=10)  # this module's metric on a layout with the reference root, the motion rows
    sonic.body_pos, sonic.ref_body_pos = rob[5:15], ref[5:15]
    m = M.tracking_metrics(sonic)
    assert m["mpjpe_l_mm"] == pytest.approx(mpjpe_l(trk), rel=1e-9) and m["n_frames"] == 10
    assert m["mpjpe_pa_mm"] == pytest.approx(0.0, abs=1e-6)


# ---- 089 end effector ------------------------------------------------------------------------------------------------
def _tel_with_hand_motion(T=60):
    tel = synthetic_telemetry(T=T)
    x = np.linspace(0, 0.2, T)
    tel.body_pos[:, 13, 0] += x
    tel.ref_body_pos[:, 13, 0] += x
    return tel


def test_pure_drift_vs_pure_local():
    tel = synthetic_telemetry(T=40)
    tel.root_pos[:, 0] += 0.3
    tel.body_pos[:, :, 0] += 0.3
    r = M.ee_metrics(tel, 20)
    assert r["ee_err_world_at_contact_mm"] == pytest.approx(300.0)
    assert r["ee_err_pelvis_at_contact_mm"] == pytest.approx(0.0, abs=1e-6)
    assert r["root_drift_at_contact_mm"] == pytest.approx(300.0)
    tel2 = synthetic_telemetry(T=40)
    tel2.body_pos[:, 13, 2] += 0.020  # only the hand, 20 mm
    r2 = M.ee_metrics(tel2, 20)
    assert r2["ee_err_world_at_contact_mm"] == pytest.approx(20.0)
    assert r2["ee_err_pelvis_at_contact_mm"] == pytest.approx(20.0)
    assert r2["root_drift_at_contact_mm"] == pytest.approx(0.0, abs=1e-9)


def test_decomposition_identity_with_given_target():
    rng = np.random.default_rng(1)
    tel = synthetic_telemetry(T=40)
    tel.root_pos += rng.normal(scale=0.05, size=tel.root_pos.shape)
    tel.body_pos += rng.normal(scale=0.01, size=tel.body_pos.shape)
    tel.ref_body_pos[:, 13] += 0.003
    r = M.ee_metrics(tel, 15, target_world=[0.3, -0.2, 0.9])
    assert r["target_source"] == "given" and r["decomposition_residual_mm"] < 1e-9
    d = r["decomposition"]
    assert np.allclose(np.add.reduce([d["drift"], d["local"], d["gen"]]), d["e_world"], atol=1e-12)


def test_closed_loop_reanchored_reference_pelvis_differs_from_robot_start():
    """Reference pelvis offset from the robot start (re-anchored segment): world error vs the given target is still exact."""
    tel = synthetic_telemetry(T=40)
    tel.ref_root_pos += np.array([1.0, 2.0, 0.0])
    tel.ref_body_pos += np.array([1.0, 2.0, 0.0])
    tgt = tel.body(RW)[20] + np.array(
        [0.0, 0.0, 0.015]
    )  # robot hand 15 mm below the requested target
    tel.ref_body_pos[:, 13] = tel.body(RW) + np.array(
        [1.0, 2.0, 0.015]
    )  # re-anchored reference reaches the target
    r = M.ee_metrics(tel, 20, target_world=tgt)
    assert r["ee_err_world_at_contact_mm"] == pytest.approx(15.0)
    assert r["gen_err_at_contact_mm"] > 1000  # reference lives elsewhere: reported, not hidden
    assert r["decomposition_residual_mm"] < 1e-9


def test_pelvis_frame_rotation_changes_value_with_yaw():
    tel = synthetic_telemetry(T=30)
    q = _quat([0, 0, 1], np.deg2rad(10))
    tel.root_quat[:] = q  # robot pelvis yawed 10 deg, reference not; hands identical in world
    r = M.ee_metrics(tel, 15)
    assert r["pelvis_frame_rotated"] and r["local_err_at_contact_mm"] == pytest.approx(0, abs=1e-9)
    assert r["ee_err_pelvis_at_contact_mm"] > 10  # same world hand, different pelvis frame
    assert r["root_yaw_diff_at_contact_deg"] == pytest.approx(10.0, abs=1e-6)


def test_normal_split_signs_and_underreach():
    tel = synthetic_telemetry(T=40)
    tel.body_pos[:, 13, 0] -= 0.010  # robot hand 10 mm short along +x
    r = M.ee_metrics(tel, 20, press_normal=[1, 0, 0])
    assert r["local_along_normal_mm"] == pytest.approx(-10.0)
    assert r["underreach_at_contact_mm"] == pytest.approx(10.0)
    assert r["local_lateral_mm"] == pytest.approx(0.0, abs=1e-9)
    tel.body_pos[:, 13, 0] += 0.020  # now 10 mm past
    r = M.ee_metrics(tel, 20, press_normal=[1, 0, 0])
    assert r["underreach_at_contact_mm"] == 0.0 and r["local_along_normal_mm"] == pytest.approx(
        10.0
    )


def test_min_dist_and_time_offset():
    tel = _tel_with_hand_motion(60)
    tgt = tel.body(RW)[30] + [0.0, 0.0, 0.004]  # robot passes within 4 mm at row 30 (frame 31)
    r = M.ee_metrics(tel, 40, target_world=tgt, interaction=(20, 50))
    assert r["min_dist_to_target_mm"] == pytest.approx(4.0, abs=1.0)
    assert r["contact_time_offset_s"] == pytest.approx((30 - 39) * 0.02, abs=0.02)


def test_contact_not_reached_and_dwell():
    tel = _tel_with_hand_motion(30)
    assert M.ee_metrics(tel, 99) == {"reached_contact": False, "hand_link": RW}
    tel2 = synthetic_telemetry(T=100)
    tel2.ref_body_pos[40:, 13, 0] += 0.5  # reference hand leaves its contact pose at row 40
    assert M.ee_metrics(tel2, 11)["ref_dwell_s"] == pytest.approx((40 - 10) / 50)


def test_dwell_scatter_and_drift_since_start():
    tel = synthetic_telemetry(T=60)
    tel.body_pos[20:40:2, 13, 0] += 0.010  # hand jitters 10 mm every other step
    ramp = np.linspace(0, 0.12, 60)
    tel.root_pos[:, 0] += ramp  # the whole robot translates: pelvis-relative error is unaffected
    tel.body_pos[:, :, 0] += ramp[:, None]
    r = M.ee_metrics(tel, 21, cfg=EeCfg(dwell_s=0.3))
    assert (
        4.5 < r["local_err_std_dwell_mm"] < 5.5
    )  # 8 of 15 rows at +10 mm: std = 10*sqrt(p(1-p)) ~ 5 mm
    assert r["drift_since_start_mm"] == pytest.approx(0.12 * 20 / 59 * 1000, rel=1e-6)


def test_hand_offset_needs_quaternions_and_applies():
    tel = synthetic_telemetry(T=30)
    tel.body_pos[:, 13, 0] += 0.010
    r = M.ee_metrics(
        tel, 10, hand_offset_wrist=[0.1, 0, 0]
    )  # identity wrist rotation: offset cancels in the error
    assert r["ee_err_world_at_contact_mm"] == pytest.approx(10.0)
    tel.body_quat = None
    with pytest.raises(ValueError):
        M.ee_metrics(tel, 10, hand_offset_wrist=[0.1, 0, 0])


# ---- 090 stability ---------------------------------------------------------------------------------------------------
def test_standing_does_not_fall():
    s = M.stability_metrics(synthetic_telemetry(T=200))
    assert (
        not s["fell"]
        and s["fall_time_s"] is None
        and s["foot_slip_m"] == 0
        and s["unintended_steps"] == 0
    )
    assert s["max_tilt_deg"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("row", [30, 77, 150])
def test_fall_time_within_one_frame(row):
    tel = synthetic_telemetry(T=200)
    tel.root_pos[row:, 2] = 0.30
    s = M.stability_metrics(tel)
    assert s["fell"] and abs(s["fall_time_s"] - row * 0.02) <= 0.02 + 1e-9


def test_short_dip_below_hold_is_not_a_fall():
    tel = synthetic_telemetry(T=100)
    tel.root_pos[40:50, 2] = 0.3  # 10 samples = 0.2 s: not strictly longer than fall_hold_s
    assert not M.stability_metrics(tel)["fell"]
    tel.root_pos[40:51, 2] = 0.3
    assert M.stability_metrics(tel)["fell"]


def test_tilt_ramp_fall_and_threshold_config():
    tel = synthetic_telemetry(T=300)
    ang = np.linspace(0, np.deg2rad(80), 300)
    tel.root_quat = np.stack([_quat([0, 1, 0], a) for a in ang])
    s = M.stability_metrics(tel)
    row = int(np.searchsorted(np.rad2deg(ang), 45.0))
    assert s["fell"] and abs(s["fall_time_s"] - row * 0.02) <= 0.02 + 1e-9
    assert s["max_tilt_deg"] == pytest.approx(80.0, abs=1e-3)
    assert not M.stability_metrics(tel, StabilityCfg(fall_tilt_deg=85.0))["fell"]


def test_terminated_early_reported_separately_and_rows_cut():
    tel = synthetic_telemetry(T=100)
    tel.terminated[30:] = True
    tel.root_pos[40:, 2] = 0.2  # after the first terminated row: ignored
    s = M.stability_metrics(tel)
    assert s["terminated_early"] and not s["fell"]
    assert (
        M.flatten_metrics(M.evaluate_run(tel))["fell_int"] == 1
    )  # but the gate metric counts the termination


def test_in_place_step_and_slow_slide():
    tel = synthetic_telemetry(T=200)
    # robot lifts the left foot 8 cm for 20 samples while the reference stands: one unintended step
    tel.body_pos[50:70, 3, 2] += 0.08
    s = M.stability_metrics(tel)
    assert s["unintended_steps"] == 1 and s["per_foot"]["left"]["steps"] == 1
    # slow slide of the right foot by 5 cm total while planted: counted as slip, not a step
    tel2 = synthetic_telemetry(T=200)
    tel2.body_pos[:, 6, 0] += np.linspace(0, 0.05, 200)
    s2 = M.stability_metrics(tel2)
    assert s2["foot_slip_m"] == pytest.approx(0.05, abs=1e-6) and s2["unintended_steps"] == 0


# ---- 091 jitter ------------------------------------------------------------------------------------------------------
def test_hf_ratio_and_jerk_analytic():
    t = np.arange(2000) / 50.0
    lo = 0.1 * np.sin(2 * np.pi * 0.5 * t)[:, None]
    hi = 0.1 * np.sin(2 * np.pi * 10.0 * t)[:, None]
    assert M._welch_hf_ratio(lo, 50.0, 5.0, 128) < 0.01
    assert M._welch_hf_ratio(hi, 50.0, 5.0, 128) > 0.95
    from agentic_humanoids.eval.config import JitterCfg

    g = M._group_stats(lo, 50.0, JitterCfg())
    assert g["jerk_rms"] == pytest.approx(0.1 * (np.pi) ** 3 / np.sqrt(2), rel=0.02)


def test_constant_signal_zero_and_fd_check():
    from agentic_humanoids.eval.config import JitterCfg

    g = M._group_stats(np.full((100, 3), 0.7), 50.0, JitterCfg())
    assert g["jerk_rms"] == pytest.approx(0.0, abs=1e-6) and g["hf_ratio"] == 0.0
    t = np.arange(400) / 50.0
    q = (0.02 * t**3)[:, None]  # cubic: third derivative = 0.12 exactly, SG order 4 recovers it
    assert M._group_stats(q, 50.0, JitterCfg())["jerk_rms"] == pytest.approx(0.12, rel=1e-6)
    fd = np.diff(q[:, 0], 3) / 0.02**3
    assert np.sqrt((fd**2).mean()) == pytest.approx(0.12, rel=1e-6)


def test_ratio_and_max_speed():
    t = np.arange(0, 20, 0.02)
    q = np.stack([np.sin(2 * np.pi * 1.0 * t)] * 3, axis=1)
    assert M.jitter_ratio(q, 0.02) == pytest.approx(2 * np.pi, rel=0.02)
    assert M.jitter_ratio(np.zeros((10, 2)), 0.02) == 0.0
    assert M.max_joint_speed(q, 0.02) == pytest.approx(2 * np.pi, rel=0.01)


def test_jitter_added_nonnegative_for_noisy_robot_and_groups():
    rng = np.random.default_rng(0)
    tel = synthetic_telemetry(T=400)
    tel.q = tel.q + rng.normal(scale=0.01, size=tel.q.shape)
    j = M.jitter_metrics(tel)
    assert set(j["groups"]) == {"legs", "waist", "left_arm", "right_arm", "all"}
    assert (
        j["groups"]["all"]["jitter_added_jerk_rms"] > 0
        and j["groups"]["all"]["jitter_added_hf_ratio"] > 0.3
    )
    assert j["groups"]["legs"]["jerk_rms_ref"] == pytest.approx(0, abs=1e-9)


def test_joint_groups_match_names():
    names = list(G1_JOINT_NAMES)
    assert all("hip" in n or "knee" in n or "ankle" in n for n in names[M.JOINT_GROUPS["legs"]])
    assert all(n.startswith("waist") for n in names[M.JOINT_GROUPS["waist"]])
    assert all(
        n.startswith("left") and ("shoulder" in n or "elbow" in n or "wrist" in n)
        for n in names[M.JOINT_GROUPS["left_arm"]]
    )
    assert all(
        n.startswith("right") and ("shoulder" in n or "elbow" in n or "wrist" in n)
        for n in names[M.JOINT_GROUPS["right_arm"]]
    )


def test_reference_limit_violation_detected():
    tel = synthetic_telemetry(T=20)
    tel.q_ref[5:8, 18] = 10.0
    r = M.reference_quality(tel)
    assert r["ref_joint_limit_violations"] == 3 and r["ref_max_limit_violation_rad"] > 1


# ---- one-call evaluation ---------------------------------------------------------------------------------------------
def test_evaluate_flatten_execution_metrics():
    tel = _tel_with_hand_motion(80)
    ev = M.evaluate_run(tel, contact_frame=40, estimate_normal=True)
    assert ev["ee"]["press_normal_is_proxy"] and ev["ee"]["press_normal"][0] == pytest.approx(1.0)
    row = M.flatten_metrics(ev, {"pressed": True, "commanded_penetration_mm": 15.0})
    assert row["pressed_int"] == 1 and row["fell_int"] == 0 and "ee_err_world_at_contact_mm" in row
    assert "ref_lateral_err_mm" not in row  # no real target given -> not computed
    em = M.to_execution_metrics(ev)
    assert set(em) == {
        "mpjpe_l_mm",
        "mpjpe_g_mm",
        "ee_err_world_mm_at_contact",
        "ee_err_pelvis_mm",
        "min_ee_target_dist_mm",
        "fell",
        "duration_s",
    }
    from agentic_humanoids.schemas import ExecutionResult

    ExecutionResult(
        request_id="r", skill_id="press_button", status="SUCCEEDED", metrics=em
    )  # schema accepts our keys


def test_telemetry_dataclass_helpers():
    tel = synthetic_telemetry(T=5)
    assert isinstance(tel, Telemetry) and tel.hz == 50.0
    r, g = tel.tracked14()
    assert r.shape == (5, 14, 3) and np.allclose(r, g)
