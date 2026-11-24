"""Unit tests for sim: ButtonDetector (085), placement helper (060.1), URDF generation (064), config, analysis.

Run: .envs/sonic/bin/python -m pytest tests/unit/test_sim_detector_placement.py -q
"""
import numpy as np
import pytest

from agentic_humanoids.sim.analysis import analyze_run, synthetic_target, synthetic_telemetry
from agentic_humanoids.sim.button_urdf import build_button_urdf
from agentic_humanoids.sim.config import ButtonSceneConfig
from agentic_humanoids.sim.detector import ButtonDetector, SimState
from agentic_humanoids.sim.placement import (
    place_button_from_hand_vertices,
    quat_wxyz_to_matrix,
    transform_points,
    yaw_quat_wxyz,
)

BTN = np.zeros(3)


def _run(trace, hand="right_wrist_yaw_link", other_xyz=(-0.4, 0, 0), hand_xyz=(0.02, 0, 0), cfg=None):
    det = ButtonDetector(cfg)
    for k, tr in enumerate(trace):
        st = det.update(SimState(k, tr, BTN, ["torso_link", hand], np.array([other_xyz, hand_xyz])))
    return st, det


def test_standing_10s_no_false_positive():
    st, _ = _run([0.0] * 500, hand_xyz=(0.5, 0.2, -0.3))  # 10 s at 50 Hz, hand far away
    assert not st.pressed and st.first_press_step == -1


def test_true_positive_hand():
    st, det = _run([0, 0, 0.006, 0.008, 0.01, 0.01])
    assert st.pressed and st.first_press_step == 2 and st.activating_body == "right_wrist_yaw_link"
    assert det.result()["success"] and det.result()["max_depression_m"] == pytest.approx(0.01)


def test_needs_three_consecutive_steps():
    st, _ = _run([0.006, 0.006, 0.0, 0.006, 0.006, 0.0])
    assert not st.pressed
    st, _ = _run([0.006, 0.006, 0.006])
    assert st.pressed


def test_torso_press_not_success_and_attributed():
    st, _ = _run([0.008] * 10, hand_xyz=(0.5, 0, 0), other_xyz=(0.03, 0, 0))
    assert not st.pressed and st.max_travel_m == pytest.approx(0.008) and st.activating_body == "torso_link"


def test_hand_marker_counts_for_owner():
    det = ButtonDetector()
    for k in range(4):
        st = det.update(SimState(k, 0.007, BTN, ["right_wrist_yaw_link"], np.array([[0.2, 0, 0]]),
                                 {"tip": np.array([0.01, 0, 0])}, {"tip": "right_wrist_yaw_link"}))
    assert st.pressed and st.min_hand_dist_m == pytest.approx(0.01)


def test_reset_clears_state():
    st, det = _run([0.01] * 5)
    assert st.pressed
    det.reset()
    assert det.result()["success"] is False


def test_placement_contact_point_within_1mm_for_synthetic_reference():
    rng = np.random.default_rng(0)
    local = rng.uniform(-0.05, 0.05, (500, 3)) + np.array([0.1, 0.0, 0.0])  # wrist-frame hand cloud
    wp, yaw_body = np.array([1.2, 0.3, 0.95]), 0.4
    wq = yaw_quat_wxyz(yaw_body)
    V = transform_points(local, wp, wq)
    for yaw in (0.0, 0.3, -0.5):
        p = place_button_from_hand_vertices(V, yaw, penetration_m=0.0075, patch_depth_m=0.01)
        n = p.press_dir
        # front-most hand point is exactly penetration past the face, along the press direction
        assert V.dot(n).max() - p.face_center.dot(n) == pytest.approx(0.0075, abs=1e-6)
        # lateral position = contact-patch centroid within 1 mm
        lateral = (p.face_center - p.contact_point) - n * ((p.face_center - p.contact_point) @ n)
        assert np.linalg.norm(lateral) < 1e-3


def test_quat_matrix_roundtrip():
    R = quat_wxyz_to_matrix(yaw_quat_wxyz(np.pi / 2))
    assert np.allclose(R @ np.array([1, 0, 0]), [0, 1, 0], atol=1e-9)


def test_urdf_has_prismatic_spring_joint_and_wall():
    cfg = ButtonSceneConfig()
    xml = build_button_urdf(cfg)
    assert xml.count("<link") == 2 and 'type="prismatic"' in xml
    assert f'upper="{cfg.button.travel_m}"' in xml


def test_config_validation_travel_vs_protrusion():
    with pytest.raises(ValueError):
        ButtonSceneConfig(button={"travel_m": 0.02, "protrusion_m": 0.015})


def test_config_yaml_loads():
    cfg = ButtonSceneConfig.from_yaml()
    assert cfg.detector.press_threshold_m == 0.005 and cfg.button.radius_m == 0.04


def test_analysis_perfect_tracking_presses_with_zero_error():
    r = analyze_run(synthetic_telemetry(), synthetic_target())
    assert r["pressed"] and r["hand_world_err_m"] == pytest.approx(0) and r["pelvis_drift_m"] == pytest.approx(0)
    r2 = analyze_run(synthetic_telemetry(press=False), synthetic_target())
    assert not r2["pressed"]


def test_analysis_drift_is_reported():
    tel = synthetic_telemetry()
    tel["bodies_pos"] = tel["bodies_pos"] + np.array([0.2, 0, 0])  # robot shifted 0.2 m in x
    tel["root_pos"] = tel["root_pos"] + np.array([0.2, 0, 0])
    r = analyze_run(tel, synthetic_target())
    assert r["pelvis_drift_m"] == pytest.approx(0.2) and r["hand_world_err_m"] == pytest.approx(0.2)
    assert r["hand_pelvis_rel_err_m"] == pytest.approx(0.0, abs=1e-9)


class _StubFK:
    """Wrists 0.3 m ahead of the pelvis, 0.2 m to the side, identity rotation (stands in for SonicFK)."""

    def link_pose(self, link, dof29, root_pos, root_quat_wxyz):
        return np.asarray(root_pos) + [0.3, -0.2 if link.startswith("right") else 0.2, 0.3], np.eye(3)


def test_commanded_penetration_comes_from_the_placement_config():
    from agentic_humanoids.sim.motion_prep import dc_to_sonic_arrays, derive_button_target

    arr = dc_to_sonic_arrays({"joints": np.zeros((4, 27)), "root": np.array([[1, 0, 0, 0, 0, 0, 0.74]] * 4)})
    dc = {"target": np.array([0.35, -0.2, 1.1]), "grab_idx": 2}
    base = ButtonSceneConfig()
    deep = base.model_copy(update={"placement": base.placement.model_copy(update={"penetration_m": 0.02})})
    t0, t1 = derive_button_target(dc, arr, _StubFK(), base), derive_button_target(dc, arr, _StubFK(), deep)
    assert t0["penetration_m"] == pytest.approx(0.0075) and t1["penetration_m"] == pytest.approx(0.02)
    # deeper commanded penetration moves the button face 12.5 mm toward the hand along the wall normal
    assert np.linalg.norm(np.subtract(t1["button_face_center"], t0["button_face_center"])) == pytest.approx(0.0125)
    tel = synthetic_telemetry()
    assert analyze_run(tel, synthetic_target(0.02))["commanded_penetration_mm"] == pytest.approx(20.0)
    assert analyze_run(tel, t1 | {"contact_frame": 5})["commanded_penetration_mm"] == pytest.approx(20.0)
    assert analyze_run(tel, synthetic_target())["commanded_penetration_mm"] is None   # not recorded -> None
