"""Encoder zero corrections (real.encoder_offsets) and their wiring: capture, servo spec, deploy patch, calibration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.real.capture import dc_stance_q29, frame_from_capture, synthetic_capture
from agentic_humanoids.real.config import load_real_config
from agentic_humanoids.real.encoder_offsets import (check_standing, corrected, deploy_env_value, estimate_from_standing,
                                                    flat_foot_reading_deg, offsets_rad)

ROOT = Path(__file__).resolve().parents[2]
OFF = {"left_ankle_pitch_joint": -3.96, "right_ankle_pitch_joint": -1.34, "left_ankle_roll_joint": -0.76}


def _cfg(off=OFF):
    return load_real_config(overrides={"encoders": {"offsets_deg": dict(off)}})


def _flat_stance():
    q = dc_stance_q29()
    q[[4, 10]] += np.radians(0.57)  # the bank stance with both soles flat when the pelvis is level
    return q


def test_config_rejects_unknown_joint_and_large_offset():
    with pytest.raises(ValueError):
        _cfg({"left_ankle_pich_joint": 1.0})
    with pytest.raises(ValueError):
        _cfg({"left_ankle_pitch_joint": 9.0})


def test_raw_reading_round_trip():
    cfg = _cfg()
    true = _flat_stance()
    raw = true + offsets_rad(cfg)
    assert np.allclose(corrected(raw, cfg), true)
    v = deploy_env_value(cfg).split(",")
    assert len(v) == 29 and abs(float(v[4]) - np.radians(-3.96)) < 1e-6


def test_estimate_recovers_offsets_with_compliance():
    comp = {"left_ankle_pitch_joint": 0.061, "right_ankle_pitch_joint": 0.179}
    true = _flat_stance()
    states = []
    for tl, tr in ((0.0, -2.0), (10.0, 5.0), (20.0, 15.0)):
        tau = np.zeros(29)
        tau[4], tau[10] = tl, tr
        raw = true + offsets_rad(_cfg())
        raw[4] += np.radians(comp["left_ankle_pitch_joint"] * tl)
        raw[10] += np.radians(comp["right_ankle_pitch_joint"] * tr)
        states.append((raw, [1.0, 0, 0, 0], tau))
    r = estimate_from_standing(states, comp)
    assert r["ok"] and r["torque_removed"]
    for k, v in OFF.items():
        assert abs(r["offsets_deg"][k] - v) < 0.02
    no_tau = estimate_from_standing([s[:2] for s in states], comp)  # torque not removed: spread too large
    assert not no_tau["ok"]


def test_check_standing_gate():
    cfg = _cfg()
    raw = _flat_stance() + offsets_rad(cfg)
    assert check_standing(raw, [1.0, 0, 0, 0], np.zeros(29), cfg)["ok"]
    stale = load_real_config(overrides={"encoders": {"offsets_deg": {}}})
    c = check_standing(raw, [1.0, 0, 0, 0], np.zeros(29), stale)
    assert not c["ok"] and abs(c["residual_deg"]["left_ankle_pitch_joint"] + 3.96) < 0.02


def test_flat_feet_read_flat_after_correction():
    cfg = _cfg()
    t = flat_foot_reading_deg(corrected(_flat_stance() + offsets_rad(cfg), cfg), [1.0, 0, 0, 0])
    assert np.abs(t).max() < 0.02


def test_capture_geometry_uses_corrected_angles():
    cfg = _cfg()
    cap = synthetic_capture(cfg=cfg)
    assert not np.allclose(cap.q29, dc_stance_q29())  # it reads like the robot
    f = frame_from_capture(cap, cfg)
    assert np.allclose(f.robot.q, dc_stance_q29())
    f0 = frame_from_capture(synthetic_capture(cfg=load_real_config(overrides={"encoders": {"offsets_deg": {}}})),
                            load_real_config(overrides={"encoders": {"offsets_deg": {}}}))
    assert np.allclose(f.obs.T_world_cam.pos, f0.obs.T_world_cam.pos, atol=1e-6)


def test_servo_spec_carries_offsets():
    from agentic_humanoids.real.reach_servo import servo_spec

    n = 50
    arrays = {"joint_pos": np.zeros((n, 29)), "body_quat": np.tile([1.0, 0, 0, 0], (n, 1, 1)),
              "joint_vel": np.zeros((n, 29))}
    spec = servo_spec(arrays, None, _cfg())
    assert abs(spec["joint_offsets_rad"][4] - np.radians(-3.96)) < 1e-5


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_deploy_patch_anchors_and_idempotence():
    m = _load(ROOT / "scripts/real/deploy_patches/apply_joint_offset_patch.py")
    src = "#include <x>\n" + m._STATE + "\n" + m._CMD + "\n"
    out = m.patch(src)
    assert "Offsets()[ah_i]" in out and "q_target.at(i) + " in out
    with pytest.raises(SystemExit):
        m.patch(out)
    with pytest.raises(SystemExit):
        m.patch("#include <x>\n")


def test_calibrate_write_config(tmp_path):
    m = _load(ROOT / "scripts/real/calibrate_encoders.py")
    p = tmp_path / "c.yaml"
    p.write_text("a: 1\nencoders:\n  offsets_deg:\n    left_ankle_pitch_joint: -3.0\n  gate_deg: 0.8\n")
    m.write_config({"left_ankle_pitch_joint": -2.5, "right_ankle_pitch_joint": 0.0, "left_ankle_roll_joint": -0.7}, p)
    s = p.read_text()
    assert "left_ankle_pitch_joint: -2.5" in s and "right_ankle_pitch_joint" not in s and "gate_deg: 0.8" in s
