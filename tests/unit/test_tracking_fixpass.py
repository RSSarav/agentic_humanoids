"""CPU unit tests for the tracking fix pass: SONIC-terminations switch and num_envs (136/138), hold extension that never
cuts a motion (137), rubber_hand points / contacts / props readout and the extended telemetry/1 file (056), and the
088/089/090-from-file demo script."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentic_humanoids.tracking import reference as R
from agentic_humanoids.tracking import telemetry as T
from agentic_humanoids.tracking.clock import EXTEND_MARGIN, MIN_HOLD_S, hold_extension_due
from agentic_humanoids.tracking.config import REPO, TrackerConfig
from agentic_humanoids.tracking.launch import SONIC_TERMINATION_TERMS, config_hash, hydra_overrides

SONIC_BODIES = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
                "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
                "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"]


# ---------------------------------------------------------------- 136: terminations are a switch; 138: num_envs
def test_sonic_terminations_switch_and_num_envs():
    on = hydra_overrides(TrackerConfig(), "p.pkl", "w")
    assert "+manager_env/terminations=tracking/eval" in on and not any("train_only_terminations" in o for o in on)
    off = hydra_overrides(TrackerConfig(sonic_terminations=False), "p.pkl", "w")
    tot = [o for o in off if "train_only_terminations" in o]
    assert len(tot) == 1
    listed = tot[0].split("=", 1)[1].strip("[]").split(",")
    assert set(listed) == set(SONIC_TERMINATION_TERMS) and "time_out" not in listed  # library time_out stays
    assert {"anchor_pos", "anchor_ori_full", "ee_body_pos", "foot_pos_xyz"} <= set(listed)  # the 4 active terms
    assert "++num_envs=1" in on and "++num_envs=2" in hydra_overrides(TrackerConfig(num_envs=2), "p", "w")
    assert TrackerConfig.load(overrides={"sonic_terminations": False}).sonic_terminations is False
    with pytest.raises(ValueError):
        TrackerConfig(num_envs=0)
    with pytest.raises(ValueError):
        TrackerConfig(settle_s=-1.0)


def test_config_hash_stable_and_sensitive():
    a = TrackerConfig.load().__dict__.copy()
    assert config_hash(a) == config_hash(dict(reversed(list(a.items()))))
    assert config_hash(a) != config_hash({**a, "seed": 1})


# ---------------------------------------------------------------- 137: hold extension never cuts the motion
def _first_extension(n_motion: int, n_frames: int, rule) -> int | None:
    """Fake motion library: the cursor advances one frame per step; SONIC's time_out fires at the last frame."""
    for idx in range(n_frames):
        if rule(idx, n_motion, n_frames):
            return idx
    return None


@pytest.mark.parametrize("end_hold_s", [0.0, 0.5, 1.0, 2.0, 20.0])
def test_hold_extension_waits_for_motion_end_and_beats_library_end(end_hold_s):
    src = R.standing_reference(4.3, fps=20.0)  # 86 frames at 20 Hz
    ref = R.resample_reference(src.q, src.root_pos, src.root_quat, 20.0)
    padded = R.hold_pad(ref, max(end_hold_s, MIN_HOLD_S))  # what set_reference()/reset() install
    k = _first_extension(padded.n_motion, padded.num_frames, hold_extension_due)
    assert k is not None and padded.n_motion <= k < padded.num_frames - 1  # after the motion, before time_out
    assert padded.num_frames - padded.n_motion >= 2 * EXTEND_MARGIN


def test_old_extension_rule_cut_short_holds_new_rule_does_not():
    n_motion, n_frames = 536, 561  # 215-frame 20 Hz clip + 0.5 s pad, as the verifier described
    old = _first_extension(n_motion, n_frames, lambda i, m, f: i >= f - EXTEND_MARGIN)
    new = _first_extension(n_motion, n_frames, hold_extension_due)
    assert old == 511 < n_motion and new == n_motion


# ---------------------------------------------------------------- 056: hands, contacts, props
def test_hand_points_match_adapter_rubber_hand_offset():
    from agentic_humanoids.adapter.fk import RUBBER_HAND_OFFSET as ADAPTER

    for side in ("left", "right"):
        np.testing.assert_allclose(T.RUBBER_HAND_OFFSET[side], ADAPTER[side])
    yaw90 = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    pos = np.zeros((14, 3))
    quat = np.tile(yaw90, (14, 1))
    hp = T.hand_points(pos, quat, SONIC_BODIES)
    np.testing.assert_allclose(hp["right"], [0.003, 0.0415, 0.0], atol=1e-12)


def _fake_isaac(torch, with_contact=True):
    nb = 14
    mc = SimpleNamespace(
        robot_joint_pos=torch.arange(29, dtype=torch.float32)[None] * 0.01, joint_pos=torch.zeros(1, 29),
        robot_joint_vel=torch.zeros(1, 29), body_pos_w=torch.ones(1, nb, 3), robot_body_pos_w=torch.ones(1, nb, 3) * 2,
        body_quat_w=torch.tensor([1.0, 0, 0, 0]).repeat(1, nb, 1), robot_body_quat_w=torch.tensor([1.0, 0, 0, 0]).repeat(1, nb, 1),
        motion_start_time_steps=torch.tensor([0]), time_steps=torch.tensor([7]))
    data = SimpleNamespace(root_pos_w=torch.tensor([[1.0, 1.0, 0.76]]), root_quat_w=torch.tensor([[1.0, 0, 0, 0]]),
                           root_lin_vel_w=torch.zeros(1, 3), root_ang_vel_w=torch.zeros(1, 3))
    names = ["pelvis", "left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link"]
    f = torch.zeros(1, 5, 3)
    f[0, 1, 2] = f[0, 2, 2] = 170.0  # both feet loaded
    f[0, 4, 0] = 3.0  # right hand pushes something with 3 N
    contact = SimpleNamespace(body_names=names, data=SimpleNamespace(net_forces_w=f)) if with_contact else None
    art = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[0.004]]), joint_vel=torch.tensor([[0.1]]),
                                               root_pos_w=torch.tensor([[1.6, 0.8, 1.0]]),
                                               root_quat_w=torch.tensor([[1.0, 0, 0, 0]])))
    button = SimpleNamespace(art=art, joint_idx=0)
    box = SimpleNamespace(data=SimpleNamespace(root_state_w=torch.tensor([[2.2, 1.9, 0.1, 1.0, 0, 0, 0] + [0.0] * 6])))
    return mc, SimpleNamespace(data=data), contact, button, [("box", box)]


def test_state_reader_snapshot_with_fake_isaac_objects():
    torch = pytest.importorskip("torch")
    from agentic_humanoids.tracking.readout import StateReader

    mc, robot, contact, button, props = _fake_isaac(torch)
    origin = np.array([1.0, 1.0, 0.0])
    r = StateReader(mc, robot, contact, origin, np.arange(29), SONIC_BODIES, button=button, props=props,
                    contact_threshold_n=1.0)
    s = r.snapshot()
    assert s["ref_idx"] == 7 and s["robot_q"].shape == (29,) and abs(s["robot_q"][3] - 0.03) < 1e-6
    np.testing.assert_allclose(s["robot_root_pos"], [0.0, 0.0, 0.76], atol=1e-6)  # env origin removed
    assert s["foot_contact"].tolist() == [True, True] and s["hand_contact"].tolist() == [False, True]
    np.testing.assert_allclose(s["hand_contact_force_n"], [0.0, 3.0], atol=1e-6)
    np.testing.assert_allclose(s["right_hand_pos"], np.array([1.0, 1.0, 2.0]) + [0.0415, -0.003, 0.0], atol=1e-6)
    assert abs(s["button_travel"] - 0.004) < 1e-9 and abs(s["button_vel"] - 0.1) < 1e-7
    np.testing.assert_allclose(s["button_pose"][:3], [0.6, -0.2, 1.0], atol=1e-6)
    np.testing.assert_allclose(s["prop_pose"][0, :3], [1.2, 0.9, 0.1], atol=1e-6)
    r0 = StateReader(mc, robot, None, origin, np.arange(29), SONIC_BODIES)
    s0 = r0.snapshot()
    assert not s0["foot_contact"].any() and "button_pose" not in s0 and "prop_pose" not in s0


def test_extended_telemetry_file_is_valid_and_loads_in_eval(tmp_path):
    tel = T.Telemetry(body_names=SONIC_BODIES, segments=[{"name": "stand", "segment_id": 0}], prop_names=["box"])
    for i in range(20):
        tel.append(T.empty_row(14, time_s=0.02 * (i + 1), foot_contact=np.array([True, True]),
                               right_hand_pos=np.array([0.3, -0.2, 1.0]), button_travel=0.001 * i, button_vel=0.05,
                               button_pose=np.array([0.6, 0, 1, 1, 0, 0, 0]), prop_pose=np.zeros((1, 7))))
    p = tel.save(str(tmp_path / "telemetry.npz"))
    chk = T.validate_file(p)
    assert chk["valid"] and chk["num_steps"] == 20, chk
    d = T.load_telemetry(p)
    assert d["foot_contact"].dtype == bool and d["prop_pose"].shape == (20, 1, 7) and list(d["prop_names"]) == ["box"]
    assert d["right_hand_pos"].shape == (20, 3) and d["button_vel"].shape == (20,)
    from agentic_humanoids.eval.telemetry import load_telemetry as eval_load

    assert eval_load(p).num_frames == 20


def test_validate_file_flags_bad_files(tmp_path):
    tel = T.Telemetry(body_names=SONIC_BODIES)
    tel.append(T.empty_row(14, time_s=0.02))
    tel.append(T.empty_row(14, time_s=0.02, robot_q=np.full(29, np.nan)))
    chk = T.validate_file(tel.save(str(tmp_path / "bad.npz")))
    assert not chk["valid"] and any("increasing" in e for e in chk["errors"]) and any("robot_q" in e for e in chk["errors"])
    assert not T.validate_file(str(tmp_path / "missing.npz"))["valid"]


def _load_script():
    spec = importlib.util.spec_from_file_location("metrics_from_telemetry",
                                                  REPO / "scripts/tracking/metrics_from_telemetry.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_metrics_088_089_090_from_file_alone(tmp_path):
    """056 acceptance: eval's 088/089/090 metrics computed from a tracker telemetry file + meta only."""
    T_ = 60
    seg = {"name": "press", "segment_id": 1, "start_step": 0, "n_lead_in": 5, "n_motion": 50, "n_frames": 150,
           "contact_lib_frame": 30, "end_effector": "right_rubber_hand", "auto_hold": False}
    tel = T.Telemetry(body_names=SONIC_BODIES, segments=[seg])
    bp = np.zeros((14, 3))
    bp[:, 2] = np.linspace(0.76, 1.3, 14)
    bp[0, 2] = 0.76
    for i in range(T_):
        tel.append(T.empty_row(14, time_s=0.02 * (i + 1), segment_id=1, ref_idx=i, robot_root_pos=np.array([0, 0, 0.76]),
                               ref_root_pos=np.array([0, 0, 0.76]), robot_body_pos=bp, ref_body_pos=bp))
    p = tel.save(str(tmp_path / "telemetry.npz"), meta={
        "button": {"face_xyz": [0.5, -0.2, 1.1], "yaw": 0.0},
        "rubber_hand_offset": {k: v.tolist() for k, v in T.RUBBER_HAND_OFFSET.items()}})
    r = _load_script().metrics_from_file(p, "press")
    assert r["segment"] == "press" and r["contact_row"] == 30
    assert r["tracking_088"]["mpjpe_l_mm"] == 0.0 and r["stability_090"]["fell"] is False
    assert r["ee_089"] is not None and r["ee_089"]["target_source"] and r["telemetry_checks"]["valid"]
    json.dumps(r)  # JSON-serialisable


def test_demo_script_cli_writes_json(tmp_path):
    tel = T.Telemetry(body_names=SONIC_BODIES)
    for i in range(10):
        tel.append(T.empty_row(14, time_s=0.02 * (i + 1)))
    p = tel.save(str(tmp_path / "t.npz"))
    out = tmp_path / "m.json"
    r = _load_script().main([p, "--out", str(out)])
    assert Path(out).exists() and r["ee_089"] is None and r["contact_row"] is None
