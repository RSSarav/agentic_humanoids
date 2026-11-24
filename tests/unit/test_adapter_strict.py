"""Strict 27+zeros contract (binding user decision "adapter strict"): waist roll/pitch (MuJoCo idx 13, 14) must be zero,
joint names must match, a mapping report is produced, and non-zero-waist inputs are rejected unless the arm re-IK
policy is chosen. Includes the reproduction from internal/results/approval_adapter.md (Known issue 1).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.adapter.blend import blend_from_state
from agentic_humanoids.adapter.config import load_adapter_config
from agentic_humanoids.adapter.export_sonic import export_motionlib
from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies, fk_positions
from agentic_humanoids.adapter.import_dc import import_dc_dict
from agentic_humanoids.adapter.joint_map import (
    DC_JOINT_NAMES,
    WAIST_FIXED_JOINTS,
    JointMapError,
    map_27_to_29,
    map_29_to_27,
)
from agentic_humanoids.adapter.strict import (
    ARM_JOINTS,
    WAIST_IDX,
    WaistNonZeroError,
    _rotvec,
    apply_waist_policy,
    enforce_strict,
    mapping_report,
    reik_arms,
)
from agentic_humanoids.adapter.validate import validate, validate_arrays
from agentic_humanoids.common.config import ConfigError
from agentic_humanoids.common.errors import AHError
from agentic_humanoids.schemas import CanonicalMotion, load_npz, save_npz
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

REPO = Path(__file__).resolve().parents[2]
HANDS = ["left_rubber_hand", "right_rubber_hand"]


def _waisty(t=40, roll=0.3, pitch=-0.2):
    q = np.zeros((t, 29))
    q[:, 13], q[:, 14] = roll, pitch
    return q


def _reach_pose(t=6):
    """Both arms bent and forward (reachable with the waist at zero)."""
    q = np.zeros((t, 29))
    q[:, G1_JOINT_NAMES.index("right_shoulder_pitch_joint")] = -0.6
    q[:, G1_JOINT_NAMES.index("left_shoulder_pitch_joint")] = -0.3
    q[:, G1_JOINT_NAMES.index("left_elbow_joint")] = 0.3
    q[:, G1_JOINT_NAMES.index("right_wrist_roll_joint")] = 0.2
    return q


def _hands_pelvis(q):
    n = len(q)
    return fk_positions(q, np.zeros((n, 3)), np.tile([1.0, 0, 0, 0], (n, 1)), HANDS)


# ------------------------------------------------------------------ constants / names
def test_waist_indices_are_13_14_by_name():
    assert WAIST_IDX == (13, 14)
    assert tuple(G1_JOINT_NAMES[i] for i in WAIST_IDX) == WAIST_FIXED_JOINTS
    assert all(len(v) == 7 for v in ARM_JOINTS.values())
    assert set(DC_JOINT_NAMES) | set(WAIST_FIXED_JOINTS) == set(G1_JOINT_NAMES)


# ------------------------------------------------------------------ approval_adapter.md reproduction
def test_reproduction_map_29_to_27_rejects_nonzero_waist():
    """approval_adapter.md: map_29_to_27 on q (40,29) with roll 0.3 / pitch -0.2 used to return (40,27) silently."""
    with pytest.raises(WaistNonZeroError) as ei:
        map_29_to_27(_waisty())
    e = ei.value
    assert isinstance(e, JointMapError) and isinstance(e, AHError)
    d = e.info.detail
    assert e.code.value == "INVALID_REQUEST" and e.info.stage == "adapter.strict" and e.info.retryable is False
    assert d["reason"] == "waist_nonzero" and d["policy"] == "reject" and d["frames"] == 40
    assert d["waist_max_abs_rad"] == {"waist_roll_joint": 0.3, "waist_pitch_joint": 0.2}
    assert d["first_frames"] == [0, 1, 2, 3, 4] and "arm_reik" in d["hint"]
    back = AHError.from_json(e.to_json())  # structured: crosses a module boundary as JSON
    assert back.info.detail["reason"] == "waist_nonzero"


def test_reproduction_validate_rejects_nonzero_waist():
    """approval_adapter.md: validate() on standing(40) with the same waist gave passed=True, codes()=set()."""
    m = CanonicalMotion.standing(40)
    rep = validate(m.copy(q=_waisty().astype(np.float32)))
    assert rep.passed is False and rep.codes() == {"WAIST_NONZERO"}
    (i,) = rep.errors
    assert i.joints == list(WAIST_FIXED_JOINTS) and i.count == 40 and i.max_value == pytest.approx(0.3)
    assert rep.mapping["waist_zero"] is False and rep.mapping["waist_policy"] == "violated"
    assert rep.mapping["waist_nonzero_frames"] == 40 and rep.mapping["joint_names_match"] is True


def test_zero_waist_passes_with_mapping_report_attached(tmp_path):
    rep, m = validate(CanonicalMotion.standing(40), attach=True)
    assert rep.passed and rep.codes() == set()
    mp = m.validation["mapping"]
    assert mp["contract"] == "27+zeros" and mp["waist_idx"] == [13, 14] and mp["waist_policy"] == "zero"
    assert mp["joint_names_match"] and mp["joint_order_matches"] and mp["names_missing"] == mp["names_unexpected"] == []
    json.dumps(mp)  # JSON-safe (embedded in the npz metadata)
    save_npz(m, tmp_path / "m.npz")
    assert load_npz(tmp_path / "m.npz").validation["mapping"] == mp


def test_waist_tolerance_is_configurable_and_single_frames_are_caught():
    m = CanonicalMotion.standing(30)
    q = m.q.copy()
    q[:, 14] = 5e-5  # below the default 1e-4
    assert validate(m.copy(q=q)).passed
    tight = load_adapter_config(["strict.waist_tol_rad=1e-5"])
    assert validate(m.copy(q=q), tight).codes("error") == {"WAIST_NONZERO"}
    q2 = m.q.copy()
    q2[17, 13] = 0.01  # one frame only
    rep = validate(m.copy(q=q2))
    assert rep.errors[0].frames == [17] and rep.errors[0].count == 1 and rep.mapping["first_nonzero_frames"] == [17]
    with pytest.raises(WaistNonZeroError):
        map_29_to_27(q2)
    assert map_29_to_27(q2, cfg=load_adapter_config(["strict.waist_tol_rad=0.02"])).shape == (30, 27)


def test_joint_names_checked_and_reported():
    q = np.random.default_rng(0).normal(size=(4, 29))
    q[:, 13:15] = 0.0
    perm = np.random.default_rng(1).permutation(29)
    names = [G1_JOINT_NAMES[i] for i in perm]
    q27, rep = map_29_to_27(q[:, perm], names, return_report=True)  # mapping by name: reordered input is fine
    assert np.array_equal(q27, map_29_to_27(q)) and rep["joint_names_match"] and not rep["joint_order_matches"]
    bad = list(G1_JOINT_NAMES[:-1]) + ["mystery_joint"]
    with pytest.raises(JointMapError) as ei:
        map_29_to_27(q, bad)
    assert not isinstance(ei.value, WaistNonZeroError) and ei.value.info.detail["unexpected"] == ["mystery_joint"]
    r = mapping_report(q, bad)
    assert r["joint_names_match"] is False and r["names_missing"] == ["right_wrist_yaw_joint"]
    va = validate_arrays(q, np.zeros((4, 3)), np.tile([1.0, 0, 0, 0], (4, 1)), 20.0, names=bad)
    assert "SHAPE" in va.codes("error") and va.mapping["names_unexpected"] == ["mystery_joint"]


def test_unknown_policy_and_nonzero_waist_fill_config_are_rejected():
    with pytest.raises(JointMapError):
        apply_waist_policy(_waisty(), policy="ignore")
    with pytest.raises(ConfigError) as ei:
        load_adapter_config(["waist_fill=0.1"])
    assert ei.value.info.code.value == "INVALID_REQUEST" and "strict 27+zeros" in str(ei.value)
    with pytest.raises(ConfigError):
        load_adapter_config(["strict.waist_policy=allow"])


# ------------------------------------------------------------------ arm re-IK policy
def test_rotvec_matches_scipy():
    from scipy.spatial.transform import Rotation

    rv = np.random.default_rng(2).normal(size=(50, 3)) * 0.8
    assert np.allclose(_rotvec(Rotation.from_rotvec(rv).as_matrix()), rv, atol=1e-9)


def test_arm_reik_keeps_hands_in_pelvis_frame():
    q = _reach_pose()
    q[:, 13], q[:, 14] = 0.05, 0.08
    naive = np.linalg.norm(_hands_pelvis(np.where(np.isin(np.arange(29), WAIST_IDX), 0.0, q)) - _hands_pelvis(q), axis=-1)
    q27, rep = map_29_to_27(q, policy="arm_reik", return_report=True)
    q29 = map_27_to_29(q27)
    err = np.linalg.norm(_hands_pelvis(q29) - _hands_pelvis(q), axis=-1)
    assert naive.max() > 0.02 and err.max() < 2e-4  # e.g. 37 mm naive drop -> < 0.2 mm after re-IK
    _, r0 = fk_bodies(q, np.zeros((6, 3)), np.tile([1.0, 0, 0, 0], (6, 1)))
    _, r1 = fk_bodies(q29, np.zeros((6, 3)), np.tile([1.0, 0, 0, 0], (6, 1)))
    w = [BODY_NAMES.index(f"{s}_wrist_yaw_link") for s in ("left", "right")]
    ang = np.linalg.norm(_rotvec(np.einsum("tkij,tklj->tkil", r0[:, w], r1[:, w])), axis=-1)
    assert ang.max() < 2e-3  # wrist orientation kept (< 0.12 deg)
    p = rep["projection"]
    assert rep["waist_policy"] == "arm_reik" and p["policy"] == "arm_reik" and p["frames"] == 6
    assert p["waist_before"] == {"waist_roll_joint": 0.05, "waist_pitch_joint": 0.08}
    legs_waist_yaw = [i for i in range(29) if i not in WAIST_IDX and "shoulder" not in G1_JOINT_NAMES[i]
                      and "elbow" not in G1_JOINT_NAMES[i] and "wrist" not in G1_JOINT_NAMES[i]]  # fmt: skip
    assert np.array_equal(q29[:, legs_waist_yaw], q[:, legs_waist_yaw])  # only arms change


def test_arm_reik_policy_from_config_and_untouched_frames():
    q = _reach_pose(8)
    q[3:5, 14] = 0.06  # only frames 3, 4 use the waist
    cfg = load_adapter_config(["strict.waist_policy=arm_reik"])
    out, info = apply_waist_policy(q, cfg)
    assert info["frames"] == 2 and np.array_equal(out[[0, 1, 2, 5, 6, 7]], q[[0, 1, 2, 5, 6, 7]])
    assert np.abs(out[:, 13:15]).max() == 0.0


def test_arm_reik_fails_structured_when_hand_unreachable():
    q = np.zeros((3, 29))
    q[:, G1_JOINT_NAMES.index("right_elbow_joint")] = 1.5  # right arm straight: no reach left
    q[:, 13], q[:, 14] = 0.3, -0.2
    with pytest.raises(WaistNonZeroError) as ei:
        map_29_to_27(q, policy="arm_reik")
    d = ei.value.info.detail
    assert d["reason"] == "waist_reik_failed" and d["policy"] == "arm_reik"
    assert d["reik"]["max_residual_m"] > load_adapter_config().strict.reik.max_residual_m


def test_enforce_strict_on_motions():
    m = CanonicalMotion.standing(20)
    assert enforce_strict(m)[0] is m
    bad = m.copy(q=(_reach_pose(20) + _waisty(20, 0.04, 0.03)).astype(np.float32))
    with pytest.raises(WaistNonZeroError):
        enforce_strict(bad)
    bad = bad.copy(validation=validate(bad).to_dict())
    assert bad.validation["passed"] is False
    out, rep = enforce_strict(bad, policy="arm_reik")
    assert out is not bad and float(np.abs(out.q[:, 13:15]).max()) == 0.0
    assert out.provenance["waist_projection"]["policy"] == "arm_reik" and rep["waist_policy"] == "arm_reik"
    assert out.validation["passed"] is True and out.validation["mapping"]["waist_zero"] is True  # re-validated
    assert validate(out).passed


# ------------------------------------------------------------------ exporter gate
def test_export_rejects_waist_motion_and_writes_nothing(tmp_path):
    good = CanonicalMotion.standing(10)
    bad = good.copy(q=_waisty(10, 0.0, 0.02).astype(np.float32))
    with pytest.raises(WaistNonZeroError) as ei:
        export_motionlib({"ok": good, "waist": bad}, tmp_path / "x.pkl")
    assert ei.value.info.detail["motion"] == "waist" and not (tmp_path / "x.pkl").exists()
    p = export_motionlib({"ok": good}, tmp_path / "y.pkl")
    meta = json.loads(Path(str(p) + ".meta.json").read_text())
    assert meta["strict"] == {"waist_policy": "reject", "waist_tol_rad": 1e-4}
    assert meta["motions"]["ok"]["mapping"]["waist_policy"] == "zero"


def test_export_with_arm_reik_policy(tmp_path):
    import joblib

    m = CanonicalMotion.standing(6).copy(q=(_reach_pose(6) + _waisty(6, 0.05, 0.08)).astype(np.float32))
    p = export_motionlib({"proj": m}, tmp_path / "z.pkl", policy="arm_reik")
    e = joblib.load(p)["proj"]
    assert np.abs(e["dof"][:, 13:15]).max() == 0.0
    meta = json.loads(Path(str(p) + ".meta.json").read_text())
    assert meta["strict"]["waist_policy"] == "arm_reik" and meta["motions"]["proj"]["mapping"]["waist_policy"] == "arm_reik"


# ------------------------------------------------------------------ measured-state blend exemption
def _dc_like(t=80):
    from agentic_humanoids.schemas import Phase

    return CanonicalMotion.standing(
        t, phases=[Phase("hold", 0, 10), Phase("blend", 10, 20), Phase("reach", 20, 50), Phase("contact", 50, 51),
                   Phase("retract", 51, t)], contact_frame=50, end_effector="right_rubber_hand",
    )  # fmt: skip


def test_blend_from_measured_waist_is_a_warning_only(tmp_path):
    q_now = np.zeros(29)
    q_now[13], q_now[14] = 0.04, -0.03  # SONIC moves the soft waist ~0.04 rad (R1)
    out = blend_from_state(_dc_like(), q_now, ([0.3, 0.0, 0.793], [1.0, 0, 0, 0]))
    assert abs(out.q[0, 13] - 0.04) < 1e-6
    rep = validate(out)
    assert rep.passed and rep.codes("warning") >= {"WAIST_NONZERO"} and "WAIST_NONZERO" not in rep.codes("error")
    assert rep.mapping["waist_policy"] == "zero+measured_blend" and rep.mapping["waist_nonzero_frames"] == 0
    assert rep.mapping["waist_exempt_frames"] > 0
    export_motionlib({"b": out}, tmp_path / "b.pkl")  # the exporter accepts it too
    off = load_adapter_config(["strict.allow_measured_blend=false"])
    assert "WAIST_NONZERO" in validate(out, off).codes("error")
    # the exemption needs provenance["blend"] from blend_from_state: a hand-made blend phase does not qualify
    fake = out.copy(provenance={})
    assert "WAIST_NONZERO" in validate(fake).codes("error")


# ------------------------------------------------------------------ importer
def test_importer_output_carries_zero_waist_mapping_report():
    t = 50
    d = {"global_pose": np.tile([1.0, 0, 0, 0, 0, 0, 0.757], (t, 1)), "joints": np.zeros((t, 27)),
         "global_position": np.zeros((t, 3)), "hit_pos": np.zeros(3), "grab_idx": 30}  # fmt: skip
    m = import_dc_dict(d, "Button_Press")
    mp = m.validation["mapping"]
    assert mp["waist_policy"] == "zero" and mp["waist_zero"] and mp["joint_names_match"] and mp["frames"] == t
    assert float(np.abs(m.q[:, 13:15]).max()) == 0.0


# ------------------------------------------------------------------ real DreamControl clip (npz, any env)
BUTTON = REPO / "runs/import_dc/Button_Press/0_n.npz"


@pytest.mark.skipif(not BUTTON.exists(), reason="needs runs/import_dc (scripts/adapter/run_adapter_report.py)")
def test_real_button_clip_reik_with_r1_typical_waist():
    m = load_npz(BUTTON)
    assert validate(m).passed and enforce_strict(m)[0] is m  # DC import is 27+zeros
    q = m.q.astype(np.float64).copy()
    q[:, 13], q[:, 14] = 0.045, 0.037  # R1: mean SONIC waist roll/pitch peaks
    q2, info = reik_arms(q)
    c = m.contact_frame
    at_contact = np.linalg.norm(_hands_pelvis(q2[c : c + 1]) - _hands_pelvis(q[c : c + 1]), axis=-1).max()
    assert info["right"]["naive_drop_max_mm"] > 15.0  # measured 22.0 mm
    assert at_contact < 1e-3 and info["max_residual_m"] <= 0.02  # measured: 0.08 mm at contact, 6.3 mm worst frame
