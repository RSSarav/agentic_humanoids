"""Unit tests for motiongen.ik (issues 037 + 130): FK vs adapter FK, reachability thresholds, IK post-pass properties.

CPU only; runs in the trajgen (py3.10) and sonic (py3.11) envs. Needs the maps in assets/workspace (built on demand).
"""

import time

import numpy as np
import pytest

from agentic_humanoids.adapter.fk import effector_pos
from agentic_humanoids.motiongen.ik.arm_chain import ArmChain, joint_limits
from agentic_humanoids.motiongen.ik.config import load_ik_config
from agentic_humanoids.motiongen.ik.correct import correct_motion, envelope
from agentic_humanoids.motiongen.ik.workspace import (
    build_workspace,
    get_workspace,
    is_reachable,
    proposal_grid,
    reachable_box,
    select_arm,
)
from agentic_humanoids.schemas import CanonicalMotion, Phase

RNG = np.random.default_rng(0)


def _random_q(n, side="right", margin=0.0):
    lo, hi = joint_limits()
    return RNG.uniform(lo + margin, hi - margin, (n, 29))


@pytest.mark.parametrize("side", ["right", "left"])
def test_chain_fk_matches_adapter_fk(side):
    q = _random_q(300)
    ref = effector_pos(q, np.zeros((300, 3)), np.tile([1.0, 0, 0, 0], (300, 1)), f"{side}_rubber_hand")
    assert np.abs(ArmChain(side).tip_pos(q) - ref).max() < 1e-9


def test_jacobian_matches_finite_difference():
    ch = ArmChain("right", free_waist_yaw=True)
    q = _random_q(20)
    p, jac = ch.tip_pos_jac(q)
    for k, j in enumerate(ch.free_idx):
        q2 = q.copy()
        q2[:, j] += 1e-6
        np.testing.assert_allclose((ch.tip_pos(q2) - p) / 1e-6, jac[:, :, k], atol=2e-5)


def test_tip_presets_differ_by_8cm_along_hand_x():
    q = _random_q(5)
    a, ra = ArmChain("right", "rubber_hand").tip_pos_rot(q)
    b, _ = ArmChain("right", "palm").tip_pos_rot(q)
    np.testing.assert_allclose(b - a, 0.08 * ra[:, :, 0], atol=1e-9)


# ------------------------------------------------------------------ 037 workspace
def test_workspace_random_inlimit_points_reachable():
    cfg = load_ik_config()
    ch = ArmChain("right")
    lo, hi = ch.lower + cfg.ik.joint_margin_rad, ch.upper - cfg.ik.joint_margin_rad
    q = np.zeros((2000, 29))
    q[:, ch.free_idx] = np.random.default_rng(123).uniform(lo, hi, (2000, ch.nv))  # unseen seed
    pts = ch.tip_pos(q)
    ok = [is_reachable(p, "pelvis", "right").reachable for p in pts]
    assert np.mean(ok) >= 0.99


def test_workspace_far_points_unreachable():
    ws = get_workspace("right")
    rng = np.random.default_rng(1)
    far = rng.normal(size=(300, 3))
    far = 2.0 * far / np.linalg.norm(far, axis=1, keepdims=True) + np.array([0.0, -0.2, 0.4])  # ~2 m from the shoulder
    assert not any(is_reachable(p, "pelvis", "right", workspace=ws).reachable for p in far)
    # 15 cm outside the max-reach sphere about the shoulder (max tip distance from the shoulder found by sampling)
    ch = ArmChain("right")
    q = np.zeros((200000, 29))
    q[:, ch.free_idx] = rng.uniform(ch.lower, ch.upper, (200000, ch.nv))
    sh = np.array([0.0039, -0.1, 0.1] ) + 0.0  # shoulder pitch joint origin ~ (0.004, -0.10, 0.24 rel torso); use sample centroid
    tip = ch.tip_pos(q)
    centre = tip.mean(axis=0)
    rmax = np.linalg.norm(tip - centre, axis=1).max()
    d = rng.normal(size=(300, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    outside = centre + (rmax + 0.15) * d
    res = [is_reachable(p, "pelvis", "right", workspace=ws).reachable for p in outside]
    assert np.mean(res) <= 0.01
    del sh


def test_is_reachable_latency_p99_under_10ms():
    get_workspace("right")
    get_workspace("left")
    pts = np.random.default_rng(2).uniform([0.1, -0.5, 0.7], [0.7, 0.5, 1.6], (1000, 3))
    ts = []
    for p in pts:
        t = time.perf_counter()
        is_reachable(p, "robot_base", "auto")
        ts.append(time.perf_counter() - t)
    assert np.percentile(ts, 99) < 0.010


def test_build_is_deterministic_for_fixed_seed():
    a = build_workspace("right", n_samples=30000, seed=7)
    b = build_workspace("right", n_samples=30000, seed=7)
    assert np.array_equal(a.margin, b.margin) and np.array_equal(a.count, b.count)


def test_reason_codes_and_arm_rule():
    assert select_arm(-0.1) == "right" and select_arm(0.1) == "left"
    assert is_reachable([0.35, -0.1, 1.0]).reason == "ok"
    assert is_reachable([0.35, -0.1, 1.9]).reason == "out_of_reach"
    assert is_reachable([0.35, -0.1, -0.2]).reason == "below_floor"
    r = is_reachable([0.35, 0.1, 1.0])
    assert r.arm == "left" and r.reachable


def test_left_right_maps_are_mirror_images():
    r, l = get_workspace("right"), get_workspace("left")
    occ_r, occ_l = r.occupancy(0.05), l.occupancy(0.05)[:, ::-1, :]
    # grid is symmetric in y; allow one-voxel boundary jitter
    iou = np.logical_and(occ_r, occ_l).sum() / np.logical_or(occ_r, occ_l).sum()
    assert iou > 0.95


def test_proposal_grid_1p5m_unreachable_and_box():
    g = proposal_grid(standoffs=(0.3, 0.4, 0.5), heights_z=(1.0, 1.5))
    assert not g["reachable"][:, 1, :].any()  # 1.5 m never reachable
    assert g["reachable"][:, 0, :].any()
    b = reachable_box("right", standoff_x=0.4)
    assert b["rect"]["z"][0] < b["rect"]["z"][1]


# ------------------------------------------------------------------ 130 IK post-pass
def _reach_clip(n=80, contact=40, side="right"):
    """Synthetic reach: arm sweeps out and back, stand pose elsewhere."""
    m = CanonicalMotion.standing(n)
    s = np.sin(np.linspace(0, np.pi, n)) ** 2
    base = 22 if side == "right" else 15
    m.q[:, base + 0] = -0.6 * s
    m.q[:, base + 3] = 0.8 * s
    m.q[:, base + 1] = -0.2 * s * (1 if side == "right" else -1)
    ph = [Phase("hold", 0, 10), Phase("reach", 20, contact), Phase("contact", contact, contact + 1),
          Phase("retract", contact + 1, n)]  # fmt: skip
    return m.copy(contact_frame=contact, end_effector=f"{side}_rubber_hand", phases=ph)


def test_zero_displacement_unchanged():
    m = _reach_clip()
    p0 = ArmChain("right").tip_pos(m.q)[40]
    r = correct_motion(m, p0)
    assert r.ok and np.abs(r.motion.q - m.q).max() <= 1e-6


@pytest.mark.parametrize("side", ["right", "left"])
def test_5cm_converges_below_1mm_and_invariants(side):
    m = _reach_clip(side=side)
    ch = ArmChain(side)
    p0 = ch.tip_pos(m.q)[40]
    tgt = p0 + np.array([0.02, -0.03 if side == "right" else 0.03, 0.03])  # |delta| ~ 4.7 cm
    r = correct_motion(m, tgt, check_workspace=False)
    assert r.ok, r.error
    assert r.report["residual_m"] < 1e-3
    q0, q1 = m.q.astype(np.float64), r.motion.q.astype(np.float64)
    assert np.linalg.norm(ch.tip_pos(q1)[40] - tgt) < 1e-3
    lo, hi = joint_limits()
    assert (q1 >= lo - 1e-9).all() and (q1 <= hi + 1e-9).all()
    assert r.report["limit_violations"] == 0
    # untouched joints and frames outside the window are bit-identical
    changed = np.abs(q1 - q0).max(axis=0) > 0
    assert set(np.flatnonzero(changed)) <= set(ch.free_idx.tolist())
    w0, w1 = r.report["window"]
    outside = np.r_[0 : w0, w1 + 1 : len(q0)]
    assert np.abs(q1[outside] - q0[outside]).max() <= 1e-6
    # non-contact phases hold/blend/approach unchanged
    assert np.abs(q1[:20] - q0[:20]).max() <= 1e-6
    # joint speed: <= 1.2 x original + 0.5 rad/s
    v0 = np.abs(np.diff(q0[:, ch.free_idx], axis=0)).max() * m.fps
    v1 = np.abs(np.diff(q1[:, ch.free_idx], axis=0)).max() * m.fps
    assert v1 <= 1.2 * v0 + 0.5 + 1e-6
    assert r.motion.provenance["ik_correction"]["status"] == "corrected"
    assert abs(np.linalg.norm(r.motion.target["pelvis"] - tgt)) < 1e-9


def test_correction_radius_guard():
    m = _reach_clip()
    p0 = ArmChain("right").tip_pos(m.q)[40]
    r = correct_motion(m, p0 + [0.0, 0.0, 0.2], cfg=load_ik_config(["ik.max_correction_m=0.15"]))  # 20 cm > 15 cm guard
    assert not r.ok and r.error.code.value == "GENERATION_FAILED"
    assert r.error.detail["reason"] == "TARGET_CORRECTION_TOO_LARGE"
    assert np.array_equal(r.motion.q, m.q) and r.motion.provenance["ik_correction"]["status"] == "correction_rejected"


def test_out_of_workspace_reported_not_failed_silently():
    m = _reach_clip()
    p0 = ArmChain("right").tip_pos(m.q)[40]
    cfg = load_ik_config(["ik.max_correction_m=5.0"])
    r = correct_motion(m, p0 + [1.5, 0.0, 0.0], cfg=cfg)
    assert r.error.code.value == "TARGET_UNREACHABLE" and r.error.detail["reason"] == "out_of_workspace"


def test_invalid_requests():
    m = CanonicalMotion.standing(10)
    assert correct_motion(m, [0.3, -0.2, 0.2]).error.code.value == "INVALID_REQUEST"  # no contact frame / effector
    m = _reach_clip()
    assert correct_motion(m, [np.nan, 0, 0]).error.code.value == "INVALID_REQUEST"


def test_envelope_shape():
    w = envelope(50, 30, 10, 0, 2, 10)
    assert w[10] == 0 and w[30] == 1 and w[32] == 1 and w[42] == 0 and w.max() <= 1 and w.min() >= 0
    assert np.all(np.diff(w[10:31]) >= 0) and np.all(np.diff(w[32:43]) <= 0)
