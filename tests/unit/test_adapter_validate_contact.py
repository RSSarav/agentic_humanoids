import numpy as np
import pytest
from _adapter_helpers import dc_file, have_dc_stack

from agentic_humanoids.adapter.contact import check_contact, contact_stats
from agentic_humanoids.adapter.root import reground
from agentic_humanoids.adapter.validate import (
    limits_table,
    repair,
    validate,
    validate_arrays,
    velocity_limits,
)
from agentic_humanoids.schemas import CanonicalMotion

LO, HI = limits_table()


def _base(t=80):
    return CanonicalMotion.standing(t, fps=20.0, pelvis_height_m=0.7919)


def test_clean_standing_passes_with_no_issues():
    r = validate(_base(), contact=True)
    assert r.passed and not r.errors


def test_nan_detected_with_code_and_frame():
    q = np.zeros((20, 29))
    q[7, 3] = np.nan
    r = validate_arrays(q, np.zeros((20, 3)), np.tile([1.0, 0, 0, 0], (20, 1)), 20.0)
    assert not r.passed and r.codes("error") == {"NAN_INF"} and r.errors[0].frames == [7]


def test_shape_mismatch_195_vs_215():
    r = validate_arrays(np.zeros((215, 29)), np.zeros((195, 3)), np.ones((215, 4)), 20.0)
    assert r.codes("error") == {"SHAPE"}


def test_limit_violation_speed_spike_quat_flip_each_detected():
    m = _base()
    q = m.q.copy()
    q[:, 3] = HI[3] - 0.01
    q[10, 3] = HI[3] + 0.05
    assert "JOINT_LIMIT" in validate(m.copy(q=q)).codes("error")
    q2 = m.q.copy()
    q2[40:, 25] = 5.0  # 100 rad/s spike
    c = validate(m.copy(q=q2)).codes("error")
    assert {"JOINT_VEL", "JUMP"} <= c
    rq = m.root_quat.copy()
    rq[30:] *= -1
    assert "QUAT_FLIP" in validate_arrays(m.q, m.root_pos, rq, 20.0).codes("error")
    p = m.root_pos.copy()
    p[50:, 0] += 1.0
    assert "ROOT_SPEED" in validate(m.copy(root_pos=p)).codes("error")


def test_velocity_warning_between_0p8_and_1x_limit():
    m = _base()
    q = m.q.copy()
    j = 25
    q[40:, j] = 0.9 * velocity_limits()[j] / 20.0
    r = validate(m.copy(q=q))
    assert "JOINT_VEL" in r.codes("warning") and "JOINT_VEL" not in r.codes("error")


def test_repair_clamps_small_overshoot_and_logs():
    m = _base()
    q = m.q.copy()
    q[:, 3] = HI[3] - 0.01
    q[10, 3] = HI[3] + 0.05
    q[20, 9] = LO[9] - 0.5  # too large to repair
    fixed, log = repair(m.copy(q=q))
    assert any(r["kind"] == "clamp_joint" and r["joint"] == "left_knee_joint" for r in log)
    assert fixed.q[10, 3] <= HI[3]
    assert fixed.q[20, 9] < LO[9]  # untouched, still flagged
    assert fixed.provenance["repairs"] == log


def test_quat_sign_unwrap_repair():
    m = _base()
    rq = m.root_quat.copy()
    rq[30:] *= -1
    fixed, log = repair(m.copy(root_quat=rq))
    assert any(r["kind"] == "unwrap_quat" for r in log)
    assert not validate(fixed).codes() & {"QUAT_FLIP"}


# ------------------------------------------------------------------ 044
def test_standing_has_no_skate_and_full_double_support():
    s = contact_stats(_base())
    assert s.max_skate_m <= 1e-9 and s.double_support_ratio == 1.0 and s.penetration_m < 0.002


def test_sliding_foot_flagged_skate():
    m = _base(160)
    p = m.root_pos.copy()
    p[:, 0] = np.linspace(0, 0.3, 160)  # 0.3 m slide at 0.038 m/s (below the contact speed)
    stats, issues = check_contact(m.copy(root_pos=p))
    assert stats["max_skate_m"] > 0.29 and "SKATE" in {i.code for i in issues}


def test_penetration_before_and_after_reground():
    un = CanonicalMotion.standing(30, pelvis_height_m=0.7919 - 0.035)
    assert contact_stats(un).penetration_m >= 0.030
    g = reground(un, "constant")
    assert contact_stats(g).penetration_m <= 0.005


def test_stand_drift_only_flagged_for_stand_variant():
    m = _base(160)
    p = m.root_pos.copy()
    p[:, 0] = np.linspace(0, 0.1, 160)
    assert "STAND_DRIFT" not in {i.code for i in check_contact(m.copy(root_pos=p))[1]}
    m2 = m.copy(root_pos=p, provenance={"variant": "stand"})
    assert "STAND_DRIFT" in {i.code for i in check_contact(m2)[1]}


@pytest.mark.skipif(not have_dc_stack(), reason="needs jax+torch (trajgen env)")
def test_clean_button_file_passes_kinematic_validation():
    from agentic_humanoids.adapter.import_dc import import_dc_pkl

    f = dc_file("Button_Press_sim2", "0_n.pkl")
    if f is None:
        pytest.skip("no DC data")
    m = import_dc_pkl(f, run_validation=False)
    rep = validate(m)
    assert rep.passed, [(e.code, e.joints) for e in rep.errors]
    assert m.num_frames == 215
