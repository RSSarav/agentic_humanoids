"""Unit tests for motiongen.ik mirror / reachable set (037) / public API (130 entry point). CPU only, any env."""

import json

import numpy as np
import pytest

from agentic_humanoids.adapter import g1_kinematics as K
from agentic_humanoids.adapter.fk import fk_bodies
from agentic_humanoids.frames import Pose, quat_from_yaw
from agentic_humanoids.motiongen.ik.api import correct_to_target, kinematic_target_error, target_to_pelvis, with_max_correction
from agentic_humanoids.motiongen.ik.arm_chain import ArmChain, joint_limits
from agentic_humanoids.motiongen.ik.config import load_ik_config
from agentic_humanoids.motiongen.ik.mirror import MIRROR_PERM, MIRROR_SIGN, mirror_motion, mirror_point, mirror_q
from agentic_humanoids.motiongen.ik.reachable_set import (
    button_reachability,
    compute_reachable_set,
    load_reachable_set,
)
from agentic_humanoids.motiongen.ik.workspace import is_reachable
from agentic_humanoids.schemas import CanonicalMotion, Phase


def _stand_reach(n=80, contact=40, h=0.778):
    """Stand-in-place right-hand reach (pelvis fixed at the DC stand height)."""
    m = CanonicalMotion.standing(n, pelvis_height_m=h)
    s = np.sin(np.linspace(0, np.pi, n)) ** 2
    m.q[:, 22] = -0.6 * s
    m.q[:, 25] = 0.8 * s
    m.q[:, 23] = -0.2 * s
    ph = [Phase("hold", 0, 10), Phase("reach", 20, contact), Phase("contact", contact, contact + 1), Phase("retract", contact + 1, n)]
    return m.copy(contact_frame=contact, end_effector="right_rubber_hand", ee_tip_offset_m=tuple(K.RUBBER_HAND_OFFSET["right"]),
                  phases=ph, target={"world": [0.3, -0.2, 1.0]})  # fmt: skip


# ------------------------------------------------------------------ mirror
def test_mirror_whole_body_fk_is_reflection():
    rng = np.random.default_rng(0)
    lo, hi = joint_limits()
    q = rng.uniform(lo, hi, (50, 29))
    rp = rng.normal(size=(50, 3))
    rq = rng.normal(size=(50, 4))
    rq /= np.linalg.norm(rq, axis=1, keepdims=True)
    m = CanonicalMotion(q=q, root_pos=rp, root_quat=rq, fps=20.0)
    mm = mirror_motion(m)
    pos, _ = fk_bodies(m.q.astype(float), m.root_pos.astype(float), m.root_quat.astype(float))
    pos2, _ = fk_bodies(mm.q.astype(float), mm.root_pos.astype(float), mm.root_quat.astype(float))
    names = list(K.BODY_NAMES)
    swap = [names.index(n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")) for n in names]
    assert np.abs(mirror_point(pos)[:, swap] - pos2).max() < 1e-4  # float32 storage + MJCF asymmetry ~1e-5 m


def test_mirror_limits_symmetric_and_involution():
    lo, hi = joint_limits()
    lo_m = np.where(MIRROR_SIGN > 0, lo[MIRROR_PERM], -hi[MIRROR_PERM])
    hi_m = np.where(MIRROR_SIGN > 0, hi[MIRROR_PERM], -lo[MIRROR_PERM])
    assert np.allclose(lo_m, lo) and np.allclose(hi_m, hi)  # a mirrored in-limit pose stays in limits
    q = np.random.default_rng(1).uniform(lo, hi, (5, 29))
    assert np.array_equal(mirror_q(mirror_q(q)), q)


def test_mirror_motion_metadata():
    m = _stand_reach()
    mm = mirror_motion(m)
    assert mm.end_effector == "left_rubber_hand" and mm.ee_tip_offset_m[1] == -m.ee_tip_offset_m[1]
    assert mm.target["world"] == [0.3, 0.2, 1.0] and mm.provenance["mirrored"] is True
    p_r = ArmChain("right").tip_pos(m.q)[40]
    p_l = ArmChain("left").tip_pos(mm.q)[40]
    assert np.allclose(mirror_point(p_r), p_l, atol=1e-5)


# ------------------------------------------------------------------ reachable set (037 benchmark)
def test_reachable_set_counts_rule_and_roundtrip(tmp_path):
    rs = compute_reachable_set()
    assert len(rs.cells) == 35 and len(rs.reachable) + len(rs.out_of_workspace) == 35
    assert all(c.arm == ("left" if c.y > 0 else "right") for c in rs.cells)  # mirror rule
    assert not any(c.reachable for c in rs.cells if c.z >= 1.4)  # 1.4/1.5 out of workspace
    assert all(c.reason in ("ok", "out_of_reach", "near_limit", "below_floor") for c in rs.cells)
    zs = sorted({c.z for c in rs.reachable})
    assert zs[0] <= 0.9 + 1e-9 and zs[-1] >= 1.3 - 1e-9  # the user's ~0.9-1.3 m band is (partly) inside
    # left/right symmetry of the set
    ids = {(c.y, c.z) for c in rs.reachable}
    assert all((-y, z) in ids for (y, z) in ids if y != 0)
    p = rs.save(tmp_path / "rs.json")
    back = load_reachable_set(p)
    assert [c.cell_id for c in back.reachable] == [c.cell_id for c in rs.reachable]
    d = json.loads(open(p).read())
    assert d["counts"]["out_of_workspace"] == len(rs.out_of_workspace) and d["meta"]["standoff_m"] == 0.3


def test_button_reachability_includes_press_depth():
    cfg = load_ik_config()
    # find a point that is reachable itself but whose press-depth point is not (boundary along +x)
    y, z = -0.2, 1.0
    xs = np.arange(0.25, 0.50, 0.005)
    ok0 = [is_reachable([x, y, z], "robot_base", "right").reachable for x in xs]
    x_edge = xs[np.flatnonzero(ok0)[-1]]
    assert is_reachable([x_edge, y, z], "robot_base", "right").reachable
    assert not button_reachability([x_edge, y, z], cfg=cfg).reachable
    assert button_reachability([x_edge, y, z], press_depth_m=0.0, cfg=cfg).reachable


def test_out_of_workspace_cells_are_flagged_by_ik_not_failed():
    rs = compute_reachable_set()
    oow = [c for c in rs.out_of_workspace if c.z >= 1.4][0]
    res = correct_to_target(_stand_reach(), oow.target_robot_base, "robot_base")  # far AND out of reach -> unreachable wins
    assert res.error.code.value == "TARGET_UNREACHABLE" and res.error.detail["reason"] == "out_of_workspace"
    assert res.report["status"] == "out_of_workspace"


# ------------------------------------------------------------------ API
def test_target_to_pelvis_frames():
    m = _stand_reach()
    p = target_to_pelvis(m, [0.3, -0.1, 1.0], "robot_base")
    assert np.allclose(p, [0.3, -0.1, 1.0 - 0.778], atol=1e-6)
    assert np.allclose(target_to_pelvis(m, [0.3, -0.1, 1.0], "world"), p, atol=1e-6)
    # measured pelvis pose (re-grounding): robot turned 90 deg and moved
    pose = Pose([1.0, 2.0, 0.778], quat_from_yaw(np.pi / 2))
    world = pose.apply(p)
    assert np.allclose(target_to_pelvis(m, world, "world", pose), p, atol=1e-9)
    with pytest.raises(ValueError):
        target_to_pelvis(m, p, "camera")


@pytest.mark.parametrize("y", [-0.2, 0.0, 0.2])
def test_correct_to_target_hits_cells_both_arms(y):
    m = _stand_reach()
    res = correct_to_target(m, [0.30, y, 1.05], "robot_base", max_correction_m=0.4)
    assert res.ok, res.error
    assert res.report["arm"] == ("left" if y > 0 else "right") and res.report["mirrored"] == (y > 0)
    assert res.report["kinematic_err_m"] < 1e-3 and res.report["limits_ok"]
    q0 = mirror_motion(m).q if y > 0 else m.q
    ch = ArmChain(res.report["arm"])
    changed = np.flatnonzero(np.abs(res.motion.q - q0).max(axis=0) > 0)
    assert set(changed) <= set(ch.free_idx.tolist())  # legs, waist, other arm and root untouched
    assert np.array_equal(res.motion.root_pos, m.root_pos) and np.array_equal(res.motion.root_quat, m.root_quat)


def test_radius_override_and_kinematic_error():
    m = _stand_reach()
    p0 = ArmChain("right").tip_pos(m.q)[40]
    tgt = p0 + np.array([0.0, 0.0, 0.2])  # 20 cm
    assert correct_to_target(m, tgt, "pelvis", max_correction_m=0.15).error.detail["reason"] == "TARGET_CORRECTION_TOO_LARGE"
    res = correct_to_target(m, tgt, "pelvis", max_correction_m=0.35)
    assert res.ok and res.report["kinematic_err_m"] < 1e-3
    assert abs(kinematic_target_error(res.motion, tgt) - res.report["kinematic_err_m"]) < 1e-9
    assert abs(kinematic_target_error(m, p0) - 0.0) < 1e-5
    cfg = load_ik_config()
    assert with_max_correction(cfg, 0.3).ik.max_correction_m == 0.3 and cfg.ik.max_correction_m == load_ik_config().ik.max_correction_m


def test_bad_inputs_return_errors():
    m = _stand_reach()
    assert correct_to_target(m, [0.3, 0.0, 1.0], "camera").error.code.value == "INVALID_REQUEST"
    assert correct_to_target(m, [0.3, 0.0, 1.0], arm="both").error.code.value == "INVALID_REQUEST"
    assert correct_to_target(m, [0.3, 0.0], "pelvis").error.code.value == "INVALID_REQUEST"
    assert correct_to_target(CanonicalMotion.standing(5), [0.3, -0.1, 0.2]).error.code.value == "INVALID_REQUEST"


def test_mirror_tables_agree_with_motiongen_mirror():
    other = pytest.importorskip("agentic_humanoids.motiongen.mirror")
    assert np.array_equal(other.MIRROR_PERM, MIRROR_PERM) and np.array_equal(np.asarray(other.MIRROR_SIGN, float), MIRROR_SIGN)


def test_workspace_check_accounts_for_waist_yaw():
    from agentic_humanoids.motiongen.ik.correct import waist_equivalent_target

    rng = np.random.default_rng(5)
    ch = ArmChain("right")
    q = np.zeros((400, 29))
    q[:, ch.free_idx] = rng.uniform(ch.lower + 0.05, ch.upper - 0.05, (400, 7))
    q[:, 12] = rng.uniform(-0.6, 0.6, 400)  # clips often carry a non-zero waist yaw at contact
    tips = ch.tip_pos(q)  # reachable by construction for that waist pose
    ok = [is_reachable(waist_equivalent_target(t, qq), "pelvis", "right").reachable for t, qq in zip(tips, q)]
    assert np.mean(ok) >= 0.99


def test_report_has_restart_flag_and_restart_can_be_disabled():
    m = _stand_reach()
    p0 = ArmChain("right").tip_pos(m.q)[40]
    r = correct_to_target(m, p0 + [0.0, -0.03, 0.03], "pelvis")
    assert r.ok and r.report["restarted"] is False
    cfg = load_ik_config(["ik.restart_seeds=0"])
    assert correct_to_target(m, p0 + [0.0, -0.03, 0.03], "pelvis", cfg=cfg).ok
