"""Inspire hand on the real G1: weight numbers, compensation options and hand geometry agree with the URDF hand model."""

import numpy as np
import pytest

from agentic_humanoids.real.config import load_real_config
from agentic_humanoids.real.hand_model import load_hand_model
from agentic_humanoids.real.hand_weight import ARM_JOINTS, HandWeightCfg, added_load, gravity_bias

CFG = load_real_config()
HM = load_hand_model()
STAND = [[0.0, 0.0, 0.757]], [[1.0, 0.0, 0.0, 0.0]]


def test_wrist_extra_mass_and_offset_match_the_hand_model():
    w = CFG.safety.whole_body
    for side in ("left", "right"):
        m, c = added_load(side)
        assert m == pytest.approx(HM.hands[side].added_mass_vs_rubber_kg, abs=1e-3)
        assert w.wrist_extra_mass_kg == pytest.approx(m, abs=0.005)
        assert w.wrist_extra_offset_m == pytest.approx(c[0], abs=0.011)
    assert CFG.export.hand_weight.extra_mass_kg == w.wrist_extra_mass_kg


def test_heavier_hands_move_the_com_forward_of_the_old_estimate():
    from agentic_humanoids.real.balance import com_positions

    q = np.asarray(CFG.export.controller_default_q_mj)[None]
    q[0, 22] = q[0, 15] = -1.2  # both arms reach forward
    old = com_positions(q, *STAND, 0.5, 0.08)[0]
    new = com_positions(q, *STAND, CFG.safety.whole_body.wrist_extra_mass_kg, CFG.safety.whole_body.wrist_extra_offset_m)[0]
    assert new[0] > old[0] + 0.003


def test_compensation_is_on_for_the_inspire_g1_and_only_touches_the_arms():
    hw = CFG.export.hand_weight
    assert hw.gravity_bias and not hw.reach_offset  # gravity bias on (2026-12-10); reach_offset would double-count the sag
    q = np.asarray(CFG.export.controller_default_q_mj)[None]
    assert np.all(gravity_bias(q, *STAND, HandWeightCfg(gravity_bias=False)) == 0.0)
    d = gravity_bias(q, *STAND, HandWeightCfg(gravity_bias=True))
    arms = ARM_JOINTS["left"] + ARM_JOINTS["right"]
    assert np.all(np.delete(d[0], arms) == 0.0) and np.abs(d[0, arms]).max() > 1e-3


def test_gravity_bias_lifts_a_forward_reaching_hand():
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies

    q = np.asarray(CFG.export.controller_default_q_mj)[None].copy()
    q[0, 22] = -1.2  # right arm forward: shoulder pitch carries the hand weight
    d = gravity_bias(q, *STAND, HandWeightCfg(gravity_bias=True))
    b = BODY_NAMES.index("right_wrist_yaw_link")
    z0 = fk_bodies(q, *STAND)[0][0, b, 2]
    z1 = fk_bodies(q + d, *STAND)[0][0, b, 2]
    assert z1 > z0  # the bias points up (against gravity)
    assert np.abs(d).max() <= HandWeightCfg().max_bias_rad


def test_reach_offset_is_added_to_the_aim_only_when_on():
    from agentic_humanoids.real.executor import aim_point

    on = load_real_config(overrides={"export": {"hand_weight": {"reach_offset": True, "reach_offset_m": [0.0, 0.0, 0.01]}}})
    assert aim_point([0.3, -0.2, 0.9], None, on)[2] - aim_point([0.3, -0.2, 0.9], None, CFG)[2] == pytest.approx(0.01)


def test_press_aims_the_closed_inspire_fist_front_from_the_model():
    g, hs = CFG.gripper, HM.hands["right"]
    front = max(hs.poses["closed"].front_x_m[k] for k in ("index", "middle", "ring", "little"))
    origin = hs.mount.xyz_m[0]  # rubber-hand origin x (0.0415)
    assert front - origin <= g.press_contact_offset_m <= front - origin + 0.015  # + finger skin


def test_table_check_envelopes_cover_the_urdf_hand():
    hs = CFG.gripper, HM.hands["right"]
    g, h = hs
    for pts, pose in ((g.points_open, "open_opposed"), (g.points_closed, "closed")):
        p = np.asarray(pts)
        lo, hi = np.asarray(h.poses[pose].box_min_m), np.asarray(h.poses[pose].box_max_m)
        assert np.all(p.min(0)[1:] <= lo[1:]) and np.all(p.max(0) >= hi)
