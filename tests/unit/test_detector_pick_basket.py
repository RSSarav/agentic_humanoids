"""Unit tests: pick detector (086, 7 scripted cases) and basket detector (087, 6 scripted cases). GPU-free.

Run: .envs/sonic/bin/python -m pytest tests/unit/test_detector_pick_basket.py -q
"""
import numpy as np
import pytest

from agentic_humanoids.sim.detectors import (
    BasketDetector,
    BasketState,
    DetectorsConfig,
    PickDetector,
    PickState,
)

DT = 0.02
REST = 0.91
TOP = 0.86
HALF = 0.05
AABB = [[0.6, -0.6, 0.012], [0.9, -0.3, 0.162]]
R = 0.04


def run_pick(lifts, attached=True, contact=False, xy=None):
    det = PickDetector(DetectorsConfig.from_yaml().pick, rest_z=REST, table_top_z=TOP, dt_s=DT)
    for k, lift in enumerate(lifts):
        z = REST + lift
        p = np.array([0.5 if xy is None else xy[k], 0.0, z])
        det.update(PickState(k, p, z - HALF, hand_contact=contact,
                             attached=attached if not callable(attached) else attached(k)))
    return det.result()


def steps(s):
    return int(round(s / DT))


def test_a_lift_12cm_hold_2s_attached_success():
    r = run_pick([0.0] * 10 + [0.12] * steps(2.0))
    assert r["success"] and r["grasp_mode"] == "attach" and r["max_lift_m"] == pytest.approx(0.12)
    assert r["hold_time_s"] == pytest.approx(2.0) and not r["dropped"]
    assert r["thresholds"]["lift_m"] == 0.10


def test_b_lift_then_drop_at_0_6s_fails_dropped():
    lifts = [0.0] * 10 + [0.12] * steps(0.6) + [0.0] * steps(1.0)
    r = run_pick(lifts, attached=lambda k: k < 10 + steps(0.6))
    assert not r["success"] and r["dropped"]


def test_c_pushed_sideways_no_lift_fails():
    n = steps(2.0)
    r = run_pick([0.0] * n, contact=True, attached=False, xy=np.linspace(0.5, 0.65, n))
    assert not r["success"] and r["max_lift_m"] == pytest.approx(0.0) and r["grasp_mode"] == "contact"


def test_d_lift_8cm_fails():
    assert not run_pick([0.08] * steps(2.0))["success"]


def test_e_lift_12cm_for_0_9s_fails():
    r = run_pick([0.0] * 5 + [0.12] * steps(0.9) + [0.0] * 20, attached=True)
    assert not r["success"] and r["hold_time_s"] == pytest.approx(0.9)


def test_f_contact_lift_without_attach_success_contact_mode():
    r = run_pick([0.12] * steps(1.5), attached=False, contact=True)
    assert r["success"] and r["grasp_mode"] == "contact" and not r["attached"]


def test_g_hysteresis_oscillation_no_success_no_drop():
    lifts = [0.10 + 0.005 * np.sign(np.sin(2 * np.pi * 2.5 * k * DT) or 1) for k in range(steps(3.0))]
    r = run_pick(lifts)
    assert not r["success"] and not r["dropped"] and r["hold_time_s"] < 1.0


def test_pick_not_off_table_is_not_success():
    det = PickDetector(rest_z=REST, table_top_z=TOP + 0.2, dt_s=DT)  # object "lifted" but still below a raised top
    for k in range(steps(2.0)):
        det.update(PickState(k, np.array([0.5, 0, REST + 0.12]), REST + 0.12 - HALF, attached=True))
    assert not det.result()["success"]


def run_basket(traj, attached_until=10, n=None, vel=None):
    det = BasketDetector(AABB, R, DetectorsConfig.from_yaml().basket, DT)
    n = n or len(traj)
    for k in range(n):
        v = np.zeros(3) if vel is None else vel(k)
        det.update(BasketState(k, np.asarray(traj[k]), v, attached=k < attached_until))
    return det.result()


CENTER = [0.75, -0.45]


def test_basket_inside_success():
    traj = [[*CENTER, 0.312]] * 10 + [[*CENTER, 0.052]] * 140
    r = run_basket(traj)
    assert r["success"] and r["released"] and r["release_time_s"] == pytest.approx(0.2)


def test_basket_outside_fails():
    traj = [[*CENTER, 0.312]] * 10 + [[0.5, -0.45, 0.04]] * 140
    assert not run_basket(traj)["success"]


def test_basket_bounced_out_fails_even_if_reentering():
    traj = ([[*CENTER, 0.312]] * 10 + [[*CENTER, 0.052]] * 30 + [[0.95, -0.45, 0.05]] * 10
            + [[*CENTER, 0.052]] * 120)
    r = run_basket(traj)
    assert not r["success"] and r["exited_after_entry"]


def test_basket_still_attached_fails():
    traj = [[*CENTER, 0.312]] * 150
    r = run_basket(traj, attached_until=10_000)
    assert not r["success"] and not r["released"]


def test_basket_rolling_at_end_fails():
    traj = [[*CENTER, 0.312]] * 10 + [[*CENTER, 0.052]] * 140
    r = run_basket(traj, vel=lambda k: np.array([0.1, 0, 0]))
    assert not r["success"] and r["final_speed_mps"] == pytest.approx(0.1)


def test_basket_on_rim_1mm_outside_fails():
    x = AABB[1][0] - R + 0.001          # centre 1 mm outside the shrunk AABB
    traj = [[x, -0.45, 0.312]] * 10 + [[x, -0.45, 0.052]] * 140
    assert not run_basket(traj)["success"]


def test_basket_window_not_elapsed_is_not_success():
    traj = [[*CENTER, 0.312]] * 10 + [[*CENTER, 0.052]] * 50     # only 1 s after release
    assert not run_basket(traj)["success"]


def test_put_down_while_held_then_release_is_not_a_drop():
    lifts = [0.0] * 10 + [0.12] * steps(1.5) + list(np.linspace(0.12, 0.0, 50)) + [0.0] * 50
    r = run_pick(lifts, attached=lambda k: k < 10 + steps(1.5) + 50)
    assert r["success"] and not r["dropped"]
