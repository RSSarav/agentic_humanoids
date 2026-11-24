"""Unit tests (CPU): contact-verified button rule (085 amended), cap-contact records, Dex3 hulls, offline verifier.

Synthetic traces only (no Isaac): the cap contact a PhysX sensor would report is given as ``CapContact`` records.
Run: .envs/sonic/bin/python -m pytest tests/unit/test_sim_contact_rule.py -q
"""

from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.sim import cap_contact as cc
from agentic_humanoids.sim.cap_contact import CapContact, attribute_links, contact_arrays, contact_from_forces
from agentic_humanoids.sim.config import ButtonSceneConfig, DetectorConfig
from agentic_humanoids.sim.contact_offline import trace_from_telemetry, verify_press_offline
from agentic_humanoids.sim.detector import ButtonDetector, SimState
from agentic_humanoids.sim.dex3_hulls import HAND_LINKS, load_link_hulls, nearest_link

ROOT = Path(__file__).resolve().parents[2]
BTN = np.array([0.6, -0.2, 1.0])
NAMES = ["torso_link", "right_wrist_yaw_link"]
NEAR = np.array([[0.2, -0.2, 1.0], BTN + [-0.05, 0, 0]])  # hand origin 5 cm from the cap (within 15 cm)
HAND = CapContact(hand_push_n=2.6, total_push_n=2.6, total_force_n=2.6, hand_body_push_n={"right_wrist_yaw_link": 2.6},
                  link_force_n={"right_hand_index_1_link": 2.4, "right_hand_middle_1_link": 0.2})
OTHER = CapContact(total_push_n=2.6, total_force_n=2.6, non_hand_push_n=2.6, non_hand_force_n=2.6)
NONE = CapContact()


@pytest.fixture(autouse=True)
def _no_live_sim():
    cc.clear_live_handle()
    yield
    cc.clear_live_handle()


def run(travels, contacts, cfg=None, body_pos=NEAR):
    det = ButtonDetector(cfg)
    for k, (tr, c) in enumerate(zip(travels, contacts)):
        det.update(SimState(k, tr, BTN, NAMES, body_pos, contact=c))
    return det.result()


TRAV = [0, 0, 0.006, 0.007, 0.008, 0.007, 0]


def test_hand_touching_with_travel_is_pressed_with_link_and_force():
    r = run(TRAV, [NONE, NONE, HAND, HAND, HAND, HAND, NONE])
    assert r["success"] and r["rule"] == "contact" and r["contact_data"] == "sensor"
    assert r["activating_link"] == "right_hand_index_1_link" and r["activating_body"] == "right_wrist_yaw_link"
    assert r["first_activation_step"] == 2 and r["peak_hand_force_n"] == 2.6 and r["success_legacy"]


def test_non_hand_body_pushing_while_hand_within_15cm_is_not_pressed():
    r = run(TRAV, [NONE, NONE, OTHER, OTHER, OTHER, OTHER, NONE])
    assert not r["success"] and r["success_legacy"]  # the old proximity rule would have said "pressed"
    assert r["non_hand_activation_steps"] == 4 and r["peak_non_hand_push_n"] == 2.6 and r["activating_link"] == ""


def test_travel_without_any_contact_is_not_pressed():
    r = run(TRAV, [NONE] * len(TRAV))
    assert not r["success"] and r["uncontacted_travel_steps"] == 4 and r["hand_contact_steps"] == 0


def test_brief_or_weak_touch_is_not_pressed():
    # touch for 2 steps (< 3 consecutive)
    assert not run([0, 0.006, 0.006, 0.006, 0], [NONE, HAND, HAND, NONE, NONE])["success"]
    # touch while the travel stays under the 5 mm threshold
    assert not run([0, 0.003, 0.004, 0.004, 0.004, 0], [NONE] + [HAND] * 4 + [NONE])["success"]
    # 0.3 N push (< contact_force_min_n 0.5 N)
    weak = CapContact(hand_push_n=0.3, total_push_n=0.3, hand_body_push_n={"right_wrist_yaw_link": 0.3})
    r = run(TRAV, [NONE, NONE] + [weak] * 4 + [NONE])
    assert not r["success"] and r["hand_contact_steps"] == 0


def test_hand_plus_pushing_non_hand_body_is_vetoed():
    both = CapContact(hand_push_n=1.0, total_push_n=3.0, non_hand_push_n=2.0, hand_body_push_n={"right_wrist_yaw_link": 1.0},
                      link_force_n={"right_hand_index_1_link": 1.0})
    assert not run(TRAV, [NONE, NONE] + [both] * 4 + [NONE])["success"]


def test_legacy_rule_still_selectable_and_unchanged():
    legacy = DetectorConfig(require_contact=False)
    r = run(TRAV, [NONE, NONE, OTHER, OTHER, OTHER, OTHER, NONE], cfg=legacy)
    assert r["success"] and r["rule"] == "legacy" and not r["success_contact"] and r["activating_body"] == "right_wrist_yaw_link"
    far = np.array([[0.2, -0.2, 1.0], BTN + [-0.3, 0, 0]])  # nearest body is the hand, but 30 cm away (> 15 cm)
    assert not run(TRAV, [None] * 7, cfg=legacy, body_pos=far)["success"]


def test_missing_contact_data_falls_back_flagged_or_fails():
    r = run(TRAV, [None] * len(TRAV))
    assert r["success"] and r["rule"] == "proximity_fallback_no_contact_data" and r["contact_data"] == "none"
    r = run(TRAV, [None] * len(TRAV), cfg=DetectorConfig(missing_contact="fail"))
    assert not r["success"] and r["rule"] == "no_contact_fail"


class _FakeHandle:
    def __init__(self, contacts):
        self.contacts, self.k = list(contacts), 0

    def cap_contact(self, env_id=0):
        c = self.contacts[min(self.k, len(self.contacts) - 1)]
        self.k += 1
        return c


def test_live_handle_is_read_when_the_caller_passes_no_contact():
    h = _FakeHandle([NONE, NONE, HAND, HAND, HAND, HAND, NONE])
    cc.register_live_handle(h)
    r = run(TRAV, [None] * len(TRAV))
    assert r["success"] and r["rule"] == "contact" and r["activating_link"] == "right_hand_index_1_link"
    det = ButtonDetector()
    assert det.contact_trace()["step"].shape == (0,)


def test_live_scene_without_sensor_never_falls_back():
    h = _FakeHandle([CapContact.unavailable()])
    cc.register_live_handle(h)
    r = run(TRAV, [None] * len(TRAV))
    assert not r["success"] and r["contact_data"] == "unavailable" and r["success_legacy"]


def test_contact_trace_records_every_contact_step():
    det = ButtonDetector()
    for k, (tr, c) in enumerate(zip(TRAV, [NONE, NONE, HAND, HAND, HAND, HAND, NONE])):
        det.update(SimState(k, tr, BTN, NAMES, NEAR, contact=c))
    t = det.contact_trace()
    assert t["step"].tolist() == list(range(7)) and t["top_link"][2] == "right_hand_index_1_link"
    assert t["hand_push_n"][3] == pytest.approx(2.6)


def test_contact_from_forces_and_arrays():
    c = contact_from_forces(np.array([2.0, 0.5, 0.0]), np.array([[0.0, 0, 0], [2.0, 0.5, 0.0]]), np.array([1.0, 0, 0]))
    assert c.hand_push_n == pytest.approx(2.0) and c.non_hand_push_n == pytest.approx(0.0) and c.non_hand_force_n < 1e-9
    a = contact_arrays([c, NONE])
    assert a["cap_hand_force_n"].shape == (2, 2) and a["cap_link_force_n"].shape == (2, len(HAND_LINKS))


def test_contact_point_attribution_uses_the_wrist_pose():
    yaw90 = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])  # wrist x along world +y
    pts = np.array([[0.0, 0.215, 0.03], [0.0, 0.215, -0.03]]) + [1.0, 2.0, 0.0]
    out = attribute_links(pts, np.array([1.5, 0.5]), "right_wrist_yaw_link", np.array([1.0, 2.0, 0.0]), yaw90)
    assert out == {"right_hand_index_1_link": 1.5, "right_hand_middle_1_link": 0.5}


def test_dex3_hull_cache_matches_the_asset_geometry():
    h = load_link_hulls()
    assert len(h) == 18 and all(len(v.vertices) <= 64 for v in h.values())
    assert h["right_hand_index_1_link"].vertices[:, 0].max() == pytest.approx(0.217, abs=5e-4)  # fingertip 217 mm
    assert h["right_hand_palm_link"].vertices[:, 0].max() == pytest.approx(0.1282, abs=5e-4)
    assert nearest_link(np.array([[0.10, 0.0, 0.0]]), "left") == ["left_hand_palm_link"]


def test_yaml_makes_contact_rule_and_sensor_consistent():
    c = ButtonSceneConfig.from_yaml()
    assert c.detector.require_contact == c.contact.enabled  # the contact rule needs the cap sensor
    assert c.detector.contact_force_min_n == 0.5 and c.detector.hand_attribution_max_m == 0.15


# ---------------------------------------------------------------- offline verifier
def _orch_tel(depth_m, travels):
    T = len(travels)
    wp = np.zeros((T, 2, 3))
    wp[:, 1] = BTN - [0.217 - depth_m, -0.005, 0.028]
    wp[:, 0] = [0.0, 0.3, 0.8]
    return {"step": np.arange(T), "button_travel": np.asarray(travels, float), "button_pos": BTN, "button_yaw": 0.0,
            "wrist_pos": wp, "wrist_quat": np.tile([1.0, 0, 0, 0], (T, 2, 1)), "pressed": np.asarray(travels) > 0.005}


def test_offline_verifier_hand_reaches_the_cap_face():
    r = verify_press_offline(_orch_tel(0.007, [0, 0.0065, 0.0065, 0.0065, 0.0065, 0]), check_non_hand=False)
    assert r["contact_verified_offline"] and r["activating_link"] == "right_hand_index_1_link" and r["legacy_pressed_any"]
    assert r["n_verified"] == 4 and r["gap_mm"] < 1.5


def test_offline_verifier_short_hand_and_brief_contact_fail():
    r = verify_press_offline(_orch_tel(-0.010, [0, 0.0065, 0.0065, 0.0065, 0]), check_non_hand=False)
    assert not r["contact_verified_offline"] and r["max_gap_mm"] > 15 and "short" in r["reason"]
    r = verify_press_offline(_orch_tel(0.007, [0, 0.0065, 0.0065, 0, 0]), check_non_hand=False)
    assert not r["contact_verified_offline"] and r["n_verified"] == 2


def test_offline_verifier_reads_sim_runner_telemetry():
    tel = _orch_tel(0.007, [0, 0.0065, 0.0065, 0.0065, 0])
    names = np.array(["pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link"])
    bp = np.concatenate([np.zeros((5, 1, 3)), tel["wrist_pos"]], axis=1)
    bq = np.tile([1.0, 0, 0, 0], (5, 3, 1))
    sim = {"button_travel": tel["button_travel"], "button_pos": BTN, "button_yaw": np.float32(0.0), "bodies_pos": bp,
           "bodies_quat": bq, "body_names": names, "valid": np.array([True] * 5)}
    assert trace_from_telemetry(sim).wrist_pos.shape == (5, 2, 3)
    assert verify_press_offline(sim, check_non_hand=False)["contact_verified_offline"]


def test_offline_verifier_on_the_demo_run_matches_contact_check():
    p = ROOT / "runs/demo/e2e/20261123T193008Z/attempt0_seed0/step0_press_button/telemetry.npz"
    if not p.exists():
        pytest.skip("demo run not present")
    r = verify_press_offline(dict(np.load(p)), check_non_hand=False)
    # runs/demo/contact_check/analysis.json: index_1 5.9 mm past the face at the first >= 5 mm step (travel 5.57 mm)
    assert r["contact_verified_offline"] and r["activating_link"] == "right_hand_index_1_link"
    assert r["depth_mm"] == pytest.approx(5.9, abs=0.3) and r["link_max_depth_mm"]["right_hand_index_1_link"] == pytest.approx(10.2, abs=0.3)
