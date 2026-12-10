"""real.bimanual_dc: DreamControl's two-hand clip, planted, with both arms on a box's side faces (synthetic clip)."""

import numpy as np

from agentic_humanoids.real.bimanual_dc import _envelope, clip_pads, demo_box, plan_bimanual_dc, planted_bimanual_clip
from agentic_humanoids.real.config import load_real_config

DEMO = {"bimanual_dc": {"clip_npz": "<demo>"}}


def test_lift_and_return_starts_and_ends_standing_with_contact_to_set_down():
    cfg = load_real_config(overrides=DEMO)
    m = planted_bimanual_clip(cfg)
    q0 = np.asarray(cfg.export.controller_default_q_mj)
    assert np.allclose(m.q[0], q0, atol=1e-6) and np.allclose(m.q[-1], q0, atol=1e-6)
    pl = m.provenance["planted"]
    contact = next(p for p in m.phases if p.name == "contact")
    assert contact.start == m.contact_frame and contact.end == pl["contact_end_frame"] > m.contact_frame + 10


def test_box_at_the_clip_hands_plans_and_the_squeeze_holds_to_the_set_down():
    cfg = load_real_config(overrides=DEMO)
    p = plan_bimanual_dc(demo_box(cfg), cfg)
    assert p["ok"], (p["ik"], p["safety"]["failures"])
    assert abs(p["separation_after_ik_m"] - p["geometry"]["separation_m"]) < 0.01
    assert p["separation_change_in_hold_m"] < 0.02


def test_far_box_walks_narrow_box_is_refused_in_place_has_no_ik():
    cfg = load_real_config(overrides=DEMO)
    far = plan_bimanual_dc(demo_box(cfg, dx=0.5), cfg)
    assert far["walk"]["needed"] and far["ok"]
    narrow = plan_bimanual_dc(demo_box(cfg, width=0.12), cfg)
    assert not narrow["ok"] and narrow["geometry"]["error"]["reason"] == "object_too_narrow"
    sq = plan_bimanual_dc(None, cfg, in_place=True)
    assert sq["ok"] and sq["ik"] == {} and not sq["walk"]["needed"]


def test_envelope_and_pads():
    e = _envelope(30, 10, 20, 5)
    assert e[:5].max() == 0 and np.all(e[10:21] == 1) and e[26:].max() == 0
    p = clip_pads(load_real_config(overrides=DEMO))
    assert np.allclose(p["mid"], (p["left"] + p["right"]) / 2)
