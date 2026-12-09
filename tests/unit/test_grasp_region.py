"""Attachment grasp, ``attach_rule: region`` + snap (sim.grasp): an object beside the BACK of the hand no longer attaches,
one between the fingers and the thumb does, and the snap blends it to the canonical in-hand pose."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.frames import Pose, quat_from_yaw
from agentic_humanoids.sim.grasp import AttachGrasp, GraspConfig, canonical_rel, in_region

BOX = ("box", (0.06, 0.06, 0.10))


def cfg(**kw):
    return GraspConfig(attach_rule="region", snap=True, **kw)


def test_back_of_hand_attaches_with_surface_rule_but_not_region():
    palm = Pose([0.5, 0.0, 0.9])
    obj = Pose([0.5, -0.05, 0.9])  # 5 cm on the BACK side (-y) of a right palm, surface 2 cm away
    surf = AttachGrasp(GraspConfig(), {"b": BOX})
    assert [e.kind for e in surf.update(0, True, palm, np.zeros(3), {"b": obj}, {})] == ["attach"]
    reg = AttachGrasp(cfg(), {"b": BOX}, side="right")
    assert reg.update(0, True, palm, np.zeros(3), {"b": obj}, {}) == []


def test_palm_side_attaches_and_left_hand_is_mirrored():
    palm = Pose([0.5, 0.0, 0.9])
    right = AttachGrasp(cfg(), {"b": BOX}, side="right")
    ev = right.update(0, True, palm, np.zeros(3), {"b": Pose([0.59, 0.06, 0.9])}, {})
    assert ev[0].kind == "attach" and ev[0].rule == "region"
    left = AttachGrasp(cfg(), {"b": BOX}, side="left")
    assert left.update(0, True, palm, np.zeros(3), {"b": Pose([0.59, 0.06, 0.9])}, {}) == []
    assert [e.kind for e in left.update(1, True, palm, np.zeros(3), {"b": Pose([0.59, -0.06, 0.9])}, {})] == ["attach"]


def test_too_far_along_the_fingers_or_behind_the_thumb_does_not_attach():
    box = GraspConfig().region_palm_m
    assert not in_region([0.20, 0.05, 0.0], "right", box)  # past the fingertips' region
    assert not in_region([0.0, 0.05, 0.0], "right", box)  # at the thumb


def test_snap_blends_to_canonical_pose_and_reports_displacement():
    c = cfg(snap_blend_s=0.1)  # 5 steps
    g = AttachGrasp(c, {"b": BOX}, side="right")
    palm = Pose([0.5, 0.0, 0.9])
    obj = Pose([0.62, 0.08, 0.92], quat_from_yaw(0.3))
    ev = g.update(0, True, palm, np.zeros(3), {"b": obj}, {})[0]
    want = canonical_rel("box", BOX[1], palm.inverse() @ obj, "right", c)
    assert ev.snap_m == pytest.approx(float(np.linalg.norm(want.pos - (palm.inverse() @ obj).pos)), abs=1e-4)
    assert ev.snap_deg == pytest.approx(np.degrees(0.3), abs=0.05)
    assert ev.obj_in_palm_m == pytest.approx([0.12, 0.08, 0.02], abs=1e-6)
    mids = []
    for k in range(1, 7):
        g.update(k, True, palm, np.zeros(3), {"b": obj}, {})
        mids.append(g.object_target(palm).pos.copy())
    assert np.linalg.norm(mids[1] - want.pos - palm.pos) > 1e-4  # still blending after 2 steps
    assert g.object_target(palm).pos == pytest.approx(palm.apply(want.pos))
    assert g.rel.quat == pytest.approx(want.quat)


def test_canonical_rel_face_on_palm():
    c = GraspConfig()
    r = canonical_rel("box", (0.06, 0.06, 0.10), Pose([0.1, 0.07, 0.0], quat_from_yaw(np.pi / 2 + 0.2)), "right", c)
    assert r.pos[1] == pytest.approx(c.snap_palm_surface_m + c.snap_gap_m + 0.03)
    assert abs(r.quat[0]) == pytest.approx(np.cos(np.pi / 4), abs=1e-9)  # nearest axis-aligned rotation: 90 deg yaw
    s = canonical_rel("sphere", (0.04, 0, 0), Pose([0.1, 0.07, 0.0], quat_from_yaw(0.4)), "right", c)
    assert s.pos[1] == pytest.approx(c.snap_palm_surface_m + c.snap_gap_m + 0.04) and s.quat == pytest.approx(quat_from_yaw(0.4))
