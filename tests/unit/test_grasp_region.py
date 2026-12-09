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


def test_region_rejects_a_cube_off_the_palm_or_past_the_plate_edge():
    palm = Pose([0.5, 0.0, 0.9])
    g = AttachGrasp(cfg(), {"b": BOX}, side="right")
    # t_sort_fix_v3 L0 s1 attached at palm (0.091, 0.081, -0.051): face 3.1 cm off the palm, centre past the plate in z
    assert g.update(0, True, palm, np.zeros(3), {"b": Pose([0.591, 0.081, 0.849])}, {}) == []
    assert g.update(1, True, palm, np.zeros(3), {"b": Pose([0.59, 0.06, 0.85])}, {}) == []  # z -0.05: past the 0.044 plate edge
    assert g.update(2, True, palm, np.zeros(3), {"b": Pose([0.59, 0.08, 0.9])}, {}) == []  # face 3 cm off (> 2.5 cm gap)
    assert g.refusals["region"] == 3 and g.attached is None
    assert [e.kind for e in g.update(3, True, palm, np.zeros(3), {"b": Pose([0.59, 0.07, 0.9])}, {})] == ["attach"]  # 2 cm gap
    left = AttachGrasp(cfg(), {"b": BOX}, side="left")  # the gap bound is mirrored with the palm
    assert left.update(0, True, palm, np.zeros(3), {"b": Pose([0.59, -0.08, 0.9])}, {}) == []
    assert [e.kind for e in left.update(1, True, palm, np.zeros(3), {"b": Pose([0.59, -0.07, 0.9])}, {})] == ["attach"]


def test_region_box_lies_on_the_measured_hand():
    lo, hi = np.asarray(GraspConfig.from_yaml().region_palm_m)
    assert lo[0] >= 0.038 and hi[0] <= 0.175  # past the thumb post, not beyond the finger plate
    assert lo[1] >= 0.020 and -lo[2] <= 0.044 and hi[2] <= 0.044  # palm side, within the 8.8 cm plate


def test_snap_limit_refuses_or_flags_a_large_snap():
    palm = Pose([0.5, 0.0, 0.9])
    far = Pose([0.64, 0.06, 0.9])  # 5.5 cm along the fingers past the pocket: snap 55 mm
    ref = AttachGrasp(cfg(max_snap_m=0.05, max_snap_deg=30.0), {"b": BOX}, side="right")
    assert ref.update(0, True, palm, np.zeros(3), {"b": far}, {}) == [] and ref.refusals["snap"] == 1
    turned = Pose([0.585, 0.06, 0.9], quat_from_yaw(np.radians(40)))  # 40 deg off the palm-aligned faces
    assert ref.update(1, True, palm, np.zeros(3), {"b": turned}, {}) == [] and ref.refusals["snap"] == 2
    ok = ref.update(2, True, palm, np.zeros(3), {"b": Pose([0.60, 0.06, 0.9], quat_from_yaw(np.radians(20)))}, {})
    assert ok[0].kind == "attach" and ok[0].snap_m <= 0.05 and ok[0].snap_deg <= 30.0 and not ok[0].snap_over_limit
    flag = AttachGrasp(cfg(max_snap_m=0.05, snap_limit="flag"), {"b": BOX}, side="right")
    ev = flag.update(0, True, palm, np.zeros(3), {"b": far}, {})
    assert ev[0].kind == "attach" and ev[0].snap_over_limit and ev[0].snap_m > 0.05


def test_yaml_bounds_the_abstraction():
    g = GraspConfig.from_yaml()
    assert g.max_snap_m is not None and g.max_snap_deg is not None and g.snap_limit == "refuse"
    assert g.region_max_gap_m is not None


def test_cylinder_turned_about_its_axis_needs_no_snap_rotation():
    """A mug yawed 0.55 rad is the same mug: the snap must not count (or refuse) a turn about its axis."""
    palm = Pose([0.5, 0.0, 0.9])
    g = AttachGrasp(cfg(max_snap_m=0.05, max_snap_deg=30.0), {"m": ("cylinder", (0.04, 0.10, 0.0))}, side="right")
    ev = g.update(0, True, palm, np.zeros(3), {"m": Pose([0.59, 0.07, 0.9], quat_from_yaw(-0.55))}, {})
    assert ev and ev[0].kind == "attach" and ev[0].snap_deg == pytest.approx(0.0, abs=1e-6)
