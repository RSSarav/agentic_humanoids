"""Unit tests (CPU) for issue 139 re-grounding: frame math, the predicted-contact gate, the pose-source switch."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.frames import Pose, quat_angle, quat_from_axis_angle, quat_from_yaw, quat_mul
from agentic_humanoids.orchestrator.config import load_orchestrator_config
from agentic_humanoids.orchestrator.fakes import TIP_LOCAL, synthetic_press_clip
from agentic_humanoids.orchestrator.geometry import contact_patch, press_dir_from_yaw, robot_base_pose, to_pelvis, to_world
from agentic_humanoids.orchestrator.press_clip import insert_press_stroke, press_frame, with_press_frame
from agentic_humanoids.orchestrator.regrounding import ListSource, ReGrounder, nominal_pelvis, plan_press_reach


def _cfg(*ov):
    return load_orchestrator_config(list(ov))


@pytest.mark.parametrize("seed", range(5))
def test_world_pelvis_round_trip_below_1mm_and_0p1deg(seed):
    rng = np.random.default_rng(seed)
    q = quat_mul(quat_from_yaw(rng.uniform(-np.pi, np.pi)), quat_from_axis_angle(rng.normal(size=3), rng.uniform(0, 0.3)))
    P = Pose(rng.uniform(-2, 2, 3) + [0, 0, 0.8], q)
    pts = rng.uniform(-2, 2, (50, 3))
    back = to_world(P, to_pelvis(P, pts))
    assert np.abs(back - pts).max() < 1e-3
    # orientation round trip of the frame itself
    Q = P @ (P.inverse() @ P)
    assert float(np.degrees(quat_angle(Q.quat, P.quat))) < 0.1


def test_robot_base_is_yaw_only_at_floor():
    P = Pose([1, 2, 0.76], quat_mul(quat_from_yaw(0.7), quat_from_axis_angle([0, 1, 0], 0.2)))
    rb = robot_base_pose(P)
    assert rb.pos[2] == 0.0
    assert np.allclose(to_world(rb, [0, 0, 1.0]), [1, 2, 1.0])


def test_contact_patch_front_most_along_direction():
    V = np.array([[0.1, 0, 0], [0.095, 0.01, 0], [0.0, 0, 0]])
    cp = contact_patch([1, 0, 0], np.eye(3), [1, 0, 0], V, depth_m=0.01)
    assert cp.n_vertices == 2 and np.allclose(cp.front, [1.1, 0, 0])


def test_press_frame_and_stroke_reach_target_exactly():
    m = synthetic_press_clip((0.40, -0.18, 0.15))
    c = press_frame(m, "right", [1, 0, 0])
    m2 = with_press_frame(m, c, 20)
    out, rep = insert_press_stroke(m2, "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0], standoff_m=0.06)
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    tip = ArmChain("right", TIP_LOCAL).tip_pos(out.q[out.contact_frame : out.contact_frame + 1].astype(float))[0]
    assert np.linalg.norm(tip - [0.46, -0.18, 0.15]) < 2e-3
    assert rep["stroke_frames"] >= 2 and out.num_frames > m.num_frames


def _face_near(clip, pelvis, offset):
    """Button face such that the clip (pre-press point + stroke) lands ``offset`` from its own press point."""
    from agentic_humanoids.orchestrator.regrounding import contact_patch_for

    c = press_frame(clip, "right", [1, 0, 0])
    cp = contact_patch_for(clip, "right", [1, 0, 0], frame=c)
    cfg = _cfg()
    return to_world(pelvis, cp.centroid + [cfg.press.standoff_m - cfg.press.penetration_m, 0, 0]) + np.asarray(offset)


def test_gate_passes_below_30mm_and_fires_above():
    P = Pose([0.0, 0.0, 0.78])
    clip = synthetic_press_clip((0.42, -0.18, 0.15))
    face = _face_near(clip, P, [0.0, -0.02, 0.02])
    ok = plan_press_reach(face, [1, 0, 0], P, ListSource([clip]), _cfg())
    assert ok.ok and ok.predicted_error_m < 0.03
    # without the IK post-pass the 2-3 cm offset stays; with a 10 mm gate it must be rejected
    bad = plan_press_reach(face + [0, -0.05, 0.05], [1, 0, 0], P, ListSource([clip]),
                           _cfg("regrounding.ik_postpass=false", "regrounding.max_contact_error_m=0.03"))
    assert not bad.ok and bad.error.code.value == "TARGET_UNREACHABLE"
    assert bad.predicted_error_m > 0.03


def test_correction_too_large_is_reported():
    P = Pose([0.0, 0.0, 0.78])
    clip = synthetic_press_clip((0.42, -0.18, 0.15))
    face = _face_near(clip, P, [0.0, -0.3, 0.2])  # 36 cm off the clip: beyond the 25 cm IK radius
    p = plan_press_reach(face, [1, 0, 0], P, ListSource([clip]), _cfg())
    assert not p.ok and p.error.code.value in ("GENERATION_FAILED", "TARGET_UNREACHABLE")


def test_empty_source_maps_to_no_feasible_candidate_or_source_error():
    from agentic_humanoids.common.errors import timeout_error

    class Slow:
        name = "api1"
        last_error = timeout_error("generation took too long", stage="generation")

        def candidates(self, *a, **k):
            return []

    p = plan_press_reach([0.5, -0.2, 1.0], [1, 0, 0], Pose([0, 0, 0.78]), Slow(), _cfg())
    assert p.error.code.value == "TIMEOUT"
    p2 = plan_press_reach([0.5, -0.2, 1.0], [1, 0, 0], Pose([0, 0, 0.78]), ListSource([]), _cfg())
    assert p2.error.code.value == "NO_FEASIBLE_CANDIDATE"


def test_pose_source_switch_is_config_only():
    gt = Pose([0.1, 0.02, 0.79], quat_mul(quat_from_yaw(0.1), quat_from_axis_angle([0, 1, 0], 0.05)))
    est = Pose([0.12, 0.0, 0.78])
    rb = Pose([0, 0, 0])
    src = ListSource([])
    p_gt = ReGrounder(_cfg("regrounding.pose_source=gt"), src, gt_pose=lambda: gt).pelvis_for_plan(rb)
    assert np.allclose(p_gt.pos, gt.pos) and abs(float(np.degrees(quat_angle(p_gt.quat, quat_from_yaw(0.1))))) < 1e-6  # yaw only
    p_full = ReGrounder(_cfg("regrounding.pose_source=gt", "regrounding.plan_frame=full"), src, gt_pose=lambda: gt).pelvis_for_plan(rb)
    assert np.allclose(p_full.quat, gt.quat)
    p_per = ReGrounder(_cfg("regrounding.pose_source=perception"), src, gt_pose=lambda: gt, perception_pose=lambda: est).pelvis_for_plan(rb)
    assert np.allclose(p_per.pos, est.pos)
    p_nom = ReGrounder(_cfg("regrounding.pose_source=nominal"), src, gt_pose=lambda: gt).pelvis_for_plan(rb, 0.778)
    assert np.allclose(p_nom.pos, nominal_pelvis(rb, 0.778).pos)
    from agentic_humanoids.common.errors import AHError

    with pytest.raises(AHError) as ei:
        ReGrounder(_cfg("regrounding.pose_source=perception"), src, gt_pose=lambda: gt).pelvis_for_plan(rb)
    assert ei.value.code.value == "INVALID_REQUEST"


def test_press_dir_from_yaw_unit():
    for y in np.linspace(-3, 3, 7):
        assert abs(np.linalg.norm(press_dir_from_yaw(y)) - 1) < 1e-12
