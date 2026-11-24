"""GPU-free tests of the verifier fixes: backend-agnostic contract over ALL four backends (learned models faked),
robot_base extents convention, pelvis_source guard, tier labels, per-frame 068 guard, partial-visibility warnings,
capture plan / case geometry."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.frames import Pose, quat_from_yaw
from agentic_humanoids.perception.backends import make_backend
from agentic_humanoids.perception.config import load_perception_config
from agentic_humanoids.perception.scene_graph import require_object, summarize, to_json
from agentic_humanoids.perception.types import PerceptionFrame, RobotState
from agentic_humanoids.schemas.scene import SceneGraph

BASE = ["localize.min_pixels=10"]
SQUARE = ["objects.button_1.shape=box", "objects.button_1.extents=[0.01,0.1,0.1]"]  # synthetic patch metadata


def _frame(**kw) -> PerceptionFrame:
    return PerceptionFrame.synthetic_example(**kw)


# ----------------------------------------------------------------------------- fake learned models
class _FakeDetector:
    """Finds the red patch of the synthetic frame (stands in for OWLv2 / Grounding DINO)."""

    def __init__(self, *a, **k):
        pass

    def detect(self, rgb, prompts, threshold=0.1):
        from agentic_humanoids.perception.models.detector import Detection

        red = (rgb[..., 0] > 200) & (rgb[..., 1] < 100)
        r, c = np.nonzero(red)
        return [Detection([float(c.min()), float(r.min()), float(c.max() + 1), float(r.max() + 1)], 0.9, prompts[0])]


class _FakeSegmenter:
    def __init__(self, *a, **k):
        pass

    def segment(self, rgb, box, multimask=False):
        return (rgb[..., 0] > 200) & (rgb[..., 1] < 100), 0.95


class _FakeMonoDepth:
    """Returns the analytic depth of the synthetic scene (perfect monocular depth)."""

    def __init__(self, *a, **k):
        pass

    def depth(self, rgb):
        red = (rgb[..., 0] > 200) & (rgb[..., 1] < 100)
        return np.where(red, 0.99, 1.0).astype(np.float32)


@pytest.fixture
def fake_models(monkeypatch):
    import agentic_humanoids.perception.models.detector as det
    import agentic_humanoids.perception.models.mono_depth as md
    import agentic_humanoids.perception.models.segmenter as seg

    monkeypatch.setattr(det, "OpenVocabDetector", _FakeDetector)
    monkeypatch.setattr(seg, "BoxSegmenter", _FakeSegmenter)
    monkeypatch.setattr(md, "MonoDepth", _FakeMonoDepth)


def _downstream(graph: SceneGraph) -> dict:
    """What consumers do: pick the object by id, read robot_base numbers, serialise, summarise."""
    o = require_object(graph, "button_1")
    return {"centroid": [round(v, 2) for v in o.centroid], "normal": [round(v, 1) for v in o.normal],
            "class": o.class_name, "color": o.color_name, "json_ok": len(to_json(graph)) < 2048,
            "summary": summarize(graph).split(",")[0]}


def test_contract_all_four_backends_same_downstream(fake_models):
    cfg = load_perception_config(BASE)
    f = _frame(width=320, height=240)
    outs = {}
    for n in ("gt", "oracle", "hybrid", "learned"):
        g = make_backend(cfg, n).observe(f)
        assert type(g) is SceneGraph and g.frame == "robot_base"
        outs[n] = _downstream(g)
    assert all(v == outs["gt"] for v in outs.values()), outs


def test_hybrid_oracle_mask_mono_depth_cell(fake_models):
    cfg = load_perception_config([*BASE, "hybrid.mask_source=oracle", "hybrid.depth_source=mono"])
    r = make_backend(cfg, "hybrid").observe_detailed(_frame(width=320, height=240))
    assert r.objects["button_1"]["sources"] == {"mask": "oracle", "depth": "mono"}


# ----------------------------------------------------------------------------- extents convention
@pytest.mark.parametrize("yaw", [0.0, 0.3])
def test_gt_and_oracle_extents_agree_in_robot_base(yaw):
    f = _frame(width=320, height=240)
    f.robot = RobotState(Pose(f.robot.pelvis_w.pos, quat_from_yaw(yaw)), f.robot.q)  # robot_base rotated vs world
    cfg = load_perception_config(BASE)
    eg = np.array(make_backend(cfg, "gt").observe(f).get("button_1").extents)
    eo = np.array(make_backend(cfg, "oracle").observe(f).get("button_1").extents)
    depth = f.gt_objects[0].extents[0]
    # one view sees only the face: the difference is at most the object depth (+ pixel quantisation ~3 mm/px)
    assert np.all(np.abs(eg - eo) <= depth + 0.006), (eg, eo)
    if yaw:
        assert eg[0] > 0.02 and eo[0] > 0.02  # the face is oblique in robot_base -> x extent grows for both


# ----------------------------------------------------------------------------- guards / labels
def test_pelvis_source_perceived_is_rejected_typed():
    from agentic_humanoids.perception.perceiver import BackendPerceiver

    cfg = load_perception_config(["pelvis_source=perceived"])
    for n in ("gt", "oracle", "hybrid", "learned"):
        with pytest.raises(AHError) as ei:
            make_backend(cfg, n)
        assert ei.value.code.value == "INVALID_REQUEST"
    with pytest.raises(AHError):
        BackendPerceiver.from_config(cfg, _frame)


def test_tier_label_follows_actual_sources():
    from agentic_humanoids.perception.perceiver import BackendPerceiver

    cfg = load_perception_config(["backend=hybrid", "hybrid.mask_source=oracle", "hybrid.depth_source=mono"])
    assert BackendPerceiver.from_config(cfg, _frame).tier == \
        "hybrid (renderer segmentation ids mask + monocular metric depth)"
    cfg = load_perception_config(["backend=learned", "learned.detector=grounding_dino", "learned.use_sam=false"])
    assert BackendPerceiver.from_config(cfg, _frame).tier == "learned (grounding_dino box crop mask + monocular metric depth)"


def test_extrinsics_guard_per_frame():
    cfg = load_perception_config(BASE)
    f = _frame()
    f.extra["sim_camera_w"] = f.obs.T_world_cam.to_dict()
    assert make_backend(cfg, "oracle").observe_detailed(f).errors == []
    f.extra["sim_camera_w"] = (Pose([0.003, 0.0, 0.0]) @ f.obs.T_world_cam).to_dict()  # 3 mm off
    errs = make_backend(cfg, "oracle").observe_detailed(f).errors
    assert [e.detail["kind"] for e in errs] == ["extrinsics_guard"] and errs[0].detail["pos_mm"] == 3.0
    assert make_backend(cfg, "gt").observe_detailed(f).errors == []  # gt does not use the camera


def test_visible_fraction_full_half_and_truncated():
    cfg = load_perception_config([*BASE, *SQUARE])
    f = _frame(width=320, height=240)
    r = make_backend(cfg, "oracle").observe_detailed(f)
    assert r.scene_graph.get("button_1").visible_fraction > 0.85 and r.errors == []
    half = _frame(width=320, height=240)
    ids = half.obs.instance_ids
    cols = np.nonzero((ids == 1).any(axis=0))[0]
    ids[:, : (cols.min() + cols.max()) // 2][ids[:, : (cols.min() + cols.max()) // 2] == 1] = 2  # hide the left half
    r = make_backend(cfg, "oracle").observe_detailed(half)
    vf = r.scene_graph.get("button_1").visible_fraction
    assert 0.35 < vf < 0.65 and r.errors[0].detail["kind"] == "partial_visibility"
    cut = _frame(width=320, height=240)
    cut.obs.instance_ids[100:140, 0:2] = 1  # a strip of cap pixels touching the left image border
    cut.obs.depth[100:140, 0:2] = 0.99
    r = make_backend(cfg, "oracle").observe_detailed(cut)
    assert r.objects["button_1"]["truncated"] is True and any(e.detail["kind"] == "partial_visibility" for e in r.errors)


def test_zero_pixel_objects_are_absent_without_error():
    cfg = load_perception_config(BASE)
    f = _frame()
    f.labels[3] = "block_1"  # labelled in the segmentation rules but parked out of view
    r = make_backend(cfg, "oracle").observe_detailed(f)
    assert r.scene_graph.ids() == ["button_1"] and r.errors == []


# ----------------------------------------------------------------------------- capture plan geometry
def test_capture_plan_sets_and_proposal_ranges():
    from agentic_humanoids.perception.capture.grid import capture_plan

    plan = capture_plan(load_perception_config().capture)
    sets = [c["set"] for c in plan]
    assert sets.count("grid") == 33 and sets.count("proposal") == 30 and sets.count("cases") == 5
    prop = [c for c in plan if c["set"] == "proposal"]
    assert all(1.0 <= c["height_m"] <= 1.5 and -0.4 <= c["lateral_m"] <= 0.4 for c in prop)
    assert len({c["id"] for c in plan}) == len(plan)
    assert capture_plan(load_perception_config().capture) == plan  # seeded


def test_lateral_for_image_u_hits_the_requested_column():
    from agentic_humanoids.perception.camera import camera_pose_world
    from agentic_humanoids.perception.capture.grid import lateral_for_image_u

    cfg = load_perception_config()
    pelvis = Pose([0.0, 0.0, 0.76], quat_from_yaw(0.2))
    T = camera_pose_world(pelvis, np.zeros(29), cfg.camera)
    K = np.array([[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1.0]])
    rb = RobotState(pelvis, np.zeros(29)).robot_base_w()
    for u in (0.0, 320.0, 640.0):
        y = lateral_for_image_u(T, K, rb, 1.0, 1.1, u)
        p = T.inverse().apply(rb.apply([1.0, y, 0.0]) + [0, 0, 1.1])
        assert abs(615.0 * p[0] / p[2] + 320.0 - u) < 1e-3
