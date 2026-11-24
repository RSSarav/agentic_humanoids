"""GPU-free tests of the perception core: camera model, waist FK, localization, scene graph, labels, grid, colour."""

from __future__ import annotations

import json

import numpy as np
import pytest

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.frames import Pose, quat_from_axis_angle, quat_from_yaw
from agentic_humanoids.perception.camera import CameraModel, camera_pose_world, mount_pose_in_link
from agentic_humanoids.perception.capture.grid import button_world_placement, capture_grid
from agentic_humanoids.perception.capture.labels import map_segmentation
from agentic_humanoids.perception.color import color_name
from agentic_humanoids.perception.config import CameraConfig, LocalizeConfig, load_perception_config
from agentic_humanoids.perception.kinematics import torso_in_pelvis
from agentic_humanoids.perception.localize import estimate_from_mask, fit_plane, robust_inliers
from agentic_humanoids.perception.scene_graph import build_scene_graph, require_object, to_json
from agentic_humanoids.perception.types import GTObject, PerceptionFrame
from agentic_humanoids.perception.localize import TargetEstimate


def test_config_loads_and_overrides():
    cfg = load_perception_config()
    assert cfg.camera.width == 640 and cfg.camera.fx == 615.0 and cfg.backend in ("gt", "oracle", "learned", "hybrid")
    assert load_perception_config(["backend=learned"]).backend == "learned"


def test_pinhole_round_trip_exact():
    cam = CameraModel.from_config(CameraConfig())
    rng = np.random.default_rng(0)
    p = np.c_[rng.uniform(-0.5, 0.5, (100, 2)), rng.uniform(0.5, 3.0, 100)]
    back = cam.backproject(cam.project(p), p[:, 2])
    assert np.max(np.abs(back - p)) < 1e-9


def test_fov_matches_spec():
    cam = CameraModel.from_config(CameraConfig())
    assert abs(cam.hfov_deg - 55.0) < 0.1 and abs(cam.vfov_deg - 42.64) < 0.01


def test_waist_fk_matches_urdf_chain():
    # zero angles: torso origin offset (-0.0039635, 0, 0.044); pure pitch rotates about y at that point
    t0 = torso_in_pelvis(0.0, 0.0, 0.0)
    assert np.allclose(t0.pos, [-0.0039635, 0.0, 0.044])
    tp = torso_in_pelvis(0.0, 0.0, 0.3)
    assert np.allclose(tp.pos, t0.pos)
    assert np.allclose(tp.rotate([1.0, 0, 0]), [np.cos(0.3), 0.0, -np.sin(0.3)])


def test_camera_mount_level_and_pitched():
    level = mount_pose_in_link(CameraConfig(pitch_deg=0.0))
    assert np.allclose(level.rotate([0, 0, 1]), [1, 0, 0])  # optical axis forward
    assert np.allclose(level.rotate([0, 1, 0]), [0, 0, -1])  # image down = link down
    pitched = mount_pose_in_link(CameraConfig(pitch_deg=10.0))
    fwd = pitched.rotate([0, 0, 1])
    assert fwd[2] < 0 and abs(np.degrees(np.arcsin(-fwd[2])) - 10.0) < 1e-9


def test_camera_pose_follows_pelvis_yaw():
    cfg = CameraConfig(pitch_deg=0.0)
    a = camera_pose_world(Pose([0, 0, 0.76]), np.zeros(29), cfg)
    b = camera_pose_world(Pose([0, 0, 0.76], quat_from_yaw(np.pi / 2)), np.zeros(29), cfg)
    assert np.allclose(b.rotate([0, 0, 1]), [0, 1, 0], atol=1e-12)
    assert np.isclose(np.linalg.norm(a.pos[:2]), np.linalg.norm(b.pos[:2]))


def test_robust_and_plane_fit():
    assert robust_inliers(np.array([1.0, 1.0, 1.0, 9.0]), 3.5).tolist() == [True, True, True, False]
    rng = np.random.default_rng(1)
    pts = np.c_[rng.uniform(-0.04, 0.04, (500, 2)), rng.normal(0, 1e-4, 500)]
    R = Pose([0.1, 0.2, 1.0], quat_from_axis_angle([1, 1, 0], 0.4))
    c, n, inl, _ = fit_plane(R.apply(pts), 0.004)
    assert abs(abs(np.dot(n, R.rotate([0, 0, 1]))) - 1.0) < 1e-4 and inl.mean() > 0.99


def test_localize_synthetic_frame_exact():
    f = PerceptionFrame.synthetic_example(320, 240)
    est = estimate_from_mask(f.obs.instance_ids == 1, f.obs.depth, f.obs.K, f.obs.T_world_cam, LocalizeConfig())
    assert np.linalg.norm(est.position_w - np.array([0.99, 0.0, 1.0])) < 1e-3
    assert np.dot(est.normal_w, [-1, 0, 0]) > 0.9999


def test_localize_rejects_wall_pixels_in_mask():
    # a mask that leaks onto the wall (1 cm behind) still yields the cap face (plane fit + MAD)
    f = PerceptionFrame.synthetic_example(320, 240)
    cap = f.obs.instance_ids == 1
    leak = np.zeros_like(cap)
    r, c = np.nonzero(cap)
    leak[r.min() - 3:r.max() + 4, c.min() - 3:c.max() + 4] = True
    est = estimate_from_mask(leak, f.obs.depth, f.obs.K, f.obs.T_world_cam, LocalizeConfig(erode_px=0))
    assert abs(est.position_w[0] - 0.99) < 2e-3


def test_localize_too_few_pixels_is_typed():
    f = PerceptionFrame.synthetic_example()
    with pytest.raises(AHError) as ei:
        estimate_from_mask(np.zeros_like(f.obs.depth, bool), f.obs.depth, f.obs.K, f.obs.T_world_cam, LocalizeConfig())
    assert ei.value.code.value == "PERCEPTION_FAILED"


def test_scene_graph_frame_ordering_and_size():
    pel = Pose([1.0, 2.0, 0.76], quat_from_yaw(np.pi / 2))
    ests = [TargetEstimate(f"button_{i}", "button", np.array([1.0 - 0.1 * i, 3.2, 1.1]), np.array([0.0, -1.0, 0.0]),
                           "red", extents=np.array([0.08, 0.0, 0.08])) for i in (2, 1, 3)]
    g = build_scene_graph(ests, pel, 1.0)
    assert g.ids() == ["button_1", "button_2", "button_3"]  # deterministic order
    o = g.get("button_1")
    assert np.allclose(o.centroid, [1.2, 0.1, 1.1], atol=1e-9)  # robot_base: x = forward (world +y)
    assert np.allclose(o.normal, [-1.0, 0.0, 0.0], atol=1e-9)
    s = to_json(g)
    assert len(s.encode()) <= 2048 and json.loads(s)["objects"][0]["class"] == "button"
    with pytest.raises(AHError):
        require_object(g, "mug_1")


def test_label_mapping_rules_order():
    seg = np.array([[1, 2, 3, 4]])
    names = {"1": "/World/envs/env_0/ButtonScene/button_cap/v", "2": "/World/envs/env_0/ButtonScene/button_base/v",
             "3": "/World/envs/env_0/Robot/pelvis/v", "4": "/World/ground/terrain"}
    rules = load_perception_config().capture.seg_labels
    idx, labels = map_segmentation(seg, names, rules)
    assert [labels[i] for i in idx[0]] == ["button_1", "wall_1", "robot", "ground"]


def test_capture_grid_and_placement():
    cfg = load_perception_config().capture
    grid = capture_grid(cfg)
    assert len(grid) == 27 + 6
    p, yaw = button_world_placement(Pose([0.0, 0.0, 0.76], quat_from_yaw(0.1)),
                                    {"standoff_m": 1.0, "lateral_m": 0.0, "height_m": 1.2, "yaw_deg": 0.0})
    assert np.allclose(p, [np.cos(0.1), np.sin(0.1), 1.2]) and np.isclose(yaw, 0.1)


def test_color_names():
    assert color_name(np.array([[217, 20, 13]], np.uint8)) == "red"
    assert color_name(np.array([[204, 204, 194]], np.uint8)) == "grey"


def test_frame_io_round_trip(tmp_path):
    f = PerceptionFrame.synthetic_example()
    f.extra["cell"] = {"standoff_m": 1.0}
    p = tmp_path / "f.npz"
    f.save(p)
    g = PerceptionFrame.load(p)
    assert g.labels == f.labels and g.gt_objects == f.gt_objects and g.extra["cell"] == {"standoff_m": 1.0}
    assert np.array_equal(g.obs.rgb, f.obs.rgb) and g.obs.T_world_cam.almost_equal(f.obs.T_world_cam)
    assert isinstance(g.gt_objects[0], GTObject)
