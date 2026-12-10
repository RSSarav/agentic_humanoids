"""GPU-free tests of 071 tabletop localization on exact synthetic RGB-D (numpy ray casting of the sim's seeded layouts).

Real-render numbers (Isaac RTX, 20 seeds, all backends) are in internal/results/phase3_M3B_tabletop.md.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from agentic_humanoids.common.errors import ErrorCode
from agentic_humanoids.perception.config import load_perception_config
from agentic_humanoids.perception.localize_tabletop import (
    aggregate_tabletop,
    fit_table_plane,
    gt_grasp_targets,
    localize_tabletop,
    min_area_rect,
    synthetic_tabletop_frame,
    tabletop_errors,
)

NOREACH = ["tabletop.reachability=false"]


@pytest.fixture(scope="module")
def cfg():
    return load_perception_config(NOREACH)


@pytest.fixture(scope="module")
def frames(cfg):
    return [synthetic_tabletop_frame(s, cfg) for s in range(6)]


def test_config_objects_mirror_the_sim_tabletop_yaml(cfg):
    from agentic_humanoids.sim.paths import repo_root
    from agentic_humanoids.sim.scenes.base import primitive_extents

    sim = yaml.safe_load(open(repo_root() / "configs" / "sim" / "scenes" / "tabletop.yaml"))
    for o in sim["objects"]:
        m = cfg.objects[o["object_id"]]
        assert m.class_name == o["class_name"] and m.color_name == o["color_name"] and m.shape == o["shape"]
        assert np.allclose(m.extents, primitive_extents(o["shape"], o["size"]))
        assert m.rgb is None  # the sim spawns them; they must not become perception capture props
    assert set(cfg.tabletop.graspable_classes) == {o["class_name"] for o in sim["objects"]}


def test_whole_table_and_every_object_in_view(frames):
    for f in frames:
        for oid in ("table", "mug_red", "box_blue", "ball_green"):
            m = f.obs.instance_ids == f.label_index(oid)
            assert m.sum() > 300, (f.frame_id, oid)
            if oid != "table":
                assert not (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()), (f.frame_id, oid)


def test_oracle_meets_071_acceptance_on_exact_depth(frames, cfg):
    rows = [r for f in frames for r in tabletop_errors(localize_tabletop(f, cfg, "oracle"), f, cfg)]
    a = aggregate_tabletop(rows)
    assert a["detection_rate"] == 1.0
    assert a["grasp_err_mm"]["p95"] <= 15.0 and a["grasp_err_mm"]["max"] < 5.0, a["grasp_err_mm"]  # spec: 15 mm p95
    assert a["table_err_mm"]["max"] <= 5.0, a["table_err_mm"]                                     # spec: 5 mm
    assert a["approach_err_deg"]["max"] < 5.0 and a["height_err_mm"]["max"] < 3.0


def test_gt_backend_is_the_gt_rule(frames, cfg):
    f = frames[0]
    rows = tabletop_errors(localize_tabletop(f, cfg, "gt"), f, cfg)
    assert all(r["detected"] and r["grasp_err_mm"] == 0.0 and r["table_err_mm"] == 0.0 for r in rows)


def test_grasp_rules(frames, cfg):
    z, g = gt_grasp_targets(frames[0], cfg)
    for t in g.values():
        assert np.isclose(t.grasp_point_w[2], z + cfg.tabletop.grasp_height_frac * t.height_m)
        assert np.isclose(np.linalg.norm(t.approach_dir_w), 1.0) and t.approach_dir_w[2] == 0.0
        assert np.allclose(t.top_grasp_point_w, [t.center_w[0], t.center_w[1], t.top_z])
        assert t.approach_dir_w[:2] @ (t.center_w[:2] - np.asarray(cfg.tabletop.pick_stance_xy_yaw[:2])) > 0
    box = g["box_blue"]  # approach snapped to a face normal of the box
    ax = np.array([np.cos(box.yaw_rad), np.sin(box.yaw_rad)])
    assert min(abs(abs(ax @ box.approach_dir_w[:2]) - 1.0), abs(ax @ box.approach_dir_w[:2])) < 1e-9


def test_box_yaw_from_top_face(frames, cfg):
    for f in frames:
        r = localize_tabletop(f, cfg, "oracle")
        _, g = gt_grasp_targets(f, cfg)
        d = np.degrees(r.targets["box_blue"].yaw_rad - g["box_blue"].yaw_rad) % 90.0
        assert min(d, 90.0 - d) < 2.0, (f.frame_id, d)


def test_min_area_rect_and_table_plane_unit():
    xy = np.random.default_rng(0).uniform(-0.03, 0.03, (500, 2)) + [0.5, 0.1]
    c, _, size = min_area_rect(xy)
    assert np.allclose(c, [0.5, 0.1], atol=2e-3) and np.all(size < 0.061)
    rng = np.random.default_rng(1)
    top = np.c_[rng.uniform(0.6, 1.1, (400, 2)), 0.86 + rng.normal(0, 0.001, 400)]
    edge = np.c_[np.full(300, 0.55), rng.uniform(-0.5, 0.5, 300), rng.uniform(0.82, 0.86, 300)]
    t = fit_table_plane(np.r_[top, edge], load_perception_config().tabletop)
    assert abs(t.height_m - 0.86) < 1e-3 and t.tilt_deg < 1.0


def test_missing_table_is_a_typed_warning_with_fallback(frames, cfg):
    f = frames[1]
    labels = dict(f.labels)
    f.labels = {k: v for k, v in labels.items() if v != "table"}
    try:
        r = localize_tabletop(f, cfg, "oracle")
    finally:
        f.labels = labels
    assert r.table is None and sorted(r.targets) == ["ball_green", "box_blue", "mug_red"]
    kinds = [(e.code, (e.detail or {}).get("kind")) for e in r.errors]
    assert (ErrorCode.PERCEPTION_FAILED, "no_table") in kinds


def test_grounded_targets_round_trip(frames, cfg):
    f = frames[2]
    r = localize_tabletop(f, cfg, "oracle")
    rb = f.robot.robot_base_w()
    for gt_ in r.grounded_targets(rb):
        t = r.targets[gt_.object_id]
        assert np.allclose(gt_.target.to_world(), t.grasp_point_w, atol=1e-9)
        n = rb.rotate(gt_.target.approach_normal)
        assert np.allclose(n, -t.approach_dir_w, atol=1e-9)
    assert len(r.scene_graph.ids()) == 3 and "table" not in r.scene_graph.ids()


def test_037_reachability_flag_consistent():
    cfg = load_perception_config()  # reachability on (motiongen.ik workspace)
    f = synthetic_tabletop_frame(0, cfg)
    rows = tabletop_errors(localize_tabletop(f, cfg, "oracle"), f, cfg)
    assert all(r["reach_agree"] for r in rows)
    r = localize_tabletop(f, cfg, "oracle")
    assert all(t.reach_reason in ("ok", "near_limit", "out_of_reach") for t in r.targets.values())


# ----------------------------------------------------------------------------- learned path with faked models
_COLOURS = {"mug": (217, 38, 31), "box": (38, 77, 217), "ball": (38, 179, 51), "table": (115, 77, 46)}


class _FakeDetector:
    def __init__(self, *a, **k):
        pass

    def detect(self, rgb, prompts, threshold=0.1):
        from agentic_humanoids.perception.models.detector import Detection

        cls = next(k for k in _COLOURS if any(w in prompts[0] for w in (k, {"table": "table"}.get(k, k))))
        m = np.all(np.abs(rgb.astype(int) - _COLOURS[cls]) < 3, axis=-1)
        if not m.any():
            return []
        r, c = np.nonzero(m)
        return [Detection([float(c.min()), float(r.min()), float(c.max() + 1), float(r.max() + 1)], 0.9, prompts[0])]


class _FakeSegmenter:
    def __init__(self, *a, **k):
        pass

    def segment(self, rgb, box, multimask=False):
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        patch = rgb[y0:y1, x0:x1].reshape(-1, 3).astype(int)
        vals, counts = np.unique(patch, axis=0, return_counts=True)
        col = vals[np.argmax(counts)]
        return np.all(np.abs(rgb.astype(int) - col) < 3, axis=-1), 0.95


def test_hybrid_learned_masks_with_sensor_depth(monkeypatch, frames):
    import agentic_humanoids.perception.models.detector as det
    import agentic_humanoids.perception.models.segmenter as seg

    monkeypatch.setattr(det, "OpenVocabDetector", _FakeDetector)
    monkeypatch.setattr(seg, "BoxSegmenter", _FakeSegmenter)
    cfg = load_perception_config([*NOREACH, "hybrid.mask_source=learned", "hybrid.depth_source=sensor"])
    rows = []
    for f in frames[:3]:
        r = localize_tabletop(f, cfg, "hybrid")
        assert sorted(r.targets) == ["ball_1", "box_1", "mug_1"], [e.message for e in r.errors]
        assert r.table is not None
        rows += tabletop_errors(r, f, cfg)
    a = aggregate_tabletop(rows)
    assert a["detection_rate"] == 1.0 and a["grasp_err_mm"]["max"] < 5.0 and a["table_err_mm"]["max"] < 1.0


def test_raised_support_measures_an_object_on_a_stand():
    """A 4 cm level on an 18 cm stand (real capture 20261208_163313: points z 0.873-0.911, table 0.69): with
    ``raised_support`` the centre and height come from the level's own bottom; off (default), the table as before."""
    from agentic_humanoids.frames import Pose
    from agentic_humanoids.perception.config import TabletopConfig
    from agentic_humanoids.perception.localize_tabletop import TablePlane, estimate_grasp_target

    rng = np.random.default_rng(0)
    top = np.c_[rng.uniform(-0.05, 0.05, (300, 2)) + [0.8, -0.1], np.full(300, 0.911)]
    side = np.c_[np.full(100, 0.75), rng.uniform(-0.15, -0.05, 100), rng.uniform(0.873, 0.911, 100)]
    pts = np.r_[top, side]
    table = TablePlane(np.array([0.8, 0.0, 0.69]), np.array([0.0, 0.0, 1.0]), 100, 0.0)
    on = estimate_grasp_target(pts, "box_1", "box", None, table, TabletopConfig(reachability=False,
                               raised_support=True), Pose())
    off = estimate_grasp_target(pts, "box_1", "box", None, table, TabletopConfig(reachability=False), Pose())
    assert 0.873 <= on.support_z <= 0.880 and on.table_z == pytest.approx(0.69)   # 2nd percentile of its heights
    assert on.height_m == pytest.approx(0.911 - on.support_z) and 0.03 <= on.height_m <= 0.038
    assert on.center_w[2] == pytest.approx((0.911 + on.support_z) / 2, abs=0.001)
    assert on.to_dict()["support_z"] == pytest.approx(on.support_z, abs=1e-4)
    assert off.support_z is None and off.height_m == pytest.approx(0.221, abs=0.001)
    assert off.center_w[2] == pytest.approx(0.8005, abs=0.001)
    # a box on the table (near face seen down to the table) is not "raised"
    box = np.c_[np.full(100, 0.75), rng.uniform(-0.15, -0.05, 100), rng.uniform(0.695, 0.79, 100)]
    g = estimate_grasp_target(np.r_[top * [1, 1, 0] + [0, 0, 0.79], box], "box_1", "box", None, table,
                              TabletopConfig(reachability=False, raised_support=True), Pose())
    assert g.support_z is None
