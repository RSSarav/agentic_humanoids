"""M0a sort reach map, pure parts (orchestrator.pick.sort_reach): bucket geometry, keep-outs, sweep, layout selection."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.orchestrator.pick.config import load_pick_config
from agentic_humanoids.orchestrator.pick.sort_reach import (Cell, blocked_reason, box_perturbations, bucket_inner_aabb, footprint_gap,
                                                             candidates_robust, load_sort_bins_config, perturbation_counts, perturbation_label, robust_of,
                                                             select_layouts, sites_of, sweep_cells, table_rb_aabb, to_perturbed_rb)


@pytest.fixture(scope="module")
def cfg():
    return load_sort_bins_config()


def test_bucket_aabb_matches_basket_object(cfg):
    from agentic_humanoids.sim.scenes.ball_basket import BasketConfig, basket_object

    b = cfg.bucket
    _, aabb = basket_object(BasketConfig(center_xy=[0.1, -0.5], inner_size=list(b.inner_size), wall_thickness_m=b.wall_thickness_m,
                                         floor_thickness_m=b.floor_thickness_m))
    lo, hi = bucket_inner_aabb([0.1, -0.5], 0.0, cfg)
    assert np.allclose(lo, aabb[0]) and np.allclose(hi, aabb[1])
    lo3, hi3 = bucket_inner_aabb([0.1, -0.5], 0.3, cfg)
    assert np.isclose(lo3[2] - lo[2], 0.3) and np.isclose(hi3[2] - hi[2], 0.3)


def test_table_frame_from_the_pick_config(cfg):
    pc = load_pick_config()
    lo, hi = table_rb_aabb(pc, cfg)
    # the cube sits mean(strip_x) behind the front edge and object_x_rb_m ahead of the pelvis
    assert np.isclose(lo[0] + np.mean(pc.scenes.strip_x), cfg.stance.object_x_rb_m)
    assert np.isclose(hi[0] - lo[0], pc.scenes.table["top_size"][0])


@pytest.mark.parametrize("xy,want", [([0.0, -0.5], None), ([0.0, 0.0], "robot"), ([0.5, 0.0], "table"), ([0.5, 0.8], None),
                                     ([-0.5, 0.0], None), ([0.2, -0.4], "table")])
def test_keepouts(cfg, xy, want):
    assert blocked_reason(xy, cfg) == want


def test_footprint_gap(cfg):
    o = 2 * (cfg.bucket.inner_size[0] / 2 + cfg.bucket.wall_thickness_m)
    assert np.isclose(footprint_gap([0, 0], [o + 0.1, 0], cfg), 0.1)
    assert np.isclose(footprint_gap([0, 0], [o + 0.03, o + 0.04], cfg), 0.05)   # diagonal: Euclidean corner gap
    assert footprint_gap([0, 0], [0.05, 0.0], cfg) < 0


def test_sweep_and_cell_ids(cfg):
    cells = sweep_cells(cfg)
    s = cfg.sweep
    assert len(cells) == len(s.radii_m) * len(s.angles_deg) * len(s.stands_m) * len(s.hands)
    assert len({c.key for c in cells}) == len(cells)
    c = Cell(radius_m=0.5, angle_deg=-90.0, stand_m=0.3, hand="right")
    assert np.allclose(c.xy_rb, [0.0, -0.5])


def test_select_layouts_respects_gap_and_diversity(cfg):
    rng = np.random.default_rng(0)
    sites = [{"xy_rb": rng.uniform(-0.7, 0.7, 2).round(2).tolist(), "stand_m": float(rng.choice([0.0, 0.3, 0.5])),
              "hands": ["right"], "score_mm": float(rng.uniform(0, 40))} for _ in range(30)]
    lays = select_layouts(sites, cfg)
    assert 0 < len(lays) <= cfg.layouts.n_layouts
    for lay in lays:
        assert len(lay) == cfg.layouts.n_buckets
        for i in range(len(lay)):
            for j in range(i + 1, len(lay)):
                assert footprint_gap(lay[i]["xy_rb"], lay[j]["xy_rb"], cfg) >= cfg.layouts.min_gap_m
        assert [b["xy_rb"][1] for b in lay] == sorted(b["xy_rb"][1] for b in lay)   # right to left
    best = max(b["score_mm"] for b in lays[0])   # the first layout is the best by its worst bucket
    assert all(max(b["score_mm"] for b in lay) >= best for lay in lays)


def test_select_layouts_empty_when_too_few_sites(cfg):
    assert select_layouts([{"xy_rb": [0, -0.5], "stand_m": 0.0, "hands": ["right"], "score_mm": 1.0}], cfg) == []


def test_recorded_layouts_are_geometrically_valid(cfg):
    lays = cfg.layouts.candidates
    assert len(lays) == cfg.layouts.n_layouts
    for lay in lays:
        assert len(lay) == cfg.layouts.n_buckets
        for b in lay:
            assert blocked_reason(b["xy_rb"], cfg) is None and b["stand_m"] in cfg.sweep.stands_m and b["hand"] in ("right", "left")
            ang = np.degrees(np.arctan2(b["xy_rb"][1], b["xy_rb"][0]))
            assert cfg.layouts.angle_range_deg[0] - 0.01 <= ang <= cfg.layouts.angle_range_deg[1] + 0.01
            assert (b["hand"] == "right") == (b["xy_rb"][1] < 0)   # M0a: no hand reaches a bucket on the other side
        for i in range(len(lay)):
            for j in range(i + 1, len(lay)):
                assert footprint_gap(lay[i]["xy_rb"], lay[j]["xy_rb"], cfg) >= cfg.layouts.min_gap_m


def _row(key, xy, hand, status="reachable", tier="margin", mm=0.0, stand=0.3):
    return {"key": key, "xy_rb": xy, "stand_m": stand, "hand": hand, "status": status, "tier": tier, "from_centre_mm": mm,
            "pred_rel_mm": [mm, 0, 300]}


def test_sites_filter_tier_bearing_and_robustness(cfg):
    rows = [_row("a", [0.0, -0.5], "right", mm=3.0), _row("a", [0.0, -0.5], "left", tier="detector", mm=70.0),
            _row("b", [-0.45, 0.0], "left"),                 # directly behind: outside angle_range_deg
            _row("c", [0.0, 0.5], "left", mm=5.0), _row("c", [0.0, 0.5], "right", status="unreachable")]
    s = sites_of(rows, cfg)
    assert sorted((tuple(x["xy_rb"]), tuple(x["hands"])) for x in s) == [((0.0, -0.5), ("right",)), ((0.0, 0.5), ("left",))]
    shifted = [{"key": "a", "hand": "right", "status": "reachable", "tier": "margin", "stance_delta": d} for d in ([-0.05, 0, 0], [0, 0, 5])]
    shifted += [{"key": "c", "hand": "left", "status": "blocked", "stance_delta": [0, -0.05, 0]}]
    rob = robust_of(shifted, cfg)
    assert rob == {("a", "right"): True, ("c", "left"): False}
    assert [tuple(x["xy_rb"]) for x in sites_of(rows, cfg, rob)] == [(0.0, -0.5)]
    off = cfg.model_copy(update={"layouts": cfg.layouts.model_copy(update={"require_robust": False})})
    assert len(sites_of(rows, off, rob)) == 2


def test_sites_keep_the_bearing_range_edge(cfg):
    c = Cell(radius_m=0.4, angle_deg=cfg.layouts.angle_range_deg[0], stand_m=0.3, hand="right")   # rounded xy: -120.0003 deg
    row = _row(c.key, list(c.xy_rb), "right") | {"angle_deg": c.angle_deg}
    assert len(sites_of([row], cfg)) == 1
    del row["angle_deg"]
    assert len(sites_of([row], cfg)) == 1


def test_default_perturbations_cover_x_y_and_yaw(cfg):
    p = np.asarray(cfg.stance.perturbations)
    assert p.shape[1] == 3
    for axis in range(3):   # each axis is perturbed both ways, alone and together with the others
        assert (p[:, axis] > 0).any() and (p[:, axis] < 0).any()
        alone = p[(p != 0).sum(axis=1) == 1]
        assert (alone[:, axis] > 0).any() and (alone[:, axis] < 0).any()
    assert ((p != 0).sum(axis=1) == 3).sum() == 8   # the 8 corners of the box
    assert sorted(map(tuple, p.tolist())) == sorted(box_perturbations(0.05, 0.05, 5.0))   # yaml = code default


def test_to_perturbed_rb_inverts_the_stance_move():
    rng = np.random.default_rng(1)
    for _ in range(20):
        xy, d = rng.uniform(-0.6, 0.6, 2), (*rng.uniform(-0.1, 0.1, 2), rng.uniform(-30, 30))
        a = np.radians(d[2])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        assert np.allclose(np.asarray(d[:2]) + R @ to_perturbed_rb(xy, d), xy)   # moved pelvis + its own frame = nominal
    assert np.allclose(to_perturbed_rb([0.3, 0.2]), [0.3, 0.2])


def test_keepouts_move_with_the_stance_but_not_the_table(cfg):
    table = table_rb_aabb(load_pick_config(), cfg)
    beside = [0.0, -0.36]                                   # 0.018 m outside the robot box
    assert blocked_reason(beside, cfg, table) is None
    assert blocked_reason(beside, cfg, table, delta=(0.0, -0.05, 0.0)) == "robot"   # stance steps toward the bucket
    assert blocked_reason(beside, cfg, table, delta=(0.0, 0.05, 0.0)) is None
    assert blocked_reason(beside, cfg, table, delta=(0.0, 0.0, 10.0)) == "robot"    # rotated footprint grows its AABB
    near_table = [0.11, -0.6]                               # outer x edge 0.232 < table front - margin 0.24
    assert blocked_reason(near_table, cfg, table) is None
    assert blocked_reason(near_table, cfg, table, delta=(-0.05, 0.0, 0.0)) is None   # the table does not move with the robot


def test_perturbation_labels_and_counts(cfg):
    assert [perturbation_label(d) for d in cfg.stance.perturbations][:6] == ["dx-0.05", "dx+0.05", "dy-0.05", "dy+0.05", "yaw-5", "yaw+5"]
    assert perturbation_label((-0.05, 0.05, 5.0)) == "dx-0.05 dy+0.05 yaw+5"
    rows = [{"status": "reachable", "tier": "detector", "stance_delta": [0.0, 0.0, -5.0]},
            {"status": "reachable", "tier": "margin", "stance_delta": [0.0, 0.0, -5.0]}]
    assert perturbation_counts(rows, cfg) == {"yaw-5": {"reached": 1, "of": 2, "blocked": 0}}


def test_candidates_robust_needs_every_bucket(cfg):
    lay = cfg.layouts.candidates[0]
    rows = [{"key": f"k{i}", "xy_rb": b["xy_rb"], "stand_m": b["stand_m"], "hand": b["hand"]} for i, b in enumerate(lay)]
    rob = {(f"k{i}", b["hand"]): True for i, b in enumerate(lay)}
    assert candidates_robust([lay], rows, rob) == [True]
    assert candidates_robust([lay], rows, rob | {("k1", lay[1]["hand"]): False}) == [False]
    assert candidates_robust([lay], rows[:2], rob) == [False]          # a bucket that was never evaluated
