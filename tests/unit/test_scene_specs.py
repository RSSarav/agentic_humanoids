"""Unit tests: task scene specs (065/066/067.x), ground truth (154 gt backend input), button tiers, repo paths.
GPU-free (kick/sit placement on shipped imports needs MuJoCo -> sonic env; skipped if the imports are absent).

Run: .envs/sonic/bin/python -m pytest tests/unit/test_scene_specs.py -q
"""
import json
import re

import numpy as np
import pytest

from agentic_humanoids.frames import FrameContext, Pose, quat_from_yaw, transform_point
from agentic_humanoids.sim.button_tiers import sweep_cells, tier_config
from agentic_humanoids.sim.ground_truth import SceneGroundTruth, button_scene_spec, compute_ground_truth
from agentic_humanoids.sim.paths import repo_root
from agentic_humanoids.sim.scenes import build_scene
from agentic_humanoids.sim.scenes.base import primitive_extents
from agentic_humanoids.sim.scenes.sit import SitConfig

ROOT = repo_root()


def _layout(seed):
    s = build_scene("tabletop", seed=seed)
    return s, np.array([o.pos for o in s.objects[1:]])


def test_tabletop_20_seeds_distinct_valid_nonoverlapping_and_reproducible():
    layouts = []
    for seed in range(20):
        s, P = _layout(seed)
        top = s.extras["table_top_z"]
        lo, hi = np.array(s.extras["region_lo_w"]), np.array(s.extras["region_hi_w"])
        for o, p in zip(s.objects[1:], P):
            assert np.all(p[:2] >= lo - 1e-9) and np.all(p[:2] <= hi + 1e-9)
            assert p[2] - o.extents()[2] / 2 == pytest.approx(top + 0.001)     # resting just above the top
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                ri = np.linalg.norm(primitive_extents(s.objects[1 + i].shape, s.objects[1 + i].size)[:2]) / 2
                rj = np.linalg.norm(primitive_extents(s.objects[1 + j].shape, s.objects[1 + j].size)[:2]) / 2
                assert np.linalg.norm(P[i, :2] - P[j, :2]) >= ri + rj + 0.03 - 1e-9
        _, P2 = _layout(seed)
        assert np.abs(P - P2).max() < 1e-6
        layouts.append(P.round(6).tobytes())
    assert len(set(layouts)) == 20


def test_tabletop_props_and_render_objects():
    s = build_scene("tabletop", seed=0)
    names = [p.name for p in s.prop_specs()]
    assert names[:5] == ["table__top", "table__leg0", "table__leg1", "table__leg2", "table__leg3"]
    assert {p.name: p.static for p in s.prop_specs()}["box_blue"] is False
    assert len(s.render_objects()) == len(names)


def test_ball_basket_aabb_and_balls_on_table():
    s = build_scene("ball_basket", seed=4)
    lo, hi = np.array(s.extras["basket_inner_aabb"])
    basket = s.get("basket")
    blo, bhi = basket.local_aabb()
    assert np.all(lo[:2] > basket.pos[:2] + blo[:2]) and np.all(hi[:2] < basket.pos[:2] + bhi[:2])
    assert len(basket.parts) == 5 and basket.static
    r = s.extras["ball_radius_m"]
    assert r >= 0.04
    for o in s.objects[2:]:
        assert o.pos[2] == pytest.approx(s.extras["table_top_z"] + r + 0.001) and not o.static


def test_sit_chair_geometry_and_default():
    s = build_scene("sit")
    lo, hi = s.extras["seat_aabb"]
    assert hi[2] == pytest.approx(SitConfig.from_yaml().default_seat_top_z)
    assert s.get("chair").extents()[2] == pytest.approx(hi[2] + 0.45)


@pytest.mark.parametrize("clip", ["11_n", "12_n", "14_n"])
def test_kick_ball_within_1cm_of_foot_at_kick_frame(clip):
    path = ROOT / f"runs/import_dc/Kick/{clip}.npz"
    if not path.exists():
        pytest.skip("imported Kick clips not present (adapter import)")
    pytest.importorskip("mujoco")
    from agentic_humanoids.sim.kinematics import load_canonical_npz
    from agentic_humanoids.sim.scenes.kick import kick_placement_from_motion

    p = kick_placement_from_motion(load_canonical_npz(path))
    assert 0.0 <= p["foot_gap_m"] <= 0.01
    assert np.linalg.norm(p["center"] - p["foot_pos"]) < 0.3


def test_sit_chair_under_reference_pelvis_0_to_3cm():
    path = ROOT / "runs/import_dc/Sit/0_n.npz"
    if not path.exists():
        pytest.skip("imported Sit clip not present (adapter import)")
    pytest.importorskip("mujoco")
    from agentic_humanoids.sim.kinematics import load_canonical_npz
    from agentic_humanoids.sim.scenes.sit import sit_placement_from_motion

    p = sit_placement_from_motion(load_canonical_npz(path))
    assert 0.0 <= p["pelvis_low_z"] - p["seat_top_z"] <= 0.03
    s = build_scene("sit", placement=p)
    lo, hi = s.extras["seat_aabb"]
    assert lo[0] - 0.05 <= p["pelvis_pos"][0] <= hi[0] + 0.05 and lo[1] - 0.05 <= p["pelvis_pos"][1] <= hi[1] + 0.05


def test_ground_truth_frames_roundtrip_and_scene_graph():
    s = build_scene("tabletop", seed=1)
    pelvis = Pose([0.3, -0.2, 0.78], quat_from_yaw(0.7))
    gt = compute_ground_truth(s, {o.object_id: o.pose() for o in s.objects}, pelvis, env_id=3, sim_step=99)
    ctx = FrameContext(pelvis_w=pelvis)
    for o in gt.objects:
        w = transform_point(o.centroid_rb, "robot_base", "world", ctx)
        assert np.abs(np.asarray(w) - np.asarray(o.centroid_w)).max() < 1e-6
        assert o.prim_paths[0].startswith("/World/envs/env_3/Prop_")
    assert gt.instance_map() == {i + 1: o.object_id for i, o in enumerate(s.objects)}
    g = gt.to_scene_graph(exclude_classes=("table",))
    assert g.ids() == ["mug_red", "box_blue", "ball_green"] and g.frame == "robot_base"
    ob = g.get("box_blue")
    assert ob.distance_m == pytest.approx(np.linalg.norm(ob.centroid[:2]))


def test_ground_truth_json_roundtrip(tmp_path):
    spec, normals = button_scene_spec([0.6, 0.1, 1.2], 0.2, 0.04, 0.015)
    gt = compute_ground_truth(spec, {}, Pose([0, 0, 0.79]), normals_w=normals)
    p = gt.save_json(tmp_path / "gt.json")
    back = SceneGroundTruth.load_json(p)
    assert back == gt and json.loads(p.read_text())["schema_version"] == "sim_gt/1"
    assert back.get("button").normal_rb == pytest.approx([-np.cos(0.2), -np.sin(0.2), 0.0])


def test_button_tiers_and_sweep():
    main, stress = tier_config("main"), tier_config("stress")
    assert (main.button.radius_m, main.button.travel_m, main.detector.press_threshold_m) == (0.04, 0.01, 0.005)
    assert 0.010 <= stress.button.radius_m <= 0.019 and 0.002 <= stress.button.travel_m <= 0.003
    assert stress.detector.press_threshold_m < stress.button.travel_m < stress.button.protrusion_m
    cells = sweep_cells("main")
    assert {c.penetration_m for c in cells} == {0.015, 0.0175, 0.02}
    assert all(c.damping_ns_per_m == pytest.approx(2 * np.sqrt(c.stiffness_n_per_m * 0.05)) for c in cells)
    assert cells[-1].scene_config().button.stiffness_n_per_m == 1200.0
    with pytest.raises(ValueError):
        tier_config("stress", travel_m=0.005)


def test_no_host_specific_absolute_paths_in_sim_code():
    # any per-host data mount (/<name>-data/...) or per-user home (/home/<user>/, /Users/<user>/) is host-specific
    pat = re.compile(r"(?<![\w.])/(?:[\w-]+-data|home|Users)/[\w.-]+/")
    files = list((ROOT / "src/agentic_humanoids/sim").rglob("*.py")) + list((ROOT / "scripts/sim").glob("*"))
    files += list((ROOT / "configs/sim").rglob("*.yaml"))
    bad = [str(f.relative_to(ROOT)) for f in files if f.is_file() and pat.search(f.read_text(errors="ignore"))]
    assert bad == []


def test_button_gt_prim_paths_match_the_spawned_articulation():
    """GT prim paths must be the prims scene_builder spawns ({ENV_REGEX_NS}/ButtonScene/button_cap), the names
    perception's RTX segmentation reports (perception/capture/labels.py)."""
    from agentic_humanoids.sim.button_urdf import ASSET_PRIM, BASE_LINK, CAP_LINK

    spec, n = button_scene_spec([0.6, 0.0, 1.2], 0.0, 0.04, 0.015)
    gt = compute_ground_truth(spec, {}, Pose([0, 0, 0.79]), env_id=2, normals_w=n)
    assert gt.get("button").prim_paths == [f"/World/envs/env_2/{ASSET_PRIM}/{CAP_LINK}"]
    assert gt.extras["static_prim_paths"] == {"button_wall": f"/World/envs/env_2/{ASSET_PRIM}/{BASE_LINK}"}
    assert "prim_templates" not in gt.extras and "static_prim_templates" not in gt.extras
    assert gt.object_for_prim("/World/envs/env_2/ButtonScene/button_cap/visuals") == "button"
    assert gt.object_for_prim("/World/envs/env_2/ButtonScene/button_capX") is None
    assert gt.object_for_prim("/World/envs/env_2/Robot/torso_link/visuals") is None
    src = (repo_root() / "src/agentic_humanoids/sim/scene_builder.py").read_text()
    assert 'prim_path=f"{{ENV_REGEX_NS}}/{ASSET_PRIM}"' in src
    tab = build_scene("tabletop", seed=0)
    gtt = compute_ground_truth(tab, {}, Pose([0, 0, 0.79]), env_id=1)
    assert gtt.get("box_blue").prim_paths == ["/World/envs/env_1/Prop_box_blue"]
    assert gtt.object_for_prim("/World/envs/env_1/Prop_table__top/geometry") == "table"
