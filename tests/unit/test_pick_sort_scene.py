"""Sort scene (plan M5, orchestrator.pick.scenes.sort_scene), WorldState refresh (orchestrator.world), the place
container lookup (orchestrator.executors.place) and the scripted sort on the CPU kinematic fake (needs the pick bank)."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.orchestrator.config import repo_root
from agentic_humanoids.frames import Pose
from agentic_humanoids.orchestrator.executors.place import container_inner_aabb
from agentic_humanoids.orchestrator.pick.config import load_pick_config
from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
from agentic_humanoids.orchestrator.pick.scenes import sort_scene, sort_spawn_xy_yaw, task_scene
from agentic_humanoids.orchestrator.pick.sort_reach import load_sort_bins_config
from agentic_humanoids.orchestrator.world import containers_of, world_state
from agentic_humanoids.schemas import SkillRequest


@pytest.fixture(scope="module")
def pcfg():
    return load_pick_config()


@pytest.mark.parametrize("layout", range(6))
def test_scene_geometry(pcfg, layout):
    s = sort_scene(pcfg, layout)
    sc, bins = pcfg.sort, load_sort_bins_config()
    conts = s.extras["containers"]
    assert sorted(conts) == ["bucket_blue", "bucket_green", "bucket_red"]
    # same prop ids in every layout (one Isaac process moves them)
    assert sorted(o.object_id for o in s.objects) == sorted(o.object_id for o in sort_scene(pcfg, 0).objects)
    sites = bins.layouts.candidates[layout]
    front, top = s.extras["front_edge_x"], s.extras["table_top_z"]
    for cid, c in conts.items():
        lo, hi = np.asarray(c["inner_aabb"][0]), np.asarray(c["inner_aabb"][1])
        assert np.allclose(hi[:2] - lo[:2], bins.bucket.inner_size[:2])
        hs = sites[c["site"]].get("stand_m", sc.stand_m)  # the site's stand height
        assert abs(lo[2] - (hs + bins.bucket.floor_thickness_m)) < 1e-6  # floor top on the stand
        assert c["stand_m"] == hs and c["hand"] == sites[c["site"]]["hand"]
        # bucket centre = stance + site xy (stance yaw 0)
        assert np.allclose((lo[:2] + hi[:2]) / 2, np.asarray(sites[c["site"]]["xy_rb"]) + np.asarray(sc.stance_xy_yaw[:2]), atol=1e-6)
        # stand under it, same footprint centre
        st = s.get(cid.replace("bucket_", "stand_"))
        assert st.static and abs(st.size[2] - hs) < 1e-9
    sx = s.extras["sort"]
    assert sorted(sx["order"]) == ["cube_blue", "cube_green", "cube_red"]
    for cube in sx["order"]:
        o = s.get(cube)
        assert o.size == tuple(sc.cube_size) and o.color_name == cube.removeprefix("cube_")
        b = sx["target"][cube]
        assert b == "bucket_" + o.color_name and sx["hand"][cube] == conts[b]["hand"]
        # on the placing hand's side, on the table, inside the side-grasp strip
        assert (o.pos[1] < sc.stance_xy_yaw[1]) == (sx["hand"][cube] == "right")
        assert front + pcfg.scenes.strip_x[0] - 1e-9 <= o.pos[0] <= front + pcfg.scenes.strip_x[1] + 1e-9
        assert o.pos[2] > top
    # the side with two buckets is picked first, outer cube before inner
    hands = [sx["hand"][c] for c in sx["order"]]
    assert hands[0] == hands[1] != hands[2]
    assert abs(s.get(sx["order"][0]).pos[1]) > abs(s.get(sx["order"][1]).pos[1])
    # cube footprints keep min_gap_m
    cs = [np.asarray(s.get(c).pos[:2]) for c in sx["order"]]
    assert min(np.linalg.norm(cs[i] - cs[j]) for i in range(3) for j in range(i + 1, 3)) > sc.min_gap_m


def test_colours_rotate_over_layouts(pcfg):
    seen = {tuple(sort_scene(pcfg, L).extras["containers"][b]["site"] for b in ("bucket_red", "bucket_green", "bucket_blue")) for L in range(3)}
    assert len(seen) == 3
    with pytest.raises(ValueError):
        sort_scene(pcfg, 99)


def test_task_routes_and_place_lookup(pcfg):
    s = task_scene(pcfg, "t200_sort", layout=2)
    assert s.name == "pick_sort"
    ex = s.extras
    aabb, src, err = container_inner_aabb(SkillRequest(skill_id="place", object_id="bucket_green"), ex, 0.1, 0.0)
    assert src == "containers" and err is None and aabb == ex["containers"]["bucket_green"]["inner_aabb"]
    # a scene with containers but not this id: an explicit error, never a silent fallback box
    aabb, src, err = container_inner_aabb(SkillRequest(skill_id="place", object_id="bucket_purple", target={"position": [0.3, 0.3, 0.7]}), ex, 0.1, 0.0)
    assert aabb is None and err == "unknown_container"
    # the 083 basket scene keeps its basket box
    b = task_scene(pcfg, "t083")
    assert list(containers_of(b)) and container_inner_aabb(SkillRequest(skill_id="place", object_id="basket"), b.extras, 0.1, 0.0)[1] == "basket_inner_aabb"


def test_world_state_tracks_containers_and_holding(pcfg):
    sim = KinematicPickRuntime(pcfg, sort_scene(pcfg, 0))
    ws = world_state(sim)
    assert ws.held() is None and all(o.in_container is None for o in ws.objects.values())
    assert ws.container_for_color("red") == "bucket_red" and ws.robot_pose_world is not None
    # move the red cube into its bucket (kinematic fake: set the pose directly)
    lo, hi = (np.asarray(v) for v in sim.spec.extras["containers"]["bucket_red"]["inner_aabb"])
    c = (lo + hi) / 2
    sim._pose["cube_red"] = Pose([c[0], c[1], lo[2] + 0.05], [1.0, 0, 0, 0])
    ws2 = world_state(sim, ws)
    assert ws2.objects["cube_red"].in_container == "bucket_red" and ws2.scene_version == ws.scene_version + 1
    assert "in(cube_red,bucket_red)" in ws2.facts


def _need_bank():
    if not (repo_root() / "runs/motiongen/bank_pick/v1/index.json").exists():
        pytest.skip("pick bank runs/motiongen/bank_pick/v1 not built")


def _scripted_sort_l0(pcfg, **fake_kw):
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.sort import run_scripted_sort

    rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, sort_scene(pcfg, 0), **fake_kw), pcfg=pcfg, walk=False)
    ep = run_scripted_sort(rt, seed=0, spawn_xy_yaw=sort_spawn_xy_yaw(pcfg))  # the default sort spawn (stance - standoff)
    assert ep["success"] and ep["n_correct"] == 3 and ep["failure"] is None, ep["failure"]
    assert [s["skill"] for s in ep["steps"]] == ["pick_side_table", "place", "return_to_ready"] * 3
    picks = [s for s in ep["steps"] if s["skill"] == "pick_side_table"]
    assert [p["hand"] for p in picks] == [ep_h for ep_h in (rt.sim.spec.extras["sort"]["hand"][c] for c in rt.sim.spec.extras["sort"]["order"])]
    assert ep["world_state"]["holding"] == {"left": None, "right": None}
    return picks


@pytest.mark.slow
def test_scripted_sort_on_the_fake_sorts_all_three(pcfg):
    """Kinematic fake (references followed exactly): every cube ends in the bucket of its colour, picked with the
    hand on its bucket's side, through the level_first transit. Pelvis at the sort stance through the settle (spawn =
    stance at the default standoff 0, ``settle_lean_m=0``): the geometry this case was designed for."""
    _need_bank()
    picks = _scripted_sort_l0(pcfg, settle_lean_m=0.0)
    assert all(p["transit"] == "level_first" for p in picks)


@pytest.mark.slow
def test_scripted_sort_on_the_fake_with_the_settle_lean(pcfg):
    """Same episode with the config's fake settle lean (``execution.fake_settle_lean_m`` 0.024: the pelvis ends 24 mm
    ahead of the stance, as SONIC's first-pick pelvis did in Isaac): still 3/3 with the right hands, but the nearer pelvis
    does not always get the level_first transit (measured on clifford CPU: pitched_-40, pitched_25, level_first)."""
    _need_bank()
    picks = _scripted_sort_l0(pcfg)
    assert all(p["transit"] for p in picks)
