"""orchestrator.pick (061 / 062 / 082 / 083): CPU tests with the kinematic fake runtime and a stub API-1 (synthetic clips).

Grasp = attachment abstraction (SONIC's G1 has fixed Dex3 fingers); these tests check the planning, the grasp window,
the detectors and the API-2 / API-3 wiring, not physics (that is the GPU run, scripts/orchestrator/pick_run.py).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from agentic_humanoids.frames import Pose
from agentic_humanoids.orchestrator.pick import PICK_SKILLS
from agentic_humanoids.orchestrator.pick.config import PRE_PLACE_FIX as EARLIER, load_pick_config
from agentic_humanoids.orchestrator.pick.execute import GRASP_MODE, PickRuntime, classify_failure, execute_pick_skill
from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
from agentic_humanoids.orchestrator.pick.grasp import hand_axes_world, plan_side_back
from agentic_humanoids.orchestrator.pick.reference import build_pick_reference, palm_pelvis, resolve_block
from agentic_humanoids.orchestrator.pick.scenes import target_of, task_scene
from agentic_humanoids.orchestrator.pick.servo import PickServo, remaining_pick
from agentic_humanoids.schemas import CanonicalMotion, Phase, SkillRequest, save_npz

KO = {"edge_w": [0.55, 0, 0], "approach": [1, 0, 0], "top_z": 0.86, "margin_x": 0.02, "margin_z": 0.03}


@pytest.fixture(scope="module")
def pcfg():
    return load_pick_config(["grasp.ik.restarts=12", *EARLIER])


def _stance_y(pcfg, obj_y: float) -> float:
    """Pick-stance pelvis y: 0 for the earlier styles (as before); side_palm aims the object at its standoff |y| on its
    own side (``approach.style_lateral``: the hand passes OUTBOARD of the object)."""
    if pcfg.grasp.style != "side_palm":
        return 0.0
    from agentic_humanoids.orchestrator.pick.stance import lateral_band

    return float(obj_y) - float(np.sign(obj_y)) * lateral_band(pcfg)[0]


@pytest.fixture(scope="module", params=["pre_place_fix", "defaults"])
def pcfg_both(request):
    """The end-to-end tests run on the earlier behaviour AND on the current defaults (side_palm, region attach + snap
    limit, closed-loop place, clearance gate)."""
    return load_pick_config(["grasp.ik.restarts=12", *(EARLIER if request.param == "pre_place_fix" else [])])


def synth_clip(side: str = "right", T: int = 120, c: int = 54, root=(0.0, 0.0), crouch: bool = False) -> CanonicalMotion:
    """Stand-in for an API-1 pick clip: arm swings forward to the contact frame (pelvis held)."""
    m = CanonicalMotion.standing(T)
    q = np.asarray(m.q, dtype=np.float64).copy()
    s = np.clip((np.arange(T) - 20) / (c - 20), 0, 1)
    s = 3 * s**2 - 2 * s**3
    sh, el = (22, 25) if side == "right" else (15, 18)
    q[:, sh], q[:, el] = -1.1 * s, 0.4 * s
    rp = np.asarray(m.root_pos, dtype=np.float64).copy()
    rp[:, 0] += root[0]
    rp[:, 1] += root[1]
    rp[:, 2] = 0.778
    return m.copy(q=q.astype(np.float32), root_pos=rp.astype(np.float32), contact_frame=c, end_effector=f"{side}_rubber_hand",
                  phases=[Phase("hold", 0, 20), Phase("reach", 20, c), Phase("contact", c, c + 10), Phase("retract", c + 10, T)])  # fmt: skip


class StubApi1:
    """``dict -> MotionResult-like``: synthetic clip at the request's robot_base pose (records the requests)."""

    def __init__(self, tmp_path, fail: str | None = None) -> None:
        self.tmp, self.fail, self.calls = tmp_path, fail, []

    def __call__(self, req: dict):
        self.calls.append(req)
        if self.fail:
            err = SimpleNamespace(code=SimpleNamespace(value=self.fail), detail={"reason": "out_of_reach"}, message="stub")
            return SimpleNamespace(state=SimpleNamespace(value="FAILED"), motion_path=None, error=err, provenance=SimpleNamespace(extra={}))
        fp = req["target"]["frame_pose_world"]["pos"]
        side = "left" if req["end_effector"].startswith("left") else "right"
        p = self.tmp / f"clip{len(self.calls)}.npz"
        save_npz(synth_clip(side, root=(fp[0], fp[1])), p)
        return SimpleNamespace(state=SimpleNamespace(value="SUCCEEDED"), motion_path=str(p), error=None,
                               provenance=SimpleNamespace(extra={"source": "stub", "profile": "side_stand"}))  # fmt: skip


def _rt(pcfg, task: str, tmp_path, *, layout=0, position=None, walk=False, **fake_kw) -> PickRuntime:
    spec = task_scene(pcfg, task, layout=layout, position=position)
    api1 = StubApi1(tmp_path)
    if pcfg.grasp.style == "side_palm":  # the palm grasp plans its transit from a real bank clip (bank_only, in-process); the
        _need_bank()                     # synthetic arm swing of StubApi1 leaves no collision-free transit to the outboard side
        api1 = None
    return PickRuntime.from_config(KinematicPickRuntime(pcfg, spec, **fake_kw), pcfg=pcfg, walk=walk, api1=api1)


def _req(rt: PickRuntime, oid: str, sid: str = "pick_side_table", **kw) -> SkillRequest:
    o = rt.sim.objects()[oid]
    return SkillRequest(skill_id=sid, object_id=oid, target={"position": list(o["pos"]), "frame": "world"}, seed=0, **kw)


# ---------------------------------------------------------------------------------------------------------- config / scenes
def test_config_profiles_and_registry(pcfg):
    assert set(pcfg.skills) == set(PICK_SKILLS)
    g = pcfg.grasp.for_profile("ground")
    assert (g.style, g.palm_height, g.pre_back_m) == ("side_back_down", "center", 0.0)
    assert pcfg.grasp.for_profile("table").style == "side_back"


def test_layouts_deterministic_target_side_and_clearance(pcfg):
    for L in range(4):
        s = task_scene(pcfg, "t061", layout=L)
        tgt, yr = target_of(pcfg, "t061", L)
        t = np.asarray(s.get(tgt).pos)
        assert yr[0] <= t[1] <= yr[1] and (t[1] < 0) == (L % 2 == 0)
        front = s.extras["front_edge_x"]
        for o in s.objects[1:]:
            assert front + pcfg.scenes.strip_x[0] - 1e-9 <= o.pos[0] <= front + pcfg.scenes.strip_x[1] + 1e-9
            if o.object_id != tgt:
                assert np.linalg.norm(np.asarray(o.pos[:2]) - t[:2]) >= pcfg.scenes.target_clear_m - 1e-9
        assert task_scene(pcfg, "t061", layout=L).get(tgt).pos == s.get(tgt).pos


# ---------------------------------------------------------------------------------------------------------- grasp geometry
def test_side_back_plan_attach_distance_and_transit(pcfg):
    from agentic_humanoids.sim.grasp import GraspConfig

    obj = {"object_id": "mug", "shape": "cylinder", "size": (0.04, 0.10, 0.0), "pos": (0.61, -0.2, 0.911), "yaw": 0.0}
    g = plan_side_back(obj, Pose([0.26, 0.0, 0.0]), 0.86, pcfg, front_edge_w=[0.55, 0, 0], approach_w=[1, 0, 0])
    assert g.side == "right" and g.surface_dist_m < GraspConfig.from_yaml().epsilon_m
    assert g.grasp_w[1] > obj["pos"][1]  # right hand passes on the object's left (back of the hand toward it)
    assert g.extra["transit_w"][0] < 0.55 and g.hi_w[2] > 0.86 + 0.10
    R = hand_axes_world([1, 0, 0])
    assert np.allclose(R @ [0, 1, 0], [0, 1, 0])  # palm normal (+y wrist) = left of the approach


@pytest.mark.parametrize("ko", [None, KO])
def test_reference_hits_waypoints_and_window_at_contact(pcfg, ko):
    obj = {"object_id": "mug", "shape": "cylinder", "size": (0.04, 0.10, 0.0), "pos": (0.61, -0.2, 0.911), "yaw": 0.0}
    g = plan_side_back(obj, Pose([0.26, 0.0, 0.0]), 0.86, pcfg, front_edge_w=None if ko is None else ko["edge_w"], approach_w=[1, 0, 0])
    ref, info = build_pick_reference(synth_clip(root=(0.26, 0.0)), g, pcfg, keepout=ko)
    c = info["contact_frame"]
    pel = Pose(np.asarray(ref.root_pos[c], dtype=float), np.asarray(ref.root_quat[c], dtype=float))
    assert np.linalg.norm(pel.apply(palm_pelvis("right", ref.q[c])) - g.grasp_w) < 2e-3
    assert ref.provenance["grasp_window"]["open_frame"] == c == ref.contact_frame
    assert info["reach_mode"] == ("blend" if ko is None else "cut_transit")
    lift = pel.apply(palm_pelvis("right", ref.q[info["lift_start"] + info["counts"]["lift"] - 1]))
    assert lift[2] - g.grasp_w[2] > 0.14


def test_resolve_block_and_remaining_pick(pcfg):
    obj = {"object_id": "mug", "shape": "cylinder", "size": (0.04, 0.10, 0.0), "pos": (0.61, -0.2, 0.911), "yaw": 0.0}
    g = plan_side_back(obj, Pose([0.26, 0.0, 0.0]), 0.86, pcfg, approach_w=[1, 0, 0])
    ref, info = build_pick_reference(synth_clip(root=(0.26, 0.0)), g, pcfg)
    f = info["pre_grasp_frame"] + 5
    r2 = resolve_block(ref, f, [0.0, 0.0, -0.02], pcfg)
    c = info["contact_frame"]
    dz = palm_pelvis("right", r2.q[c])[2] - palm_pelvis("right", ref.q[c])[2]
    assert abs(dz + 0.02) < 2e-3 and r2.num_frames == ref.num_frames
    assert remaining_pick(ref, f).provenance["grasp_window"]["open_frame"] == c - f


def test_pick_servo_swaps_on_arm_bias(pcfg):
    obj = {"object_id": "mug", "shape": "cylinder", "size": (0.04, 0.10, 0.0), "pos": (0.61, -0.2, 0.911), "yaw": 0.0}
    g = plan_side_back(obj, Pose([0.26, 0.0, 0.0]), 0.86, pcfg, approach_w=[1, 0, 0])
    ref, info = build_pick_reference(synth_clip(root=(0.26, 0.0)), g, pcfg)
    sv = PickServo(pcfg, ref, g, n_lead=0)
    f = info["pre_grasp_frame"] + 12
    q = np.asarray(ref.q[f], dtype=float).copy()
    q[25] += 0.15  # elbow bias -> hand error of several cm
    st = {"q": q, "root_pos": np.asarray(ref.root_pos[f], dtype=float), "root_quat": np.asarray(ref.root_quat[f], dtype=float)}
    out = sv(None, int(np.ceil(f * 50 / 20)), st)
    assert out is not None and sv.log[-1].get("swapped") and np.linalg.norm(sv.log[-1]["err_mm"]) > 10


# ---------------------------------------------------------------------------------------------------------- API-2
def _need_bank():
    from agentic_humanoids.orchestrator.config import repo_root

    if not (repo_root() / "runs/motiongen/bank_pick/v1/index.json").exists():
        pytest.skip("pick bank runs/motiongen/bank_pick/v1 not built (step 1)")


def test_api2_ground_pick_succeeds_on_the_fake(pcfg, tmp_path):
    _need_bank()  # the crouch comes from the real API-1 ground clip (bank_only, in-process); a synthetic stand clip cannot reach
    rt = _rt(pcfg, "t062", tmp_path, position=[0.62, -0.18])
    rt.api1 = None
    rt.sim.reset(0)
    res = execute_pick_skill(_req(rt, "ball_red", "pick_ground"), rt, run_dir=tmp_path / "g")
    assert res.status.value == "SUCCEEDED" and res.metrics["success"] and res.metrics["attached"]
    assert res.provenance.extra["grasp_mode"] == GRASP_MODE and res.provenance.extra["grasp_plan"]["style"] == "side_back_down"
    assert (tmp_path / "g" / "plan.json").exists() and (tmp_path / "g" / "result.json").exists()
    assert res.provenance.extra["api1"]["profile"] == "ground"


def test_api2_table_pick_via_execute_skill_dispatch(pcfg_both, tmp_path):
    pcfg = pcfg_both
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime, execute_skill, validate_request

    rt = _rt(pcfg, "t061", tmp_path)
    tgt = target_of(pcfg, "t061", 0)[0]
    o = rt.sim.objects()[tgt]
    rt.sim.reset(0, (float(o["pos"][0]) - pcfg.approach.standoff_x_m, _stance_y(pcfg, o["pos"][1]), 0.0))  # at the pick stance (no walk bank here)
    req = _req(rt, tgt)
    assert validate_request(req) == ("pick_side_table", None)
    orch = OrchestratorRuntime(sim=rt.sim, cfg=rt.ocfg, press_source=None, extra={"pick": rt})  # type: ignore[arg-type]
    res = execute_skill(req, orch)
    assert res.status.value == "SUCCEEDED", res.provenance.extra.get("failure_mode")
    assert res.provenance.extra["pick_block"]["reach_mode"] == "cut_transit"
    assert res.metrics["max_lift_m"] >= 0.10 and res.metrics["hold_time_s"] >= 1.0


def _pick_9cm_off(pcfg, tmp_path, **fake_kw):
    """t061 pick from the pick stance with the target layer 9 cm off in y (e.g. perception): (runtime, result)."""
    rt = _rt(pcfg, "t061", tmp_path, **fake_kw)
    tgt = target_of(pcfg, "t061", 0)[0]
    o = rt.sim.objects()[tgt]
    rt.sim.reset(0, (float(o["pos"][0]) - pcfg.approach.standoff_x_m, _stance_y(pcfg, o["pos"][1]), 0.0))
    p = list(o["pos"])
    p[1] += 0.09
    return rt, execute_pick_skill(SkillRequest(skill_id="pick_side_table", object_id=tgt, target={"position": p, "frame": "world"}), rt)


def test_api2_failures_are_typed(pcfg_both, tmp_path):
    pcfg = pcfg_both
    # settle_lean_m=0: the pelvis stays at the pick stance through the settle (the geometry this case was designed
    # for); with the config's lean see test_api2_9cm_off_target_with_the_settle_lean
    _, res = _pick_9cm_off(pcfg, tmp_path, settle_lean_m=0.0)
    # the palm never comes within the 4 cm attach distance
    assert res.status.value == "TASK_FAILED" and res.provenance.extra["failure_mode"] in ("tracking", "grasp_window", "drift")
    rt2 = _rt(pcfg, "t062", tmp_path, position=[0.62, -0.18])
    rt2.api1 = StubApi1(tmp_path, fail="TARGET_UNREACHABLE")
    r2 = execute_pick_skill(_req(rt2, "ball_red", "pick_ground"), rt2)
    assert r2.status.value == "ERROR" and r2.provenance.extra["failure_mode"] == "out_of_workspace"
    r3 = execute_pick_skill(SkillRequest(skill_id="place", object_id="basket", target={"position": [0.4, -0.4, 0.1]}), rt2)
    assert r3.error.code.value == "INVALID_REQUEST" and r3.error.detail["reason"] == "not_holding"


def test_api2_9cm_off_target_with_the_settle_lean(pcfg_both, tmp_path):
    """The same 9 cm-off target with the config's fake settle lean (``execution.fake_settle_lean_m``, 0.024): the pelvis
    moves 24 mm toward the table on the first bank-frame-0 hold. Measured on the fake: the earlier back-of-hand grasp
    still fails in execution (TASK_FAILED tracking); the side_palm defaults find no collision-free IK transit to the
    off target from the nearer pelvis and refuse before executing (ERROR ik, TARGET_UNREACHABLE ik_transit)."""
    pcfg = pcfg_both
    rt, res = _pick_9cm_off(pcfg, tmp_path)
    assert rt.sim.settle_lean_m == pytest.approx(pcfg.execution.fake_settle_lean_m) and rt.sim.settle_lean_m > 0
    if pcfg.grasp.style == "side_palm":
        assert res.status.value == "ERROR" and res.provenance.extra["failure_mode"] == "ik"
        assert res.error.code.value == "TARGET_UNREACHABLE" and res.error.detail["reason"] == "ik_transit"
    else:
        assert res.status.value == "TASK_FAILED" and res.provenance.extra["failure_mode"] in ("tracking", "grasp_window", "drift")


def test_classify_failure_table():
    assert classify_failure({"success": False, "fell": True}) == "fall"
    assert classify_failure({"success": False, "attached": True, "dropped": False}) == "lift_short"
    assert classify_failure({"success": False, "attached": False, "obj_moved_before_attach_mm": 45.0}) == "grasp_window"
    assert classify_failure({"success": False, "attached": False, "palm_within_eps": False, "drift_mm": 80, "tracking_err_mm": 20}) == "drift"


def test_held_radius_is_the_half_extent():
    from agentic_humanoids.orchestrator.pick.execute import _held_radius

    assert _held_radius({"shape": "sphere", "size": [0.04, 0.0, 0.0]}) == 0.04  # 083 ball: unchanged
    assert _held_radius({"shape": "cylinder", "size": [0.04, 0.10, 0.0]}) == 0.05  # mugs: the earlier hard-coded 0.05
    assert _held_radius({"shape": "box", "size": [0.06, 0.06, 0.10]}) == 0.05  # box_blue: unchanged
    assert _held_radius({"shape": "box", "size": [0.06, 0.06, 0.06]}) == 0.03  # M0b 6 cm cube (was 0.05)


def test_place_uses_the_cube_half_extent_on_the_fake(pcfg_both, tmp_path):
    pcfg = pcfg_both
    rt = _rt(pcfg, "t_sort_probe", tmp_path)
    tgt = target_of(pcfg, "t_sort_probe", 0)[0]
    o = rt.sim.objects()[tgt]
    rt.sim.reset(0, (float(o["pos"][0]) - pcfg.approach.standoff_x_m, _stance_y(pcfg, o["pos"][1]), 0.0))  # at the pick stance (no walk bank here)
    pick = execute_pick_skill(_req(rt, tgt), rt)
    assert pick.status.value == "SUCCEEDED", pick.provenance.extra.get("failure_mode")
    seen: list[float] = []
    start = rt.sim.start_basket_detector
    rt.sim.start_basket_detector = lambda aabb, oid, r: (seen.append(r), start(aabb, oid, r))[1]
    place = execute_pick_skill(SkillRequest(skill_id="place", object_id="basket", target={"position": [0.36, -0.42, 0.1]}), rt)
    assert seen == [0.03], (seen, place.provenance.extra.get("failure_mode"))
    hi_z = place.provenance.extra["container_inner_aabb"][1][2]
    if pcfg.place.mode == "open_loop" and place.provenance.extra.get("place_release_mode") == "ordered":  # centre = rim + half + height
        dz = place.provenance.extra["object_target_w"][2] - hi_z - 0.03
        assert min(abs(dz - h) for h in pcfg.place.release_heights_m) < 2e-4  # rounded to 0.1 mm


@pytest.mark.parametrize("margin", [None, 0.01])
def test_place_carry_is_checked_against_the_table(pcfg, tmp_path, margin):
    """wave6: a release whose planned carry sweeps the held cube into the table top is retried as a two-stage carry
    (retreat behind the edge, then place) or skipped (path_table) for the next candidate; the chosen carry is clear, or
    the violation is disclosed. ``null`` = the earlier behaviour (no check)."""
    from agentic_humanoids.frames import Pose
    from agentic_humanoids.orchestrator.pick.place_exec import table_path_violation, table_slab

    cfg = pcfg.model_copy(update={"place": pcfg.place.model_copy(update={"path_table_margin_m": margin,
                                                                         "retreat_margin_m": None if margin is None else 0.04})})
    rt = _rt(cfg, "t_sort_probe", tmp_path)
    tgt = target_of(cfg, "t_sort_probe", 0)[0]
    o = rt.sim.objects()[tgt]
    rt.sim.reset(0, (float(o["pos"][0]) - cfg.approach.standoff_x_m, _stance_y(cfg, o["pos"][1]), 0.0))
    assert execute_pick_skill(_req(rt, tgt), rt).status.value == "SUCCEEDED"
    place = execute_pick_skill(SkillRequest(skill_id="place", object_id="basket", target={"position": [0.36, -0.42, 0.1]}), rt)
    ex = place.provenance.extra
    flagged = [t for t in ex.get("place_tried", []) if t["error"] == "path_table"]
    if margin is None:
        assert not flagged and "path_table_violation_mm" not in ex
        return
    assert all(t["path_table_mm"] > 0 and t["frame"] >= 0 for t in flagged)
    slab = table_slab(rt.sim.spec.extras, cfg.scenes.table)
    assert slab is not None and slab[2] == rt.sim.spec.extras["table_top_z"]
    if ex.get("place_release_mode") == "ordered" and "path_table_violation_mm" not in ex:  # the chosen carry is clear
        if "place_carry" in ex:  # two-stage: the via point is behind the table's front edge
            assert ex["place_carry"]["mode"].startswith("retreat") and ex["place_carry"]["via_w"][0] < slab[0][0]
        else:
            assert np.round(ex["object_target_w"], 3).tolist() not in [t["object_target_w"] for t in flagged]
    del Pose, table_path_violation


def test_two_stage_carry_clears_a_table_the_direct_move_crosses():
    """retreat_point + concat_carry on a synthetic arm: the direct min-jerk move to a point below and beside a table top
    dips into it; going via the retreat point does not (FK of the right arm, pelvis at 0.78 m)."""
    from agentic_humanoids.frames import Pose
    from agentic_humanoids.orchestrator.pick.grasp import palm_offset
    from agentic_humanoids.orchestrator.pick.place_correct import arm_move_reference
    from agentic_humanoids.orchestrator.pick.place_exec import _predict, concat_carry, retreat_point, table_path_violation
    from agentic_humanoids.orchestrator.pick.grasp import solve_hand_pose

    body, relp, half = Pose([0.0, 0.0, 0.78]), np.array([0.08, 0.05, 0.0]), np.array([0.03, 0.03, 0.05])
    tip = palm_offset("right") + relp
    q0, _ = solve_hand_pose("right", np.zeros(29), np.array([0.40, -0.20, 0.25]), None, tip=tip)  # held object high over the table
    q1, _ = solve_hand_pose("right", q0, np.array([0.15, -0.30, -0.15]), None, tip=tip)  # low, behind / beside the table
    c0, c1 = _predict(q0, body, "right", relp)[1], _predict(q1, body, "right", relp)[1]
    slab = ((0.30, 0.90), (-0.5, 0.5), float(c0[2]) - 0.12)  # top 12 cm below the start, front edge between the two points
    assert c0[0] > 0.30 > c1[0] and c1[2] < slab[2]
    direct = arm_move_reference(q0, q1, body, "right", 20.0, 2.0, 0.5, "direct")
    via = retreat_point(c0, slab, half, 0.04)
    assert via is not None and via[0] == pytest.approx(0.30 - 0.03 - 0.04)
    qv, inf = solve_hand_pose("right", q0, body.inverse().apply(via), None, tip=tip)
    assert inf["pos_err_m"] < 0.01
    a = arm_move_reference(q0, qv, body, "right", 20.0, 1.0, 0.5, "a")
    b = arm_move_reference(qv, q1, body, "right", 20.0, 1.0, 0.5, "b")
    two = concat_carry(a, 20, b)
    d_direct, _ = table_path_violation(direct.q, body, "right", relp, half, slab, 0.01)
    d_two, _ = table_path_violation(two.q, body, "right", relp, half, slab, 0.01)
    assert d_two < d_direct, (d_two, d_direct)


def test_carry_rim_check_covers_every_sort_bucket(pcfg):
    """The carry clearance check sees every container's walls (not only the table): a held cube swept across a
    non-target bucket below its rim is flagged; the lift-first via point clears every rim by the configured margin;
    inside the target's opening is allowed."""
    from agentic_humanoids.orchestrator.pick.place_exec import container_walls, lift_point, walls_violation
    from agentic_humanoids.orchestrator.pick.scenes import sort_scene

    m = float(pcfg.place.path_container_margin_m)
    assert m > 0
    ex = sort_scene(pcfg, 0).extras
    walls = container_walls(ex, "bucket_red")
    assert len(walls) == 3 and sum(w[3] is not None for w in walls) == 1
    blue = ex["containers"]["bucket_blue"]
    (lx, ly, _), (hx, hy, rim) = blue["inner_aabb"]
    assert blue["wall_m"] > 0
    half = [0.03, 0.03, 0.05]
    # straight line at rim height across the blue bucket's wall: flagged by about half height + margin
    path = [[lx - 0.2, 0.5 * (ly + hy), rim], [lx, 0.5 * (ly + hy), rim], [0.5 * (lx + hx), 0.5 * (ly + hy), rim]]
    d, k = walls_violation(path, half, walls, m)
    assert d == pytest.approx(half[2] + m, abs=1e-3) and k >= 1
    via = lift_point(path[0], walls, half, m)
    assert via is not None and via[2] - half[2] >= max(w[2] for w in walls) + m - 1e-6
    lifted = [[p[0], p[1], via[2]] for p in path]
    assert walls_violation(lifted, half, walls, m) == (0.0, -1)
    # the same low point inside the target's (blue) opening is the place itself, not a hit
    own = container_walls(ex, "bucket_blue")
    assert walls_violation([path[2]], half, own, m) == (0.0, -1)


def test_pick_place_summary_counts_final_rest_separately_from_the_detector():
    """M0b review: a cube released outside the BasketDetector's shrunk box that lands inside the basket is a detector
    failure but a final-rest success; the summary reports both."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts/orchestrator/pick_run.py"
    spec = importlib.util.spec_from_file_location("pick_run_m0b", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def row(pick: bool, det: bool, final: bool | None) -> dict:
        return {"pick_success": pick, "place_success": det, "side": "right", "release_from_centre_mm": None, "wall_s": 1.0,
                "pick": {"failure_mode": None if pick else "drift"},
                "place": {"failure_mode": None if det else ("drop" if pick else "not_holding"), "final_obj_in_aabb": final}}

    rows = [row(True, True, True), row(True, False, True), row(True, False, False), row(False, False, None)]
    s = mod.pick_place_summary(rows)
    assert (s["basket_detector"], s["final_rest_in_container"], s["final_rest_in_container_given_pick"]) == ("1/4", "2/4", "2/3")


# ---------------------------------------------------------------------------------------------------------- API-3
def test_api3_ball_to_basket_and_plan_only(pcfg_both, tmp_path):
    pcfg = pcfg_both
    from agentic_humanoids.agent import GoldenSet
    from agentic_humanoids.orchestrator.execute_instruction import execute_instruction
    from agentic_humanoids.orchestrator.pick.instruction import GTPickPerceiver, make_pick_instruction_runtime

    rt = _rt(pcfg, "t083", tmp_path)
    b = rt.sim.objects()["ball_red"]
    rt.sim.reset(0, (float(b["pos"][0]) - pcfg.approach.standoff_x_m, _stance_y(pcfg, b["pos"][1]), 0.0))
    irt = make_pick_instruction_runtime(rt, GTPickPerceiver(rt.sim), place_executable=True)
    res = execute_instruction("Pick up the red ball from the table and put it in the basket", None, irt, {"case_id": "multi_006"})
    assert res.status.value == "SUCCEEDED", [s.provenance.extra.get("failure_mode") for s in res.step_results]
    assert [s.skill_id for s in res.step_results] == ["pick_side_table", "place"]
    assert res.step_results[1].metrics["success"] and res.provenance.extra["agent_source"] == "replay (pre-built outputs)"
    gs = GoldenSet.load()
    c = gs.get("multi_001")
    r0 = execute_instruction(c.instruction, gs.scene(c), make_pick_instruction_runtime(rt, GTPickPerceiver(rt.sim)), {"case_id": "multi_001"})
    assert r0.status.value == "ABORTED" and r0.provenance.extra.get("plan_only") and not r0.step_results


def test_api3_nl_green_mug_selects_the_right_object(pcfg_both, tmp_path):
    pcfg = pcfg_both
    from agentic_humanoids.orchestrator.execute_instruction import execute_instruction
    from agentic_humanoids.orchestrator.pick.instruction import GTPickPerceiver, make_pick_instruction_runtime

    rt = _rt(pcfg, "t082", tmp_path, layout=1)
    m = rt.sim.objects()["mug_green"]
    rt.sim.reset(0, (float(m["pos"][0]) - pcfg.approach.standoff_x_m, _stance_y(pcfg, m["pos"][1]), 0.0))
    res = execute_instruction("Pick up the green mug on the table", None, make_pick_instruction_runtime(rt, GTPickPerceiver(rt.sim)),
                              {"case_id": "attr_013"})  # fmt: skip
    assert [d.object_id for d in res.decisions] == ["mug_green"]
    assert res.status.value == "SUCCEEDED" and res.step_results[0].provenance.extra["grasp_plan"]["side"] == "left"


def test_api2_fall_during_pick_is_aborted_not_a_crash(pcfg_both, tmp_path):
    pcfg = pcfg_both
    """A fall mid-pick returns ABORTED + ROBOT_FELL (regression: the abort handler raised UnboundLocalError)."""
    rt = _rt(pcfg, "t061", tmp_path, fall_after_s=0.5)
    tgt = target_of(pcfg, "t061", 0)[0]
    o = rt.sim.objects()[tgt]
    rt.sim.reset(0, (float(o["pos"][0]) - pcfg.approach.standoff_x_m, _stance_y(pcfg, o["pos"][1]), 0.0))
    res = execute_pick_skill(_req(rt, tgt), rt, run_dir=tmp_path / "fall")
    assert res.status.value == "ABORTED", (res.status, res.error)
    assert res.error is not None and res.error.code.value == "ROBOT_FELL"
    assert res.metrics["fell"] is True and res.metrics["executed"] is True
    assert res.provenance.extra["failure_mode"] == "fall"
