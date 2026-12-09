"""place-fix defaults on the CPU fake: palm-side grasp (region attach + snap), clearance gate with re-plan, hand on the
container's side, closed-loop place into the basket with the container rest detector (and the 087 detector alongside)."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.frames import Pose, mat_to_quat
from agentic_humanoids.orchestrator.pick.config import load_pick_config
from agentic_humanoids.orchestrator.pick.execute import PickRuntime, execute_pick_skill
from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
from agentic_humanoids.orchestrator.pick.grasp import plan_side_back
from agentic_humanoids.orchestrator.pick.place_exec import release_candidates
from agentic_humanoids.orchestrator.pick.scenes import target_of, task_scene
from agentic_humanoids.orchestrator.pick.stance import stance_check
from agentic_humanoids.schemas import SkillRequest


@pytest.fixture(scope="module")
def pcfg():
    return load_pick_config()


def test_defaults_are_the_place_fix(pcfg):
    g = pcfg.grasp.for_profile("table")
    assert (g.style, g.attach_rule, g.snap) == ("side_palm", "region", True)
    assert pcfg.grasp.for_profile("ground").attach_rule == "surface"  # the ground pick keeps its weld (disclosed)
    assert pcfg.clearance.gate and pcfg.clearance.max_replans > 0
    assert pcfg.place.mode == "closed_loop" and min(pcfg.place.release_clearances_m) <= 0.10
    assert pcfg.tasks["t_sort_probe"].pick_hand == "container"


def test_side_palm_puts_the_palm_toward_the_object(pcfg):
    obj = {"object_id": "c", "shape": "box", "size": (0.06, 0.06, 0.10), "pos": (0.62, -0.10, 0.911), "yaw": 0.0}
    g = plan_side_back(obj, Pose([0.30, 0.0, 0.0]), 0.86, pcfg, gc=pcfg.grasp.for_profile("table"))
    R = g.rot_target_w()
    to_obj = np.asarray(obj["pos"]) - g.grasp_w
    assert g.side == "right" and g.grasp_w[1] < obj["pos"][1]  # right hand OUTBOARD (to the object's right)
    assert R[:, 1] @ to_obj > 0.05  # right palm normal (+y) points at the object
    palm = Pose(g.grasp_w, mat_to_quat(R))
    c = palm.inverse().apply(np.asarray(obj["pos"]))
    from agentic_humanoids.sim.grasp import GraspConfig, in_region

    assert in_region(c, "right", GraspConfig().region_palm_m)  # planned grasp = object in the palm-side region
    gl = plan_side_back(obj, Pose([0.30, 0.0, 0.0]), 0.86, pcfg, side="left", gc=pcfg.grasp.for_profile("table"))
    assert gl.side == "left" and gl.grasp_w[1] > obj["pos"][1]  # forced left hand: outboard on the object's left


def test_stance_check_with_a_forced_hand(pcfg):
    chk = stance_check(Pose([0.30, 0.0, 0.78]), [0.62, 0.12, 0.91], pcfg, side="right")
    assert chk["side"] == "right" and chk["reason"] == "lateral"  # the object is across the centreline for the right hand
    assert stance_check(Pose([0.30, 0.22, 0.78]), [0.62, 0.12, 0.91], pcfg, side="right")["in_band"]


def test_release_candidates_lowest_first():
    c = release_candidates([0.21, -0.57, 0.012], [0.51, -0.27, 0.162], np.array([0.03, 0.03, 0.05]), [0.5, -0.2], [0.2, 0.06], 0.03)
    assert len(c) == 6 and c[0][2] == pytest.approx(0.162 + 0.05 + 0.06) and c[3][2] == pytest.approx(0.162 + 0.05 + 0.2)


def _stance_rt(pcfg, task, layout, dy=0.12):
    sim = KinematicPickRuntime(pcfg, task_scene(pcfg, task, layout=layout))
    rt = PickRuntime.from_config(sim, pcfg=pcfg, walk=False)
    tgt = target_of(pcfg, task, layout)[0]
    o = sim.objects()[tgt]
    sgn = 1.0 if o["pos"][1] < 0 else -1.0
    sim.reset(0, (float(o["pos"][0]) - pcfg.approach.standoff_x_m, float(o["pos"][1]) + sgn * dy, 0.0))
    return rt, tgt, o


def test_palm_pick_then_closed_loop_place_on_the_fake(pcfg):
    rt, tgt, o = _stance_rt(pcfg, "t_sort_probe", 0)
    pick = execute_pick_skill(SkillRequest(skill_id="pick_side_table", object_id=tgt, target={"position": list(o["pos"]), "frame": "world"}), rt)
    assert pick.status.value == "SUCCEEDED", (pick.provenance.extra.get("failure_mode"), pick.error)
    m = pick.metrics
    assert m["attach_dist_mm"] is not None and m["snap_mm"] is not None and m["plan_table_penetration_mm"] <= 10.0
    assert pick.provenance.extra["attach_rule"] == "region"
    place = execute_pick_skill(SkillRequest(skill_id="place", object_id="basket"), rt)
    pm, pe = place.metrics, place.provenance.extra
    assert place.status.value == "SUCCEEDED" and pm["success"], (pe.get("failure_mode"), place.error)
    assert pe["container_detector"]["reason"] == "inside" and "basket_detector" in pe
    assert pm["release_err_xy_mm"] < 30.0 and pm["release_corrections"] == 0  # the fake tracks the plan exactly
    assert pe["release"]["object_planned_w"] and pe["release"]["object_measured_w"]
    assert m["snap_mm"] <= 50.0 and not m["snap_over_limit"] and set(pick.provenance.extra["attach_refusals"]) == {"region", "speed", "snap"}
    assert m["attach_centre_mm"] > m["attach_dist_mm"]  # centre distance vs palm-point-to-surface distance


def _pick(rt, tgt, o):
    return execute_pick_skill(SkillRequest(skill_id="pick_side_table", object_id=tgt, target={"position": list(o["pos"]), "frame": "world"}), rt)


def _biased_place(pcfg, bias: float = 0.06, rt_out: list | None = None):
    """Pick on the exact fake, then give the arm a joint bias (SONIC's arm error) and place."""
    rt, tgt, o = _stance_rt(pcfg, "t_sort_probe", 0)
    pick = _pick(rt, tgt, o)
    assert pick.status.value == "SUCCEEDED", (pick.provenance.extra.get("failure_mode"), pick.error)
    side = pick.provenance.extra["grasp_plan"]["side"]
    sh = 22 if side == "right" else 15  # shoulder pitch / roll of the grasping arm (MuJoCo order)
    rt.sim.q_bias = np.zeros(29)
    rt.sim.q_bias[sh : sh + 2] = bias
    if rt_out is not None:
        rt_out.append(rt)
    return execute_pick_skill(SkillRequest(skill_id="place", object_id="basket"), rt)


def test_place_keeps_holding_when_the_object_is_not_over_the_opening(pcfg):
    """M5 smoke L0 s0: the correction found no IK and the cube was released 140 mm off, onto the floor. With
    release_outside_opening false the object stays in the hand and the place fails out_of_reach."""
    p0 = load_pick_config(["place.correction_gain=0.0"])  # corrections cannot fix the bias
    assert p0.place.release_outside_opening is False  # the default
    rts: list = []
    place = _biased_place(p0, bias=0.35, rt_out=rts)
    pm, pe, corr = place.metrics, place.provenance.extra, place.provenance.extra["release_corrections"]
    assert not corr[-1]["inside"], corr  # the bias moved the object off the opening
    assert place.status.value == "TASK_FAILED" and pe["failure_mode"] == "out_of_reach"
    assert place.error.code.value == "TARGET_UNREACHABLE" and place.error.detail["reason"] == "out_of_reach"
    assert pm["released"] is False and pm["still_holding"] is True and rts[0].sim.attached() is not None
    assert "release" not in pe  # nothing was released


def test_place_can_still_release_outside_the_opening_when_configured(pcfg):
    p0 = load_pick_config(["place.correction_gain=0.0", "place.release_outside_opening=true"])
    place = _biased_place(p0, bias=0.35)
    assert place.provenance.extra["release"]["object_measured_w"] and place.metrics["released"] is True


def test_release_correction_converges_under_an_arm_bias(pcfg):
    place = _biased_place(pcfg)
    pm, pe = place.metrics, place.provenance.extra
    corr = pe["release_corrections"]
    assert corr[0]["err_xy_mm"] > 30.0 and not corr[0]["ok"]  # the bias puts the first release off the plan
    assert pm["release_corrections"] >= 1 and pm["release_gate_ok"], corr
    assert pm["release_err_xy_mm"] < 30.0 and pm["release_err_xy_mm"] < corr[0]["err_xy_mm"]


def test_release_correction_that_does_not_converge_releases_anyway(pcfg):
    """The opt-in old behaviour (release_outside_opening true); the default refuses, see the out_of_reach test above."""
    p0 = load_pick_config(["place.correction_gain=0.0", "place.release_outside_opening=true"])  # the bias stays
    place = _biased_place(p0)
    pm, pe = place.metrics, place.provenance.extra
    assert pm["release_corrections"] == p0.place.max_release_corrections and not pm["release_gate_ok"]
    assert pm["release_err_xy_mm"] > 30.0 and pe["release"]["object_measured_w"]  # released anyway, recorded


@pytest.mark.xfail(strict=True, reason="M4/M5 WIP level_first transit (4360fa9): after a table-clearance replan every raised "
                   "plan fails IK (ik_transit / ik_waypoint at +1/+2/+3 cm) -> plan_collision; with "
                   "reference.transit_level_first=false the first replan succeeds (rise_first), measured on clifford 2026-12-09")
def test_clearance_gate_replans_a_plan_through_the_table(pcfg, monkeypatch):
    import agentic_humanoids.orchestrator.pick.execute as ex

    real, calls = ex.clearance_report, []

    def first_penetrates(*a, **kw):
        r = dict(real(*a, **kw))
        calls.append(1)
        if len(calls) == 1:
            r["table_penetration_m"] = 0.05
        return r

    monkeypatch.setattr(ex, "clearance_report", first_penetrates)
    rt, tgt, o = _stance_rt(pcfg, "t_sort_probe", 0)
    pick = _pick(rt, tgt, o)
    m, rp = pick.metrics, pick.provenance.extra["clearance_replans"]
    assert m["clearance_replans"] == 1 and rp[0]["table_penetration_m"] == 0.05
    assert rp[1]["raise_m"] == pytest.approx(pcfg.clearance.replan_raise_m)
    assert pick.status.value == "SUCCEEDED", (pick.provenance.extra.get("failure_mode"), pick.error)


def test_clearance_gate_refuses_after_max_replans():
    p1 = load_pick_config(["clearance.table_tol_m=-1.0"])  # every plan "penetrates"
    rt, tgt, o = _stance_rt(p1, "t_sort_probe", 0)
    pick = _pick(rt, tgt, o)
    pe = pick.provenance.extra
    assert pick.status.value == "ERROR" and pe["failure_mode"] == "plan_collision"
    assert len(pe["clearance_replans"]) == p1.clearance.max_replans + 1 and not pick.metrics.get("executed")
    assert pick.error.detail["reason"] == "plan_collision" and rt.sim.attached() is None
