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


def _earlier_carry(pc):
    """The correction-loop scenarios below are calibrated (joint biases, error sizes) on the release the planner chose
    before the wave6 carry table / rim checks (``place.path_table_margin_m`` / ``path_container_margin_m`` /
    ``retreat_margin_m``, tested in test_orchestrator_pick.py): keep that choice here so they keep testing the correction
    loop only."""
    return pc.model_copy(update={"place": pc.place.model_copy(update={"path_table_margin_m": None, "path_container_margin_m": None,
                                                                      "retreat_margin_m": None})})


def _biased_place(pcfg, bias: float = 0.06, rt_out: list | None = None):
    """Pick on the exact fake, then give the arm a joint bias (SONIC's arm error) and place."""
    pcfg = _earlier_carry(pcfg)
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


# ---- release correction (wave4 place-correction; diagnosis in orchestrator/pick/README.md "Place: release correction")
_L4_PLAN_ARM_DEG = [5.8, -34.3, -83.9, 79.9, -0.6, -45.1, 70.9]  # base_v2 L4 s0 place command (right arm), from motion_place.npz


def test_local_correction_stays_on_the_arm_branch(pcfg):
    """The L4 s0 check 0 asked for 52 mm in -y; the IK re-solve moved the command by up to 142 deg (another branch). The
    local step moves each joint a few degrees, leaves the capped wrist pitch alone and reaches the request on the model."""
    from agentic_humanoids.orchestrator.pick.grasp import palm_offset
    from agentic_humanoids.orchestrator.pick.place_correct import arm_limits, frozen_mask, local_correction

    q = np.zeros(29)
    q[22:29] = np.radians(_L4_PLAN_ARM_DEG)
    plc = pcfg.place
    tip = palm_offset("right") + np.array([0.085, 0.055, -0.016])  # held-cube offset measured in L4 s0 (wrist frame)
    q2, info = local_correction(q, q, Pose([0.30, 0.0, 0.78]), "right", tip, [-0.004, -0.052, 0.0],
                                limits=arm_limits("right", plc.ik_joint_limits_deg), frozen=frozen_mask(plc.correction_frozen_joints),
                                damping=plc.correction_damping_m, max_step_rad=plc.correction_max_step_rad, iters=plc.correction_iters)  # fmt: skip
    assert info["model_residual_mm"] < 1.0 and info["step_max_deg"] < 30.0, info
    assert q2[27] == q[27]  # wrist pitch frozen (SONIC caps it)


def test_local_correction_moves_the_command_by_the_measured_step(pcfg):
    """The step is computed on the MEASURED arm and added to the COMMAND: a constant joint offset (SONIC error) stays."""
    from agentic_humanoids.orchestrator.pick.grasp import palm_offset
    from agentic_humanoids.orchestrator.pick.place_correct import arm_limits, local_correction

    q_cmd = np.zeros(29)
    q_cmd[22:29] = np.radians([-20.0, -20.0, 0.0, 60.0, 0.0, 0.0, 0.0])
    q_meas = q_cmd.copy()
    q_meas[22:24] += 0.10  # the arm sits 0.1 rad off the command in shoulder pitch / roll
    q2, _ = local_correction(q_meas, q_cmd, Pose([0, 0, 0.78]), "right", palm_offset("right"), [0.0, 0.04, 0.0],
                             limits=arm_limits("right", None), frozen=np.zeros(7, bool), damping=0.02, max_step_rad=0.6, iters=30)  # fmt: skip
    q3, _ = local_correction(q_meas, q_meas, Pose([0, 0, 0.78]), "right", palm_offset("right"), [0.0, 0.04, 0.0],
                             limits=arm_limits("right", None), frozen=np.zeros(7, bool), damping=0.02, max_step_rad=0.6, iters=30)  # fmt: skip
    assert np.allclose(q2[22:29] - q_cmd[22:29], q3[22:29] - q_meas[22:29], atol=1e-9)


def test_place_ik_stays_in_the_trackable_box(pcfg):
    """place_reference obeys place.ik_joint_limits_deg (shoulder yaw / wrist pitch SONIC tracks)."""
    from agentic_humanoids.orchestrator.pick.reference import palm_pelvis, place_reference

    q0 = np.zeros(29)
    q0[25] = 0.8
    p = Pose([0, 0, 0.78]).apply(palm_pelvis("right", q0) + [0.05, -0.05, 0.05])
    m, info = place_reference(q0, [0, 0, 0.78], [1, 0, 0, 0], 20.0, "right", p, [1, 0, 0], pcfg)
    yaw, pitch = np.degrees(m.q[-1][24]), np.degrees(m.q[-1][27])
    lim = pcfg.place.ik_joint_limits_deg
    assert lim["shoulder_yaw"][0] - 1e-3 <= yaw <= lim["shoulder_yaw"][1] + 1e-3 and lim["wrist_pitch"][0] - 1e-3 <= pitch <= lim["wrist_pitch"][1] + 1e-3
    assert info["ik_err_mm"] < 1.0


#: SONIC's measured steady-state stops (base_v2 telemetry): shoulder yaw ~ +-48 deg, wrist pitch ~ +-23 deg (MuJoCo order)
_SONIC_CAP = {j: (-np.radians(d), np.radians(d)) for j, d in ((17, 48.0), (24, 48.0), (20, 23.0), (27, 23.0))}
_LEGACY = ["place.correction_mode=resolve", "place.ik_joint_limits_deg={}", "place.correction_lower_z=true", "place.release_keep_inside=false"]


def _sort_place(pc, layout: int, cube: str, cap=None, bias=None, spawn=None, lean=None):
    """Sort scene on the fake (SONIC-like joint caps ``cap``, joint bias ``bias``): pick ``cube`` from ``spawn`` (default:
    the default sort spawn ``sort_spawn_xy_yaw``, the stance moved back by ``sort.standoff_back_m``; ``lean``: the fake's
    ``settle_lean_m``, default the config's) with its bucket's hand, then place it into its bucket."""
    from agentic_humanoids.orchestrator.pick.scenes import sort_scene, sort_spawn_xy_yaw

    _need_bank()
    pc = _earlier_carry(pc)
    sim = KinematicPickRuntime(pc, sort_scene(pc, layout), q_cap=cap, settle_lean_m=lean)
    rt = PickRuntime.from_config(sim, pcfg=pc, walk=False)
    sim.reset(0, sort_spawn_xy_yaw(pc) if spawn is None else tuple(spawn))
    sx, o = sim.spec.extras["sort"], sim.objects()[cube]
    pick = execute_pick_skill(SkillRequest(skill_id="pick_side_table", object_id=cube, target={"position": list(o["pos"]), "frame": "world"},
                                           options={"hand": sx["hand"][cube]}), rt)  # fmt: skip
    assert pick.status.value == "SUCCEEDED", (pick.provenance.extra.get("failure_mode"), pick.error)
    if bias is not None:
        sim.q_bias = np.asarray(bias, dtype=np.float64)
    return execute_pick_skill(SkillRequest(skill_id="place", object_id=sx["target"][cube]), rt), rt


def _need_bank():
    from agentic_humanoids.orchestrator.config import repo_root

    if not (repo_root() / "runs/motiongen/bank_pick/v1/index.json").exists():
        pytest.skip("pick bank runs/motiongen/bank_pick/v1 not built")


@pytest.mark.slow
def test_resolve_correction_diverges_under_sonic_joint_caps():
    """The measured failure on the fake: with SONIC's joint stops the unboxed place IK commands poses the arm does not
    reach, and the IK re-solve correction jumps arm branches (> 90 deg) and ends further off: refused out_of_reach.
    Pinned to the geometry it was measured in (pelvis at the sort stance, no settle lean; before the wave4 posture fix):
    from standoff 0.045 with lean 0.024 (the default spawn at 2d1ae7b) the legacy correction ended inside the opening
    (45 mm off)."""
    pc = load_pick_config(_LEGACY)
    place, rt = _sort_place(pc, 4, "cube_blue", cap=_SONIC_CAP, spawn=pc.sort.stance_xy_yaw, lean=0.0)
    pe = place.provenance.extra
    corr = pe["release_corrections"]
    assert corr[0]["err_xy_mm"] > 30.0 and max(c.get("cmd_jump_deg") or 0.0 for c in corr) > 90.0, corr
    assert not corr[-1]["inside"] and place.status.value == "TASK_FAILED" and pe["failure_mode"] == "out_of_reach", corr
    assert rt.sim.attached() == "cube_blue"


@pytest.mark.slow
def test_local_correction_converges_under_sonic_joint_caps():
    """The local correction alone (place IK NOT boxed, so the caps bite as on SONIC): it stays on the arm branch
    (command changes < 40 deg) and converges where the re-solve diverged."""
    place, _ = _sort_place(load_pick_config(["place.ik_joint_limits_deg={}"]), 4, "cube_blue", cap=_SONIC_CAP)
    pm, pe = place.metrics, place.provenance.extra
    corr = pe["release_corrections"]
    assert corr[0]["err_xy_mm"] > 30.0 and pm["release_corrections"] >= 1, corr
    assert all((c.get("cmd_jump_deg") or 0.0) < 40.0 for c in corr), corr
    assert place.status.value == "SUCCEEDED" and pm["release_gate_ok"] and corr[-1]["err_xy_mm"] < 30.0, corr


@pytest.mark.slow
def test_trackable_place_ik_and_local_correction_place_under_sonic_joint_caps(pcfg):
    """Same scene with the fix: the boxed IK stays where the arm tracks, the place succeeds inside the 30 mm gate."""
    place, _ = _sort_place(pcfg, 4, "cube_blue", cap=_SONIC_CAP)
    pm, pe = place.metrics, place.provenance.extra
    assert place.status.value == "SUCCEEDED" and pm["release_gate_ok"] and pm["release_err_xy_mm"] < 30.0, pe["release_corrections"]


#: joint bias that leaves the first check over the opening but outside the 30 mm gate (t_sort_probe layout 0, clifford
#: CPU probe with no correction: 0.03 -> 23.6 mm inside, 0.04 -> 30.4 mm inside, 0.06 -> 44.1 mm outside)
BIAS_INSIDE = 0.045


def _inject_branch_jump(monkeypatch, dq_rad: float = 0.5):
    """Every correction move ends ``dq_rad`` off in shoulder roll (outward): what an IK branch jump did on SONIC (L4 s0)."""
    import agentic_humanoids.orchestrator.pick.place_exec as pex

    real = pex._correction

    def jumped(q_cmd, q_meas, body_k, side, *a, **kw):
        ref_c, rec = real(q_cmd, q_meas, body_k, side, *a, **kw)
        n = len(ref_c.q)
        ref_c.q[n // 2 :, 23 if side == "right" else 16] += dq_rad * (-1.0 if side == "right" else 1.0)
        return ref_c, rec

    monkeypatch.setattr(pex, "_correction", jumped)


def test_correction_never_moves_an_inside_object_out(pcfg, monkeypatch):
    """L4 s0: check 0 was over the opening (52 mm off the plan), the correction moved it 158 mm off and it was refused.
    With release_keep_inside the place goes back to the best over-the-opening command and releases there."""
    _inject_branch_jump(monkeypatch)
    place = _biased_place(pcfg, bias=BIAS_INSIDE)
    pm, pe = place.metrics, place.provenance.extra
    corr = pe["release_corrections"]
    assert corr[0]["inside"] and not corr[0]["ok"], corr  # over the opening, outside the 30 mm gate
    assert not corr[1]["inside"] and corr[1]["err_xy_mm"] > corr[0]["err_xy_mm"], corr  # the (injected) jump: off the opening
    assert pe["release_correction_stop"] == "error_grew" and pe["release_reverted_to"] == 0 and pm["release_reverted"], corr
    assert len(corr) == 3 and corr[-1]["revert_to"] == 0 and corr[-1]["inside"], corr  # back over the opening
    assert pm["released"] and pm["release_inside_opening"] and place.status.value == "SUCCEEDED", (pe.get("failure_mode"), corr)


def test_correction_out_of_the_opening_without_keep_inside_is_refused(pcfg, monkeypatch):
    """The same run with release_keep_inside false (the earlier rule): corrected out of the opening, not released."""
    _inject_branch_jump(monkeypatch)
    p0 = load_pick_config(["place.release_keep_inside=false"])
    place = _biased_place(p0, bias=BIAS_INSIDE)
    pe = place.provenance.extra
    assert pe["release_corrections"][0]["inside"] and not pe["release_corrections"][-1]["inside"], pe["release_corrections"]
    assert place.status.value == "TASK_FAILED" and pe["failure_mode"] == "out_of_reach" and pe["release_reverted_to"] is None


@pytest.mark.parametrize("override, match", [
    ("place.ik_joint_limits_deg={shoulder_yawx: [-45, 45]}", "shoulder_yawx"),
    ("place.ik_joint_limits_deg={shoulder_yaw: [45, -45]}", "lo <= hi"),
    ("place.correction_frozen_joints=[wrist_pich]", "wrist_pich"),
])
def test_place_joint_names_and_bounds_are_checked_at_load(override, match):
    """A misspelled arm joint or reversed bounds fail when the config loads, not at place time."""
    from agentic_humanoids.common.config import ConfigError

    with pytest.raises(ConfigError, match=match):
        load_pick_config([override])
    load_pick_config(["place.ik_joint_limits_deg={shoulder_yaw: [-45, 45]}", "place.correction_frozen_joints=[wrist_pitch_joint]"])


@pytest.mark.parametrize("mode", ["local", "resolve"])
def test_correction_lower_z_false_never_commands_below_the_release_height(monkeypatch, mode):
    """``correction_lower_z: false`` on its own (the other fix flags unchanged): a correction never commands the held
    object below the planned release z; ``true`` (the earlier behaviour) commands it lower. Kinematics are stubbed: only the
    commanded object point of ``place_exec._correction`` is checked."""
    from agentic_humanoids.orchestrator.pick import place_exec

    monkeypatch.setattr(place_exec, "local_correction", lambda q_meas, *a, **k: (np.asarray(q_meas, float), {}))
    monkeypatch.setattr(place_exec, "arm_move_reference", lambda *a, **k: "ref")
    monkeypatch.setattr(place_exec, "_solve", lambda *a, **k: ("ref", None, None))
    target = np.array([0.5, -0.2, 0.80])
    obj_k = target + [0.03, 0.02, 0.10]  # measured object above the plan (local: the step would move it down)
    e_track = np.array([0.03, 0.02, 0.15])  # tracking error up (resolve: the pre-compensated point goes down)
    z = {}
    for lower in (False, True):
        pc = load_pick_config([f"place.correction_mode={mode}", f"place.correction_lower_z={str(lower).lower()}"])
        _, rec = place_exec._correction(np.zeros(29), np.zeros(29), Pose([0.0, 0.0, 0.78]), "right", target, obj_k, e_track,
                                        np.array([1.0, 0.0, 0.0]), np.zeros(3), pc)  # fmt: skip
        assert rec["mode"] == mode
        z[lower] = rec["object_cmd_w"][2]
    assert z[False] >= target[2] - 1e-9, z
    assert z[True] < z[False] - 0.05, z  # with the flag true the correction moves the object down (resolve: below the plan)
