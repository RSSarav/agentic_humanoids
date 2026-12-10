"""What the agent sees when a pick fails (wave4 pick-failure-reason): a structured error with measured facts.

Every non-success ``pick_side_table`` result carries an ``ErrorInfo`` (``TRACKING_FAULT``, stage ``execute``), a one-line
message with the measured numbers and flat scalar ``detail`` that ``SkillToolEnv`` passes to the model as
``data["error_detail"]``. The failures are forced in the kinematic pick fake (``orchestrator.pick.fakes``): a capped
shoulder joint (the hand never reaches the cube: no attach), ``drop_at_lift_m`` (the cube is released during the
lift) and a constrained transit search (keep-out margin / IK limit: ``ik_transit`` plan failure). The end-to-end cases
need the pick motion bank (``runs/motiongen/bank_pick/v1``).
Run: CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q tests/unit/test_pick_failure_reason.py
"""

from __future__ import annotations

import pytest

from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall
from agentic_humanoids.agent.loop import AgentLoop
from agentic_humanoids.agent.loop_config import load_loop_config
from agentic_humanoids.orchestrator.agent_env import SkillToolEnv
from agentic_humanoids.orchestrator.pick.config import load_pick_config
from agentic_humanoids.orchestrator.pick.execute import PickRuntime
from agentic_humanoids.orchestrator.pick.failure import attach_limits, pick_failure_error
from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
from agentic_humanoids.orchestrator.pick.reference import transit_failure
from agentic_humanoids.orchestrator.pick.scenes import sort_scene
from agentic_humanoids.sim.grasp import GraspConfig

#: shoulder pitch joint of each arm (MuJoCo order); capping it near 0 keeps the hand at the hip (it never reaches the cube)
SHOULDER_PITCH = {"left": 15, "right": 22}
#: the keys the agent must see for a no-attach failure (task statement)
NO_ATTACH_KEYS = {"reason", "failed_phase", "failure_mode", "hand", "object_id", "object_x_rb_m", "object_y_rb_m", "palm_obj_min_mm",
                  "attach_rule", "attach_refused_region_steps", "attach_refused_speed_steps", "attach_refused_snap_steps",
                  "align_frac", "drift_mm_at_grasp", "max_lift_m", "dropped", "attached"}  # fmt: skip


@pytest.fixture(scope="module")
def pcfg():
    return load_pick_config()


def _ref_cfg(pcfg, **reference):
    """``pcfg`` with ``reference`` fields replaced (a copy; the shared config is not changed)."""
    return pcfg.model_copy(update={"reference": pcfg.reference.model_copy(update=reference)})


def _env(pcfg, layout=0, **fake_kw):
    sim = KinematicPickRuntime(pcfg, sort_scene(pcfg, layout), **fake_kw)
    rt = PickRuntime.from_config(sim, pcfg=pcfg, walk=False)
    if not rt.ocfg.path("runs/motiongen/bank_pick/v1/index.json").exists():
        pytest.skip("pick motion bank runs/motiongen/bank_pick/v1 not present")
    sim.reset(0, tuple(pcfg.sort.stance_xy_yaw))
    sim.hold(pcfg.execution.object_settle_s, name="object_settle")
    sx = sim.spec.extras["sort"]
    cube = sx["order"][0]
    return SkillToolEnv(rt), cube, sx["hand"][cube]


class Scripted:
    name, model = "scripted", "scripted-v1"

    def __init__(self, calls):
        self.calls, self.n = calls, 0

    def complete(self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None):
        name, args = self.calls[min(self.n, len(self.calls) - 1)]
        self.n += 1
        return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)])


# ------------------------------------------------------------------------------------------------- pure (no bank needed)
def test_attach_limits_come_from_the_grasp_config():
    g = GraspConfig.from_yaml()
    assert attach_limits("surface", False)["attach_epsilon_mm"] == round(1000 * g.epsilon_m, 1)
    r = attach_limits("region", True)
    assert r["attach_region_max_gap_mm"] == round(1000 * g.region_max_gap_m, 1) and "attach_epsilon_mm" not in r
    assert r["attach_max_rel_speed_mps"] == g.max_rel_speed_mps


def test_no_attach_error_from_the_measured_posture_c_numbers():
    """posture_c call 6 (Isaac): left hand, blue cube 0.285 m ahead, y 0.068 m; before this change error was null."""
    m = {"success": False, "attached": False, "dropped": False, "palm_obj_min_mm": 61.4, "palm_err_at_contact_mm": 85.6,
         "attach_refused_region_steps": 80, "attach_refused_speed_steps": 0, "attach_refused_snap_steps": 0,
         "drift_mm_at_grasp": 13.4, "max_lift_m": 0.0, "grasp_moment": "closest"}  # fmt: skip
    e = pick_failure_error("pick_side_table", "cube_blue", m, {"hand": "left", "object_x_rb_m": 0.285, "object_y_rb_m": 0.068,
                                                               "failure_mode": "tracking", "align_frac": 1.0, **attach_limits("region", True)})  # fmt: skip
    assert e.code.value == "TRACKING_FAULT" and e.stage == "execute"
    d = e.detail
    assert (d["reason"], d["failed_phase"], d["hand"], d["palm_obj_min_mm"], d["attach_refused_region_steps"]) == ("no_attach", "grasp", "left", 61.4, 80)
    assert all(v is None or isinstance(v, (str, int, float, bool)) for v in d.values())  # flat scalars only
    assert "grasp_moment" not in d  # only the listed metric keys
    for s in ("61.4 mm", "85.6 mm", "region 80", "x 0.285 y 0.068 m", "13.4 mm", "left hand"):
        assert s in e.message, (s, e.message)
    assert "palm min 61.4 mm to surface (region rule: not used)" in e.message  # region rule: palm value not compared
    s = pick_failure_error("pick_side_table", "cube_blue", m, {"hand": "left", **attach_limits("surface", False)}).message
    assert "palm <= 40.0 mm from surface" in s and "region rule: not used" not in s
    assert len(e.message) <= 300  # SkillToolEnv shows the first 300 characters
    assert not any(w in e.message.lower() for w in ("try", "should", "retry", "switch"))  # facts, no advice


def test_transit_failure_reports_one_variant_with_its_own_numbers():
    tried = [{"variant": "level_first", "ik_err_mm": 4.2, "keepout_frames": 6}, {"variant": "pitched_-40", "ik_err_mm": 12.5, "keepout_frames": 2}]
    d = transit_failure(tried, 0.025)
    assert (d["closest_variant"], d["closest_ik_err_mm"], d["closest_keepout_frames"]) == ("pitched_-40", 12.5, 2)
    assert "pitched_-40 (fewest keep-out frames within the IK limit), IK 12.5 mm, 2 keep-out frames" in d["message"]
    assert "4.2" not in d["message"]  # the earlier message paired level_first's 4.2 mm with pitched_-40's 2 frames
    assert "0 keep-out frames" not in transit_failure(tried, 0.025, gate=False)["message"]


def test_transit_failure_ranks_like_the_search():
    """_plan_transit's fallback: IK error <= transit_max_err_m first, then (keep-out frames, IK error)."""
    tried = [{"variant": "level_first", "ik_err_mm": 4.2, "keepout_frames": 6}, {"variant": "rise_first", "ik_err_mm": 31.0, "keepout_frames": 0},
             {"variant": "pitched_-40", "ik_err_mm": 12.5, "keepout_frames": 2}, {"variant": "pitched_25", "ik_err_mm": 9.0, "keepout_frames": 2}]  # fmt: skip
    d = transit_failure(tried, 0.025)  # rise_first has 0 frames but fails the IK limit: not named
    assert (d["closest_variant"], d["closest_met_ik_limit"]) == ("pitched_25", True)  # 2 frames, 9.0 < 12.5 mm
    d = transit_failure(tried, 0.004)  # nothing within 4 mm: the smallest IK error is named, and the message says so
    assert (d["closest_variant"], d["closest_ik_err_mm"], d["closest_met_ik_limit"]) == ("level_first", 4.2, False)
    assert "no variant met IK <= 4.0 mm" in d["message"]
    # the unrounded errors decide the limit (4.04 mm rounds to 4.0 but is over a 4.0 mm limit)
    assert transit_failure(tried, 0.004, errs_m=[0.00404, 0.031, 0.0125, 0.009])["closest_met_ik_limit"] is False


# ------------------------------------------------------------------------------------------------- agent env (kinematic fake)
def test_success_has_no_error(pcfg):
    env, cube, hand = _env(pcfg)
    r = env.run_skill("pick_side_table", cube, {"hand": hand})
    assert r.ok and r.error_code is None and "error_detail" not in r.data
    assert env.calls[-1]["error"] is None


def test_no_attach_reaches_the_agent_as_error_detail(pcfg):
    hand = _env(pcfg)[2]  # the hand the scripted sort uses for the first cube
    # settle_lean_m=0: the shoulder cap forces a no-attach for the pelvis at the stance; the fake's pre-pick lean
    # (execution.fake_settle_lean_m, 24 mm closer) lets the capped arm still reach the cube.
    env, cube, _ = _env(pcfg, q_cap={SHOULDER_PITCH[hand]: (-0.2, 0.5)}, settle_lean_m=0.0)
    prov = Scripted([("pick_side_table", {"object_id": cube, "hand": hand}), ("done", {"summary": "stop"})])
    cfg = load_loop_config(list(pcfg.sort.agent.loop_set))
    res = AgentLoop(prov, cfg=cfg).run("sort", env)
    tr = res.steps[0].result  # the ToolResult the model receives
    assert tr.ok is False and tr.error_code == "TRACKING_FAULT"
    d = tr.data["error_detail"]
    assert NO_ATTACH_KEYS <= set(d), NO_ATTACH_KEYS - set(d)
    assert (d["reason"], d["failed_phase"], d["hand"], d["object_id"], d["attached"]) == ("no_attach", "grasp", hand, cube, False)
    assert d["failure_mode"] in ("tracking", "drift", "grasp_window") and d["failure_mode"] == tr.data["failure_mode"]
    rule = d["attach_rule"]
    assert rule == pcfg.grasp.attach_rule
    lim = attach_limits(rule, pcfg.grasp.snap)
    assert all(d[k] == v for k, v in lim.items())  # thresholds = configs/sim/grasp.yaml with the pick's rule
    assert d["palm_obj_min_mm"] is None or d["palm_obj_min_mm"] > 0
    o = env.sim.objects()[cube]["pos"]
    sx, sy, _ = pcfg.sort.stance_xy_yaw
    assert abs(d["object_x_rb_m"] - (o[0] - sx)) < 0.01 and abs(d["object_y_rb_m"] - (o[1] - sy)) < 0.01  # stance robot frame
    assert tr.message.startswith(f"pick_side_table({cube}): no attach, {hand} hand") and len(tr.message) <= 300
    assert env.calls[0]["error"] == "TRACKING_FAULT" and env.calls[0]["error_reason"] == "no_attach"


def test_drop_during_the_lift_reaches_the_agent(pcfg):
    env, cube, hand = _env(pcfg, drop_at_lift_m=0.12)  # lifted past the detector's 0.10 m, then released
    r = env.run_skill("pick_side_table", cube, {"hand": hand})
    assert r.ok is False and r.error_code == "TRACKING_FAULT"
    d = r.data["error_detail"]
    assert (d["reason"], d["failed_phase"], d["attached"], d["dropped"], d["released"]) == ("dropped", "hold", True, True, True)
    assert d["max_lift_m"] >= 0.12 - 1e-6 and d["lift_required_m"] == 0.10 and d["hold_required_s"] == 1.0
    assert 0.12 - 1e-6 <= d["release_lift_m"] <= d["max_lift_m"] and d["attached_at_end"] is False
    assert r.data["failure_mode"] == "drop" and r.data["state"]["holding"] is None
    assert f"attached to the {hand} hand, then dropped at lift {d['release_lift_m']:.3f} m (hold phase)" in r.message


@pytest.mark.parametrize("drop_at", [0.03, 0.08])
def test_release_below_the_detector_lift_is_stated(pcfg, drop_at):
    """Released below the detector's lift_m (0.10): the detector counts no drop (it does only after lift_m), so the
    error says what the per-step attach state measured: attached, then released at that lift height."""
    env, cube, hand = _env(pcfg, drop_at_lift_m=drop_at)
    r = env.run_skill("pick_side_table", cube, {"hand": hand})
    d = r.data["error_detail"]
    assert r.ok is False and r.error_code == "TRACKING_FAULT"
    assert (d["reason"], d["failed_phase"], d["attached"], d["dropped"], d["released"], d["attached_at_end"]) == (
        "released", "lift", True, False, True, False)
    assert drop_at - 1e-6 <= d["release_lift_m"] < d["lift_required_m"] and d["max_lift_m"] < d["lift_required_m"]
    assert r.data["failure_mode"] == "lift_short" and r.data["state"]["holding"] is None  # classify_failure's label
    assert f"then released at lift {d['release_lift_m']:.3f} m (lift phase; not attached at the end" in r.message
    assert len(r.message) <= 300


def test_ik_transit_failure_reaches_the_agent(pcfg):
    """A forced ik_transit plan failure (every transit variant crosses a 0.5 m keep-out margin above the table) reaches
    the model as error_detail through SkillToolEnv, naming the variant the search ranks first with its own numbers."""
    env, cube, hand = _env(_ref_cfg(pcfg, keepout_margin_z_m=0.5))
    r = env.run_skill("pick_side_table", cube, {"hand": hand})
    assert r.ok is False and r.error_code == "TARGET_UNREACHABLE" and r.data["status"] == "ERROR"
    d = r.data["error_detail"]
    assert (d["reason"], d["hand"], d["failure_mode"]) == ("ik_transit", hand, r.data["failure_mode"])
    assert d["closest_met_ik_limit"] is True and d["closest_ik_err_mm"] <= d["transit_max_err_mm"]
    assert d["closest_keepout_frames"] == d["violations"] > 0 and d["n_variants"] >= 2
    assert "tried" not in d  # the list stays in the error's detail; the agent gets scalars only
    assert f"closest variant {d['closest_variant']} (fewest keep-out frames within the IK limit), IK {d['closest_ik_err_mm']:.1f} mm, " \
           f"{d['closest_keepout_frames']} keep-out frames" in r.message


def test_ik_transit_failure_none_within_the_ik_limit(pcfg):
    """Same, with a 1 mm transit IK limit as well: no variant meets it, so the smallest-IK-error variant is named."""
    env, cube, hand = _env(_ref_cfg(pcfg, keepout_margin_z_m=0.5, transit_max_err_m=0.001))
    r = env.run_skill("pick_side_table", cube, {"hand": hand})
    d = r.data["error_detail"]
    assert r.ok is False and d["reason"] == "ik_transit" and d["closest_met_ik_limit"] is False
    assert d["closest_ik_err_mm"] > 1.0 and d["transit_max_err_mm"] == 1.0
    assert f"no variant met IK <= 1.0 mm; smallest IK error {d['closest_variant']}" in r.message


def test_plan_failure_detail_has_the_hand_and_object_position(pcfg):
    env, cube, hand = _env(pcfg, settle_lean_m=0.0)  # pelvis stays at the reset pose (no pre-pick lean) for the x check
    sx, sy, syaw = pcfg.sort.stance_xy_yaw
    env.sim.reset(0, (sx - 0.30, sy, syaw))  # 30 cm behind the pick stance (walk=False: no approach): the plan cannot reach
    r = env.run_skill("pick_side_table", cube, {"hand": hand})
    assert r.ok is False and r.data["status"] == "ERROR"
    d = r.data["error_detail"]
    assert d["hand"] == hand and d["failure_mode"] == r.data["failure_mode"] and "reason" in d
    o = env.sim.objects()[cube]["pos"]
    assert abs(d["object_x_rb_m"] - (o[0] - sx + 0.30)) < 0.01
    if d["reason"] == "ik_transit":  # the transit search: one variant with its own numbers
        assert {"closest_variant", "closest_ik_err_mm", "closest_keepout_frames"} <= set(d) and d["closest_variant"] in r.message
