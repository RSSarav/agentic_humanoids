"""What the agent sees when a pick fails (wave4 pick-failure-reason): a structured error with measured facts.

Every non-success ``pick_side_table`` result carries an ``ErrorInfo`` (``TRACKING_FAULT``, stage ``execute``), a one-line
message with the measured numbers and flat scalar ``detail`` that ``SkillToolEnv`` passes to the model as
``data["error_detail"]``. The failures are forced in the kinematic pick fake (``orchestrator.pick.fakes``): a capped
shoulder joint (the hand never reaches the cube: no attach) and ``drop_at_lift_m`` (the cube is released during the
lift). The end-to-end cases need the pick motion bank (``runs/motiongen/bank_pick/v1``).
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
    assert len(e.message) <= 300  # SkillToolEnv shows the first 300 characters
    assert not any(w in e.message.lower() for w in ("try", "should", "retry", "switch"))  # facts, no advice


def test_transit_failure_reports_one_variant_with_its_own_numbers():
    tried = [{"variant": "level_first", "ik_err_mm": 4.2, "keepout_frames": 6}, {"variant": "pitched_-40", "ik_err_mm": 12.5, "keepout_frames": 2}]
    d = transit_failure(tried, 0.025)
    assert (d["closest_variant"], d["closest_ik_err_mm"], d["closest_keepout_frames"]) == ("pitched_-40", 12.5, 2)
    assert "pitched_-40, IK 12.5 mm, 2 keep-out frames" in d["message"]
    assert "4.2" not in d["message"]  # the earlier message paired level_first's 4.2 mm with pitched_-40's 2 frames
    assert "0 keep-out frames" not in transit_failure(tried, 0.025, gate=False)["message"]


# ------------------------------------------------------------------------------------------------- agent env (kinematic fake)
def test_success_has_no_error(pcfg):
    env, cube, hand = _env(pcfg)
    r = env.run_skill("pick_side_table", cube, {"hand": hand})
    assert r.ok and r.error_code is None and "error_detail" not in r.data
    assert env.calls[-1]["error"] is None


def test_no_attach_reaches_the_agent_as_error_detail(pcfg):
    hand = _env(pcfg)[2]  # the hand the scripted sort uses for the first cube
    env, cube, _ = _env(pcfg, q_cap={SHOULDER_PITCH[hand]: (-0.2, 0.5)})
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
    assert (d["reason"], d["failed_phase"], d["attached"], d["dropped"]) == ("dropped", "hold", True, True)
    assert d["max_lift_m"] >= 0.12 - 1e-6 and d["lift_required_m"] == 0.10 and d["hold_required_s"] == 1.0
    assert r.data["failure_mode"] == "drop" and r.data["state"]["holding"] is None
    assert f"attached to the {hand} hand, then dropped (hold phase)" in r.message


def test_drop_before_the_detector_lift_is_the_lift_phase(pcfg):
    env, cube, hand = _env(pcfg, drop_at_lift_m=0.03)  # released below the detector's lift_m: not a "drop", lift_short
    r = env.run_skill("pick_side_table", cube, {"hand": hand})
    d = r.data["error_detail"]
    assert r.ok is False and (d["reason"], d["failed_phase"], d["attached"]) == ("lift_short", "lift", True)
    assert d["max_lift_m"] < 0.10


def test_plan_failure_detail_has_the_hand_and_object_position(pcfg):
    env, cube, hand = _env(pcfg)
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
