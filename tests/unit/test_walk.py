"""walk_to: planning (orchestrator.walk), API-2 dispatch, agent auto-approach, the planner wire format, sim-gate scoring."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentic_humanoids.orchestrator.walk import load_walk_config, plan_walk

REPO = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.path.insert(0, str((REPO / rel).parent))
    spec.loader.exec_module(mod)
    return mod


def test_plan_walk_forward_lateral_and_limits():
    cfg = load_walk_config()
    p = plan_walk([0.80, -0.15, 0.95], cfg)  # 0.5 m too far ahead, already at the goal laterally
    assert p["needed"] and p["error"] is None and p["displacement_m"] == [0.5, 0.0]
    walk, settle = p["segments"]
    assert walk["mode"] == cfg.planner_mode and np.allclose(walk["movement"], [1, 0, 0]) and settle["mode"] == 0
    assert np.isclose(walk["duration_s"], cfg.distance_gain * 0.5 / cfg.speed_m_s)
    assert np.allclose(p["point_after_m"][:2], cfg.goal_xy_m)
    side = plan_walk([0.30, 0.25, 1.0], cfg)
    assert side["displacement_m"] == [0.0, 0.4] and np.allclose(side["segments"][0]["movement"], [0, 1, 0])
    assert not plan_walk([0.31, -0.14, 0.95], cfg)["needed"]  # inside min_distance_m: no walk
    far = plan_walk([2.5, -0.15, 1.0], cfg)
    assert far["error"] and "max_distance_m" in far["error"] and not far["segments"]
    assert plan_walk([0.3, 1.2, 1.0], cfg)["error"]  # beyond max_lateral_m


def test_api2_walk_uses_runtime_hook_or_returns_structured_error():
    from agentic_humanoids.orchestrator.execute_skill import execute_skill, validate_request
    from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus, SkillRequest

    req = SkillRequest(skill_id="walk_to", object_id="box_1", target={"position": [0.9, -0.15, 0.95]})
    assert validate_request(req) == ("walk_to", None)
    seen = {}

    def hook(r, plan):
        seen["plan"] = plan
        return ExecutionResult(request_id=r.request_id, skill_id=r.skill_id, status=ExecutionStatus.SUCCEEDED)

    assert execute_skill(req, SimpleNamespace(extra={"walk": hook})).status == ExecutionStatus.SUCCEEDED
    assert seen["plan"]["displacement_m"] == [0.6, 0.0]
    r = execute_skill(req, SimpleNamespace(extra={}))
    assert r.status == ExecutionStatus.ERROR and r.error.detail["reason"] == "runtime_cannot_walk"
    far = execute_skill(SkillRequest(skill_id="walk_to", target={"position": [3.0, 0, 1]}), SimpleNamespace(extra={"walk": hook}))
    assert far.status == ExecutionStatus.ERROR and far.error.code.value == "TARGET_UNREACHABLE"


def test_validator_inserts_walk_only_when_enabled_and_out_of_reach():
    from agentic_humanoids.agent.config import load_agent_config
    from agentic_humanoids.agent.models import Plan, Subgoal
    from agentic_humanoids.agent.semantics import AgentRegistry, load_agent_registry
    from agentic_humanoids.agent.validation import validate_plan
    from agentic_humanoids.schemas import SceneGraph, SceneObject

    base = load_agent_registry("p0")
    on = AgentRegistry({**base.skills, "walk_to": replace(base.get("walk_to"), agent_enabled=True)})

    def scene(reachable):
        o = SceneObject(object_id="box_1", class_name="button", centroid=[0.9, -0.15, 0.95], extents=[.1, .1, .1],
                        distance_m=0.9, bearing_deg=0, reachable=reachable)
        return SceneGraph(stamp_s=0.0, objects=[o])

    plan = Plan(steps=[Subgoal(step_id="s1", skill_id="press_button_stand", object_id="box_1")])
    cfg = load_agent_config()
    ins = "press the button"
    rep = validate_plan(plan, scene(False), ins, on, cfg)
    assert rep.ok, rep
    assert [(s.skill_id, s.depends_on) for s in rep.plan.steps] == [("walk_to", []), ("press_button_stand", ["s1"])]
    assert [s.skill_id for s in validate_plan(plan, scene(True), ins, on, cfg).plan.steps] == ["press_button_stand"]
    off = validate_plan(plan, scene(False), ins, base, cfg)  # walk_to disabled (p0 default): stays out of reach
    assert not off.ok


def test_planner_wire_format_matches_zmq_manager():
    sp = _load("sonic_planner", "scripts/real/robot/sonic_planner.py")
    sm = _load("stream_motion", "scripts/real/robot/stream_motion.py")
    msg = sp.planner_message(1, [1, 0, 0], [1, 0, 0], 0.3)
    assert msg.startswith(b"planner")
    head = json.loads(msg[len(b"planner"):len(b"planner") + sm.HEADER_SIZE].rstrip(b"\x00"))
    assert [(f["name"], f["dtype"], f["shape"]) for f in head["fields"]] == [
        ("mode", "i32", [1]), ("movement", "f32", [3]), ("facing", "f32", [3]), ("speed", "f32", [1]), ("height", "f32", [1])]
    body = msg[len(b"planner") + sm.HEADER_SIZE:]
    assert len(body) == 4 + 12 + 12 + 4 + 4 and np.frombuffer(body[:4], np.int32)[0] == 1
    cmd = sm.command_message(start=True)
    h = json.loads(cmd[len(b"command"):len(b"command") + sm.HEADER_SIZE].rstrip(b"\x00"))
    assert [f["name"] for f in h["fields"]] == ["start", "stop", "planner"]
    assert cmd[len(b"command") + sm.HEADER_SIZE:] == bytes([1, 0, 1])


def test_sim_gate_walk_scoring_flags_fall_and_turn():
    from agentic_humanoids.real.config import SimGateCfg
    from agentic_humanoids.real.sim_gate import evaluate_walk

    plans = [{"needed": True, "displacement_m": [0.5, 0.0]}]
    ok = "[sim] xy=(+0.000,+0.000) yaw=+0.0 pelvis_z=0.78\n[sim] xy=(+0.480,+0.010) yaw=+3.0 pelvis_z=0.78"
    w = evaluate_walk(ok, plans, SimGateCfg())
    assert w["failures"] == [] and w["error_m"] < 0.03
    turned = ok.replace("yaw=+3.0", "yaw=+40.0")
    assert any("heading" in f for f in evaluate_walk(turned, plans, SimGateCfg())["failures"])
    fell = ok.replace("yaw=+3.0 pelvis_z=0.78", "yaw=+3.0 pelvis_z=0.30")
    assert any("fall" in f for f in evaluate_walk(fell, plans, SimGateCfg())["failures"])
    assert evaluate_walk("no poses", plans, SimGateCfg())["failures"]


@pytest.mark.parametrize("enabled", [False, True])
def test_real_registry_enables_walk_only_when_configured(enabled):
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.runtime import agent_registry

    cfg = load_real_config(overrides={"walk": {"enabled": enabled}})
    assert ("walk_to" in {s.skill_id for s in agent_registry(cfg).enabled()}) is enabled
    assert load_real_config().walk.enabled is False  # stationary gantry profile stays the default


def test_closed_loop_steer_keeps_a_stepping_speed_and_stops_short_of_the_target():
    sp = _load("sonic_planner", "scripts/real/robot/sonic_planner.py")
    cl = load_walk_config().model_dump()
    cl = {"stop_lead_m": cl["odom_stop_lead_m"], "slow_radius_m": cl["odom_slow_radius_m"], "speed_min_m_s": cl["odom_speed_min_m_s"]}
    move, v, prog, done = sp.steer([0.30, 0.0], [0.0, 0.0], 0.3, cl)
    assert not done and v == 0.3 and np.allclose(move, [1, 0])
    _, v_near, _, _ = sp.steer([0.30, 0.0], [0.24, 0.0], 0.3, cl)  # 6 cm left: no slow-down (SONIC takes no step < 0.2 m/s)
    assert v_near >= 0.2
    move, _, _, _ = sp.steer([0.30, 0.0], [0.10, 0.05], 0.3, cl)  # drifted left: steer back right
    assert move[1] < 0
    assert sp.steer([0.30, 0.0], [0.28, 0.0], 0.3, cl)[3]  # within stop_lead_m: stop


def test_plan_carries_closed_loop_limits():
    p = plan_walk([0.80, -0.15, 0.95], load_walk_config(["startup_s=1.0"]))
    cl = p["closed_loop"]
    assert cl["max_s"] == pytest.approx(1.0 + 3.0 * 0.5 / 0.3) and cl["stop_lead_m"] == 0.03


def test_leg_odometry_tracks_a_two_step_walk():
    from agentic_humanoids.real.leg_odometry import LegOdometry

    odo, I = LegOdometry(), np.eye(3)
    left, right = np.array([0.0, 0.1, -0.75]), np.array([0.0, -0.1, -0.70])  # world feet; pelvis starts at 0
    pelvis = np.zeros(3)
    for k in range(40):  # left stance: pelvis forward 0.10 m, right foot swings ahead and lands
        pelvis[0] = 0.10 * (k + 1) / 40
        right[0] = 0.20 * (k + 1) / 40
        right[2] = -0.70 if k < 39 else -0.77  # lands clearly lower than the stance foot (hysteresis 0.01)
        xy = odo.update_feet(left - pelvis, right - pelvis, I)
    for k in range(40):  # right stance: pelvis forward another 0.10 m
        pelvis[0] = 0.10 + 0.10 * (k + 1) / 40
        xy = odo.update_feet(left - pelvis + [0, 0, 0.05], right - pelvis, I)
    assert odo.switches == 1 and np.allclose(xy, [0.20 - 0.10 / 40, 0.0], atol=1e-6)  # measured from the first sample


def test_closed_loop_corrects_an_overshoot_with_a_pulse_and_logs_each_stop(tmp_path, monkeypatch):
    sp = _load("sonic_planner", "scripts/real/robot/sonic_planner.py")
    plan = plan_walk([1.10, -0.15, 0.9], load_walk_config())  # 0.80 m forward: a drive (>= pulse_below_m), then pulses
    pos = {"xy": np.zeros(2)}

    class FakeOdom:
        def reset(self, m):
            pos["xy"] = np.zeros(2)

        def xy(self):
            return pos["xy"].copy(), 100, 2

        def wait_settled(self, dq_max, window_s, max_s):
            return True, 0.5, 0.1

    def fake_drive(sock, seg, hz, odom, origin, target, cl, speed, max_s, trace, t00):
        pos["xy"] = np.array([0.90, 0.0])  # braking overshoot
        return "reached", 5

    def fake_pulse(sock, seg, hz, odom, pulse, cl, trace, t00):
        assert pulse["name"] == "back"  # 0.10 m past the target: the backward library pulse
        pos["xy"] = np.array([0.81, 0.0])
        return "timed", 3, 0.8

    monkeypatch.setattr(sp, "_drive", fake_drive)
    monkeypatch.setattr(sp, "_pulse", fake_pulse)
    monkeypatch.setattr(sp, "_idle", lambda sock, facing, s, hz: 1)
    log = tmp_path / "odom.json"
    sp.walk_closed_loop(None, plan, 20.0, FakeOdom(), str(log))
    out = json.loads(log.read_text())
    assert [s["after"] for s in out["stops"]] == ["walk", "pulse 1"] and out["corrections"] == 1
    assert np.allclose(out["after_settle_m"], [0.81, 0.0]) and out["stop_reason"] == "reached"


def test_drive_stops_early_when_braking_would_reach_the_target(monkeypatch):
    sp = _load("sonic_planner", "scripts/real/robot/sonic_planner.py")
    sent, clock = [], {"t": 0.0}
    # Fake clock for sonic_planner only: replace the module's `time` name, never attributes of the global `time` module.
    # Patching time.sleep / time.monotonic globally let any other thread that sleeps meanwhile (a worker left over from
    # an earlier test) advance this clock, so the walk "ran" past the target and the test failed only in the full suite.
    monkeypatch.setattr(sp, "time", SimpleNamespace(monotonic=lambda: clock["t"],
                                                    sleep=lambda s: clock.__setitem__("t", clock["t"] + s)))

    class Odom:  # walks at 0.3 m/s along x
        def xy(self):
            return np.array([0.3 * clock["t"], 0.0]), 100, 0

    class Sock:
        def send(self, m):
            sent.append(m)

    seg = plan_walk([0.58, -0.15, 0.9], load_walk_config())["segments"][0]
    cl = {"stop_lead_m": 0.03, "slow_radius_m": 0.0, "speed_min_m_s": 0.12, "brake_s": 0.6}
    why, n = sp._drive(Sock(), seg, 20.0, Odom(), np.zeros(2), np.array([0.28, 0.0]), cl, 0.3, 5.0, [], 0.0)
    assert why == "reached"
    # without braking it would run to 0.25 m (0.83 s); 0.3 m/s x 0.6 s = 0.18 m of predicted braking stops it near 0.07 m
    assert 0.05 <= 0.3 * clock["t"] <= 0.12
