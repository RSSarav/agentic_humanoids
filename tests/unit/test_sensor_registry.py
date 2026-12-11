"""perception.sensors: the G1 sensor registry (REAL first, SIM twin), its agent tools, UI cards and automatic checks."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.perception.sensors import SensorContext, SensorReading, SensorSuite, load_sensors_config, run_check
from agentic_humanoids.perception.sensors.real import real_sensor_context
from agentic_humanoids.real.gripper import DEFAULTS, FakeModbus, InspireHand

ROOT = Path(__file__).resolve().parents[2]
ALL = ["camera", "lidar", "imu", "joint_encoders", "odometry", "hand_force", "hand_angles", "battery", "speaker"]


def _sim():
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import task_scene

    pcfg = load_pick_config()
    sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe", layout=0))
    sim.reset(0, (-0.5, 0.0, 0.0))
    return pcfg, sim


def _lowstate(tilt_rad: float = 0.0, gyro=(0.0, 0.0, 0.0)):
    q = [np.cos(tilt_rad / 2), np.sin(tilt_rad / 2), 0.0, 0.0]
    return lambda: {"q": np.zeros(29), "dq": np.zeros(29), "tau": np.full(29, 1.5), "temp_c": [41.0] * 28 + [75.0],
                    "imu_quat": q, "imu_gyro": list(gyro), "battery": {"soc_pct": 15.0, "voltage_v": 50.1, "current_a": 3.0}}  # fmt: skip


def _real_suite(**kw):
    hands = {h: InspireHand(FakeModbus(), DEFAULTS) for h in ("left", "right")}
    return SensorSuite(SensorContext(mode="real", real={"lowstate": _lowstate(**kw), "hands": hands}))


def test_config_lists_every_g1_sensor_except_the_microphone():
    cfg = load_sensors_config()
    assert list(cfg.sensors) == ALL and "microphone" not in cfg.sensors
    assert set(cfg.by_tool()) == {f"read_{n}" for n in ALL if n != "speaker"} | {"speaker"}
    assert set(cfg.agent_real.sensors) <= set(cfg.sensors)
    for chk in cfg.checks.values():
        assert set(chk.sensors) <= set(cfg.sensors)


def test_real_readings_from_lowstate_and_inspire_registers():
    s = _real_suite()
    imu = s.read("imu")
    assert imu.mode == "real" and imu.data["stable"] and imu.data["pelvis"]["gyro_deg_s"] == [0.0, 0.0, 0.0]
    j = s.read("joint_encoders")
    assert j.data["joints"]["left_hip_pitch_joint"] == {"q_deg": 0.0, "dq_deg_s": 0.0, "tau_nm": 1.5, "temp_c": 41.0}
    assert j.data["hot_motors"] == ["right_wrist_yaw_joint"] and j.simulated == []
    assert set(j.data["palms_base_m"]) == {"left", "right"}
    b = s.read("battery")
    assert b.data["low"] and b.data["max_motor_temp_c"] == 75.0
    a = s.read("hand_angles")
    assert a.data["jaw_width"] == {"left": 1.0, "right": 1.0} and a.data["closing"]["left"]["index"] == 0.0


def test_real_force_reads_force_act_per_finger():
    hands = {h: InspireHand(FakeModbus(), DEFAULTS) for h in ("left", "right")}
    hands["right"].transport.write(DEFAULTS["registers"]["force_act"], [0, 0, 0, 350, 120, 0])  # index 3.5 N, thumb 1.2 N
    s = SensorSuite(SensorContext(mode="real", real={"hands": hands}))
    r = s.read("hand_force", hand="right")
    assert r.data["forces_n"]["right"]["index"] == 3.5 and r.data["forces_n"]["right"]["thumb"] == 1.2
    assert r.data["forces_n"]["right"]["palm"] is None and r.data["contact"] == {"right": True}


def test_unstable_imu_and_missing_transports_are_structured():
    assert not _real_suite(tilt_rad=0.4).read("imu").data["stable"]
    assert not _real_suite(gyro=(1.0, 0.0, 0.0)).read("imu").data["stable"]
    s = SensorSuite(SensorContext(mode="real"))
    for n in ALL:
        r = s.read(n)
        assert r.status == "failed" and r.error_code == "SENSOR_NOT_CONNECTED", n
    assert "192.168.123.120" in s.read("lidar").summary


def test_real_context_from_a_capture_reads_camera_imu_and_joints():
    from agentic_humanoids.real.capture import synthetic_capture

    s = SensorSuite(real_sensor_context(synthetic_capture()))
    assert s.read("camera").data["width"] == 640 and s.read("imu").status == "ok"
    j = s.read("joint_encoders")
    assert any("tau not in this source" in n for n in j.notes)


def test_sim_twin_reads_and_states_its_fallbacks():
    _, sim = _sim()
    s = SensorSuite(SensorContext(sim=sim))
    lid = s.read("lidar")
    assert lid.status == "ok" and lid.data["n_obstacle_points"] > 0 and lid.images["topdown"].shape == (320, 320, 3)
    assert 0.5 < lid.data["nearest"]["distance_m"] < 1.5          # basket / table about 0.7-1.1 m ahead of the robot
    f = s.read("hand_force")
    assert f.data["forces_n"]["left"]["thumb"] is None and "no Inspire hand" in f.notes[0]
    assert s.read("battery").simulated and s.read("joint_encoders").simulated == ["temp_c"]
    assert s.read("camera").error_code == "SENSOR_UNAVAILABLE"     # gt perception: no camera


def test_checks_read_sensors_by_name():
    s = _real_suite()
    assert run_check("standing_stable", s)["passed"] is True
    assert run_check("hands_free", s)["passed"] is True
    assert run_check("path_clear_ahead", s)["passed"] is None      # lidar not connected: undecided, never a pass
    assert run_check("standing_stable", _real_suite(tilt_rad=0.5))["passed"] is False


def test_sensor_tools_in_the_loop_emit_sensor_call_cards(tmp_path):
    from agentic_humanoids.agent.loop import tool_kind
    from agentic_humanoids.agent.loop_config import LoopToolsConfig
    from agentic_humanoids.agent.semantics import load_agent_registry
    from agentic_humanoids.agent.tools import derive_tools
    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.orchestrator.agent_env import SkillToolEnv
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.schemas.ui_events import parse_event

    pcfg, sim = _sim()
    em = EventEmitter(MemorySink(), "r")
    env = SkillToolEnv(PickRuntime.from_config(sim, pcfg=pcfg, walk=False), events=em)
    assert "camera" not in env.sensor_tool_names() and "lidar" in env.sensor_tool_names()
    tools = derive_tools(load_agent_registry("all_skills"), env.perceive(), LoopToolsConfig(sensor_tools=["imu", "lidar"]))
    assert [t.name for t in tools][2:4] == ["read_imu", "read_lidar"] and tool_kind("read_imu") == "perception"
    r = env.read_sensor("lidar")
    assert r.ok and "nearest obstacle" in r.message and "sectors" in r.data["data"]
    r = env.read_sensor("hand_force", {"hand": "left"})
    assert r.ok and list(r.data["data"]["forces_n"]) == ["left"]
    evs = [e for e in em.sink.events if e.kind == "sensor_call" and e.tool.startswith("read_")]
    assert [e.sensor_kind for e in evs] == ["lidar", "force"]
    for e in evs:
        parse_event(e.model_dump(mode="json"))


def test_default_loop_tools_are_unchanged():
    from agentic_humanoids.agent.fake_sort import FakeSortExecutor
    from agentic_humanoids.agent.loop_config import load_loop_config
    from agentic_humanoids.agent.semantics import load_agent_registry
    from agentic_humanoids.agent.tools import derive_tools

    assert load_loop_config().tools.sensor_tools == []
    names = [t.name for t in derive_tools(load_agent_registry("all_skills"), FakeSortExecutor().perceive())]
    assert not any(n.startswith("read_") for n in names)


def test_reading_sensor_call_writes_the_lidar_plot(tmp_path):
    from agentic_humanoids.orchestrator.sensor_calls import reading_sensor_call

    _, sim = _sim()
    rd = SensorSuite(SensorContext(sim=sim)).read("lidar")
    f = reading_sensor_call(rd, "read_lidar", tmp_path)
    assert (tmp_path / f["media"][0]["path"]).is_file() and f["values"]["mode"] == "sim" and f["values"]["notes"]


def test_real_claude_agent_reads_sensors_before_planning(monkeypatch):
    from agentic_humanoids.real.claude_agent import ClaudeCodeProvider

    replies = [{"tool_name": "read_sensor", "sensor": "imu"},
               {"tool_name": "read_sensor", "sensor": "hand_force", "arguments": {"hand": "left"}},
               {"tool_name": "report_infeasible", "reason": "x", "reason_code": "no_matching_object", "reasoning": "r"}]  # fmt: skip
    prompts, cards = [], []
    p = ClaudeCodeProvider(command="none", sensors=_real_suite(), on_sensor=cards.append)
    sysp = p._system_prompt()
    assert "read_sensor" in sysp and "- imu:" in sysp and "- lidar:" not in sysp  # lidar: no real bridge yet (backend new)
    monkeypatch.setattr(p, "_ask", lambda prompt: (prompts.append(prompt), (replies[len(prompts) - 1], {}))[1])
    p.complete([{"role": "user", "content": "touch the box"}], [])
    assert [r["sensor"] for r in p.last_info["sensor_reads"]] == ["imu", "hand_force"]
    assert "<sensor_reading>" in prompts[-1] and [c.sensor for c in cards] == ["imu", "hand_force"]
    assert isinstance(cards[0], SensorReading)


def test_plain_provider_prompt_is_unchanged_without_sensors():
    from agentic_humanoids.real.claude_agent import SYSTEM_PROMPT, ClaudeCodeProvider

    assert ClaudeCodeProvider(command="none", enabled_skills=["a"])._system_prompt() == SYSTEM_PROMPT + "\nEnabled skills: a"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_sensor_card_helpers_in_node():
    js = ROOT / "src" / "agentic_humanoids" / "ui" / "static" / "app.js"
    code = (f"const H = require({json.dumps(str(js))});"
            "console.log(JSON.stringify([H.forceBars({forces_n: {left: {thumb: 10, palm: null}}}),"
            "H.imuTilt({'pelvis rpy (deg)': [1, -2, 0], 'pelvis tilt (deg)': 2.2, stable: false})]));")  # fmt: skip
    bars, tilt = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert bars == [{"hand": "left", "part": "thumb", "n": 10, "frac": 1}, {"hand": "left", "part": "palm", "n": None, "frac": 0}]
    assert tilt == {"tilt": 2.2, "roll": 1, "pitch": -2, "torso_tilt": 0, "stable": False}


def test_real_camera_reads_the_pc2_rs_stream_protocol():
    """A local server speaking rs_stream_server.py's protocol; the camera reader connects, decodes, closes."""
    import io
    import socket
    import struct
    import threading

    from PIL import Image

    from agentic_humanoids.perception.sensors.real import rs_stream_source

    j, p = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (640, 480), (200, 50, 50)).save(j, "JPEG")
    Image.fromarray(np.full((480, 640), 800, np.uint16)).save(p, "PNG")
    hdr = json.dumps({"width": 640, "height": 480, "fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0, "dist": [0] * 5,
                      "depth_scale": 0.001}).encode()  # fmt: skip
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def serve():
        c, _ = srv.accept()
        c.sendall(struct.pack(">I", len(hdr)) + hdr + struct.pack(">II", len(j.getvalue()), len(p.getvalue()))
                  + j.getvalue() + p.getvalue())  # fmt: skip
        c.close()

    threading.Thread(target=serve, daemon=True).start()
    cam = rs_stream_source("127.0.0.1", srv.getsockname()[1], 5.0)
    r = SensorSuite(SensorContext(mode="real", real={"camera": cam})).read("camera")
    assert r.status == "ok" and r.data["width"] == 640 and r.data["depth_min_m"] == 0.8
    assert "assumed" in r.images["frame"].extra["pose_source"]
    srv.close()
    dead = SensorSuite(SensorContext(mode="real", real={"camera": rs_stream_source("127.0.0.1", 1, 1.0)})).read("camera")
    assert dead.error_code == "SENSOR_NOT_CONNECTED" and "rs_stream_server" in dead.summary
