"""Head LiDAR (Livox MID-360): packet parsing, the receive-only UDP routes (loopback), the robot_base transform, the
walk corridor, the real ``lidar`` reading, and the task loop's ``lidar`` tool + walk displacement. No robot needed."""

from __future__ import annotations

import asyncio
import io
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from agentic_humanoids.perception.sensors import SensorSuite
from agentic_humanoids.perception.sensors.config import default_sensors_config
from agentic_humanoids.perception.sensors.lidar import corridor_ahead, floor_height, rpy_matrix, sensor_to_base, torso_pose_rb
from agentic_humanoids.perception.sensors.livox import (DUMP_SCRIPT, HEADER, LidarCapture, LivoxSource, LivoxUnavailable,
                                                        capture_local, make_packet, parse_imu, parse_packet,
                                                        points_from_packets, read_dump)  # fmt: skip
from agentic_humanoids.perception.sensors.real import lidar_points_rb, livox_lidar_source
from agentic_humanoids.perception.sensors.registry import SensorContext

REAL = dict(default_sensors_config().sensors["lidar"].real)


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _send_later(port: int, packets: list[bytes], delay: float = 0.15) -> threading.Thread:
    def run() -> None:
        time.sleep(delay)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for b in packets:
            s.sendto(b, ("127.0.0.1", port))
        s.close()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


# ---------------------------------------------------------------- packets
def test_header_is_36_bytes_and_full_packet_is_1380():
    assert HEADER.size == 36
    assert len(make_packet(np.zeros((96, 3)), 1)) == 36 + 96 * 14
    assert len(make_packet(np.zeros((96, 3)), 2)) == 36 + 96 * 8
    assert len(make_packet(np.zeros((96, 3)), 3)) == 36 + 96 * 10


@pytest.mark.parametrize("dtype,tol", [(1, 1e-3), (2, 1e-2), (3, 5e-3)])
def test_roundtrip_each_point_type(dtype, tol):
    rng = np.random.default_rng(1)
    pts = rng.uniform(-3, 3, (96, 3))
    p = parse_packet(make_packet(pts, dtype, udp_cnt=7, timestamp_ns=123456789))
    assert p.data_type == dtype and p.dot_num == 96 and p.udp_cnt == 7 and p.timestamp_ns == 123456789
    assert np.abs(p.points - pts).max() < tol * 3


def test_header_fields_at_documented_offsets():
    """Byte layout per Livox SDK2 LivoxLidarEthernetPacket (pack(1), little-endian)."""
    b = make_packet(np.array([[1.0, 2.0, 3.0]]), 1, udp_cnt=0x0102, timestamp_ns=0x1122334455667788)
    assert b[0] == 0 and struct.unpack_from("<H", b, 1)[0] == len(b)           # version, length
    assert struct.unpack_from("<H", b, 5)[0] == 1 and struct.unpack_from("<H", b, 7)[0] == 0x0102  # dot_num, udp_cnt
    assert b[10] == 1                                                           # data_type
    assert struct.unpack_from("<Q", b, 28)[0] == 0x1122334455667788             # timestamp
    assert struct.unpack_from("<iii", b, 36) == (1000, 2000, 3000)              # first point, mm


def test_imu_truncated_and_noise():
    assert parse_imu(make_packet(np.zeros((0, 3)), 0, imu=(0.1, 0.2, 0.3, 0.0, 0.0, 1.0))) == {"gyro": [0.1, 0.2, 0.3], "acc_g": [0.0, 0.0, 1.0]}
    assert parse_packet(make_packet(np.zeros((0, 3)), 0)) is None
    full = make_packet(np.ones((96, 3)), 1)
    assert len(parse_packet(full[:-14]).points) == 95                           # a truncated packet keeps whole points
    pk = [make_packet(np.ones((3, 3))), make_packet(np.ones((2, 3)), tag=0x01), make_packet(np.zeros((4, 3)))]
    assert len(points_from_packets(pk)) == 3 and len(points_from_packets(pk, drop_noise=False)) == 5


def test_read_dump_stops_on_a_partial_record():
    b = struct.pack("<dH", 1.0, 2) + b"ab" + struct.pack("<dH", 2.0, 5) + b"xy"
    assert read_dump(io.BytesIO(b)) == [(1.0, b"ab")]


# ---------------------------------------------------------------- receive routes (loopback UDP)
def test_capture_local_receives_and_filters_source():
    port = _free_port()
    pk = [make_packet(np.full((96, 3), 1.0), udp_cnt=i) for i in range(20)]
    _send_later(port, pk)
    recs = capture_local(port, 0.6, "127.0.0.1", bind_ip="127.0.0.1")
    assert len(recs) == 20 and len(points_from_packets([b for _, b in recs])) == 20 * 96
    _send_later(port, pk[:3])
    assert capture_local(port, 0.4, "10.9.9.9", bind_ip="127.0.0.1") == []      # not from the LiDAR address


def test_capture_local_port_owned_elsewhere_is_structured():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    try:
        with pytest.raises(LivoxUnavailable, match="owned by another program"):
            capture_local(s.getsockname()[1], 0.1, bind_ip="127.0.0.1")
    finally:
        s.close()


def test_dump_script_stdlib_receiver_over_a_pipe():
    """livox_dump.py is what runs on PC2 (streamed over ssh stdin); here it runs locally the same way."""
    port = _free_port()
    pk = [make_packet(np.full((96, 3), 2.0), udp_cnt=i) for i in range(10)]
    _send_later(port, pk, delay=0.4)
    r = subprocess.run([sys.executable, "-", "--port", str(port), "--secs", "1.0", "--bind", "127.0.0.1", "--src", "127.0.0.1"],
                       input=DUMP_SCRIPT.read_bytes(), capture_output=True, timeout=20)  # fmt: skip
    assert r.returncode == 0 and b'"ok": true' in r.stderr
    recs = read_dump(io.BytesIO(r.stdout))
    assert [b for _, b in recs] == pk


def test_source_auto_falls_back_and_remembers():
    pk = [(0.0, make_packet(np.full((96, 3), 1.0)))] * 5

    def busy():
        raise LivoxUnavailable("port busy")

    src = LivoxSource({"receive_on": "auto", "window_s": 0.5}, routes={"local": busy, "pc2": lambda: pk})
    c = src()
    assert c.route == "pc2" and c.points.shape == (480, 3) and c.points_per_s == 960.0 and src.order() == ["pc2"]
    with pytest.raises(LivoxUnavailable, match="local: port busy; pc2: 0 packet"):
        LivoxSource({"receive_on": "auto"}, routes={"local": busy, "pc2": lambda: []})()


# ---------------------------------------------------------------- transform
def _stance():
    from agentic_humanoids.real.capture import dc_stance_q29

    return dc_stance_q29()


def test_torso_pose_and_sensor_height():
    pos, rot = torso_pose_rb(_stance())
    sensor = pos + rot @ np.asarray(REAL["mount_xyz_m"])
    assert 1.1 < sensor[2] < 1.4 and abs(sensor[1]) < 0.01                       # head height on a standing G1


@pytest.mark.parametrize("roll_deg,pitch_deg", [(0.0, 0.0), (1.5, -2.0)])
def test_floor_maps_to_zero_with_measured_imu(roll_deg, pitch_deg):
    """Floor points (z = 0 in robot_base) expressed in the LiDAR frame of the configured mount come back at z = 0."""
    q, roll, pitch = _stance(), np.radians(roll_deg), np.radians(pitch_deg)
    pos, rot = torso_pose_rb(q, roll, pitch)
    r_s = rot @ rpy_matrix(*REAL["mount_rpy_rad"])
    o = pos + rot @ np.asarray(REAL["mount_xyz_m"])
    rng = np.random.default_rng(0)
    floor = np.c_[rng.uniform(0.5, 3, 500), rng.uniform(-1.5, 1.5, 500), np.zeros(500)]
    table = np.c_[rng.uniform(0.9, 1.5, 300), rng.uniform(-0.25, 0.25, 300), np.full(300, 0.74)]
    world = np.r_[floor, table]
    sensor = (world - o) @ r_s                                                    # inverse transform
    assert np.mean(sensor[:, 2] > 0) > 0.95                                       # upside down: the floor is +z in the sensor
    rb, how = lidar_points_rb(sensor, REAL, {"q": q, "imu_rpy": [roll, pitch, 0.3]})
    assert how == "rt/lowstate" and np.abs(rb - world).max() < 1e-9
    assert abs(floor_height(rb)) < 1e-9
    c = corridor_ahead(rb, REAL["corridor"])
    assert c["table_edge_ahead_m"] == pytest.approx(0.9, abs=0.03) and c["table_top_z_m"] == pytest.approx(0.74, abs=1e-6)


def test_quaternion_imu_and_stance_fallback():
    from agentic_humanoids.frames import mat_to_quat

    p = np.array([[1.0, 0.0, 1.0]])
    a, _ = lidar_points_rb(p, REAL, {"q": _stance(), "imu_quat": mat_to_quat(rpy_matrix(0.02, -0.03, 1.0))})
    b, _ = lidar_points_rb(p, REAL, {"q": _stance(), "imu_rpy": [0.02, -0.03, 0.0]})
    assert np.allclose(a, b, atol=1e-9)
    _, how = lidar_points_rb(p, REAL, None)
    assert how.startswith("assumed DreamControl stance")


# ---------------------------------------------------------------- corridor
def test_corridor_clear_obstacles_and_noise():
    cfg = REAL["corridor"]
    rng = np.random.default_rng(2)
    floor = np.c_[rng.uniform(0.3, 4, 2000), rng.uniform(-2, 2, 2000), rng.normal(0, 0.01, 2000)]
    c = corridor_ahead(floor, cfg)
    assert c["nearest_surface_ahead_m"] is None and c["obstacles"] == []
    noise = np.array([[0.5, 0.0, 0.4], [0.6, 0.1, 0.3]])                          # 2 stray points < min_points
    box = np.c_[rng.uniform(1.5, 1.8, 200), rng.uniform(-0.1, 0.2, 200), rng.uniform(0.05, 0.3, 200)]
    side = np.c_[rng.uniform(0.6, 0.8, 200), rng.uniform(0.5, 0.7, 200), rng.uniform(0.1, 1.0, 200)]   # outside the corridor
    overhead = np.c_[rng.uniform(0.6, 0.8, 200), rng.uniform(-0.2, 0.2, 200), np.full(200, 2.2)]
    c = corridor_ahead(np.r_[floor, noise, box, side, overhead], cfg)
    assert c["nearest_surface_ahead_m"] == pytest.approx(1.5, abs=0.02) and c["table_edge_ahead_m"] is None
    assert len(c["obstacles"]) == 1 and c["obstacles"][0]["top_z_m"] <= 0.3


def test_real_lidar_reading_through_the_suite():
    rng = np.random.default_rng(3)
    world = np.r_[np.c_[rng.uniform(0.5, 3, 800), rng.uniform(-1, 1, 800), np.zeros(800)],
                  np.c_[rng.uniform(1.0, 1.4, 300), rng.uniform(-0.3, 0.3, 300), np.full(300, 0.75)]]  # fmt: skip
    pos, rot = torso_pose_rb(_stance())
    sensor = (world - (pos + rot @ np.asarray(REAL["mount_xyz_m"]))) @ (rot @ rpy_matrix(*REAL["mount_rpy_rad"]))
    src = livox_lidar_source(REAL, capture=lambda: LidarCapture(sensor, 12, 0.5, "pc2"), lowstate=lambda: {"q": _stance(), "imu_rpy": [0, 0, 0]})
    r = SensorSuite(SensorContext(mode="real", real={"lidar": src})).read("lidar")
    assert r.status == "ok", r.summary
    v = r.values
    assert v["points"] == 1100 and v["points_per_s"] == 2200.0 and v["route"] == "pc2" and abs(v["floor_z_m"]) < 1e-6
    assert v["table_edge_ahead_m"] == pytest.approx(1.0, abs=0.02) and "table edge" in r.summary
    assert r.images["topdown"].shape == (320, 320, 3) and not r.notes


def test_real_lidar_not_reachable_is_a_failed_reading():
    def nothing():
        raise LivoxUnavailable("local: 0 packet(s)")

    r = SensorSuite(SensorContext(mode="real", real={"lidar": livox_lidar_source(REAL, capture=nothing)})).read("lidar")
    assert r.status == "failed" and r.error_code == "SENSOR_NOT_CONNECTED" and "0 packet" in r.summary


# ---------------------------------------------------------------- task loop
def _table_lidar(xs):
    from agentic_humanoids.taskloop.lidar import LidarCorridor

    it = iter(xs)

    def cap():
        g = np.mgrid[0:30, 0:20].reshape(2, -1).T * [0.02, 0.03]
        x = next(it)
        return LidarCapture(np.c_[x + g[:, 0], g[:, 1] - 0.3, np.full(len(g), 0.75)], 10, 0.5, "local")

    return LidarCorridor({"corridor": dict(REAL["corridor"])}, capture=cap, sensor_frame_is_base=True)


def test_walk_reports_lidar_measured_displacement():
    from agentic_humanoids.taskloop import fakes
    from agentic_humanoids.taskloop.interfaces import SubtaskNode
    from agentic_humanoids.taskloop.steps import Steps

    st = Steps(fakes.FakePerceiver(), fakes.FakeStateReader(), fakes.FakeMotionGenerator(), fakes.FakeExecutor(), fakes.FakeHandActuator(),
               lidar=_table_lidar([1.1, 0.82]))  # fmt: skip
    r = asyncio.run(st.walk(None, SubtaskNode(id="w", tool="walk", gate="motion_done"), {"dx_m": 0.3, "dy_m": 0, "dyaw_deg": 0}))
    assert r.ok and "moved 0.28 m" in r.text
    m = r.gate.measured
    assert m["measured_dx_m"] == pytest.approx(0.28) and m["commanded_dx_m"] == 0.3 and m["lidar_ref"] == "table_edge_ahead_m"


def test_loop_lidar_tool_is_read_only_and_offered_only_with_a_lidar(tmp_path):
    from agentic_humanoids.taskloop import fakes
    from agentic_humanoids.taskloop.brain import ScriptedBrain
    from agentic_humanoids.taskloop.catalogue import TOOLS
    from agentic_humanoids.taskloop.loop import LoopDeps, TaskLoop

    assert not TOOLS["lidar"].moves_robot and TOOLS["lidar"].plan_node  # a read-only plan node (sensor, no motion)
    ex = fakes.FakeExecutor()
    brain = ScriptedBrain([{"tool": "lidar", "args": {"reason": "how far is the table"}}, {"tool": "report_infeasible", "args": {"reason": "test"}}])
    deps = LoopDeps(fakes.FakePerceiver(), fakes.FakeStateReader(), fakes.FakeMotionGenerator(), ex, fakes.FakeHandActuator(),
                    fakes.FakeUserAsker(), brain, lidar=_table_lidar([0.9]))  # fmt: skip
    loop = TaskLoop(deps, tmp_path)
    out = asyncio.run(loop.run("walk to the table"))
    assert out.status == "infeasible" and ex.calls == []
    assert "lidar" in brain.prompts[0].allowed and "table edge 0.9 m" in brain.prompts[1].user
    brain2 = ScriptedBrain([{"tool": "lidar", "args": {}}, {"tool": "report_infeasible", "args": {"reason": "x"}}])
    deps2 = LoopDeps(fakes.FakePerceiver(), fakes.FakeStateReader(), fakes.FakeMotionGenerator(), ex, fakes.FakeHandActuator(),
                     fakes.FakeUserAsker(), brain2)  # fmt: skip
    asyncio.run(TaskLoop(deps2, tmp_path / "b").run("x"))
    assert "lidar" not in brain2.prompts[0].allowed and "no LiDAR in this run" in brain2.prompts[1].user


# ---------------------------------------------------------------- init check
def test_init_network_check_reports_the_lidar_point_count(tmp_path):
    """The LiDAR answers ping (loopback here) -> one receive-only read; its point count joins the network check."""
    from agentic_humanoids.common.events import EventEmitter
    from agentic_humanoids.real.bringup_config import BringupConfig
    from agentic_humanoids.real.init_check import CheckSources, run_init
    from agentic_humanoids.real.robot_init import BringupContext

    async def no_cards():
        return []

    card = {"tool": "read_lidar", "sensor": "livox_mid360", "status": "ok", "summary": "x",
            "values": {"points": 1100, "points_per_s": 2200.0, "route": "pc2", "floor_z_m": 0.004}}  # fmt: skip
    c = BringupContext(EventEmitter.for_run(str(tmp_path), "init"), {}, tmp_path, False, BringupConfig(check_timeouts={"network": 10.0}))
    src = CheckSources(lowstate_cards=no_cards, lidar_host="127.0.0.1", lidar_card=lambda: card)
    r = asyncio.run(run_init(c, None, src, close=False))
    net = next(s for s in r["steps"] if s["step"] == "network")
    assert net["status"] == "ok" and "lidar 1100 points (2200.0 /s via pc2), floor z 0.004 m" in net["summary"], net
