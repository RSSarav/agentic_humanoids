"""Inspire hands as parallel jaws (real.gripper) and the hand-vs-table check on exported motions (real.export)."""

import socketserver
import struct
import threading

import numpy as np
import pytest

from agentic_humanoids.real import gripper as g
from agentic_humanoids.real.config import load_real_config


class _ModbusHandler(socketserver.BaseRequestHandler):
    regs: list = []

    def handle(self):
        head = self.request.recv(7)
        tid, _, length, unit = struct.unpack(">HHHB", head)
        pdu = self.request.recv(length - 1)
        fn = pdu[0]
        if fn == 3:
            addr, n = struct.unpack(">HH", pdu[1:5])
            body = struct.pack(f">BB{n}h", 3, 2 * n, *self.regs[addr:addr + n])
        elif fn == 0x10:
            addr, n, _ = struct.unpack(">HHB", pdu[1:6])
            self.regs[addr:addr + n] = list(struct.unpack(f">{n}h", pdu[6:6 + 2 * n]))
            body = struct.pack(">BHH", 0x10, addr, n)
        else:
            body = struct.pack(">BB", fn | 0x80, 1)
        self.request.sendall(struct.pack(">HHHB", tid, 0, len(body) + 1, unit) + body)


@pytest.fixture()
def modbus_server():
    _ModbusHandler.regs = [0] * 2000
    _ModbusHandler.regs[1000] = 1
    _ModbusHandler.regs[1546:1552] = [1000, 1000, 1000, 1000, 998, 988]
    srv = socketserver.TCPServer(("127.0.0.1", 0), _ModbusHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv.server_address[1], _ModbusHandler.regs
    srv.shutdown()
    srv.server_close()


def test_modbus_client_reads_and_writes_registers(modbus_server):
    port, regs = modbus_server
    m = g.ModbusTCP("127.0.0.1", port)
    assert m.read(1000, 1) == [1] and m.read(1546, 6) == [1000, 1000, 1000, 1000, 998, 988]
    hand = g.InspireHand(m, g.DEFAULTS)
    hand.configure()
    assert regs[1498:1504] == g.DEFAULTS["force_limit"] and regs[1522:1528] == g.DEFAULTS["speed"]
    assert hand.set_width(0.25) == [250, 250, 250, 250, 400, 0] and regs[1486:1492] == [250, 250, 250, 250, 400, 0]
    with pytest.raises(IOError):
        m._call(struct.pack(">B", 0x2B))  # unsupported function -> Modbus exception


def test_cli_status_against_a_server(modbus_server, capsys):
    port, _ = modbus_server
    cfg = dict(g.DEFAULTS, hands={"right": {"ip": "127.0.0.1", "port": port, "unit": 1}})
    import json, tempfile, os

    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(cfg, f)
    f.close()
    try:
        assert g.main(["status", "--hand", "right", "--config", f.name]) == 0
    finally:
        os.unlink(f.name)
    assert "width 1.00" in capsys.readouterr().out


def test_wait_stops_when_the_object_blocks_the_jaw():
    fake = g.FakeModbus()
    hand = g.InspireHand(fake, g.DEFAULTS)
    hand.set_width(0.0)
    fake.regs[1546:1552] = [0, 0, 300, 300, 440, 0]  # fingers stopped on an object: jaw ~0.3 open
    w, t = hand.wait(0.0, timeout_s=2.0)
    assert 0.25 < w < 0.35 and t < 1.0


def test_config_matches_the_robot_defaults():
    rj = load_real_config().gripper.robot_json()
    for k, v in rj.items():
        assert v == g.DEFAULTS[k], k
    assert set(rj) == set(g.DEFAULTS)


def _arrays_with_right_wrist(z):
    from agentic_humanoids.real.export import SONIC_BODIES, sonic_arrays
    from agentic_humanoids.schemas import CanonicalMotion

    a, _ = sonic_arrays(CanonicalMotion.standing(20, fps=20.0), load_real_config().export)
    j = SONIC_BODIES.index("right_wrist_yaw_link")
    a["body_pos_w"][:, j] = [0.35, -0.15, 0.9]
    a["body_pos_w"][10, j, 2] = z  # one frame dips
    a["body_quat_w"][:, j] = [1.0, 0.0, 0.0, 0.0]
    return a


def test_table_check_catches_a_dip_anywhere_in_the_motion():
    from agentic_humanoids.real.executor import table_check_args
    from agentic_humanoids.real.export import safety_check

    cfg = load_real_config(overrides={"gripper": {"enabled": True}})
    a = _arrays_with_right_wrist(0.72)  # 0.72 - 0.04 (hand half-height) = 0.68 < table 0.70
    info = {"q_mj": np.zeros((len(a["joint_pos"]), 29)), "root_pos": np.tile([0.0, 0.0, 0.79], (len(a["joint_pos"]), 1)),
            "root_quat": np.tile([1.0, 0.0, 0.0, 0.0], (len(a["joint_pos"]), 1)), "task_frames": [0, len(a["joint_pos"])]}
    rep = safety_check(a, info, cfg.safety, **table_check_args(cfg, 0.70, hand_closed=False))
    assert rep["metrics"]["min_hand_table_clearance_m"] == pytest.approx(-0.02, abs=1e-3)
    assert any("above the table" in f for f in rep["failures"])
    ok = safety_check(_arrays_with_right_wrist(0.80), info, cfg.safety, **table_check_args(cfg, 0.70, hand_closed=False))
    assert ok["metrics"]["min_hand_table_clearance_m"] == pytest.approx(0.06, abs=1e-3)
    assert not any("above the table" in f for f in ok["failures"])


def test_press_aims_the_closed_inspire_hand_when_mounted():
    from agentic_humanoids.real.executor import hand_target

    off = load_real_config()
    on = load_real_config(overrides={"gripper": {"enabled": True}})
    d = hand_target([0.3, 0.0, 1.0], off)[0] - hand_target([0.3, 0.0, 1.0], on)[0]
    assert d == pytest.approx(on.gripper.press_contact_offset_m - off.executor.hand_contact_offset_m)


def test_press_checks_the_closed_hand_and_a_grasp_both_envelopes():
    from agentic_humanoids.real.executor import table_check_args

    cfg = load_real_config(overrides={"gripper": {"enabled": True}})
    assert table_check_args(cfg, 0.7)["hand_points"] == cfg.gripper.points_closed
    assert len(table_check_args(cfg, 0.7, hand_closed=False)["hand_points"]) == 16
