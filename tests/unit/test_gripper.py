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
    a = _arrays_with_right_wrist(0.72)  # 0.72 - 0.054 (open Inspire hand half-height, URDF box + skin) = 0.666 < table 0.70
    info = {"q_mj": np.zeros((len(a["joint_pos"]), 29)), "root_pos": np.tile([0.0, 0.0, 0.79], (len(a["joint_pos"]), 1)),
            "root_quat": np.tile([1.0, 0.0, 0.0, 0.0], (len(a["joint_pos"]), 1)), "task_frames": [0, len(a["joint_pos"])]}
    rep = safety_check(a, info, cfg.safety, **table_check_args(cfg, 0.70, hand_closed=False))
    assert rep["metrics"]["min_hand_table_clearance_m"] == pytest.approx(-0.034, abs=1e-3)
    assert any("above the table" in f for f in rep["failures"])
    ok = safety_check(_arrays_with_right_wrist(0.80), info, cfg.safety, **table_check_args(cfg, 0.70, hand_closed=False))
    assert ok["metrics"]["min_hand_table_clearance_m"] == pytest.approx(0.046, abs=1e-3)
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


# ---- contact stop (HD-07): FORCE_SET does not stop a close, so wait() holds each finger at contact_force ----
_OBJECT = {2: 300, 3: 300, 4: 440}  # a rigid object under the middle finger, index and thumb: jaw 0.3 open


def test_close_on_a_rigid_object_stops_at_contact_with_bounded_force():
    free = g.FakeModbus(block=_OBJECT)  # what the stop prevents: commanded past the object, the force keeps rising
    free.write(1486, g.jaw_angles(0.0, g.DEFAULTS))
    assert max([free.read(1582, 6) for _ in range(100)][-1]) == 4000

    fake = g.FakeModbus(block=_OBJECT)
    hand = g.InspireHand(fake, g.DEFAULTS)
    hand.configure()
    assert hand.set_width(0.0) == [0, 0, 0, 0, 200, 0]
    w, _ = hand.wait(0.0, timeout_s=2.0)
    assert w == pytest.approx(0.3) and hand.contact == _OBJECT
    assert fake.read(1486, 6) == [0, 0, 300, 300, 440, 0]  # blocked fingers re-commanded to where they are
    step = fake.force_step
    assert g.DEFAULTS["contact_force"] <= max(hand.peak_force) < g.DEFAULTS["contact_force"] + step
    assert [fake.read(1582, 6) for _ in range(20)][-1] == [0, 0, 180, 180, 180, 0]  # held: the force no longer rises


def test_contact_force_comes_from_the_config_and_an_old_gripper_json_still_works(tmp_path):
    import json

    hand = g.InspireHand(g.FakeModbus(block=_OBJECT), dict(g.DEFAULTS, contact_force=300))
    hand.set_width(0.0)
    hand.wait(0.0)
    assert max(hand.peak_force) == 300 and hand.contact == _OBJECT
    old = {k: v for k, v in g.DEFAULTS.items() if k not in ("contact_force", "contact_poll_s")}
    hand = g.InspireHand(g.FakeModbus(block=_OBJECT), old)  # a config dict without the new keys
    hand.set_width(0.0)
    hand.wait(0.0)
    assert hand.contact == _OBJECT and max(hand.peak_force) == 180
    path = tmp_path / "gripper.json"
    path.write_text(json.dumps(old))
    cfg = g.load_cfg(str(path))
    assert cfg["contact_force"] == 150 and cfg["contact_poll_s"] == 0.03


def test_an_open_is_not_watched_even_with_force_on_the_fingers():
    fake = g.FakeModbus()
    hand = g.InspireHand(fake, g.DEFAULTS)
    hand.set_width(0.0)
    hand.wait(0.0)
    opened = hand.set_width(1.0)
    # still opening, a high force on every finger, thumb rotation not yet at its preset (commanded below its angle)
    fake.regs[1546:1552] = [500, 500, 500, 500, 500, 990]
    fake.regs[1582:1588] = [900] * 6
    w, _ = hand.wait(1.0, timeout_s=1.0)
    assert w == pytest.approx(0.4583, abs=1e-3) and hand.contact == {} and hand.peak_force == [0] * 6
    assert fake.writes == [(1486, [0, 0, 0, 0, 200, 0]), (1486, opened)]  # nothing re-commanded


def test_a_close_on_nothing_commands_only_the_setpoint():
    fake = g.FakeModbus()
    hand = g.InspireHand(fake, g.DEFAULTS)
    hand.set_width(0.0)
    fake.regs[1546:1552] = [0, 0, 300, 300, 440, 0]  # short of the target, no force (e.g. finger on finger)
    w, _ = hand.wait(0.0, timeout_s=2.0)
    assert 0.25 < w < 0.35 and hand.contact == {} and fake.writes == [(1486, [0, 0, 0, 0, 200, 0])]
    hand = g.InspireHand(g.FakeModbus(), g.DEFAULTS)  # wait() without set_width on this object: nothing is watched
    hand.transport.regs[1582:1588] = [900] * 6
    hand.wait(0.0, timeout_s=0.5)
    assert hand.transport.writes == [] and hand.contact == {}


class _FakeHandHandler(socketserver.BaseRequestHandler):
    """Modbus TCP in front of one ``FakeModbus`` (one request per connection, as ``ModbusTCP`` sends them)."""

    fake: g.FakeModbus

    def handle(self):
        _, _, length, unit = struct.unpack(">HHHB", self.request.recv(7))
        pdu = self.request.recv(length - 1)
        if pdu[0] == 3:
            addr, n = struct.unpack(">HH", pdu[1:5])
            body = struct.pack(f">BB{n}h", 3, 2 * n, *self.fake.read(addr, n))
        else:
            addr, n, _ = struct.unpack(">HHB", pdu[1:6])
            self.fake.write(addr, list(struct.unpack(f">{n}h", pdu[6:6 + 2 * n])))
            body = struct.pack(">BHH", 0x10, addr, n)
        self.request.sendall(struct.pack(">HHHB", 1, 0, len(body) + 1, unit) + body)


def test_cli_close_reports_the_contact_stop(tmp_path, capsys):
    import json

    _FakeHandHandler.fake = fake = g.FakeModbus(block=_OBJECT)
    srv = socketserver.TCPServer(("127.0.0.1", 0), _FakeHandHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cfg = {k: v for k, v in g.DEFAULTS.items() if k not in ("contact_force", "contact_poll_s")}  # an old gripper.json
    cfg["hands"] = {"right": {"ip": "127.0.0.1", "port": srv.server_address[1], "unit": 1}}
    path = tmp_path / "gripper.json"
    path.write_text(json.dumps(cfg))
    try:
        assert g.main(["close", "--hand", "right", "--config", str(path)]) == 0
        out = capsys.readouterr().out
        assert "measured width 0.30" in out and "stopped at contact (force >= 150)" in out and "peak force 180" in out
        assert fake.read(1486, 6) == [0, 0, 300, 300, 440, 0]
        assert g.main(["open", "--hand", "right", "--config", str(path)]) == 0
        assert "stopped at contact" not in capsys.readouterr().out and fake.read(1546, 6) == g.DEFAULTS["open"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_defaults_match_the_config_apart_from_the_contact_keys():
    # contact_force / contact_poll_s reach GripperCfg.robot_json() through another ticket; until then only they differ
    rj = load_real_config().gripper.robot_json()
    assert all(g.DEFAULTS[k] == v for k, v in rj.items())
    assert set(g.DEFAULTS) - set(rj) <= {"contact_force", "contact_poll_s"}


def test_cli_close_refuses_an_open_hand_whose_force_sensors_are_not_zeroed(tmp_path, capsys):
    import json

    _FakeHandHandler.fake = fake = g.FakeModbus(block=_OBJECT)
    fake.regs[1582:1588] = [10, 20, 300, 80, 0, 0]  # idle readings with nothing in the hand; the limit is 75
    srv = socketserver.TCPServer(("127.0.0.1", 0), _FakeHandHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    path = tmp_path / "gripper.json"
    path.write_text(json.dumps(dict(g.DEFAULTS, hands={"right": {"ip": "127.0.0.1", "port": srv.server_address[1], "unit": 1}})))
    args = ["--hand", "right", "--config", str(path)]
    try:
        assert g.main(["close", *args]) == 1
        err = capsys.readouterr().err
        assert "NOT MOVED" in err and "{2: 300, 3: 80}" in err and "calibrate" in err
        assert not [w for w in fake.writes if w[0] == 1486] and fake.read(1546, 6) == g.DEFAULTS["open"]
        assert g.main(["open", *args]) == 0  # an opening is not checked
        fake.regs[1582:1588] = [0] * 6  # zeroed: the close runs, and a second close on the held object is not refused
        assert g.main(["close", *args]) == 0 and g.main(["close", *args]) == 0
        assert capsys.readouterr().out.count("stopped at contact") == 2 and fake.read(1486, 6) == [0, 0, 300, 300, 440, 0]
    finally:
        srv.shutdown()
        srv.server_close()
