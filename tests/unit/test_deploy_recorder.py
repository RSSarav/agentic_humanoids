"""State recorder for SONIC's deployment binary: msgpack subset, raw log, decoding, a run over a real socket."""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.deploy import (
    RawLog,
    StateRecorder,
    decode_config,
    decode_state,
    load_recorder_config,
    read_raw,
    summarize,
)
from agentic_humanoids.deploy.msgpack_lite import packb, unpackb

REPO = Path(__file__).resolve().parents[2]
QUAT = [1.0, 0.0, 0.0, 0.0]
ROBOT_CONFIG = {
    "control_frequency": 50.0,
    "encoder_file": "policy/release/model_encoder.onnx",
    "is_using_encoder": True,
    "model_path": "policy/release/model_decoder.onnx",
    "obs_config_path": "policy/release/observation_config.yaml",
    "planner_fp16": True,
    "planner_frequency": 10.0,
    "planner_path": "planner/target_vel/V2/planner_sonic.onnx",
    "policy_fp16": False,
    "reference_motion_path": "reference/example/",
}


def binary_state(index: int, *, heading: bool = True) -> dict:
    """One state map with the keys, order and sizes ``ZMQOutputHandler::pack_combined_state`` writes."""
    q = [0.01 * index + 0.001 * j for j in range(29)]
    state = {
        "control_loop_type": "cpp",
        "index": index,
        "ros_timestamp": 0.0,
        "base_quat": QUAT,
        "base_ang_vel": [0.0] * 3,
        "body_torso_quat": QUAT,
        "body_torso_ang_vel": [0.0] * 3,
        "body_q": q,
        "body_dq": [0.5] * 29,
        "last_action": [x + 0.02 for x in q],
        "left_hand_q": [0.0] * 7,
        "left_hand_dq": [0.0] * 7,
        "right_hand_q": [0.0] * 7,
        "right_hand_dq": [0.0] * 7,
        "last_left_hand_action": [0.0] * 7,
        "last_right_hand_action": [0.0] * 7,
        "token_state": [],
        "motor_temperature": [30.0 + (index % 3)] * 58,
    }
    if heading:
        state |= {"init_base_quat": QUAT, "delta_heading": 0.25}
    return state | {
        "base_quat_measured": QUAT,
        "base_quat_target": QUAT,
        "base_trans_measured": [0.0, -1.0, 0.793],
        "base_trans_target": [0.0] * 3,
        "body_q_measured": q,
        "body_q_target": [x + 0.01 for x in q],
        "left_hand_q_measured": [0.0] * 7,
        "right_hand_q_measured": [0.0] * 7,
        "vr_3point_compliance": [0.5, 0.5, 0.0],
        "vr_3point_orientation": QUAT * 3,
        "vr_3point_position": [0.0] * 9,
    }


# ------------------------------------------------------------------------------------------- msgpack subset

VALUES = [
    None, True, False, 0, 127, 128, 255, 256, 65535, 65536, 2**32, 2**64 - 1,
    -1, -32, -33, -128, -129, -32768, -32769, -(2**31) - 1, -(2**63),
    0.0, -1.5, 1e300, "", "a" * 31, "a" * 32, "é" * 200, "a" * 70000,
    [], [1, "x", [2.0, None]], list(range(16)), [0.5] * 29, [0.5] * 70000,
    {}, {"k": [1.0, 2.0], "n": {"deep": True}}, {str(i): i for i in range(16)},
    binary_state(300), ROBOT_CONFIG,
]  # fmt: skip


@pytest.mark.parametrize("value", VALUES, ids=lambda v: type(v).__name__)
def test_msgpack_roundtrip(value):
    assert unpackb(packb(value)) == value


def test_msgpack_matches_the_reference_library():
    msgpack = pytest.importorskip("msgpack")
    for value in VALUES:
        assert packb(value) == msgpack.packb(value)
    for value in (b"\x00\x01", b"x" * 300, [b"ab", 1.5]):
        assert unpackb(msgpack.packb(value)) == value
    assert unpackb(msgpack.packb(1.5, use_single_float=True)) == 1.5


@pytest.mark.parametrize(
    "data", [b"", b"\x92\x01", b"\xcb\x00", b"\xa5ab", b"\x00\x00", b"\xc7\x01\x01\x00"]
)
def test_msgpack_rejects_bad_input(data):
    with pytest.raises(ValueError):
        unpackb(data)


# ------------------------------------------------------------------------------------- raw log and decoding


def test_read_raw_rejects_other_files(tmp_path):
    (tmp_path / "x.raw").write_bytes(b"not a recording")
    with pytest.raises(ValueError, match="AHREC1"):
        read_raw(tmp_path / "x.raw")


def test_raw_log_does_not_overwrite(tmp_path):
    RawLog(tmp_path / "state.raw").close()
    with pytest.raises(FileExistsError):
        RawLog(tmp_path / "state.raw")


def test_decode_state_of_the_binary_layout():
    records = [(0.0, 0, b"robot_config" + packb(ROBOT_CONFIG))]
    indices = [5, 6, 7, 9, 10]
    for n, k in enumerate(indices):
        message = b"g1_debug" + packb(binary_state(k, heading=n > 0))
        records.append((100.0 + 0.02 * k, 1_000 + k, message))
    state = decode_state(records)

    assert state["index"].dtype == np.int64 and state["index"].tolist() == indices
    assert state["t_wall_ns"].tolist() == [1_000 + k for k in indices]
    for key in ("body_q", "body_dq", "last_action", "body_q_target", "body_q_measured"):
        assert state[key].shape == (5, 29), key
    assert state["motor_temperature"].shape == (5, 58)
    assert state["base_quat"].shape == (5, 4) and state["vr_3point_orientation"].shape == (5, 12)
    assert np.allclose(state["body_q"][3], [0.09 + 0.001 * j for j in range(29)])
    assert np.allclose(state["last_action"] - state["body_q"], 0.02)
    # keys the binary adds only once it has a heading are NaN before that
    assert np.isnan(state["delta_heading"][0]) and state["delta_heading"][1:].tolist() == [0.25] * 4
    assert np.isnan(state["init_base_quat"][0]).all()
    assert "token_state" not in state and "control_loop_type" not in state

    assert decode_config(records) == ROBOT_CONFIG
    summary = summarize(state)
    assert summary["messages"] == 5 and summary["missed_messages"] == 1 and summary["restarts"] == 0
    assert summary["max_motor_temperature"] == 32.0


def test_summarize_counts_a_restart_of_the_binary():
    state = {"t_mono": np.arange(5) * 0.02, "index": np.array([40, 41, 0, 1, 2])}
    assert summarize(state)["restarts"] == 1 and summarize(state)["missed_messages"] == 0


# -------------------------------------------------------------------------------- against a stand-in binary


class StandInBinary:
    """A PUB socket set up like ``ZMQOutputHandler``: state at 50 Hz while ``running``, config every 0.2 s.

    The binary repeats its config every 2 s; the shorter period only keeps these tests short.
    """

    def __init__(self, zmq):
        self._zmq = zmq
        self._sock = zmq.Context.instance().socket(zmq.PUB)
        self._sock.setsockopt(zmq.SNDHWM, 10)
        self._sock.setsockopt(zmq.SNDBUF, 32768)
        self.port = self._sock.bind_to_random_port("tcp://127.0.0.1")
        self.running = True  # False: the policy has not been started, only the config is published
        self.sent = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _send(self, topic: bytes, value: dict) -> None:
        try:
            self._sock.send(topic + packb(value), self._zmq.DONTWAIT)
        except self._zmq.Again:
            pass

    def _run(self) -> None:
        t0 = time.monotonic()
        tick = 0
        while not self._stop.is_set():
            if tick % 10 == 0:
                self._send(b"robot_config", ROBOT_CONFIG)
            if self.running:
                self._send(b"g1_debug", binary_state(self.sent))
                self.sent += 1
            tick += 1
            self._stop.wait(max(0.0, t0 + tick * 0.02 - time.monotonic()))

    def __enter__(self) -> StandInBinary:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sock.close(linger=0)


def _script():
    spec = importlib.util.spec_from_file_location(
        "record_state", REPO / "scripts/deploy/record_state.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_record_a_run_end_to_end(tmp_path, capsys):
    zmq = pytest.importorskip("zmq")
    with StandInBinary(zmq) as binary:
        args = [
            "--robot",
            "sim",
            "--unit",
            "mujoco",
            "--routine",
            "squat",
            "--condition",
            "cold",
            "--repeat",
            "2",
        ]
        status = _script().main(
            [
                *args,
                "--seconds",
                "1.5",
                f"port={binary.port}",
                f"out_dir={tmp_path}",
                "status_every_s=0.5",
            ]
        )
        sent = binary.sent
    assert status == 0
    (out,) = tmp_path.iterdir()
    assert out.name.endswith("_mujoco_squat_cold_r02")
    assert "per second" in capsys.readouterr().out

    session = json.loads((out / "session.json").read_text())
    assert session["robot"] == "sim" and session["unit"] == "mujoco" and session["repeat"] == 2
    assert session["robot_config"] == ROBOT_CONFIG and session["config_messages"] >= 1
    assert set(session) >= {"git_sha", "git_dirty", "sonic_sha", "model_sha256", "started_utc"}
    summary = session["summary"]
    assert 50 <= summary["messages"] <= sent
    assert summary["missed_messages"] == 0 and summary["restarts"] == 0
    assert 45 <= summary["rate_hz"] <= 55

    with np.load(out / "state.npz") as state:
        assert state["body_q"].shape == (summary["messages"], 29)
        assert np.array_equal(np.diff(state["index"]), np.ones(summary["messages"] - 1))
        k = int(state["index"][0])
        assert np.allclose(state["body_q"][0], binary_state(k)["body_q"])

    (out / "state.npz").unlink()
    assert _script().main(["--decode", str(out)]) == 0 and (out / "state.npz").exists()


def test_recording_before_the_policy_runs_says_so(tmp_path, capsys):
    zmq = pytest.importorskip("zmq")
    with StandInBinary(zmq) as binary:
        binary.running = False
        status = _script().main(
            ["--robot", "sim", "--unit", "mujoco", "--routine", "idle", "--seconds", "0.8",
             f"port={binary.port}", f"out_dir={tmp_path}", "status_every_s=0.5"]
        )  # fmt: skip
    captured = capsys.readouterr()
    (out,) = tmp_path.iterdir()
    assert status == 1 and not (out / "state.npz").exists()
    assert "policy is not running" in captured.out and "the binary was reachable" in captured.err
    assert json.loads((out / "session.json").read_text())["robot_config"] == ROBOT_CONFIG


def test_script_rejects_labels_that_break_the_directory_name(tmp_path):
    with pytest.raises(SystemExit):
        _script().main(
            ["--robot", "sim", "--unit", "g1_a", "--routine", "squat", f"out_dir={tmp_path}"]
        )
    assert not list(tmp_path.iterdir())


def test_recorder_socket_cannot_send(tmp_path):
    zmq = pytest.importorskip("zmq")
    rec = StateRecorder(tmp_path / "state.raw", load_recorder_config(["port=1"])).start()
    try:
        assert rec._socket.type == zmq.SUB
        with pytest.raises(zmq.ZMQError):
            rec._socket.send(b"g1_debug")
    finally:
        rec.stop()


def test_a_stalled_recorder_does_not_block_the_sender(tmp_path):
    """The binary's send is non-blocking with a 10-message queue: a recorder that stops reading costs it nothing."""
    zmq = pytest.importorskip("zmq")
    with StandInBinary(zmq) as binary:
        rec = StateRecorder(
            tmp_path / "state.raw",
            load_recorder_config([f"port={binary.port}", "receive_queue_messages=1"]),
        )
        rec._open_socket()  # connected and subscribed, but never polled
        try:
            time.sleep(1.0)
            assert 45 <= binary.sent <= 55
        finally:
            rec.stop()
