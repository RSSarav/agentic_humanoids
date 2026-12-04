"""Reference stream to SONIC's deployment binary: wire format, timeline, publisher (CPU, no robot)."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.deploy import (
    HEADER_SIZE,
    MIN_LOOKAHEAD_FRAMES,
    ReferencePublisher,
    ReferenceTimeline,
    load_stream_config,
    pack,
    unpack,
)
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, mj_to_il

REPO = Path(__file__).resolve().parents[2]
UPSTREAM_PACKER = (
    REPO / "submodules/GR00T-WholeBodyControl/gear_sonic/utils/teleop/zmq/zmq_planner_sender.py"
)
IDENTITY = [1.0, 0.0, 0.0, 0.0]


def _motion(n: int, scale: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    """n frames whose every joint equals ``scale * (row + 1)``, so a frame's value names its row."""
    q = np.repeat(scale * np.arange(1, n + 1)[:, None], 29, axis=1)
    return q, np.tile(IDENTITY, (n, 1))


# ---------------------------------------------------------------------------------------------- wire format


def test_pack_layout():
    w = ReferenceTimeline(*_motion(4)).window(0, 4)
    msg = pack(w)
    assert msg.startswith(b"pose{")
    assert len(msg) == 4 + HEADER_SIZE + sum(a.nbytes for a in w.values())
    version, out = unpack(msg)
    assert version == 1 and list(out) == list(w)
    for name in w:
        assert out[name].dtype == w[name].dtype and np.array_equal(out[name], w[name])


@pytest.mark.skipif(not UPSTREAM_PACKER.exists(), reason="SONIC submodule not cloned")
def test_pack_is_byte_identical_to_upstream_packer():
    spec = importlib.util.spec_from_file_location("zmq_planner_sender", UPSTREAM_PACKER)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    w = ReferenceTimeline(*_motion(80)).window(3, 61)
    assert pack(w, topic="pose", version=1) == upstream.pack_pose_message(
        w, topic="pose", version=1
    )


@pytest.mark.parametrize(
    "message, error",
    [
        (b"nope" + bytes(HEADER_SIZE), "topic"),
        (b"pose" + b"{}", "smaller than"),
        (b"pose" + b"not json".ljust(HEADER_SIZE, b"\x00"), "not JSON"),
        (pack({"joint_pos": np.zeros((2, 29), np.float32)})[:-1], "past the end"),
    ],
)
def test_unpack_rejects_what_the_subscriber_rejects(message, error):
    with pytest.raises(ValueError, match=error):
        unpack(message)


# ------------------------------------------------------------------------------------------------- timeline


def test_window_meets_protocol_v1():
    q, quat = _motion(10)
    q[:, G1_JOINT_NAMES.index("left_knee_joint")] = 0.5
    w = ReferenceTimeline(q, quat, start=20).window(22, 5)
    assert list(w) == ["joint_pos", "joint_vel", "body_quat", "frame_index"]
    assert w["joint_pos"].shape == w["joint_vel"].shape == (5, 29)
    assert w["body_quat"].shape == (5, 4) and w["frame_index"].tolist() == [22, 23, 24, 25, 26]
    assert np.allclose(w["joint_pos"], mj_to_il(q[2:7]))  # Isaac Lab order
    assert np.allclose(w["joint_vel"], mj_to_il(np.diff(q[2:8], axis=0) * 50.0), atol=1e-6)


def test_window_holds_last_pose_with_zero_velocity():
    q, quat = _motion(3)
    w = ReferenceTimeline(q, quat).window(1, 6)
    assert np.allclose(w["joint_pos"][1:], q[-1, 0])
    assert np.all(w["joint_vel"][1:] == 0.0)


def test_splice_replaces_the_future_and_velocity_spans_the_join():
    tl = ReferenceTimeline(*_motion(100))
    q_new, quat_new = _motion(10, scale=0.01)
    tl.splice(40, q_new, quat_new)
    assert (tl.first, tl.last) == (0, 49)
    w = tl.window(38, 4)
    assert np.allclose(w["joint_pos"][:, 0], [0.039, 0.040, 0.01, 0.02])
    assert np.allclose(w["joint_vel"][:, 0], [0.05, -1.5, 0.5, 0.5], atol=1e-5)


@pytest.mark.parametrize(
    "q, quat, error",
    [
        (np.zeros((2, 28)), np.tile(IDENTITY, (2, 1)), r"\(N, 29\)"),
        (np.zeros((2, 29)), np.tile(IDENTITY, (3, 1)), r"\(2, 4\)"),
        (np.full((1, 29), np.nan), [IDENTITY], "finite"),
        (np.zeros((1, 29)), [[2.0, 0, 0, 0]], "unit quaternions"),
    ],
)
def test_timeline_rejects_bad_frames(q, quat, error):
    with pytest.raises(ValueError, match=error):
        ReferenceTimeline(q, quat)


def test_dropped_frames_cannot_be_read_or_rewritten():
    tl = ReferenceTimeline(*_motion(10))
    tl.drop_before(6)
    with pytest.raises(ValueError, match="dropped"):
        tl.window(5, 2)
    with pytest.raises(ValueError, match="fixed"):
        tl.splice(6, *_motion(2))


# ---------------------------------------------------------------- publisher against the binary's merge rules


class BinaryPlayback:
    """What the deployment binary does with the stream, ported for ``frame_step == 1`` from
    GR00T-WholeBodyControl 1e1ec4f: ``StreamedMotionMerger`` (``CalculateSlidingWindow``,
    ``CopyOldDataToNewMotion``, ``CopyIncomingDataToMotion``), the cursor handling of
    ``ZMQEndpointInterface::handle_input`` and the 50 Hz frame advance of ``g1_deploy_onnx_ref.cpp``.
    A reset is the merger's "catch-up": playback jumps to the new window's first frame and heading is re-zeroed.
    """

    HISTORY_FRAMES, MAX_GAP_FRAMES = 5, 200

    def __init__(self):
        self.window_start = 0
        self.joint_pos = np.zeros((0, 29), np.float32)
        self.cursor = 0
        self.resets = 0
        self.min_frames_ahead = 10**9

    def receive(self, message: bytes) -> None:
        _, f = unpack(message)
        start, end = int(f["frame_index"][0]), int(f["frame_index"][-1])
        old_end = self.window_start + len(self.joint_pos) - 1
        playback = self.window_start + max(0, self.cursor - self.HISTORY_FRAMES)
        new_start = min(playback, start)
        if (
            len(self.joint_pos) == 0
            or start <= self.window_start
            or end <= old_end
            or start - new_start > self.MAX_GAP_FRAMES + self.HISTORY_FRAMES
            or start > old_end + 1
        ):
            self.window_start, self.joint_pos, self.cursor = start, f["joint_pos"].copy(), 0
            self.resets += 1
            return
        kept = self.joint_pos[new_start - self.window_start : start - self.window_start]
        self.joint_pos = np.concatenate([kept, f["joint_pos"]])
        self.cursor = int(
            np.clip(self.cursor - (new_start - self.window_start), 0, len(self.joint_pos) - 1)
        )
        self.window_start = new_start

    @property
    def playing(self) -> int:
        return self.window_start + self.cursor

    def read(self, ahead: int = 0) -> float:
        """Reference value of joint 0 at ``cursor + ahead``, clamped to the last frame as the binary does."""
        return float(self.joint_pos[min(self.cursor + ahead, len(self.joint_pos) - 1), 0])

    def control_tick(self) -> None:
        self.min_frames_ahead = min(self.min_frames_ahead, len(self.joint_pos) - 1 - self.cursor)
        self.cursor = min(self.cursor + 1, len(self.joint_pos) - 1)


class Rig:
    """A publisher on a fake clock feeding a :class:`BinaryPlayback`; both run at 50 Hz."""

    def __init__(self):
        self.t = 0.0
        self.sent: list[bytes] = []
        self.pub = ReferencePublisher(
            ReferenceTimeline(np.zeros(29), IDENTITY),
            load_stream_config(),
            send=self.sent.append,
            clock=lambda: self.t,
        )
        self.binary = BinaryPlayback()
        self.frame = 0

    def step(self, *, deliver: bool = True, binary_ticks: int = 1) -> int:
        """One publisher tick, its delivery, then ``binary_ticks`` control ticks. Returns the published frame."""
        k = self.pub.tick()
        if deliver:
            self.binary.receive(self.sent[-1])
        for _ in range(binary_ticks):
            self.binary.control_tick()
        self.frame += binary_ticks
        self.t = self.frame / 50.0
        return k


def test_binary_stays_in_step_and_never_resets_after_the_first_window():
    rig = Rig()
    for _ in range(10):
        rig.step()
    first, last = rig.pub.play(*_motion(120))
    assert (first, last) == (11, 130)
    for _ in range(200):
        k = rig.pub.tick()
        rig.binary.receive(rig.sent[-1])
        assert rig.binary.playing == k
        # the value under the cursor and 45 frames ahead are the motion's rows for those frame indices
        for ahead in (0, MIN_LOOKAHEAD_FRAMES):
            row = int(np.clip(k + ahead - first, -1, 119))  # -1: still holding the start pose
            assert rig.binary.read(ahead) == pytest.approx(0.001 * (row + 1))
        rig.binary.control_tick()
        rig.frame += 1
        rig.t = rig.frame / 50.0
    assert rig.binary.resets == 1
    assert rig.binary.min_frames_ahead >= MIN_LOOKAHEAD_FRAMES
    assert (rig.pub.sent, rig.pub.skipped) == (210, 0)


def test_lost_messages_are_repaired_by_the_next_window():
    rig = Rig()
    rig.step()
    rig.pub.play(*_motion(150))
    for i in range(150):
        rig.step(deliver=i % 3 == 0)
    assert rig.binary.resets == 1
    assert rig.binary.playing == rig.pub.now()
    assert rig.binary.min_frames_ahead >= MIN_LOOKAHEAD_FRAMES


def test_a_stall_within_the_margin_keeps_the_lookahead_full():
    rig = Rig()
    stall = rig.pub.cfg.lookahead_frames - MIN_LOOKAHEAD_FRAMES
    rig.step()
    rig.pub.play(*_motion(300))
    for _ in range(20):
        rig.step()
    rig.step(
        binary_ticks=stall + 1
    )  # the publisher misses `stall` ticks while the binary keeps playing
    rig.step()
    assert rig.pub.skipped == stall
    assert rig.binary.resets == 1
    assert rig.binary.playing == rig.pub.now()
    assert rig.binary.min_frames_ahead == MIN_LOOKAHEAD_FRAMES


def test_replanning_overwrites_the_future_without_a_reset():
    rig = Rig()
    rig.step()
    rig.pub.play(*_motion(200))
    for _ in range(50):
        rig.step()
    first, _ = rig.pub.play(*_motion(100, scale=0.01))
    assert first == rig.pub.now() + 1
    for _ in range(30):
        rig.step()
    assert rig.binary.resets == 1
    assert rig.binary.read() == pytest.approx(0.01 * (rig.binary.playing - first + 1))


def test_same_frame_is_never_sent_twice():
    rig = Rig()
    assert [rig.pub.tick(), rig.pub.tick(), rig.pub.tick()] == [0, 0, 0]
    assert len(rig.sent) == 1


def test_lookahead_below_what_the_policy_reads_is_refused():
    with pytest.raises(Exception, match="lookahead_frames"):
        load_stream_config([f"lookahead_frames={MIN_LOOKAHEAD_FRAMES - 1}"])


# ----------------------------------------------------------------------------------------- real ZMQ socket


def test_stream_over_a_real_socket():
    zmq = pytest.importorskip("zmq")
    pub = ReferencePublisher(
        ReferenceTimeline(np.zeros(29), IDENTITY), load_stream_config(["port=0"])
    )
    sub = zmq.Context.instance().socket(zmq.SUB)
    try:
        pub.start()
        sub.connect(f"tcp://127.0.0.1:{pub.port}")
        sub.setsockopt(zmq.SUBSCRIBE, b"pose")
        sub.setsockopt(zmq.RCVTIMEO, 2000)
        pub.play(*_motion(20))
        starts = []
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline:
            version, fields = unpack(sub.recv())
            assert version == 1 and fields["joint_pos"].shape == (61, 29)
            starts.append(int(fields["frame_index"][0]))
    finally:
        pub.stop()
        sub.close(linger=0)
    assert len(starts) >= 5
    assert all(b > a for a, b in zip(starts, starts[1:]))


def test_onboard_reference_matches_timeline():
    msgpack = pytest.importorskip("msgpack")
    timeline = ReferenceTimeline(*_motion(12))
    sent = []
    publisher = ReferencePublisher(timeline, load_stream_config(onboard=True), send=sent.append)
    publisher.tick()
    prefix = b"command"
    assert sent[0].startswith(prefix)
    data = msgpack.unpackb(sent[0][len(prefix):], raw=False)
    assert data["encoder_mode"] == "g1"
    assert all(data[key] is False for key in ("start", "stop", "planner"))
    for key, expected in timeline.window(0, 10).items():
        np.testing.assert_array_equal(data["body_quat_w" if key == "body_quat" else key], expected)
