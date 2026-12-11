"""Task-loop wiring of a real run: the live classes, the streaming lowstate source, the Inspire hand actuator and the
run's close-down. No robot, camera, GPU or LLM: fake link, fake Modbus, file-answered approvals."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from pathlib import Path

import pytest

from agentic_humanoids.common.events import EventEmitter, MemorySink
from agentic_humanoids.real.approval import ApprovalGate, write_answer
from agentic_humanoids.real.gripper import FakeModbus
from agentic_humanoids.real.lowstate_stream import LowstateStream, stream_command
from agentic_humanoids.taskloop import wiring
from agentic_humanoids.taskloop.hands import InspireHandActuator, jaw_target
from agentic_humanoids.taskloop.interfaces import HandCommand
from agentic_humanoids.taskloop.loop_config import LoopConfig, RobotIoCfg
from agentic_humanoids.taskloop.motion.backends import InprocBackend

HOSTS = {"AH_ROBOT": "u@robot", "AH_ROBOT_DIR": "/home/u/ah", "AH_ROBOT_SIM_PY": "/py", "AH_ROBOT_IFACE": "eth0",
         "AH_ROBOT_CYCLONEDDS_HOME": "/cdds"}  # fmt: skip
SAMPLE = 'AH_LS {"t": 1.0, "tick": 3, "q": [0.0, 0.1], "imu_rpy": [0, 0, 0], "imu_quat_wxyz": [1, 0, 0, 0]}'


class _Stream:
    def __init__(self, lines, then_sleep_s=10.0, fail=None):
        self.lines, self.then_sleep_s, self.fail = lines, then_sleep_s, fail

    def __aiter__(self):
        return self._it()

    async def _it(self):
        for line in self.lines:
            yield line
        if self.fail:
            raise self.fail
        await asyncio.sleep(self.then_sleep_s)


class FakeLink:
    """``stream_lines`` stand-in that records its calls and whether the stream was closed."""

    def __init__(self, lines, **kw):
        self.lines, self.kw = lines, kw
        self.calls: list[tuple[str, bool]] = []
        self.closed = 0

    @contextlib.asynccontextmanager
    async def stream_lines(self, cmd, step=None, keep_all=True):
        self.calls.append((cmd, keep_all))
        try:
            yield _Stream(self.lines, **self.kw)
        finally:
            self.closed += 1


def _gate(tmp_path: Path) -> ApprovalGate:
    return ApprovalGate(EventEmitter(MemorySink(), "r"), tmp_path, poll_s=0.01, ui_url="")


# --------------------------------------------------------------------------------------------- lowstate stream
def test_stream_command_needs_the_robot_keys():
    cmd = stream_command(HOSTS, 25)
    assert cmd == "CYCLONEDDS_HOME=/cdds /py /home/u/ah/ah_tools/lowstate_stream.py eth0 --hz 25 --max-s 3600"
    assert stream_command({k: v for k, v in HOSTS.items() if k != "AH_ROBOT_IFACE"}) is None


def test_stream_serves_the_newest_sample_stamped_on_arrival_and_keeps_only_the_tail():
    t = [100.0]
    link = FakeLink(["AH_LS_READY", "garbage", "AH_LS {not json", SAMPLE])

    async def go():
        s = LowstateStream(link, "cmd", max_age_s=0.5, clock=lambda: t[0])
        d = await s.read()
        await s.aclose()
        return s, d

    s, d = asyncio.run(go())
    assert d["q"] == [0.0, 0.1] and d["stamp"] == 100.0 and d["robot_t"] == 1.0 and d["source"] == "rt/lowstate (stream)"
    assert s.n_samples == 1 and s.n_bad == 1
    assert link.calls == [("cmd", False)] and link.closed == 1  # keep_all=False; closed by aclose


def test_stale_sample_is_refused():
    t = [100.0]
    link = FakeLink([SAMPLE])

    async def go():
        s = LowstateStream(link, "cmd", max_age_s=0.5, clock=lambda: t[0])
        await s.read()
        t[0] = 100.6
        try:
            with pytest.raises(RuntimeError, match="0.60 s old"):
                await s.read()
        finally:
            await s.aclose()

    asyncio.run(go())


def test_no_sample_in_time_and_ended_stream_are_refused_with_the_cause():
    async def no_sample():
        s = LowstateStream(FakeLink(["AH_LS_READY", "AH_LS_WAIT no rt/lowstate for 1.0 s"]), "cmd", first_sample_timeout_s=0.05)
        try:
            with pytest.raises(RuntimeError, match="no rt/lowstate"):
                await s.read()
        finally:
            await s.aclose()

    async def ended():
        s = LowstateStream(FakeLink([SAMPLE], fail=OSError("ssh died")), "cmd", clock=lambda: 0.0)
        s.start()
        await asyncio.sleep(0.05)
        with pytest.raises(RuntimeError, match="ssh died"):
            await s.read()
        await s.aclose()

    asyncio.run(no_sample())
    asyncio.run(ended())


# --------------------------------------------------------------------------------------------- wiring
def _ctx(tmp_path, stream=True, hands_command=False, lowstate="stream", link=None):
    lcfg = LoopConfig(robot_io=RobotIoCfg(lowstate=lowstate, hands_command=hands_command, hand_sensors=False))
    return wiring.WiringContext(em=None, approval=_gate(tmp_path), run_dir=tmp_path, stream=stream, dry_run=False,
                                hosts=dict(HOSTS), link=link or FakeLink([SAMPLE]), loop_cfg=lcfg)  # fmt: skip


def test_real_run_uses_the_live_classes_and_monitors_every_streamed_motion(tmp_path):
    w = _ctx(tmp_path)
    d = wiring.build_deps(w, backend=InprocBackend())
    assert type(d.perceiver).__name__ == "LivePerceiver"
    assert type(d.state).__name__ == "LowstateReader"
    assert type(d.generator).__name__ == "DreamControlGenerator"
    assert type(d.executor).__name__ == "SonicExecutor" and d.executor.reader is d.state  # executor monitors on its own
    assert type(d.monitor).__name__ == "SonicMonitor"
    assert d.executor.tracker is d.generator.tracker  # one held pose for generation and execution
    assert type(d.hands).__name__ == "NoStreamHandActuator" and "hands_command" in d.hands.reason
    assert w.closers  # the lowstate stream is closed at the run's end
    asyncio.run(wiring.aclose(w))
    assert w.closers == []


def test_state_reads_the_stream(tmp_path):
    q29 = [0.0, 0.1] + [0.0] * 27
    w = _ctx(tmp_path, link=FakeLink(['AH_LS {"q": ' + str(q29) + ', "imu_rpy": [0.01, -0.02, 0.3]}']))
    d = wiring.build_deps(w, backend=InprocBackend())

    async def go():
        try:
            return await d.state.read()
        finally:
            await wiring.aclose(w)

    s = asyncio.run(go())
    assert list(s.q[:2]) == [0.0, 0.1] and s.source == "rt/lowstate (stream)" and s.palm("right") is not None


def test_hand_commands_only_with_the_flag(tmp_path):
    d = wiring.build_deps(_ctx(tmp_path, hands_command=True), backend=InprocBackend())
    assert type(d.hands).__name__ == "InspireHandActuator"


def test_not_streaming_sends_nothing(tmp_path):
    w = _ctx(tmp_path, stream=False)
    d = wiring.build_deps(w, backend=InprocBackend())
    assert type(d.executor).__name__ == "NoStreamExecutor" and type(d.hands).__name__ == "NoStreamHandActuator"
    assert d.monitor is None


def test_stream_mode_without_robot_keys_is_refused(tmp_path):
    w = _ctx(tmp_path)
    w.hosts = {"AH_ROBOT": "u@robot"}
    with pytest.raises(RuntimeError, match="AH_ROBOT_DIR"):
        wiring.build_deps(w, backend=InprocBackend())


# --------------------------------------------------------------------------------------------- hands
def test_jaw_targets():
    assert jaw_target(HandCommand(hand="right", action="release")) == 1.0
    assert jaw_target(HandCommand(hand="right", action="close", closing=0.6)) == 0.4


def test_rejected_hand_card_sends_nothing(tmp_path):
    fakes: list[FakeModbus] = []

    def factory(side, addr):
        fakes.append(FakeModbus())
        return fakes[-1]

    g = _gate(tmp_path)
    act = InspireHandActuator(g, transport_factory=factory)
    threading.Timer(0.05, lambda: write_answer(tmp_path, "a0", "rejected", "not now")).start()
    r = asyncio.run(act.approve_and_act(HandCommand(hand="left", action="close"), "close the left hand"))
    assert (r.approved, r.completed, r.stop) == (False, False, "rejected") and fakes == []


def test_approved_grasp_reports_contact_and_a_dead_hand_is_an_error(tmp_path):
    g = _gate(tmp_path)
    act = InspireHandActuator(g, transport_factory=lambda s, a: FakeModbus(block={2: 300, 3: 300, 4: 440}))
    threading.Timer(0.05, lambda: write_answer(tmp_path, "a0", "approved")).start()
    r = asyncio.run(act.approve_and_act(HandCommand(hand="right", action="grasp"), "grasp"))
    assert r.approved and r.completed and "contact on fingers [2, 3, 4]" in r.note
    assert act.log[-1]["ip"] == "192.168.123.211"

    class Dead:
        def read(self, *a):
            raise OSError("no route to host")

        write = read

    act2 = InspireHandActuator(g, transport_factory=lambda s, a: Dead())
    threading.Timer(0.05, lambda: write_answer(tmp_path, "a1", "approved")).start()
    r2 = asyncio.run(act2.approve_and_act(HandCommand(hand="left", action="open"), "open"))
    assert r2.approved and not r2.completed and r2.stop == "error" and "no route to host" in r2.note


def test_hand_address_override_from_hosts(tmp_path):
    act = InspireHandActuator(_gate(tmp_path), {"AH_HAND_LEFT": "10.1.1.1"}, transport_factory=lambda s, a: FakeModbus())
    assert act.cfg["hands"]["left"]["ip"] == "10.1.1.1" and act.cfg["hands"]["left"]["port"] == 6000


def test_hands_build_from_the_hosts_env_tcp_specs():
    """Regression (robot, 2026-12-10): hosts.env writes AH_HAND_LEFT=tcp:192.168.123.210; the port parse crashed the run."""
    from agentic_humanoids.taskloop.hands import InspireHandActuator

    h = InspireHandActuator(None, {"AH_HAND_LEFT": "tcp:192.168.123.210", "AH_HAND_RIGHT": "tcp:192.168.123.211"})
    assert (h.cfg["hands"]["left"]["ip"], h.cfg["hands"]["right"]["ip"]) == ("192.168.123.210", "192.168.123.211")
    assert h.cfg["hands"]["left"]["port"] == 6000
