"""``real.measured_state``: the measured-robot rows a real run writes for the UI's 3D view (no robot: fake streams).

CPU: ``CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu .envs/sonic/bin/python -m pytest tests/unit/test_measured_state.py``.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

from agentic_humanoids.real.capture import dc_stance_q29
from agentic_humanoids.real.measured_state import MeasuredStateWriter, attach_reader, closing_to_radians, measured_pose


def _quat_z(deg: float) -> list[float]:
    a = np.radians(deg) / 2
    return [float(np.cos(a)), 0.0, 0.0, float(np.sin(a))]


def test_pose_keeps_roll_pitch_and_takes_yaw_from_the_start():
    from agentic_humanoids.real.leg_odometry import LegOdometry

    odo = LegOdometry()
    q = dc_stance_q29()
    p0, q0 = measured_pose(q, _quat_z(40.0), odo)               # first sample: the start heading
    p1, q1 = measured_pose(q, _quat_z(70.0), odo)               # turned 30 deg on the spot
    assert p0[:2] == [0.0, 0.0] and q0 == pytest.approx([1, 0, 0, 0], abs=1e-6)
    assert np.degrees(2 * np.arctan2(q1[3], q1[0])) == pytest.approx(30.0, abs=0.1)
    tilt = [0.9990482, 0.0436194, 0.0, 0.0]                     # 5 deg roll: kept
    _, qt = measured_pose(q, tilt)
    assert np.degrees(2 * np.arccos(qt[0])) == pytest.approx(5.0, abs=0.05) and p0[2] == pytest.approx(0.778, abs=0.002)


def test_closing_maps_to_the_register_radians_of_the_sim_hand():
    from agentic_humanoids.sim.inspire_hand import InspireHandConfig, registers_to_radians

    c = InspireHandConfig.from_yaml()
    for closing in ([0, 0, 0, 0, 0, 1], [0.3, 0.5, 0.7, 1.0, 0.2, 0.9]):
        regs = [1000 * (1 - x) for x in closing]
        assert closing_to_radians(closing) == pytest.approx(registers_to_radians(regs, c).tolist(), abs=1e-4)
    assert closing_to_radians([float("nan")] * 6) is None and closing_to_radians([0.1] * 5) is None


def test_writer_skips_repeats_and_keeps_the_last_finger_reading(tmp_path):
    s = {"q": dc_stance_q29().tolist(), "imu_quat_wxyz": [1.0, 0, 0, 0], "tick": 10}
    w = MeasuredStateWriter(tmp_path, lambda: s, hz=10.0, monotonic=iter([5.0, 5.1, 5.2, 5.3]).__next__)
    assert w.step() and not w.step()
    # the real sensor's shape: thumb rotation never read (nan); right ring missing too
    w.set_hands({"angles": {"left": [1, 1, 1, 1, 0.5, float("nan")], "right": [0.5, None, 0, 0, 0, 1]}})
    w.set_hands({"angles": {"right": [None] * 6}})               # nothing usable: the right hand keeps its angles
    s = {**s, "tick": 11}
    assert w.step()
    rows = [json.loads(x) for x in (tmp_path / "state.jsonl").read_text().splitlines()]
    assert [r["t_sim"] for r in rows] == [0.0, pytest.approx(0.1)] and rows[0]["hand_q"] is None
    assert rows[0]["hand_src"] == "right: no reading (drawn open); left: no reading (drawn open)"
    assert rows[1]["hand_q"]["left"] == pytest.approx([1.4381, 1.4381, 1.4381, 1.4381, 0.2932, 1.1641], abs=1e-4)
    assert rows[1]["hand_q"]["right"] == pytest.approx([0.719, 0.0, 0.0, 0.0, 0.0, 1.1641], abs=1e-3)
    assert rows[1]["hand_src"] == ("right: Inspire angle read (ring not read: open preset); "
                                   "left: Inspire angle read (thumb_rot not read: open preset)")
    assert rows[1]["tick"] == 11 and rows[1]["source"] == "rt/lowstate" and len(rows[1]["q"]) == 29
    w2 = MeasuredStateWriter(tmp_path / "x", lambda: s, hands=False)
    w2.set_hands({"angles": {"left": [1] * 6}})
    assert w2.hand_q == {}


def test_run_loop_shares_the_loops_stream_and_tees_async_hand_reads(tmp_path):
    class Stream:
        def __init__(self):
            self.latest, self.started, self.closed = None, 0, 0

        def start(self):
            self.started += 1

        async def read(self):
            return self.latest

        async def aclose(self):
            self.closed += 1

    st = Stream()

    class Reader:
        lowstate = st.read

        async def hands(self):
            return {"angles": {"right": [0.5] * 5 + [1.0]}}

    r = Reader()
    w = MeasuredStateWriter(tmp_path, lambda: None, hz=50.0)
    assert attach_reader(w, r) == "lowstate stream shared; hand angles teed"

    async def go():
        w.start()
        await asyncio.sleep(0.05)                               # no sample yet: nothing written
        n0 = w.n_rows
        st.latest = {"q": [0.0] * 29, "imu_quat_wxyz": [1, 0, 0, 0], "tick": 1}
        await r.hands()
        await asyncio.sleep(0.08)
        await w.aclose()
        return n0

    assert asyncio.run(go()) == 0 and w.n_rows == 1 and st.started == 1 and st.closed == 0   # shared: not closed here
    assert w.hand_q["right"][:2] == pytest.approx([0.719, 0.719], abs=1e-3)


def test_a_reader_without_a_stream_is_reported(tmp_path):
    class Reader:
        def lowstate(self):
            return {}

        hands = None

    w = MeasuredStateWriter(tmp_path, lambda: None)
    assert attach_reader(w, Reader()) == "no lowstate stream (nothing measured to draw)" and w.stream is None


def test_ui_run_view_opens_its_own_read_only_stream_and_writes_rows(tmp_path):
    """``scripts/real/ui_run.py start_measured_view`` for a home / stand run: its own lowstate stream over the run's
    link (a fake one here: the robot-side reader's AH_LS lines), rows in state.jsonl, stream closed with the view."""
    import contextlib
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    from agentic_humanoids.ui.config import MeasuredStateConfig

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("ui_run_measured", root / "scripts/real/ui_run.py")
    ui_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui_run)
    line = "AH_LS " + json.dumps({"q": dc_stance_q29().tolist(), "imu_quat_wxyz": [1, 0, 0, 0], "tick": 3})
    sent: list[str] = []

    class Lines:
        def __aiter__(self):
            return self._it()

        async def _it(self):
            yield "AH_LS_READY"
            yield line
            await asyncio.sleep(10)

    class Link:
        @contextlib.asynccontextmanager
        async def stream_lines(self, cmd, step=None, keep_all=True):
            sent.append(cmd)
            yield Lines()

    hosts = {"AH_ROBOT_DIR": "/r", "AH_ROBOT_SIM_PY": "/py", "AH_ROBOT_IFACE": "eth0"}
    c = SimpleNamespace(measured=MeasuredStateConfig(hz=50.0), run_dir=tmp_path, hosts=hosts)

    async def go():
        v = await ui_run.start_measured_view(c, link=Link())
        await asyncio.sleep(0.1)
        await v.aclose()
        none = await ui_run.start_measured_view(SimpleNamespace(measured=MeasuredStateConfig(), run_dir=tmp_path, hosts={}), link=Link())
        off = await ui_run.start_measured_view(SimpleNamespace(measured=MeasuredStateConfig(enabled=False), run_dir=tmp_path, hosts=hosts),
                                               link=Link())  # fmt: skip
        return v, none, off

    v, none, off = asyncio.run(go())
    assert none is None and off is None and len(sent) == 1 and "lowstate_stream.py eth0" in sent[0]
    rows = [json.loads(x) for x in (tmp_path / "state.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["tick"] == 3 and v.stream.ended == "closed"
