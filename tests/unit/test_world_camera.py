"""Pure parts of sim.cameras (ticket M0c): look-at pose math, intrinsics, MuJoCo orbit, config, capture schedule."""

from __future__ import annotations

import types

import numpy as np
import pytest

from agentic_humanoids.frames import quat_to_mat
from agentic_humanoids.sim.cameras import (
    VideoConfig,
    WorldCameraConfig,
    capture_due,
    intrinsics,
    load_video_config,
    look_at_quat,
    look_at_rotation,
    mujoco_orbit,
    project,
    table_prop,
)
from agentic_humanoids.sim.cameras.recorder import RenderGate, WorldCameraRecorder, summarize_index
from agentic_humanoids.sim.cameras.replica import replica_objects, replica_render_config

EYES = [([2.6, -1.9, 1.7], [0.45, 0.0, 0.75]), ([-3.0, 0.5, 2.0], [0.0, 0.0, 0.8]), ([0.1, 4.0, 0.3], [0.0, 0.0, 1.2])]


@pytest.mark.parametrize(("eye", "target"), EYES)
def test_look_at_is_rotation_with_optical_axis_on_target(eye, target):
    R = look_at_rotation(eye, target)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)
    d = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    assert np.allclose(R[:, 2], d)          # optical axis points at the target
    assert abs(R[2, 0]) < 1e-12             # image x is horizontal (no roll)
    assert R[2, 1] < 0                      # image y (down) has a downward world component


@pytest.mark.parametrize(("eye", "target"), EYES)
def test_look_at_quat_matches_matrix(eye, target):
    q = look_at_quat(eye, target)
    assert np.isclose(np.linalg.norm(q), 1.0) and q[0] >= 0
    assert np.allclose(quat_to_mat(q), look_at_rotation(eye, target), atol=1e-9)


def test_look_at_rejects_degenerate():
    with pytest.raises(ValueError):
        look_at_rotation([0, 0, 1], [0, 0, 1])
    with pytest.raises(ValueError):
        look_at_rotation([0, 0, 3], [0, 0, 1])     # straight down, parallel to up


def test_intrinsics_and_projection():
    K = intrinsics(640, 480, 60.0)
    assert np.isclose(K[0, 0], 320 / np.tan(np.radians(30)))
    c = load_video_config().world_camera            # the configured (720p) camera
    uv = project(c, [c.target_m, c.eye_m])
    assert np.allclose(uv[0], [c.width / 2, c.height / 2])
    assert np.isnan(uv[1]).all()                   # the eye itself is not in front of the camera
    # a point 0.5 m above the target projects above the centre (smaller v); robot + table corners are in view
    assert project(c, [np.add(c.target_m, [0, 0, 0.5])])[0, 1] < c.height / 2
    pts = [[0, 0, 0], [0, 0, 1.35], [1.35, 0.5, 0.75], [1.35, -0.5, 0.75], [0.75, 0.5, 0.75], [0.75, -0.5, 0.75]]
    uv = project(c, pts)
    assert np.all((uv[:, 0] > 0) & (uv[:, 0] < c.width) & (uv[:, 1] > 0) & (uv[:, 1] < c.height)), uv


def test_mujoco_orbit_reproduces_eye():
    for eye, target in EYES:
        o = mujoco_orbit(eye, target)
        az, el = np.radians(o["azimuth"]), np.radians(o["elevation"])
        fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        assert np.allclose(np.asarray(o["lookat"]) - o["distance"] * fwd, eye)


def test_capture_schedule():
    assert [s for s in range(1, 31) if capture_due(s, 10)] == [10, 20, 30]
    assert sum(capture_due(s, 5) for s in range(1, 1476)) == 295
    assert not any(capture_due(s, 0) for s in range(1, 20))


def test_config_file_and_overrides():
    vc = load_video_config()
    assert vc.source in ("mujoco_egl", "isaac_rtx", "replay_mp4")
    assert (vc.world_camera.width, vc.world_camera.height) == (1280, 720)
    assert load_video_config(overrides=["video.source=isaac_rtx"]).source == "isaac_rtx"
    with pytest.raises(Exception):
        VideoConfig(source="webcam")
    with pytest.raises(Exception):
        WorldCameraConfig(bogus=1)
    p = table_prop(vc.probe.table)
    assert p["static"] and not p["collision"]
    assert replica_objects(vc.probe.table)[0]["size"] == [s / 2 for s in vc.probe.table.size_m]
    rc = replica_render_config(vc)
    assert rc["size"] == [1280, 720] and rc["camera"]["track"] is False


def test_recorder_and_gate(tmp_path):
    calls = []
    sim = types.SimpleNamespace(render=lambda *a, **k: calls.append(1))
    gate = RenderGate(sim)
    gate.enable()
    cam = types.SimpleNamespace(data=types.SimpleNamespace(output={"rgb": np.full((1, 8, 10, 4), 7, np.uint8)}))
    rec = WorldCameraRecorder(cam, tmp_path, every_n=3, gate=gate, renders_per_capture=2)
    for i in range(7):
        sim.render()                                # the env's per-step render: skipped while gated
        rec(None, {"time_s": 0.02 * (i + 1)})
    rec.close()
    rec(None, {})                                   # closed: ignored
    assert len(calls) == 4                          # 2 captures x 2 real renders
    gate.disable()
    sim.render()
    assert len(calls) == 5
    s = rec.summary()
    assert s["frames"] == 2 and s["rgb_mean"] == 7.0
    assert (tmp_path / "index.jsonl").read_text().count("\n") == 2
    assert summarize_index([])["read_ms_mean"] is None


def test_place_world_camera_adds_env_origin_and_hides_markers():
    torch = pytest.importorskip("torch")
    from agentic_humanoids.sim.cameras import hide_debug_markers, place_world_camera

    got = {}

    class Cam:
        data = types.SimpleNamespace(pos_w=torch.zeros(1, 3), quat_w_ros=torch.tensor([[1.0, 0, 0, 0]]))

        def set_world_poses(self, positions, orientations, convention):
            got.update(pos=positions[0].tolist(), quat=orientations[0].tolist(), convention=convention)

    wc = WorldCameraConfig()
    out = place_world_camera(Cam(), wc, [-20.0, -76.0, 0.004])
    assert np.allclose(got["pos"], np.add(wc.eye_m, [-20.0, -76.0, 0.004]), atol=1e-5)
    assert np.allclose(got["quat"], look_at_quat(wc.eye_m, wc.target_m), atol=1e-6)
    assert got["convention"] == "ros" and out["spawned"]["pos_w"] == [0.0, 0.0, 0.0]
    calls = []
    tr = types.SimpleNamespace(mc=types.SimpleNamespace(set_debug_vis=lambda v: calls.append(v) or True))
    assert hide_debug_markers(tr) is True and calls == [False]


def test_condition_schedule_rounds_contain_every_condition_once():
    from agentic_humanoids.sim.cameras.timing import condition_schedule

    names = ["ref", "n5g", "n10g", "n5"]
    sched = condition_schedule(names, repeats=3, seed=0)
    assert len(sched) == 12
    for r in range(3):
        assert sorted(n for k, n in sched if k == r) == sorted(names)
    assert condition_schedule(names, 3, seed=0) == sched                      # seeded, reproducible
    lasts = [[n for k, n in sched if k == r][-1] for r in range(3)]
    assert len(set(lasts)) > 1                                                 # no condition always runs last
    assert [n for _, n in condition_schedule(names, 2, order="given")] == names * 2
    with pytest.raises(ValueError):
        condition_schedule(names, 1, order="random")


def test_paired_costs_uses_same_round_baseline():
    from agentic_humanoids.sim.cameras.timing import paired_costs

    # the host gets faster between rounds; paired against its own round, "x" costs 10 % in both
    rows = [{"cond": "ref", "round": 0, "steps_per_s": 10.0}, {"cond": "x", "round": 0, "steps_per_s": 9.0},
            {"cond": "ref", "round": 1, "steps_per_s": 12.0}, {"cond": "x", "round": 1, "steps_per_s": 10.8},
            {"cond": "y", "round": 2, "steps_per_s": 5.0}]
    s = paired_costs(rows, "ref")
    assert s["x"]["cost_pct"] == [10.0, 10.0] and s["x"]["cost_pct_median"] == 10.0
    assert s["y"]["cost_pct"] == [] and s["y"]["cost_pct_median"] is None   # no baseline in round 2
    assert s["ref"]["steps_per_s_median"] == 11.0


def test_probe_config_timing_defaults():
    pc = load_video_config().probe
    assert pc.repeats >= 2 and pc.order == "shuffled_rounds" and pc.baseline == "ref"
