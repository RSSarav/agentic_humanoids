"""Run videos (sim.cameras.run_video / session / overlay / settings, orchestrator.video) with fake cameras (CPU)."""

from __future__ import annotations

import json
import types

import numpy as np
import pytest

from agentic_humanoids.sim.cameras import (
    REPLAY_LABEL,
    RecordConfig,
    RtxConfig,
    RunVideoRecorder,
    VideoSession,
    camera_set,
    finalize_run_video,
    load_video_config,
    project,
    resolve_source,
    rtx_available,
)
from agentic_humanoids.sim.cameras.overlay import BannerLine, burn_banner
from agentic_humanoids.sim.cameras.recorder import RenderGate


class FakeCam:
    """Camera whose image encodes how many renders happened (pixel value = render count)."""

    def __init__(self, sim, h=72, w=128):
        self.sim, self.h, self.w = sim, h, w

    @property
    def data(self):
        img = np.full((1, self.h, self.w, 4), min(255, 10 * self.sim.n), np.uint8)
        return types.SimpleNamespace(output={"rgb": img})


class FakeSim:
    n = 0

    def render(self, *a, **k):
        self.n += 1


def _mp4_frames(path) -> int:
    import imageio_ffmpeg

    return imageio_ffmpeg.count_frames_and_secs(str(path))[0]


def test_rtx_decision_and_off_switch():
    rc = RtxConfig()
    assert rtx_available(rc, env={"AH_ISOLATE": "bwrap"}, driver="570.133.07") == (True, "ok")
    assert not rtx_available(rc, env={"AH_ISOLATE": "bwrap"}, driver="595.91")[0]
    assert not rtx_available(rc, env={}, driver="570.133.07")[0]
    vc = load_video_config()
    assert vc.source == "isaac_rtx" and vc.fallback_source == "mujoco_egl"
    assert resolve_source(vc, env={"AH_ISOLATE": "bwrap"}, driver="570.133.07") == ("isaac_rtx", "ok")
    assert resolve_source(vc, env={"AH_ISOLATE": "bwrap"}, driver="595.91")[0] == "mujoco_egl"
    assert resolve_source(vc, record=False)[0] == "off"
    assert resolve_source(load_video_config(overrides=["video.record.enabled=false"]))[0] == "off"


def test_quality_defaults():
    vc = load_video_config()
    cams = camera_set(vc, "tabletop")
    for c in cams.values():
        assert c.width >= 1280 and c.height >= 720
        assert 50.0 / c.every_n_steps >= 25.0          # real-time playback at >= 25 fps
    assert vc.record.crf <= 18 and vc.record.enabled and vc.record.closeup and vc.record.composite


def test_tabletop_preset_frames_the_sort_scene():
    """Table, cubes, basket and the robot (start and pick stance) project inside the 1280x720 world image; the
    close-up sees the cubes on the table edge, the basket opening and the held cube at lift height."""
    cams = camera_set(load_video_config(), "tabletop")
    assert sorted(cams) == ["closeup", "world"]
    table = [(x, y, z) for x in (0.55, 1.15) for y in (-0.5, 0.5) for z in (0.0, 0.86)]
    basket_top = [(x, y, 0.17) for x in (0.2, 0.52) for y in (-0.58, -0.26)]
    cubes = [(0.6, y, 0.89) for y in (-0.4, -0.16, 0.08, 0.34)]
    robot = [(x, y, z) for x in (-0.5, 0.27) for y in (-0.25, 0.25) for z in (0.0, 1.35)]

    def inside(c, pts, margin=0):
        uv = project(c, pts)
        return bool(np.all((uv[:, 0] >= margin) & (uv[:, 0] <= c.width - margin) & (uv[:, 1] >= margin)
                           & (uv[:, 1] <= c.height - margin)))

    w, cl = cams["world"], cams["closeup"]
    assert inside(w, table + basket_top + cubes + robot, margin=10)
    assert inside(cl, basket_top + cubes, margin=5)
    # the cube held at lift height (pick then carry, ~1.15-1.45 m) stays below the 2-line banner (~70 px)
    held = [(x, y, z) for x in (0.35, 0.6) for y in (-0.3, 0.1) for z in (1.15, 1.45)]
    uv = project(cl, held)
    assert inside(cl, held, margin=8) and uv[:, 1].min() >= 70
    assert camera_set(load_video_config(), None).keys() == {"world"}   # no preset: world camera only


def test_recorder_gated_multi_camera_with_overlay(tmp_path):
    sim = FakeSim()
    gate = RenderGate(sim)
    gate.enable()
    cams = {"world": FakeCam(sim), "closeup": FakeCam(sim, 36, 64)}
    rec = RunVideoRecorder(cams, tmp_path, every_n=2, record=RecordConfig(writer_threads=2), gate=gate)
    rec.labels.update(skill="pick_side_table(cube_red)", phase="pick")
    attached = {"v": None}
    rec.add_overlay_hook(lambda ctx: [BannerLine(f"ATTACHED: {attached['v']}", "attached")] if attached["v"] else [])
    rec.add_overlay_hook(lambda ctx: 1 / 0)          # a broken hook never stops the run
    for i in range(10):
        if i == 5:
            attached["v"] = "cube_red"
        sim.render()                                  # the env's per-step render: a no-op while gated
        rec(None, {"time_s": 0.02 * (i + 1)})
    s = rec.close()
    assert s["frames"] == 5 and sim.n == 5            # one real render per capture, none per step
    assert sorted(p.name for p in (tmp_path / "frames" / "world").iterdir())[:2] == ["f000002.jpg", "f000004.jpg"]
    assert len(list((tmp_path / "frames" / "closeup").iterdir())) == 5
    assert s["errors"] and "ZeroDivisionError" in s["errors"][0]
    rows = [json.loads(x) for x in (tmp_path / "index.jsonl").read_text().splitlines()]
    assert rows[0]["labels"] == {"skill": "pick_side_table(cube_red)", "phase": "pick"}
    texts = [ln.text for ln in rec.banner(0.2, "world")]
    assert texts[0].startswith("t = 0.20 s") and "phase: pick" in texts[0] and texts[1] == "ATTACHED: cube_red"
    v = finalize_run_video(tmp_path, rec, source="isaac_rtx", reason="ok")
    assert v["fps"] == 25.0 and not v["errors"]
    for name in ("world", "closeup", "composite"):
        assert _mp4_frames(v["mp4"][name]) == 5
    prov = json.loads((tmp_path / "provenance.json").read_text())
    assert prov["source"] == "isaac_rtx" and prov["physics"] and prov["label"] is None
    assert prov["encoder"]["codec"] == "libx264" and prov["encoder"]["pix_fmt"] == "yuv420p" and prov["encoder"]["crf"] == 16


def test_banner_styles_are_visible():
    img = np.full((720, 1280, 3), 120, np.uint8)
    out = burn_banner(img, ["t = 1.00 s", BannerLine("ATTACHED: cube_red (sim weld, not a physical grasp)", "attached"),
                            BannerLine(REPLAY_LABEL, "alert")], source="Isaac Sim RTX camera")
    top = out[:120, :900].reshape(-1, 3).astype(int)
    assert ((top[:, 0] > 180) & (top[:, 1] < 60)).any()            # red alert background
    assert ((top[:, 0] > 200) & (top[:, 1] > 180) & (top[:, 2] < 100)).any()   # yellow attachment text
    assert (out[-10:, -10:] != 120).any() and (out[-10:, :10] == 120).all()     # source tag bottom-right only


class _FakeScene:
    def __init__(self, cfg, objects):
        self.size = cfg["size"]
        self.model = types.SimpleNamespace(vis=types.SimpleNamespace(global_=types.SimpleNamespace(fovy=45.0)))
        self.data = types.SimpleNamespace(mocap_pos=np.zeros((len(objects), 3)), mocap_quat=np.zeros((len(objects), 4)))
        self.mocap_id = {o["name"]: i for i, o in enumerate(objects)}

    def set_robot(self, *a):
        pass

    def render(self, lookat):
        return np.full((self.size[1], self.size[0], 3), 90, np.uint8)

    def close(self):
        pass


def test_session_fallback_replica_is_labelled(tmp_path, monkeypatch):
    import agentic_humanoids.render.scene as scene_mod

    monkeypatch.setattr(scene_mod, "Scene", _FakeScene)
    vc = load_video_config(overrides=["video.presets.tabletop.world_camera.width=160",
                                      "video.presets.tabletop.world_camera.height=90",
                                      "video.presets.tabletop.closeup_camera.width=160",
                                      "video.presets.tabletop.closeup_camera.height=90"])
    s = VideoSession(vc, preset="tabletop", env={}, driver=None)
    assert s.source == "mujoco_egl" and s.tracker_overrides() == {} and s.app_hooks() == []
    st = {"root_pos": np.zeros(3), "root_quat": np.array([1.0, 0, 0, 0]), "q": np.zeros(29),
          "objects": {"cube_red": (np.array([0.6, 0, 0.89]), np.array([1.0, 0, 0, 0]))}}
    rec = s.start(tmp_path / "video", state_fn=lambda: st, replica_objects=[{"name": "cube_red"}], labels={"skill": "place"})
    for i in range(6):
        rec(None, {"time_s": 0.02 * (i + 1)})
    v = s.stop()
    prov = json.loads((tmp_path / "video" / "provenance.json").read_text())
    assert prov["source"] == "mujoco_egl" and prov["label"] == REPLAY_LABEL and not prov["physics"]
    assert prov["replica"]["frames"] == 3 and v["frames"] == {"world": 3, "closeup": 3}
    from PIL import Image

    f = np.asarray(Image.open(sorted((tmp_path / "video" / "frames" / "world").glob("*.jpg"))[0])).astype(int)
    assert ((f[:20, :, 0] > 170) & (f[:20, :, 1] < 80)).any()      # the red KINEMATIC REPLAY line
    assert _mp4_frames(v["mp4"]["composite"]) == 3


def test_session_off_and_rtx_without_launch():
    assert VideoSession(load_video_config(), record=False).start("unused") is None
    s = VideoSession(load_video_config(), preset="tabletop", env={"AH_ISOLATE": "bwrap"}, driver="570.133.07")
    assert s.source == "isaac_rtx" and s.tracker_overrides() == {"enable_cameras": True} and len(s.app_hooks()) == 1
    with pytest.raises(ValueError):
        VideoSession(load_video_config(), env={}, driver=None).start("unused")   # replica needs a state function


def test_runtime_mixin_labels_phase_and_attachment(tmp_path):
    from agentic_humanoids.orchestrator.video import RunVideoMixin

    class Rt(RunVideoMixin):
        def __init__(self):
            sim = FakeSim()
            self.video = VideoSession(load_video_config(), preset="tabletop", env={"AH_ISOLATE": "bwrap"}, driver="570.1")
            self.video.sensors = {"world": FakeCam(sim), "closeup": FakeCam(sim)}   # what attach() finds after launch
            self.video._placed = {}
            self.held = None

        def _video_attached(self):
            return self.held

    rt = Rt()
    rec = rt.start_video(tmp_path / "video", run="cell0")
    rt._video_set_phase("pick")
    rt.set_video_label("skill", "pick_side_table(cube_red)")
    rt.held = "cube_red"
    texts = [ln.text for ln in rec.banner(1.0, "world")]
    assert "skill: pick_side_table(cube_red)" in texts[0] and "phase: pick" in texts[0] and "run: cell0" in texts[0]
    assert texts[1] == "ATTACHED: cube_red (sim weld, not a physical grasp)"
    for i in range(4):
        rt._video_step(0.02 * (i + 1))
    v = rt.stop_video(success=True)
    assert v["source"] == "isaac_rtx" and v["frames"]["world"] == 2
    assert json.loads((tmp_path / "video" / "provenance.json").read_text())["success"] is True
    assert rt.stop_video() is None
