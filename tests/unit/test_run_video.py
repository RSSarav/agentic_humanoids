"""Run videos (sim.cameras.run_video / session / overlay / settings, orchestrator.video) with fake cameras (CPU)."""

from __future__ import annotations

import importlib.util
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
from agentic_humanoids.sim.cameras.overlay import BannerLine, base_lines, burn_banner
from agentic_humanoids.sim.cameras.recorder import RenderGate

# the encode / replica path imports mujoco (sonic env); the trajgen env has none
needs_mujoco = pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="needs mujoco (sonic env)")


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


def _sort_scene_points():
    """Test points of the M0b sort scene, built from configs/orchestrator_pick.yaml (moves with the scene)."""
    from agentic_humanoids.orchestrator.pick.config import load_pick_config

    sc = load_pick_config().scenes
    t, b = sc.table, sc.basket
    (tx, ty), (sx, sy), th = t["center_xy"], t["top_size"], t["height_m"]
    table = [(x, y, z) for x in (tx - sx / 2, tx + sx / 2) for y in (ty - sy / 2, ty + sy / 2) for z in (0.0, th)]
    (bx, by), (ix, iy, iz) = b["center_xy"], b["inner_size"]
    hx, hy = ix / 2 + b["wall_thickness_m"], iy / 2 + b["wall_thickness_m"]
    rim = iz + b["floor_thickness_m"]
    basket = [(x, y, z) for x in (bx - hx, bx + hx) for y in (by - hy, by + hy) for z in (0.0, rim)]  # whole basket
    edge = tx - sx / 2
    cube = max(o["size"][2] for o in sc.objects.values() if o.get("class_name") == "cube")
    cubes = [(edge + x, y, th + cube / 2) for x in sc.strip_x for y in (ty - sy / 2 + 0.1, ty + sy / 2 - 0.1)]
    return table, basket, cubes


def test_tabletop_preset_frames_the_sort_scene():
    """Table, cubes, the whole basket and the robot (start and pick stance) project inside the 1280x720 world image;
    the close-up sees the cubes on the table edge, the whole basket (floor to rim) and the held cube at lift height
    below the banner.
    Scene points come from configs/orchestrator_pick.yaml, so moving the scene there re-checks the framing."""
    cams = camera_set(load_video_config(), "tabletop")
    assert sorted(cams) == ["closeup", "hand", "world"]
    table, basket, cubes = _sort_scene_points()
    robot = [(x, y, z) for x in (-0.5, 0.27) for y in (-0.25, 0.25) for z in (0.0, 1.35)]

    def inside(c, pts, margin=0):
        uv = project(c, pts)
        return bool(np.all((uv[:, 0] >= margin) & (uv[:, 0] <= c.width - margin) & (uv[:, 1] >= margin)
                           & (uv[:, 1] <= c.height - margin)))

    w, cl = cams["world"], cams["closeup"]
    assert inside(w, table + basket + cubes + robot, margin=10)
    assert inside(cl, basket + cubes, margin=20)
    # the held cube: its path measured in Isaac (a1_closeup_B2 telemetry, scripts/ui/measure_closeup.py ->
    # logs/afx_closeup_measure_B2.log "held": x 0.631-0.698, y -0.277..-0.150, z 0.942-1.147 m while lifted), mirrored in y
    # for left-hand picks, as the box x 0.62-0.71, |y| 0.14-0.29, z 0.94-1.16 m (contains the measured range) plus the
    # 3 cm half cube, stays in frame and below a 3-line banner. Both mirror images are in the list, so their convex hull
    # spans y -0.32..0.32 and covers lifts near the centre line too (target_y_abs 0.06-0.20): a perspective projection
    # maps the hull into the hull of the projected corners, and the frame and the below-banner half-plane are convex.
    held = [(x + dx, sy * y + dy, z + dz) for x in (0.62, 0.71) for y in (0.14, 0.29) for sy in (-1, 1) for z in (0.94, 1.16)
            for dx in (-0.03, 0.03) for dy in (-0.03, 0.03) for dz in (-0.03, 0.03)]  # fmt: skip
    assert inside(cl, held, margin=8)
    labels = {"skill": "place(basket)", "phase": "place", "run": "t_sort_probe_L0_s0",
              "last": "pick_side_table(cube_red) SUCCEEDED (pick_success)"}
    banner = burn_banner(np.full((cl.height, cl.width, 3), 120, np.uint8), base_lines(31.48, labels, attached="cube_red"))
    rows = np.nonzero((banner[: cl.height // 2] != 120).any(axis=(1, 2)))[0]
    assert len(base_lines(31.48, labels, attached="cube_red")) == 2 and rows.max() > 80      # wrapped to 3 rows
    assert project(cl, held)[:, 1].min() >= rows.max() + 4                                   # held cube below the banner
    # a true close-up: every 6 cm cube on the strip spans >= 80 px (smaller side of its projected bounding box)
    for c in cubes:
        corners = [(c[0] + dx, c[1] + dy, c[2] + dz) for dx in (-0.03, 0.03) for dy in (-0.03, 0.03) for dz in (-0.03, 0.03)]
        uv = project(cl, corners)
        assert min(np.ptp(uv[:, 0]), np.ptp(uv[:, 1])) >= 80
    # the basket floor is not hidden under the table top (segment eye -> floor centre misses the top slab)
    (bx, by, _), top_z = np.mean(basket, axis=0), table[1][2]
    eye, floor = np.asarray(cl.eye_m), np.array([bx, by, 0.02])
    s = (top_z - floor[2]) / (eye[2] - floor[2])
    x_at_top = floor[0] + s * (eye[0] - floor[0])
    y_at_top = floor[1] + s * (eye[1] - floor[1])
    xs, ys = sorted({p[0] for p in table}), sorted({p[1] for p in table})
    assert not (xs[0] <= x_at_top <= xs[1] and ys[0] <= y_at_top <= ys[1])
    assert camera_set(load_video_config(), None).keys() == {"world"}   # no preset: world camera only


def test_hand_camera_follows_the_palm_and_frames_the_held_cube():
    """The hand camera is placed relative to the palm point (follow_pose): the palm and a 6 x 6 x 10 cm cube beside it
    (palm side, either hand) project well inside the image wherever the hand is (grasp at the table edge, carry over
    the basket); the replica fallback records only the fixed cameras."""
    from agentic_humanoids.sim.cameras.world_camera import follow_pose

    vc = load_video_config()
    hc = camera_set(vc, "tabletop")["hand"]
    assert hc.follow == "palm" and camera_set(vc, "tabletop", closeup=False).keys() == {"world", "hand"}
    for palm in ([0.55, -0.2, 0.95], [0.36, -0.42, 1.3], [0.55, 0.2, 0.95]):
        eye, tgt = follow_pose(hc, palm)
        placed = hc.model_copy(update={"eye_m": tuple(eye), "target_m": tuple(tgt), "follow": "none"})
        cube = [np.add(palm, (dx, dy, dz)) for dx in (0.055, 0.115) for dy in (-0.085, 0.085) for dz in (-0.05, 0.05)]
        uv = project(placed, [palm] + cube)
        assert np.allclose(uv[0], [hc.width / 2, hc.height / 2], atol=1.0)     # the palm is at the image centre
        assert np.all((uv[:, 0] > 80) & (uv[:, 0] < hc.width - 80) & (uv[:, 1] > 80) & (uv[:, 1] < hc.height - 80))
    off = load_video_config(overrides=["video.record.hand=false"])
    assert "hand" not in camera_set(off, "tabletop")


@needs_mujoco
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
    assert prov["frames_deleted"] and not (tmp_path / "frames").exists()   # keep_frames: false (default)
    assert prov["encoder"]["codec"] == "libx264" and prov["encoder"]["pix_fmt"] == "yuv420p" and prov["encoder"]["crf"] == 16


def test_banner_styles_are_visible():
    img = np.full((720, 1280, 3), 120, np.uint8)
    out = burn_banner(img, ["t = 1.00 s", BannerLine("ATTACHED: cube_red (sim weld, not a physical grasp)", "attached"),
                            BannerLine(REPLAY_LABEL, "alert")], source="Isaac Sim RTX camera")
    top = out[:120, :900].reshape(-1, 3).astype(int)
    assert ((top[:, 0] > 180) & (top[:, 1] < 60)).any()            # red alert background
    assert ((top[:, 0] > 200) & (top[:, 1] > 180) & (top[:, 2] < 100)).any()   # yellow attachment text
    assert (out[-10:, -10:] != 120).any() and (out[-10:, :10] == 120).all()     # source tag bottom-right only


def test_banner_fits_each_composite_panel():
    """A real-run banner line (wider than a 1280 px panel at 24 px) wraps inside the panel: the right-most columns stay
    untouched, and every field of the line is still drawn (more rows, not cut text)."""
    from agentic_humanoids.sim.cameras.overlay import _font, base_lines, wrap_lines

    labels = {"skill": "place(basket)", "phase": "place", "run": "t_sort_probe_L0_s0",
              "last": "pick_side_table(cube_red) SUCCEEDED (pick_success)"}
    lines = base_lines(31.48, labels, attached="cube_red")
    img = np.full((720, 1280, 3), 120, np.uint8)
    out = burn_banner(img, lines, source="Isaac Sim RTX camera - physics simulation")
    assert (out[:150, -2:] == 120).all()                         # banner strip ends inside the panel
    from PIL import Image, ImageDraw

    d, f = ImageDraw.Draw(Image.new("RGB", (8, 8))), _font(24)
    assert d.textlength(lines[0].text, font=f) > 1280 - 20       # the case that clipped before
    wrapped = wrap_lines(lines, 1280 - 14, lambda s: d.textlength(s, font=f))
    assert len(wrapped) == 3 and "   ".join(ln.text for ln in wrapped[:2]) == lines[0].text
    assert all(d.textlength(ln.text, font=f) <= 1280 - 14 for ln in wrapped)
    narrow = burn_banner(np.full((90, 160, 3), 120, np.uint8), lines)   # tiny panel: wraps at spaces, never raises
    assert (narrow[:, -1] == 120).all()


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


@needs_mujoco
def test_session_fallback_replica_is_labelled(tmp_path, monkeypatch):
    import agentic_humanoids.render.scene as scene_mod

    monkeypatch.setattr(scene_mod, "Scene", _FakeScene)
    vc = load_video_config(overrides=["video.record.keep_frames=true",
                                      "video.presets.tabletop.world_camera.width=160",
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
            self.video.sensors = {"world": FakeCam(sim), "closeup": FakeCam(sim), "hand": FakeCam(sim)}   # what attach() finds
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


@needs_mujoco
def test_keep_frames_and_failed_encode_keep_the_frames(tmp_path, monkeypatch):
    import agentic_humanoids.sim.cameras.run_video as rv

    real_encode = rv.encode_frames
    sim = FakeSim()
    for keep, sub in ((True, "keep"), (False, "fail")):
        out = tmp_path / sub
        rec = RunVideoRecorder({"world": FakeCam(sim)}, out, every_n=1, record=RecordConfig(writer_threads=1, keep_frames=keep))
        for i in range(3):
            rec(None, {"time_s": 0.02 * (i + 1)})
        rec.close()
        if sub == "fail":   # the encode fails, so the frames stay for a re-encode
            monkeypatch.setattr(rv, "encode_frames", lambda *a, **k: 1 / 0)
        else:
            monkeypatch.setattr(rv, "encode_frames", real_encode)
        v = finalize_run_video(out, rec, source="isaac_rtx", reason="ok")
        assert (out / "frames" / "world").is_dir()
        assert json.loads((out / "provenance.json").read_text())["frames_deleted"] is False
        assert bool(v["errors"]) == (sub == "fail")


def test_runtime_video_is_opt_in_and_perception_safe():
    from agentic_humanoids.orchestrator.video import make_video_session, runtime_video

    assert runtime_video(None, "ball_basket", False) is None                       # the runtimes' default
    s = runtime_video("auto", "ball_basket", False)
    assert s.preset == "tabletop" and s.gate_ok and s.apply_rtx
    assert runtime_video("auto", "button", True) is None                           # perception camera: no video
    assert runtime_video(make_video_session("ball_basket"), "ball_basket", True) is None
    on = ["video.record.with_perception=true"]
    s = runtime_video(make_video_session("ball_basket", overrides=on), "ball_basket", True)
    assert not s.gate_ok and not s.apply_rtx                                       # ungated, Kit defaults kept
    with pytest.raises(ValueError):
        runtime_video("yes", "button", False)


def test_session_skips_rtx_settings_when_told(monkeypatch):
    import agentic_humanoids.sim.cameras.settings as st

    calls = []
    monkeypatch.setattr(st, "apply_rtx_settings", lambda rtx: calls.append(rtx) or {"applied": True})
    tracker = types.SimpleNamespace(isaac_scene={"ui_world_camera": object(), "ui_closeup_camera": object()},
                                    mc=types.SimpleNamespace(_env=types.SimpleNamespace(sim=FakeSim())))
    for apply_rtx in (True, False):
        s = VideoSession(load_video_config(overrides=["video.world_camera.hide_debug_markers=false"]), env={"AH_ISOLATE": "bwrap"},
                         driver="570.1", gate_ok=apply_rtx, apply_rtx=apply_rtx)
        s.attach(tracker)
        assert (s.gate is not None) == apply_rtx
    assert len(calls) == 1


def test_video_fps_is_derived():
    from agentic_humanoids.sim.cameras import VideoConfig

    assert load_video_config().fps == 25.0
    assert load_video_config(overrides=["video.world_camera.every_n_steps=4"]).fps == 12.5
    with pytest.raises(ValueError):
        VideoConfig(fps=30.0)


def test_execute_pick_skill_never_raises_around_video_labels(monkeypatch):
    import agentic_humanoids.orchestrator.pick.execute as ex
    from agentic_humanoids.schemas import SkillRequest

    req = SkillRequest(skill_id="pick_side_table", target={"position": [1, 0, 1]})
    monkeypatch.setattr(ex, "pick_runtime_of", lambda rt: 1 / 0)          # raises before the runtime is bound
    assert ex.execute_pick_skill(req, object()).status.value == "ERROR"

    def bad_label(*a):
        raise RuntimeError("banner broke")

    rt = types.SimpleNamespace(sim=types.SimpleNamespace(set_video_label=bad_label), pcfg=types.SimpleNamespace(skills={}))
    monkeypatch.setattr(ex, "pick_runtime_of", lambda r: rt)
    assert ex.execute_pick_skill(req, object()).status.value == "ERROR"   # unknown profile; the label error stays inside


def test_sort_preset_frames_every_sort_layout():
    """The ``sort`` preset (M5): for all 6 layouts the three buckets (outer walls, floor to rim) and the three cubes
    project inside the world and the overhead close-up images; the robot at the sort spawn (``sort_spawn_xy_yaw``: stance
    moved back by ``sort.standoff_back_m``; +- the seed perturbation, feet to head) is inside the world image."""
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.scenes import sort_scene, sort_spawn_xy_yaw

    vc = load_video_config()
    assert vc.scene_presets["sort"] == "sort"
    cams = camera_set(vc, "sort")
    pc = load_pick_config()

    def inside(c, pts, margin):
        uv = project(c, pts)
        return bool(np.all((uv[:, 0] >= margin) & (uv[:, 0] <= c.width - margin) & (uv[:, 1] >= margin) & (uv[:, 1] <= c.height - margin)))

    for layout in range(6):
        s = sort_scene(pc, layout)
        pts = []
        for c in s.extras["containers"].values():
            lo, hi = c["inner_aabb"]
            pts += [(x, y, z) for x in (lo[0] - 0.012, hi[0] + 0.012) for y in (lo[1] - 0.012, hi[1] + 0.012) for z in (lo[2], hi[2])]
        for o in s.objects:
            if o.object_id.startswith("cube_"):
                pts += [(o.pos[0] + dx, o.pos[1] + dy, o.pos[2] + dz) for dx in (-0.05, 0.05) for dy in (-0.05, 0.05) for dz in (-0.05, 0.05)]
        assert inside(cams["world"], pts, margin=20), layout
        assert inside(cams["closeup"], pts, margin=10), layout
    sx, sy, _ = sort_spawn_xy_yaw(pc)
    robot = [(sx + dx, sy + dy, z) for dx in (-0.1, 0.1) for dy in (-0.3, 0.3) for z in (0.0, 1.35)]
    assert inside(cams["world"], robot, margin=20)
