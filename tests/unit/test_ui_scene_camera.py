"""Scene camera (sim third-person view) and the one-screen layout of the real page. CPU only, no sim, no robot.

* ``scripts/real/sim/scene_camera.py``: the tracking camera's framing (follows the robot towards the box, smooth, snaps
  on a reset, keeps its azimuth while the robot turns in place) and its config loader;
* ``ui.scene_camera``: the panel exists only with the sim hosts profile;
* the server's ``/real/scene.*`` routes over a fake rs_stream server (JPEG + empty depth, as ``sim_robot.py`` sends);
* the page helpers (node): layout choice, detection line, the Plan panel's now line / counters / gate text.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.ui.scene_camera import SceneCamera, scene_camera_address, scene_camera_from_hosts

ROOT = repo_root()
STATIC = ROOT / "src" / "agentic_humanoids" / "ui" / "static"


def _scene_camera_module():
    spec = importlib.util.spec_from_file_location("scene_camera", ROOT / "scripts/real/sim/scene_camera.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scene_camera"] = mod  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


# --- the tracking camera (scripts/real/sim/scene_camera.py) ---------------------------------------------------------
def test_config_file_loads_and_matches_the_defaults():
    sc = _scene_camera_module()
    c = sc.load_scene_cam_config(ROOT / "configs/real/sim_robot.yaml")
    assert c == sc.SceneCamConfig()  # the dataclass defaults are the shipped config
    assert c.focus_bodies == ["box"] and 0 < c.hz <= 15


def test_tracking_camera_frames_robot_and_box_and_is_smooth():
    sc = _scene_camera_module()
    cfg = sc.SceneCamConfig()
    cam = sc.TrackingCamera(cfg)
    box = [(2.0, 0.0, 0.1)]
    v0 = cam.update(0.0, (0.0, 0.0), 0.0, box)
    # the focus lies between the robot and the box; the camera on the robot's right (side_deg < 0), at its fixed height
    assert 0.0 < v0.lookat[0] < 2.0 and v0.position[1] < 0.0 and v0.position[2] == pytest.approx(cfg.height_m)
    # the robot walks 1 m towards the box in one 0.1 s step: the view moves only part of the way (smoothing)
    v1 = cam.update(0.1, (1.0, 0.0), 0.0, box)
    target_x = 1.0 + cfg.box_weight * 1.0
    assert v0.lookat[0] < v1.lookat[0] < target_x
    for k in range(2, 200):  # ... and settles there
        v = cam.update(0.1 * k, (1.0, 0.0), 0.0, box)
    assert v.lookat[0] == pytest.approx(target_x, abs=1e-3)
    # the robot turns in place (search): the robot-to-box line is unchanged, so the camera does not swing
    az = v.azimuth
    for k in range(200, 230):
        v = cam.update(0.1 * k, (1.0, 0.0), math.radians(3 * (k - 199)), box)
    assert v.azimuth == pytest.approx(az, abs=1e-6)


def test_tracking_camera_snaps_on_a_reset_and_wraps_angles():
    sc = _scene_camera_module()
    cam = sc.TrackingCamera(sc.SceneCamConfig(smooth_s=5.0))
    cam.update(0.0, (0.0, 0.0), 0.0, [])
    v = cam.update(0.1, (5.0, 5.0), 0.0, [])  # a jump beyond snap_m: re-framed at once
    assert v.lookat[:2] == pytest.approx([5.0, 5.0])
    # no focus body: the camera stands side_deg off the heading; headings across +-180 deg do not spin it the long way
    cam = sc.TrackingCamera(sc.SceneCamConfig(smooth_s=1.0))
    a = cam.update(0.0, (0.0, 0.0), math.radians(179.0), []).azimuth
    b = cam.update(0.2, (0.0, 0.0), math.radians(-179.0), []).azimuth
    assert abs(((b - a) + 180) % 360 - 180) < 2.0


def test_far_or_missing_box_frames_the_robot_alone():
    sc = _scene_camera_module()
    cfg = sc.SceneCamConfig(smooth_s=0.0)
    v = sc.TrackingCamera(cfg).update(0.0, (1.0, 2.0), 0.0, [(1.0 + cfg.max_sep_m + 1, 2.0, 0.1)])
    assert v.lookat[:2] == pytest.approx([1.0, 2.0])
    assert math.hypot(v.position[0] - 1.0, v.position[1] - 2.0) == pytest.approx(cfg.distance_base_m)


# --- ui.scene_camera: only the sim profile ---------------------------------------------------------------------------
def test_scene_camera_only_with_the_sim_profile():
    assert scene_camera_address({"AH_ROBOT_KIND": "sim", "AH_ROBOT_SCENE_CAM": "127.0.0.1:45106"}) == ("127.0.0.1", 45106)
    for hosts in ({}, {"AH_ROBOT_SCENE_CAM": "127.0.0.1:45106"}, {"AH_ROBOT_KIND": "real", "AH_ROBOT_SCENE_CAM": "127.0.0.1:45106"},
                  {"AH_ROBOT_KIND": "sim"}, {"AH_ROBOT_KIND": "sim", "AH_ROBOT_SCENE_CAM": "127.0.0.1:x"}):  # fmt: skip
        assert scene_camera_from_hosts(hosts) is None


def _scene_server(n_frames: int = 50) -> socket.socket:
    """A fake ``sim_robot.py`` scene camera: header, then JPEG + EMPTY depth frames."""
    import cv2

    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    jpg = cv2.imencode(".jpg", np.full((54, 96, 3), 120, np.uint8))[1].tobytes()
    hdr = json.dumps({"width": 96, "height": 54, "fx": 60.0, "fy": 60.0, "cx": 48, "cy": 27, "depth_scale": 0.001}).encode()

    def serve():
        try:
            conn, _ = srv.accept()
            with conn:
                conn.sendall(struct.pack(">I", len(hdr)) + hdr)
                for _ in range(n_frames):
                    conn.sendall(struct.pack(">II", len(jpg), 0) + jpg)
                    time.sleep(0.02)
        except OSError:
            return

    threading.Thread(target=serve, daemon=True).start()
    return srv


def test_scene_camera_reads_jpeg_frames_with_empty_depth():
    srv = _scene_server()
    cam = SceneCamera("127.0.0.1", srv.getsockname()[1])
    t_end = time.monotonic() + 5
    while cam.latest_jpeg() is None and time.monotonic() < t_end:
        time.sleep(0.02)
    assert cam.latest_jpeg()[:2] == b"\xff\xd8"
    d = cam.describe()
    assert d["source"].startswith("sim scene camera (127.0.0.1:") and d["kind"] == "sim"
    cam.close()
    srv.close()


def test_server_scene_routes_and_layout_key(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from agentic_humanoids.real.head_camera import ReplayHeadCamera
    from agentic_humanoids.ui.config import load_ui_config
    from agentic_humanoids.ui.harness import Harness
    from agentic_humanoids.ui.real_launcher import RealLauncher
    from agentic_humanoids.ui.server import create_app

    class Fake:
        def __init__(self, jpg):
            self.jpg = jpg

        def latest_jpeg(self):
            return self.jpg

        def describe(self):
            return {"source": "sim scene camera (127.0.0.1:1)", "measured_fps": 12.0, "stale": self.jpg is None, "age_s": None}

    cfg = load_ui_config()
    L = RealLauncher(cfg.real, root=tmp_path, dry_run=True)
    cam = Fake(b"\xff\xd8scene")
    c = TestClient(create_app(cfg=cfg, harness=Harness(cfg, L), head_camera=ReplayHeadCamera([], fps=5.0), scene_camera=cam,
                                robot_kind="sim"))
    r = c.get("/api/run").json()
    assert r["scene_camera"]["source"].startswith("sim scene camera") and r["dashboard"] == "auto" and r["robot_kind"] == "sim"
    assert c.get("/real/scene.jpg").content == b"\xff\xd8scene"
    assert c.get("/real/camera.jpg").content[:2] == b"\xff\xd8"  # the head camera route is unchanged
    cam.jpg = None
    assert c.get("/real/scene.jpg").status_code == 204
    # no scene camera (a real robot profile): no routes, no key
    c2 = TestClient(create_app(cfg=cfg, harness=Harness(cfg, L), head_camera=ReplayHeadCamera([], fps=5.0)))
    assert "scene_camera" not in c2.get("/api/run").json() and "robot_kind" not in c2.get("/api/run").json() and c2.get("/real/scene.jpg").status_code == 404


def test_page_has_the_scene_panel_and_keeps_every_panel():
    html = (STATIC / "index.html").read_text()
    for pid in ("scenecam-panel", "headcam-panel", "headcam-overlay", "sim3d-panel", "video-panel", "eval-panel", "scene-panel",
                "plan-panel", "chat", "composer", "btn-layout"):  # fmt: skip
        assert f'id="{pid}"' in html, pid


# --- page helpers (node) -----------------------------------------------------------------------------------------------
@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_layout_and_detection_helpers_in_node():
    ev_ok = {"status": "ok", "request": {"phrase": "box"}, "values": {"point_rb": [0.6441, 0.012, 0.117], "confidence": 0.583},
             "backend": "owlv2", "sensor": "head_rgbd"}  # fmt: skip
    ev_bad = {"status": "failed", "summary": "box: not found: best candidate score 0.20 < 0.35", "request": {"phrase": "box"}}
    code = (f"const H = require({json.dumps(str(STATIC / 'app.js'))});"
            "console.log(JSON.stringify([H.dashboardOn(null, 'auto', true, true), H.dashboardOn(null, 'auto', false, true),"
            " H.dashboardOn('page', 'on', true, true), H.dashboardOn('dash', 'off', false, true), H.dashboardOn('dash', 'on', true, false),"
            f" H.detectionLine({json.dumps(ev_ok)}), H.detectionLine({json.dumps(ev_bad)}),"
            " H.robotWord('sim'), H.robotWord('sim', true), H.robotWord(undefined), H.robotWord('real', true)]));")  # fmt: skip
    out = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert out[:5] == [True, False, False, True, False]
    assert out[5] == "perception: box at (0.64, 0.01, 0.12) m robot_base · conf 0.58 · owlv2"
    assert out[6] == "perception: box: not found: best candidate score 0.20 < 0.35"
    assert out[7:] == ["sim robot", "sim G1", "real robot", "real G1"]  # the header / notes name the sim robot


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_plan_panel_now_line_counts_and_gate_text_in_node():
    now = {"step": "reach1", "tool": "dc_motion", "attempt": 2, "n_attempts": 2, "stage": "SONIC stream", "sub": "3.2 s"}
    counts = {"explore": 2, "retries": 1, "replans": 1, "refused": 0, "gates_pass": 5, "gates_fail": 1}
    gate = {"gate_id": "C2_pregrasp", "passed": False, "brief": "error_m 0.061 vs pass_m 0.02"}
    code = (f"const H = require({json.dumps(str(STATIC / 'plan.js'))});"
            f"console.log(JSON.stringify([H.planNowLine({json.dumps(now)}), H.planCounts({json.dumps(counts)}), H.planGateText({json.dumps(gate)}),"
            " H.planSince(100, 112.4), H.planSince(0, 125)]));")  # fmt: skip
    line, cs, gt, s1, s2 = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert line == "reach1 (dc_motion) · attempt 2 of 2 · SONIC stream · 3.2 s"
    assert [t for t, _ in cs] == ["explore moves 2", "retries 1", "replans 1", "gates 5 pass", "1 fail"] and cs[-1][1] is True
    assert gt == "C2_pregrasp FAIL · error_m 0.061 vs pass_m 0.02" and (s1, s2) == ("12 s", "2 min 5 s")
