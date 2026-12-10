"""sensor_call events: schema, the camera / scene-graph builders, the perceive emit point (inline in the tool's card),
the backfill script's refusals, the page's overlay helpers (node) and the image route. CPU only."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.orchestrator.sensor_calls import (camera_sensor_call, load_sensor_calls_config, perceiver_sensor_call,
                                                         scene_graph_sensor_call, sensor_call_fields)  # fmt: skip
from agentic_humanoids.perception.types import PerceptionFrame
from agentic_humanoids.schemas.ui_events import SensorCall, parse_event

ROOT = Path(__file__).resolve().parents[2]


def _tabletop():
    from agentic_humanoids.perception.localize_tabletop import load_perception_config, synthetic_tabletop_frame

    c = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
                                "camera.cx=160", "camera.cy=120", "tabletop.reachability=false"])  # fmt: skip
    return synthetic_tabletop_frame(3, c), c


def _event(fields: dict, seq: int = 0, call_id: str | None = "c1_0") -> dict:
    return {"kind": "sensor_call", "run_id": "r", "seq": seq, "t_wall": 1.0, "call_id": call_id, **fields}


def test_schema_accepts_any_sensor_and_checks_overlay_geometry():
    imu = sensor_call_fields("get_state", "pelvis_imu", "imu", values={"roll_deg": 0.4, "gyro_rad_s": [0, 0.01, 0]})
    assert parse_event(_event(imu)).values["roll_deg"] == 0.4
    ok = {"path": "sensors/s000/rgb.jpg", "overlays": [{"type": "box", "box": [1, 2, 3, 4]}, {"type": "mask", "path": "m.png"},
                                                       {"type": "point", "uv": [1, 2]}, {"type": "text", "uv": [1, 2], "text": "x"}]}  # fmt: skip
    ev = parse_event(_event(sensor_call_fields("perceive", "head_rgbd", "camera", media=[ok])))
    assert isinstance(ev, SensorCall) and [o.type for o in ev.media[0].overlays] == ["box", "mask", "point", "text"]
    for bad in ({"type": "box", "uv": [1, 2]}, {"type": "mask"}, {"type": "point", "box": [1, 2, 3, 4]}, {"type": "text", "text": "x"},
                {"type": "circle", "uv": [1, 2]}):  # fmt: skip
        with pytest.raises(ValueError):
            parse_event(_event(sensor_call_fields("perceive", "head_rgbd", "camera", media=[{"path": "a.jpg", "overlays": [bad]}])))


def test_camera_call_writes_the_image_once_and_describes_overlays(tmp_path):
    f, _ = _tabletop()
    mask = f.obs.instance_ids == f.label_index("mug_red")
    objs = [{"object_id": "mug_red", "class_name": "mug", "color_name": "red", "position_w": [0.8, -0.1, 0.92], "xyz": [0.5, -0.1, 0.92]},
            {"object_id": "box_blue", "class_name": "box", "color_name": "blue", "box": [10, 20, 60, 80], "score": 0.9}]  # fmt: skip
    ev = camera_sensor_call(f, "perceive", objs, tmp_path, backend="oracle", masks={"mug_red": mask})
    m = ev["media"][0]
    assert m["path"] == "sensors/s000/rgb.jpg" and (tmp_path / m["path"]).is_file() and (m["width"], m["height"]) == (320, 240)
    by = {(o["type"], o["label"]): o for o in m["overlays"]}
    assert (tmp_path / by[("mask", "mug_red")]["path"]).is_file()
    ys, xs = np.nonzero(mask)
    assert by[("box", "mug_red")]["box"] == [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    assert by[("box", "mug_red")]["source"] == "mask bbox" and by[("box", "mug_red")]["color"] == "#dc2626"
    assert by[("box", "box_blue")]["box"] == [10, 20, 60, 80] and by[("box", "box_blue")]["source"] == "detector box"
    assert "(0.50, -0.10, 0.92)" in by[("text", "mug_red")]["text"]
    assert ev["values"]["objects"]["box_blue"]["score"] == 0.9
    parse_event(_event(ev))
    second = camera_sensor_call(f, "locate", [], tmp_path)                          # a new folder per call
    assert second["media"][0]["path"] == "sensors/s001/rgb.jpg"


def test_a_large_frame_is_downscaled_with_its_overlays(tmp_path):
    f, _ = _tabletop()
    cfg = load_sensor_calls_config(["sensor_calls.max_image_px=160"])
    ev = camera_sensor_call(f, "perceive", [{"object_id": "x", "box": [100, 50, 200, 150]}], tmp_path, cfg=cfg)
    m = ev["media"][0]
    assert (m["width"], m["height"]) == (160, 120) and m["overlays"][0]["box"] == [50.0, 25.0, 100.0, 75.0]


def test_no_run_folder_keeps_the_values_only():
    f, _ = _tabletop()
    ev = camera_sensor_call(f, "perceive", [{"object_id": "mug_red", "xyz": [0.5, 0, 0.9]}], None)
    assert ev["media"] == [] and ev["values"]["objects"]["mug_red"]["xyz"] == [0.5, 0, 0.9]


def test_perceiver_call_uses_the_camera_frame_and_projects_the_3d_estimates(tmp_path):
    from types import SimpleNamespace as NS

    from agentic_humanoids.perception.localize_tabletop import localize_tabletop

    f, c = _tabletop()
    r = localize_tabletop(f, c, "oracle")
    cam = NS(last_frame=f, last_result=r, pcfg=c)
    fields = {"backend": "oracle", "frame": "robot_base",
              "objects": [{"id": o.object_id, "class": o.class_name, "xyz": list(o.centroid)} for o in r.scene_graph.objects]
              + [{"id": "bucket_red", "class": "basket", "xyz": [0, -0.4, 0.58]}]}  # fmt: skip
    ev = perceiver_sensor_call(NS(camera=cam), fields, tmp_path)
    boxes = [o for o in ev["media"][0]["overlays"] if o["type"] == "box"]
    assert sorted(o["label"] for o in boxes) == sorted(r.targets) and {o["source"] for o in boxes} == {"3D estimate projected"}
    for o in boxes:
        u0, v0, u1, v1 = o["box"]
        assert 0 <= u0 < u1 <= 320 and 0 <= v0 < v1 <= 240
    assert ev["values"]["other_objects"]["bucket_red"]["source"].startswith("layout")
    assert ev["sensor"] == "head_rgbd" and not ev["privileged"]
    gt = perceiver_sensor_call(NS(camera=cam), fields | {"backend": "gt"}, tmp_path)   # gt: no pixels, privileged
    assert gt["sensor"] == "sim_scene_graph" and gt["privileged"] and gt["media"] == []


def test_perceive_tool_emits_its_sensor_call_in_the_tool_call():
    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.orchestrator.agent_env import SkillToolEnv
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import task_scene

    pcfg = load_pick_config()
    sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe"))
    sim.reset(0)
    em = EventEmitter(MemorySink(), "r", strict=True)
    env = SkillToolEnv(PickRuntime.from_config(sim, pcfg=pcfg, walk=False), events=em)
    with em.call_scope("c3_0"):
        env.perceive()
    sc = [e for e in em.sink.events if e.kind == "sensor_call"]
    assert len(sc) == 1 and sc[0].call_id == "c3_0" and sc[0].tool == "perceive"
    assert sc[0].sensor == "sim_scene_graph" and sc[0].privileged and len(sc[0].values["objects"]) == 4
    kinds = [e.kind for e in em.sink.events]
    assert kinds.index("perception_result") < kinds.index("sensor_call")


def test_scene_graph_call_names_what_the_run_used():
    objs = [{"id": "cube_red", "class": "cube", "color": "red", "xyz": [0.3, -0.1, 0.9]}]
    assert scene_graph_sensor_call("perceive", objs)["sensor"] == "sim_scene_graph"
    cam = scene_graph_sensor_call("perceive", objs, backend="hsv_ransac")
    assert (cam["sensor_kind"], cam["privileged"]) == ("camera", False) and "not kept" in cam["summary"]
    assert scene_graph_sensor_call("perceive", objs, backend="oracle")["privileged"]


def test_add_sensor_calls_script_refuses_the_source_and_needs_events(tmp_path):
    src = tmp_path / "rec"
    src.mkdir()
    f = PerceptionFrame.synthetic_example()
    f.save(tmp_path / "f.npz")
    script = str(ROOT / "scripts" / "ui" / "add_sensor_calls.py")
    r = subprocess.run([sys.executable, script, "--run", str(src), "--frame", str(tmp_path / "f.npz"), "--out", str(src)],
                       capture_output=True, text=True, cwd=ROOT)  # fmt: skip
    assert r.returncode == 2 and "source run" in r.stderr
    r = subprocess.run([sys.executable, script, "--run", str(src), "--frame", str(tmp_path / "f.npz"), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True, cwd=ROOT)  # fmt: skip
    assert r.returncode == 2 and "no events" in r.stderr


def test_add_sensor_calls_camera_call_runs_the_backend_on_the_frame(tmp_path):
    """The script's camera call: the backend runs on the frame's pixels, its masks become mask overlays + mask boxes,
    and the error vs the simulator is reported (evaluation only)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("add_sensor_calls", ROOT / "scripts" / "ui" / "add_sensor_calls.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    f, c = _tabletop()
    fields, rep = mod.camera_call(f, c, "oracle", tmp_path, "perceive", "synthetic frame")
    assert rep["ids"] == ["ball_green", "box_blue", "mug_red"] and rep["n_masks"] == 3
    assert max(rep["eval_err_mm"].values()) < 20.0
    assert {o["source"] for o in fields["media"][0]["overlays"] if o["type"] == "box"} == {"mask bbox"}
    parse_event(_event(fields))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_overlay_helpers_in_node():
    js = ROOT / "src" / "agentic_humanoids" / "ui" / "static" / "app.js"
    media = {"overlays": [{"type": "text", "uv": [5, 9], "text": "cube_red", "label": "cube_red"},
                          {"type": "box", "box": [10, 20, 50, 60], "label": "cube_red", "color": "#dc2626"},
                          {"type": "mask", "path": "sensors/s000/mask_cube_red.png", "label": "cube_red"},
                          {"type": "point", "uv": [30, 40], "label": "cube_blue"}]}  # fmt: skip
    ev = {"sensor": "head_rgbd", "sensor_kind": "camera", "tool": "perceive", "backend": "hsv_ransac", "privileged": False, "duration_s": 0.21}
    vals = {"objects": {"cube_red": {"class_name": "cube", "color_name": "red", "xyz": [0.31, -0.12, 0.91], "score": 0.9}}, "mask_px": 812}
    code = (f"const H = require({json.dumps(str(js))}); const m = {json.dumps(media)};"
            "console.log(JSON.stringify([H.overlayOps(m, null, 0.5), H.overlayOps(m, {box: false, mask: false}, 1).map(o => o.op),"
            f"H.sensorValueRows({json.dumps(vals)}), H.sensorHeader({json.dumps(ev)}), H.OVERLAY_KINDS]));")  # fmt: skip
    ops, filtered, rows, head, kinds = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert [o["op"] for o in ops] == ["mask", "rect", "dot", "text"]                     # masks under boxes under points under labels
    rect = ops[1]
    assert (rect["x"], rect["y"], rect["w"], rect["h"], rect["color"]) == (5, 10, 20, 20, "#dc2626")
    assert ops[0]["url"] == "/api/file/sensors/s000/mask_cube_red.png"
    assert filtered == ["dot", "text"]
    assert rows == [["cube_red", "cube · red · (0.310, -0.120, 0.910) · score 0.9"], ["mask_px", "812"]]
    assert head == "head_rgbd (camera) · by perceive · backend hsv_ransac · 0.21 s" and kinds == ["mask", "box", "point", "text"]


def test_server_serves_sensor_images_and_masks(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from agentic_humanoids.ui import load_ui_config
    from agentic_humanoids.ui.server import create_app

    f, _ = _tabletop()
    ev = camera_sensor_call(f, "perceive", [{"object_id": "mug_red"}], tmp_path, masks={"mug_red": f.obs.instance_ids == 1})
    (tmp_path / "events.jsonl").write_text(json.dumps(_event(ev, call_id=None)) + "\n")
    c = TestClient(create_app(tmp_path, load_ui_config(["replay.speed=0"])))
    assert c.get("/api/file/" + ev["media"][0]["path"]).headers["content-type"] == "image/jpeg"
    mask = [o for o in ev["media"][0]["overlays"] if o["type"] == "mask"][0]
    assert c.get("/api/file/" + mask["path"]).headers["content-type"] == "image/png"
    assert c.get("/api/run").json()["problems"] == []
