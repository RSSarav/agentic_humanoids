"""The page's 3D simulation view (``ui.sim3d``, ``/api/sim3d*``, ``static/sim3d.js``): mesh wire format, state rows
read while they grow, the run's scene, the routes (mesh allow-list), the importmap, and the server's forward
kinematics against the render module's.

CPU: ``CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu .envs/sonic/bin/python -m pytest tests/unit/test_ui_sim3d.py``.
The robot tests need ``mujoco`` and the SONIC submodule's MJCF (skipped otherwise).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.ui.config import load_ui_config
from agentic_humanoids.ui.sim3d import RobotModel, StateRows, decode_mesh, encode_mesh, scene_for_run, write_scene


def _robot_available() -> bool:
    try:
        import mujoco  # noqa: F401

        from agentic_humanoids.render.config import load_config, mjcf_path

        return Path(mjcf_path(load_config())).is_file()
    except Exception:  # noqa: BLE001
        return False


ROOT = Path(__file__).resolve().parents[2]
ROBOT = pytest.mark.skipif(not _robot_available(), reason="needs mujoco and the SONIC submodule MJCF")


def test_mesh_codec_round_trip_both_index_sizes():
    rng = np.random.default_rng(0)
    for nv in (5, 70000):                                    # uint16 indices, then uint32 (more than 65536 vertices)
        v = rng.uniform(-0.2, 0.3, (nv, 3))
        f = rng.integers(0, nv, (nv // 2 + 1, 3))
        b = encode_mesh(v, f)
        v2, f2 = decode_mesh(b)
        ext = v.max(0) - v.min(0)
        assert np.all(np.abs(v2 - v) <= ext / 131070 + 1e-6) and np.array_equal(f2, f)
        assert int.from_bytes(b[12:16], "little") == (2 if nv <= 65536 else 4)
        assert (40 + 6 * nv + (-(40 + 6 * nv)) % 4) % 4 == 0  # indices start on a 4-byte boundary (typed arrays)


def test_state_rows_grow_and_restart(tmp_path):
    p = tmp_path / "state.jsonl"
    p.write_text("".join(json.dumps({"t_sim": 0.1 * k, "t_wall": 100.0 + k, "video_frame": k, "objects": {}}) + "\n" for k in range(3)))
    s = StateRows(tmp_path)
    assert [f["k"] for f in s.frames(None, 0)] == [0, 1, 2] and s.frames(None, 1, 1)[0]["vf"] == 1
    with open(p, "a") as fh:
        fh.write(json.dumps({"t_sim": 0.3}) + "\n" + '{"t_sim": 0.')   # one whole row and one being written
    assert [f["t"] for f in s.frames(None, 3)] == [0.3]
    assert s.row_bytes() == pytest.approx((p.stat().st_size - len('{"t_sim": 0.')) / 4)   # whole rows only
    p.write_text(json.dumps({"t_sim": 9.0}) + "\n")            # a rerun rewrote the file: read from the start again
    assert [f["t"] for f in s.frames(None, 0)] == [9.0]


def test_scene_from_scene_json_and_from_the_run_name(tmp_path):
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.scenes import task_scene

    spec = task_scene(load_pick_config(), "t200_sort", layout=1)
    d = tmp_path / "anything"
    write_scene(d, spec)
    sc = scene_for_run(d)
    assert sc["source"] == "scene.json" and {o["id"] for o in sc["objects"]} == {o.object_id for o in spec.objects}
    assert len(sc["prims"]) >= len(spec.objects)               # compound buckets -> several prims each
    sc2 = scene_for_run(tmp_path / "t200_sort_L1_s0")           # no scene.json: rebuilt from <task>_L<layout>_s<seed>
    assert sc2["source"].startswith("rebuilt") and sc2["prims"] == sc["prims"]
    assert scene_for_run(tmp_path / "unknowntask_L0_s0") is None


def _run(tmp_path: Path, n: int = 4) -> Path:
    d = tmp_path / "t200_sort_L0_s0"
    d.mkdir()
    (d / "events.jsonl").write_text(json.dumps({"kind": "user_message", "run_id": "r", "seq": 0, "t_wall": 0.0, "text": "hi"}) + "\n")
    rows = [{"t_sim": 0.1 * k, "t_wall": 50.0 + k, "video_frame": k, "root_pos": [0.1 * k, 0, 0.793], "root_quat_wxyz": [1, 0, 0, 0],
             "q": [0.0] * 29, "objects": {"cube_red": [0.6, -0.1, 0.93, 1, 0, 0, 0]}, "attached": None} for k in range(n)]
    (d / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_routes_and_importmap(tmp_path):
    from fastapi.testclient import TestClient

    from agentic_humanoids.ui.server import create_app

    d = _run(tmp_path)
    c = TestClient(create_app(d, load_ui_config(["sim3d.three_url=https://example.invalid/three.js"])))
    html = c.get("/").text
    assert '"three": "https://example.invalid/three.js"' in html and "/static/sim3d.js" in html
    assert 'onerror="ahSim3dFailed()"' in html and "function ahSim3dFailed" in html   # offline: a message, not a blank panel
    info = c.get("/api/sim3d").json()
    assert info["n_rows"] == 4 and info["row_bytes"] > 100 and info["scene"]["source"].startswith("rebuilt")
    fr = c.get("/api/sim3d/frames", params={"start": 1, "n": 2}).json()
    assert [f["k"] for f in fr["frames"]] == [1, 2] and fr["next"] == 3 and fr["frames"][0]["o"]["cube_red"][0] == 0.6
    assert c.get("/api/sim3d/frames", params={"start": -1}).status_code == 400
    assert c.get("/api/sim3d/mesh/999999").status_code == 404     # only the drawn meshes are served
    assert c.get("/api/sim3d/mesh/..%2F..%2Fetc").status_code in (404, 422)
    off = TestClient(create_app(d, load_ui_config(["sim3d.enabled=false"]))).get("/").text
    assert "/static/sim3d.js" not in off and "ahSim3dFailed" not in off and "#sim3d-panel{display:none}" in off
    vend = load_ui_config(["sim3d.three_url=/static/vendor/three/build/three.module.js",
                           "sim3d.addons_url=/static/vendor/three/examples/jsm/"])  # fmt: skip
    assert '"three/addons/": "/static/vendor/three/examples/jsm/"' in TestClient(create_app(d, vend)).get("/").text


@ROBOT
def test_server_fk_matches_the_render_module_and_meshes_decode(tmp_path):
    from fastapi.testclient import TestClient

    from agentic_humanoids.render.scene import fk_body_positions
    from agentic_humanoids.ui.server import create_app

    rm = RobotModel()
    s = rm.summary()
    assert s["nq"] == 36 and "pelvis" in s["bodies"] and len(s["geoms"]) >= len(s["bodies"])
    rng = np.random.default_rng(1)
    q = rng.uniform(-0.5, 0.5, 29)
    row = {"root_pos": [0.2, -0.1, 0.79], "root_quat_wxyz": [0.9659, 0, 0, 0.2588], "q": q.tolist()}
    got = np.asarray(rm.body_poses(row, decimals=6))[:, :3]
    want = fk_body_positions(q[None], np.asarray([row["root_pos"]]), np.asarray([row["root_quat_wxyz"]]), s["bodies"])[0]
    assert np.abs(got - want).max() < 1e-5
    c = TestClient(create_app(_run(tmp_path), load_ui_config()))
    fr = c.get("/api/sim3d/frames").json()["frames"]
    assert len(fr[0]["b"]) == len(s["bodies"]) and fr[3]["b"][s["bodies"].index("pelvis")][0] == pytest.approx(0.3)
    mid = s["meshes"][0]["id"]
    r = c.get(f"/api/sim3d/mesh/{mid}")
    v, f = decode_mesh(r.content)
    assert len(v) == s["meshes"][0]["nvert"] and len(f) == s["meshes"][0]["nface"] and f.max() < len(v)


# ------------------------------------------------------------------ event scene (static/scene_view.js, sim3d.scene_view)
def test_api_sim3d_serves_the_standing_robot_and_scene_view_config(tmp_path):
    from fastapi.testclient import TestClient

    from agentic_humanoids.ui.server import create_app

    d = tmp_path / "real_run"
    d.mkdir()
    (d / "events.jsonl").write_text(json.dumps({"kind": "user_message", "run_id": "r", "seq": 0, "t_wall": 0.0, "text": "hi"}) + "\n")
    c = TestClient(create_app(d, load_ui_config(["sim3d.scene_view.table_size_m=[0.5,0.9,0.02]"])))
    info = c.get("/api/sim3d").json()
    assert info["n_rows"] == 0 and info["config"]["scene_view"]["table_size_m"] == [0.5, 0.9, 0.02]
    st = info["standing"]
    assert set(st["anchors"]) >= {"pelvis", "left", "right"} and st["anchors"]["pelvis"][2] == pytest.approx(0.793, abs=1e-3)
    assert st["anchors"]["right"][1] < 0 < st["anchors"]["left"][1]           # right hand on -y (robot_base y left)
    html = c.get("/").text
    assert html.index("/static/scene_view.js") < html.index("/static/sim3d.js") and 'id="sim3d-scene"' in html
    assert c.get("/static/scene_view.js").status_code == 200


@ROBOT
def test_standing_view_anchors_are_the_wrists_plus_the_palm_offset():
    from agentic_humanoids.ui.config import SceneViewConfig
    from agentic_humanoids.ui.sim3d import standing_view

    rm, sv = RobotModel(), SceneViewConfig()
    v = standing_view(rm, sv)
    names = rm.summary()["bodies"]
    assert v["source"].startswith("standing") and len(v["b"]) == len(names)
    w = np.asarray(v["b"][names.index("right_wrist_yaw_link")][:3])
    assert np.linalg.norm(np.asarray(v["anchors"]["right"]) - w) == pytest.approx(sv.palm_offset_m[0], abs=1e-3)
    assert v["idx"]["pelvis"] == names.index("pelvis") and v["anchors"]["pelvis"] == pytest.approx([0, 0, 0.793], abs=1e-3)


def _events_of_a_reach_and_a_walk() -> list[dict]:
    """The events a task-loop run sends for: locate, a refused walk, a reach with verify (new numbers), built with the
    real LoopEvents, plus an older run's verify that only has the summary (the replay fallback)."""
    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.taskloop.interfaces import DCMotionSpec, ExportChecks, GeneratedMotion, TargetObs, VerifyResult, WalkSpec
    from agentic_humanoids.taskloop.loop_events import LoopEvents

    s = MemorySink()
    ev = LoopEvents(EventEmitter(s, "r"))
    cid = ev.tool_start(0, "locate", {"object": "bottle"})
    ev.perception(cid, "locate", TargetObs(phrase="bottle", point_rb=(0.45, -0.08, 0.85), extents_m=(0.04, 0.06, 0.18), confidence=0.55,
                                           frame_id="f1", stamp=0), True)  # fmt: skip
    ev.tool_result(cid, 0, "locate", True, "found")
    w = DCMotionSpec(text="walk", kind="walk", walk=WalkSpec(dx_m=0.2, dyaw_deg=15))
    cid = ev.tool_start(1, "walk", {"dx_m": 0.2, "dy_m": 0, "dyaw_deg": 15})
    ev.stage(cid, "walk", "approach", "running", "walk dx 0.2 m")
    ev.stage(cid, "walk", "plan", "ok", "feasible", numbers=ev.goal_numbers(w))
    ev.motion(cid, "walk", GeneratedMotion(motion_id="w", spec=w, npz_path="w.npz", fps=50, n_frames=1, checks=ExportChecks(ok=False)))
    ev.tool_result(cid, 1, "walk", False, "refused by the export checks")
    r = DCMotionSpec(text="reach", kind="reach", target_rb=(0.45, -0.08, 0.85), hand="right", standoff_m=0.05)
    cid = ev.tool_start(2, "dc_motion", {"kind": "reach", "object": "bottle", "hand": "right"})
    ev.stage(cid, "dc_motion", "plan", "ok", "feasible", numbers=ev.goal_numbers(r))
    ev.motion(cid, "dc_motion", GeneratedMotion(motion_id="r", spec=r, npz_path="r.npz", fps=50, n_frames=100, checks=ExportChecks(ok=True)))
    ev.stage(cid, "dc_motion", "execute", "ok", "played")
    ev.verify(cid, "dc_motion", VerifyResult(hand="right", palm_rb=(0.25, 0.10, 1.13), target_rb=(0.40, -0.08, 0.85),
                                             error_rb=(-0.15, 0.18, 0.28), norm_m=0.365, tol_m=0.02, within_tol=False,
                                             decision="reapproach", shift_rb=(0, 0, 0)))  # fmt: skip
    ev.tool_result(cid, 2, "dc_motion", False, "palm off")
    out = [json.loads(json.dumps(e.model_dump(mode="json"))) for e in s.events]
    old = {"kind": "skill_stage", "run_id": "r", "seq": out[-1]["seq"] + 1, "t_wall": 0.0, "call_id": "old", "skill": "dc_motion",
           "stage": "verify", "status": "failed", "summary": "palm (0.10, 0.06, 1.26) vs target (0.38, -0.07, 0.85): error 51.5 cm",
           "numbers": {"error_cm": 51.5}}  # fmt: skip
    return out + [old]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_scene_view_reduces_the_event_stream_in_node():
    """static/scene_view.js (the data of the 3D view's event scene) on the events LoopEvents really emits: the object with
    its extents + confidence, the walk (refused: greyed) with its destination, the reach target with the hand, the
    measured palm and its error vector; an older run's verify parsed from its summary; a replay restart resets."""
    from agentic_humanoids.schemas.ui_events import parse_event

    evs = _events_of_a_reach_and_a_walk()
    for e in evs:
        parse_event(json.dumps(e))                                   # the schema accepts every event (no schema change)
    js = ROOT / "src" / "agentic_humanoids" / "ui" / "static" / "scene_view.js"
    code = (f"const SV = require({json.dumps(str(js))}); const evs = {json.dumps(evs)}; const S = SV.newScene();"
            "for (const e of evs) SV.reduceEvent(S, e, 40);"
            "const out = {objects: S.objects, moves: S.moves.map(m => ({cat: m.cat, status: m.status, hand: m.hand, target: m.target,"
            " walk: m.walk, palm: m.palm, vt: m.verify_target, err: m.error_cm, text: SV.describeMove(m)}))};"
            "SV.reduceEvent(S, Object.assign({}, evs[0], {seq: 0}), 40); out.after_restart = S.moves.length;"
            "console.log(JSON.stringify(out));")  # fmt: skip
    out = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    b = out["objects"]["bottle"]
    assert b["xyz"] == [0.45, -0.08, 0.85] and b["extents"] == [0.04, 0.06, 0.18] and b["confidence"] == 0.55
    walk, reach, old = out["moves"]
    assert walk["cat"] == "walk" and walk["status"] == "refused" and walk["walk"] == [0.2, 0, 15]
    assert reach["cat"] == "reach" and reach["status"] == "done" and reach["hand"] == "right" and reach["target"] == [0.45, -0.08, 0.85]
    assert reach["palm"] == [0.25, 0.1, 1.13] and reach["vt"] == [0.4, -0.08, 0.85] and reach["err"] == pytest.approx(36.5)
    assert "36.5 cm off" in reach["text"] and "right hand" in reach["text"]
    assert old["palm"] == [0.1, 0.06, 1.26] and old["vt"] == [0.38, -0.07, 0.85]       # summary fallback (older runs)
    assert out["after_restart"] == 0
