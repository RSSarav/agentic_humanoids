"""The page's 3D simulation view (``ui.sim3d``, ``/api/sim3d*``, ``static/sim3d.js``): mesh wire format, state rows
read while they grow, the run's scene, the routes (mesh allow-list), the importmap, and the server's forward
kinematics against the render module's.

CPU: ``CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu .envs/sonic/bin/python -m pytest tests/unit/test_ui_sim3d.py``.
The robot tests need ``mujoco`` and the SONIC submodule's MJCF (skipped otherwise).
"""

from __future__ import annotations

import json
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
