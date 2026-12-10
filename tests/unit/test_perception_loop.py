"""wave6 perception loop (CPU): per-call perception traces, the camera completion check and its agent tool."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from agentic_humanoids.perception.config import VerifyPlacedToolConfig, load_perception_config
from agentic_humanoids.perception.container_check import check_placed, synthetic_bucket_frame


# ----------------------------------------------------------------------------------------- container check
@pytest.mark.parametrize("cube_in, cube_rgb, obj, cont, verdict", [
    (True, (235, 50, 40), "red", "red", "inside"),          # same colour as the bucket: found by height above the floor
    (False, (235, 50, 40), "red", "red", "not_inside"),     # on the table
    (True, (40, 70, 220), "blue", "red", "inside"),         # another colour inside
    (False, (40, 70, 220), "blue", "red", "not_inside"),
    (True, (40, 70, 220), "blue", "green", "unsure"),       # no green container in view
])  # fmt: skip
def test_check_placed_verdicts(cube_in, cube_rgb, obj, cont, verdict):
    r = check_placed(*synthetic_bucket_frame(cube_in, cube_rgb=cube_rgb), obj, cont, VerifyPlacedToolConfig())
    assert r["verdict"] == verdict
    assert r["inside"] == {"inside": True, "not_inside": False, "unsure": None}[verdict]


def test_check_placed_measures_the_opening_and_floor():
    r = check_placed(*synthetic_bucket_frame(True), "red", "red")
    c = r["container"]
    assert c["center_xy"] == pytest.approx([0.3, -0.4], abs=0.005)
    assert c["opening_size"] == pytest.approx([0.22, 0.22], abs=0.01)
    assert c["floor_z"] == pytest.approx(0.51, abs=0.006) and c["rim_z"] == pytest.approx(0.66, abs=0.006)
    assert r["object"]["inside_median_world"][:2] == pytest.approx([0.3, -0.4], abs=0.01)


def test_occluded_object_is_unsure():
    rgb, depth, K, T = synthetic_bucket_frame(True, cube_rgb=(40, 70, 220))
    blue = (rgb[..., 2] > 200) & (rgb[..., 0] < 80)
    rgb = rgb.copy()
    rgb[blue] = (90, 90, 90)  # a grey hand over the cube
    assert check_placed(rgb, depth, K, T, "blue", "red")["verdict"] == "unsure"


# ----------------------------------------------------------------------------------------- perception trace
def _tabletop():
    from agentic_humanoids.perception.localize_tabletop import localize_tabletop, synthetic_tabletop_frame

    cfg = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
                                  "camera.cx=160", "camera.cy=120", "tabletop.reachability=false"])  # fmt: skip
    f = synthetic_tabletop_frame(3, cfg)
    return f, localize_tabletop(f, cfg, "oracle"), cfg


def test_trace_files_and_depth_to_3d_numbers(tmp_path):
    from agentic_humanoids.perception.trace import write_perception_trace

    f, r, _ = _tabletop()
    rec = write_perception_trace(f, r, tmp_path / "perception" / "perceive00", rel_to=tmp_path)
    for p in rec["files"].values():
        assert (tmp_path / p).is_file()
    o = next(x for x in rec["objects"] if x["object_id"] == "box_blue")
    assert (tmp_path / o["mask_image"]).is_file() and o["n_mask_px"] > 0
    # the estimate's three frames are consistent with the recorded extrinsics
    from agentic_humanoids.frames import Pose

    T_wc = Pose(rec["camera"]["T_world_cam"]["pos"], rec["camera"]["T_world_cam"]["quat_wxyz"])
    assert T_wc.apply(np.array([o["estimate"]["camera"]]))[0] == pytest.approx(o["estimate"]["world"], abs=1e-3)
    assert o["evaluation"]["evaluation_only"] is True and o["evaluation"]["err_mm"] < 5.0
    assert json.loads((tmp_path / rec["files"]["trace"]).read_text())["objects"][0]["object_id"] == "ball_green"


# ----------------------------------------------------------------------------------------- SkillToolEnv + agent tool
class _WsPerceiver:
    """Stand-in camera perceiver: scene graph = simulator truth; camera frame = the synthetic tabletop; the workspace
    camera shows the synthetic bucket frame (the red cube inside the red bucket)."""

    fixture_classes = ("basket",)
    tier = "hsv_ransac (stub camera)"
    backend = "hsv_ransac"
    has_workspace_camera = True

    def __init__(self, sim) -> None:
        self.sim = sim
        self.last_frame, self.last_result, _ = _tabletop()
        self.pcfg = load_perception_config()

    def perceive(self):
        return self.sim.ground_truth_scene_graph()

    def fresh_frame(self):
        return self.last_frame

    def world_target(self, object_id):
        o = self.sim.objects().get(object_id)
        return None if o is None else {"pos": [float(v) for v in o["pos"]], "yaw_rad": 0.0, "source": "hsv_ransac"}

    def workspace_frame(self, hold_s=0.0):
        rgb, d, K, T = synthetic_bucket_frame(True)
        return {"frame_id": "ws001", "rgb": rgb, "depth": d, "K": K, "T_world_cam": T, "extra": {}}


@pytest.fixture()
def ws_env(monkeypatch, tmp_path):
    from agentic_humanoids.common.events import EventEmitter, MemorySink
    from agentic_humanoids.orchestrator import agent_env as ae
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import sort_scene
    import agentic_humanoids.orchestrator.execute_skill as es
    from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus

    pcfg = load_pick_config()
    sim = KinematicPickRuntime(pcfg, sort_scene(pcfg, 0))
    sim.reset(0, tuple(pcfg.sort.stance_xy_yaw))
    state = {"held": "cube_red"}
    monkeypatch.setattr(sim, "attached", lambda: state["held"], raising=False)
    monkeypatch.setattr(sim, "sort_result", lambda: {"per_object": {"cube_red": {"status": "correct", "container": "bucket_red"}}},
                        raising=False)  # fmt: skip

    def fake_execute(req, rt, run_dir=None):
        if req.skill_id == "place":
            state["held"] = None
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=ExecutionStatus.SUCCEEDED,
                               metrics={"success": True, "final_obj_in_aabb": True},
                               provenance={"extra": {"container_detector": {"reason": "inside"}}})  # fmt: skip

    monkeypatch.setattr(es, "execute_skill", fake_execute)
    em = EventEmitter(MemorySink(), "r")
    env = ae.SkillToolEnv(PickRuntime.from_config(sim, pcfg=pcfg, walk=False), _WsPerceiver(sim), events=em,
                          artifacts_dir=tmp_path, hide_sim_container_verdict=True)  # fmt: skip
    return env, em, tmp_path


def test_perceive_writes_a_trace_and_emits_it(ws_env):
    env, em, d = ws_env
    env.perceive()
    kinds = [e.kind for e in em.sink.events]
    i = kinds.index("perception_result")
    assert kinds[i + 1] == "perception_trace"  # skill_stage / sensor_call (UI pipeline stages) may follow
    tr = em.sink.events[i + 1]
    assert tr.backend == "hsv_ransac" and (d / tr.files["frame"]).is_file() and tr.n_objects == 3
    assert em.sink.events[i].image == tr.files["overlay"]


def test_place_runs_the_camera_check_and_hides_the_sim_verdict(ws_env):
    env, em, d = ws_env
    env.perceive()
    r = env.run_skill("place", "bucket_red")
    assert r.ok and r.data["camera_check"]["verdict"] == "inside"
    assert "container_reason" not in r.data and "final_obj_in_aabb" not in r.data["metrics"]
    assert "evaluation" not in r.data["camera_check"]  # truth never goes to the model
    chk = [e for e in em.sink.events if e.kind == "completion_check"][-1]
    assert chk.trigger == "after_place" and chk.evaluation["gt_inside"] is True and chk.evaluation["agree"] is True
    assert (d / chk.files["image"]).is_file()


def test_a_failing_camera_check_never_fails_the_place(ws_env, monkeypatch):
    env, em, _ = ws_env
    env.perceive()

    def boom(hold_s=0.0):
        raise RuntimeError("render failed")

    monkeypatch.setattr(env.perceiver, "workspace_frame", boom)
    r = env.run_skill("place", "bucket_red")
    assert r.ok and r.data["camera_check"]["verdict"] == "unsure" and "render failed" in r.data["camera_check"]["reason"]
    assert env.calls[-1]["ok"] is True  # the place is still recorded
    chk = [e for e in em.sink.events if e.kind == "completion_check"][-1]
    assert chk.verdict == "unsure"
    v = env.verify_placed("cube_red", "bucket_red")
    assert not v.ok and v.error_code == "PERCEPTION_FAILED"
    assert [c["verdict"] for c in env.final_checks()] == ["unsure"] * 3


def test_verify_placed_tool_and_final_checks(ws_env):
    env, em, _ = ws_env
    assert "verify_placed" in env.perception_tool_names()
    env.perceive()
    r = env.verify_placed("cube_red", "bucket_red")
    assert r.ok and r.data["verdict"] == "inside" and "evaluation" not in r.data
    finals = env.final_checks()
    assert [(c["object_id"], c["container_id"], c["trigger"]) for c in finals] == [
        ("cube_red", "bucket_red", "episode_end"), ("cube_green", "bucket_green", "episode_end"),
        ("cube_blue", "bucket_blue", "episode_end")]  # fmt: skip


def test_loop_offers_verify_placed_and_discloses_the_backend(ws_env):
    from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall
    from agentic_humanoids.agent.loop import AgentLoop
    from agentic_humanoids.agent.loop_config import load_loop_config

    env, _, _ = ws_env
    seen: list[dict[str, Any]] = []
    calls = [("perceive", {}), ("verify_placed", {"object_id": "cube_red", "container_id": "bucket_red"}), ("done", {"summary": "ok"})]

    class P:
        name, model = "scripted", None

        def complete(self, messages, tools, *a, **k):
            seen.append({t["name"]: t for t in tools})
            n, args = calls.pop(0)
            return LLMResponse(tool_calls=[ToolCall(name=n, arguments=args)])

    cfg = load_loop_config(["tools.perception_tools=[locate,verify_placed]"])
    res = AgentLoop(P(), cfg=cfg).run("sort", env)
    assert res.status == "done" and "verify_placed" in seen[0]
    by = {s.name: s for s in res.steps}
    assert by["perceive"].result.data["perception"]["backend"] == "hsv_ransac"
    assert by["verify_placed"].result.data["verdict"] == "inside"


def test_new_events_validate():
    from agentic_humanoids.schemas.ui_events import parse_event

    e = parse_event({"kind": "completion_check", "run_id": "r", "seq": 0, "t_wall": 0.0, "object_id": "a", "container_id": "b",
                     "trigger": "after_place", "verdict": "unsure"})  # fmt: skip
    assert e.kind == "completion_check"
    with pytest.raises(Exception):
        parse_event({"kind": "completion_check", "run_id": "r", "seq": 0, "t_wall": 0.0, "object_id": "a", "container_id": "b",
                     "trigger": "x", "verdict": "maybe"})  # fmt: skip
