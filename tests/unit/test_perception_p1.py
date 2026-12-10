"""P1 (camera-only grounding of the sort): camera presets, multi-instance ids, hsv_ransac on tabletops, the size gate,
tabletop ``reachable``, the agent's ``locate`` / ``inspect`` tools and perceived skill targets. CPU only."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest

from agentic_humanoids.perception.config import CameraConfig, load_perception_config
from agentic_humanoids.perception.types import PerceptionFrame


def test_head_camera_preset_is_the_real_g1_d435_mount():
    from agentic_humanoids.perception.interop.extrinsics import compare_chains, hse_mount_override

    c = load_perception_config(["camera_preset=g1_head_d435"])
    o = hse_mount_override()
    assert np.allclose(c.camera.mount_pos, o["mount_pos"], atol=1e-5)
    assert abs(c.camera.pitch_deg - o["pitch_deg"]) < 0.01
    assert (c.camera.width, c.camera.height, c.camera.cx, c.camera.fx) == (848, 480, 424.0, 615.0)
    assert compare_chains((0.0, 0.0, 0.0), CameraConfig(**c.camera.model_dump()))["rot_deg"] == 0.0
    assert load_perception_config().camera.pitch_deg == 5.0  # default unchanged (button wall)
    with pytest.raises(Exception):
        load_perception_config(["camera_preset=nope"])


def _cube_frame() -> PerceptionFrame:
    f = PerceptionFrame.synthetic_example()
    rgb = np.full_like(f.obs.rgb, 200)
    rgb[2:10, 2:10] = (220, 30, 30)
    rgb[2:10, 40:48] = (220, 30, 30)
    rgb[30:38, 20:28] = (30, 40, 220)
    f.obs.rgb = rgb
    f.obs.depth = np.full(f.obs.depth.shape, 1.0, np.float32)
    return f


def test_grounder_backend_multi_instance_ids():
    from agentic_humanoids.perception.interop.backend import GrounderBackend
    from agentic_humanoids.perception.interop.grounders import HsvGrounder

    cfg = load_perception_config(["localize.min_pixels=10", "learned.multi_instance_classes=[cube]"])
    b = GrounderBackend(cfg, HsvGrounder(open_px=0, min_area_px=10))
    ids = sorted(c.object_id for c in b.candidates(_cube_frame(), "cube"))
    assert ids == ["cube_blue", "cube_red", "cube_red_2"]
    single = GrounderBackend(load_perception_config(["localize.min_pixels=10", "learned.multi_instance_classes=[]",
                                                     "learned.prompts.cube=[a red cube]"]),
                             HsvGrounder({"cube": "red"}, open_px=0, min_area_px=10))  # fmt: skip
    assert [c.object_id for c in single.candidates(_cube_frame(), "cube")] == ["cube_1"]


def test_hsv_ransac_face_path_multi_instance():
    from agentic_humanoids.perception.interop.hsv_ransac import HsvRansacBackend

    cfg = load_perception_config(["localize.min_pixels=10", "learned.multi_instance_classes=[cube]"])
    b = HsvRansacBackend(cfg)
    b.grounder.open_px, b.grounder.min_area_px = 0, 10
    b.lifter.min_pixels = 10
    b.lifter.rc = b.lifter.rc.model_copy(update={"axis_mode": "none", "min_inliers": 10})
    r = b.observe_detailed(_cube_frame(), "cube")
    assert sorted(r.scene_graph.ids()) == ["cube_blue", "cube_red"]  # face path: one object per colour query


def test_hsv_ransac_runs_the_tabletop_rules():
    from agentic_humanoids.perception.localize_tabletop import localize_tabletop, synthetic_tabletop_frame

    cfg = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
                                  "camera.cx=160", "camera.cy=120", "tabletop.reachability=false",
                                  "learned.multi_instance_classes=[box]"])  # fmt: skip
    f = synthetic_tabletop_frame(3, cfg)
    r = localize_tabletop(f, cfg, "hsv_ransac")
    assert r.backend == "hsv_ransac"
    assert "box_blue" in r.targets  # multi-instance id from the mask colour
    gt = {o["object_id"]: np.asarray(o["pos_w"]) for o in f.extra["sim_gt"]["objects"]}
    assert np.linalg.norm(r.targets["box_blue"].center_w - gt["box_blue"]) < 0.01


def test_tabletop_scene_graph_carries_reachable(monkeypatch):
    from agentic_humanoids.perception import localize_tabletop as _lt  # noqa: F401  (module import)
    import importlib

    lt = importlib.import_module("agentic_humanoids.perception.localize_tabletop")

    import sys

    monkeypatch.setattr(sys.modules["agentic_humanoids.perception.localize_tabletop"], "reach_check", lambda p, stance: (True, 0.1, "ok", "right"))
    cfg = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
                                  "camera.cx=160", "camera.cy=120", "tabletop.reach_from=frame"])  # fmt: skip
    r = lt.localize_tabletop(lt.synthetic_tabletop_frame(3, cfg), cfg, "oracle")
    assert r.scene_graph.objects and all(o.reachable is True for o in r.scene_graph.objects)


def test_size_gate_drops_a_flat_blob():
    from agentic_humanoids.perception.config import ObjectMeta, TabletopConfig
    from agentic_humanoids.perception.localize_tabletop import make_grasp_target, size_check
    from agentic_humanoids.frames import Pose

    m = ObjectMeta(class_name="cube", shape="box", extents=[0.06, 0.06, 0.1])
    g = make_grasp_target("cube_yellow", "cube", "box", [0.5, 0.2, 0.8], 0.8, 0.86, 0.0, TabletopConfig(reachability=False), Pose())
    assert size_check(g, np.zeros((0, 3)), m, TabletopConfig(size_gate=True)).startswith("height")
    assert size_check(g, np.zeros((0, 3)), m, TabletopConfig(size_gate=False)) is None


# ----------------------------------------------------------------------------------------------- agent tools
class _ToolEnv:
    """Fake env with the P1 perception tools."""

    def __init__(self, names=("locate", "inspect")) -> None:
        from agentic_humanoids.agent.fake_sort import FakeSortExecutor

        self.base, self.names, self.calls = FakeSortExecutor(), list(names), []

    def perceive(self):
        return self.base.perceive()

    def get_state(self):
        return self.base.get_state()

    def run_skill(self, skill_id, object_id, arguments=None):
        return self.base.run_skill(skill_id, object_id, arguments)

    def perception_tool_names(self):
        return self.names

    def locate(self, phrase):
        from agentic_humanoids.agent.loop import ToolResult

        self.calls.append(("locate", phrase))
        so = {"object_id": "cube_yellow", "class": "cube", "color_name": "yellow", "centroid": [0.45, 0.0, 0.8],
              "extents": [0.06, 0.06, 0.06], "distance_m": 0.45, "bearing_deg": 0.0, "reachable": True}  # fmt: skip
        return ToolResult(ok=True, message="located cube_yellow", data={"object": {"object_id": "cube_yellow"}, "scene_object": so})

    def inspect(self, object_id, question):
        from agentic_humanoids.agent.loop import ToolResult

        self.calls.append(("inspect", object_id, question))
        return ToolResult(ok=True, message="yes: it is", data={"answer": "yes"})


class _Scripted:
    name = "scripted"

    def __init__(self, calls: list[tuple[str, dict]]) -> None:
        self.calls, self.seen_tools = list(calls), []

    def complete(self, messages, tools, images=None, temperature=0.0, seed=None, *, model=None, metadata=None):
        from agentic_humanoids.agent.llm.base import LLMResponse, ToolCall

        self.seen_tools.append({t["name"]: t for t in tools})
        name, args = self.calls.pop(0)
        return LLMResponse(tool_calls=[ToolCall(name=name, arguments=args)])


def _loop(provider, perception_tools):
    from agentic_humanoids.agent.loop import AgentLoop
    from agentic_humanoids.agent.loop_config import load_loop_config

    cfg = load_loop_config([f"tools.perception_tools=[{','.join(perception_tools)}]"])
    return AgentLoop(provider, cfg=cfg)


def test_loop_offers_and_dispatches_locate_and_inspect():
    p = _Scripted([("locate", {"phrase": "the yellow block"}), ("inspect", {"object_id": "cube_yellow", "question": "is it there?"}),
                   ("done", {"summary": "ok"})])  # fmt: skip
    env = _ToolEnv()
    res = _loop(p, ["locate", "inspect"]).run("find the yellow block", env)
    assert res.status == "done"
    assert "locate" in p.seen_tools[0] and "inspect" in p.seen_tools[0]
    assert "cube_yellow" not in p.seen_tools[0]["inspect"]["parameters"]["properties"]["object_id"]["enum"]
    assert "cube_yellow" in p.seen_tools[1]["inspect"]["parameters"]["properties"]["object_id"]["enum"]  # joined the scene
    assert env.calls == [("locate", "the yellow block"), ("inspect", "cube_yellow", "is it there?")]


def test_loop_hides_perception_tools_the_env_cannot_serve():
    from agentic_humanoids.agent.fake_sort import FakeSortExecutor

    p = _Scripted([("done", {"summary": "ok"})])
    _loop(p, ["locate", "inspect"]).run("sort", FakeSortExecutor())
    assert "locate" not in p.seen_tools[0] and "inspect" not in p.seen_tools[0]
    p2 = _Scripted([("done", {"summary": "ok"})])
    _loop(p2, ["locate", "inspect"]).run("sort", _ToolEnv(names=["locate"]))
    assert "locate" in p2.seen_tools[0] and "inspect" not in p2.seen_tools[0]


def test_default_loop_tools_unchanged():
    from agentic_humanoids.agent.fake_sort import FakeSortExecutor
    from agentic_humanoids.agent.semantics import load_agent_registry
    from agentic_humanoids.agent.tools import derive_tools

    names = [t.name for t in derive_tools(load_agent_registry("all_skills"), FakeSortExecutor().perceive())]
    assert names == ["perceive", "get_state", "pick_side_table", "place", "done", "report_infeasible"]


# ----------------------------------------------------------------------------------------- perceived skill targets
class _CamPerceiver:
    """Stand-in camera perceiver: cube_red perceived 2 cm off its true position, cube_blue missed."""

    fixture_classes = ("basket",)
    tier = "oracle (stub camera)"

    def __init__(self, sim) -> None:
        self.sim = sim
        o = sim.objects()["cube_red"]
        self.red = [float(o["pos"][0]) + 0.02, float(o["pos"][1]), float(o["pos"][2])]

    def perceive(self):
        return self.sim.ground_truth_scene_graph()

    def world_target(self, object_id):
        return {"pos": self.red, "yaw_rad": 0.3, "source": "oracle"} if object_id == "cube_red" else None


@pytest.fixture()
def sort_env(monkeypatch):
    from agentic_humanoids.orchestrator import agent_env as ae
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import sort_scene
    import agentic_humanoids.orchestrator.execute_skill as es

    pcfg = load_pick_config()
    sim = KinematicPickRuntime(pcfg, sort_scene(pcfg, 0))
    sim.reset(0, tuple(pcfg.sort.stance_xy_yaw))
    seen: list[Any] = []

    def fake_execute(req, rt, run_dir=None):
        from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus

        seen.append(req)
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=ExecutionStatus.SUCCEEDED,
                               metrics={"success": True}, provenance={"extra": {"target_error_mm": 20.0}})  # fmt: skip

    monkeypatch.setattr(es, "execute_skill", fake_execute)
    env = ae.SkillToolEnv(PickRuntime.from_config(sim, pcfg=pcfg, walk=False), _CamPerceiver(sim), target_yaw=True)
    return env, seen, sim


def test_camera_targets_replace_the_simulator_pose(sort_env):
    env, seen, sim = sort_env
    r = env.run_skill("pick_side_table", "cube_red", {"hand": "right"})
    assert r.ok
    assert seen[-1].target.position == pytest.approx(env.perceiver.red)
    assert seen[-1].options["target_yaw_rad"] == 0.3 and seen[-1].options["hand"] == "right"
    assert env.calls[-1]["target_source"] == "oracle" and env.calls[-1]["target_error_mm"] == 20.0


def test_unperceived_camera_object_fails_without_simulator_fallback(sort_env):
    env, seen, _ = sort_env
    r = env.run_skill("pick_side_table", "cube_blue")
    assert not r.ok and r.error_code == "PERCEPTION_FAILED" and not seen


def test_fixture_target_comes_from_the_layout(sort_env):
    env, seen, sim = sort_env
    r = env.run_skill("place", "bucket_red")
    assert r.ok and seen[-1].target.position == pytest.approx(list(sim.spec.get("bucket_red").pos))
    assert env.calls[-1]["target_source"] == "layout" and "target_yaw_rad" not in seen[-1].options


def test_perception_tools_need_a_camera(sort_env):
    env, _, _ = sort_env
    assert env.perception_tool_names() == []
    assert not env.locate("a red cube").ok


def test_locate_and_inspect_on_a_frame():
    from agentic_humanoids.perception.interop.grounders import HsvGrounder
    from agentic_humanoids.perception.tools import inspect, locate

    cfg = load_perception_config(["localize.min_pixels=10", "learned.multi_instance_classes=[cube]"])
    f = _cube_frame()
    r = locate(f, "a blue cube", cfg, grounder=HsvGrounder(open_px=0, min_area_px=10))
    assert r["status"] == "ok" and r["object_id"] == "cube_blue" and r["confidence"] > 0
    again = locate(f, "a blue cube", cfg, grounder=HsvGrounder(open_px=0, min_area_px=10),
                   known={"cube_blue": {"class_name": "cube", "position_w": r["position_w"]}})  # fmt: skip
    assert again["object_id"] == "cube_blue" and again["merged"]
    assert locate(f, "a purple lamp", cfg, grounder=HsvGrounder(open_px=0, min_area_px=10))["status"] == "not_found"
    a = inspect(f, "is it blue?", r["position_w"], cfg, vlm=lambda png, q: {"answer": "YES", "reason": "blue", "model": "m"})
    assert a["answer"] == "yes" and a["png_bytes"] > 0


def test_claude_cli_ask_image_command_and_parse():
    import json

    from agentic_humanoids.agent.llm.claude_cli import ClaudeCliProvider

    seen: dict[str, Any] = {}

    def runner(cmd, **kw):
        seen["cmd"], seen["input"] = cmd, kw.get("input")
        lines = [{"type": "system"}, {"type": "result", "is_error": False, "structured_output": {"answer": "no", "reason": "empty"},
                                      "modelUsage": {"m": {}}, "total_cost_usd": 0.0}]  # fmt: skip
        return NS(returncode=0, stdout="\n".join(json.dumps(x) for x in lines), stderr="")

    r = ClaudeCliProvider(runner=runner).ask_image(b"png", "is the bucket empty?")
    assert r["answer"] == "no" and r["model"] == "m"
    assert "--input-format" in seen["cmd"] and json.loads(seen["input"])["message"]["content"][0]["type"] == "image"


# ------------------------------------------------------------------------------------- review fixes (P1 follow-up)
def test_camera_overrides_win_over_the_preset():
    from agentic_humanoids.common.config import ConfigError
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.instruction import sort_perception_config
    from agentic_humanoids.orchestrator.pick.scenes import sort_scene

    for ovs in (["camera_preset=g1_head_d435", "camera.width=640"], ["camera.width=640", "camera_preset=g1_head_d435"]):
        c = load_perception_config(ovs)
        assert (c.camera.width, c.camera.pitch_deg, c.camera.height) == (640, 47.6, 480)
    assert load_perception_config(["camera_preset=g1_head_d435"]).camera.width == 848
    pc = load_pick_config()
    assert sort_perception_config(sort_scene(pc, 0), pc, "oracle", ["camera.width=640"]).camera.width == 640
    with pytest.raises(ConfigError):
        load_perception_config(["camera.pitch_deg=90"])


def _two_blob_frame() -> PerceptionFrame:
    f = _cube_frame()
    f.obs.rgb[30:38, 40:48] = (30, 200, 40)  # a green blob 20 px right of the blue one (about 0.33 m at 1 m)
    return f


class _FakeCamera:
    """Stand-in for ``LiveTabletopPerceiver``: a fixed frame and scene graph (one camera cube)."""

    def __init__(self, cfg, frame, graph) -> None:
        self.pcfg, self.frame, self.graph, self.last_frame = cfg, frame, graph, None
        self.last_result = NS(targets={})

    def grab_frame(self):
        self.last_frame = self.frame
        return self.frame

    def perceive(self):
        self.last_frame = self.frame
        return self.graph


def _cam_graph():
    from agentic_humanoids.schemas.scene import SceneGraph, SceneObject

    o = SceneObject(object_id="cube_red", class_name="cube", color_name="red", centroid=[0.5, 0.0, 0.9], extents=[0, 0, 0],
                    distance_m=0.5, bearing_deg=0.0)  # fmt: skip
    return SceneGraph(stamp_s=1.0, objects=[o])


@pytest.fixture()
def cam_env(monkeypatch):
    import agentic_humanoids.orchestrator.execute_skill as es
    from agentic_humanoids.orchestrator import agent_env as ae
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    from agentic_humanoids.orchestrator.pick.instruction import SortCameraPerceiver
    from agentic_humanoids.orchestrator.pick.scenes import sort_scene
    from agentic_humanoids.perception import tools as ptools
    from agentic_humanoids.perception.interop.grounders import HsvGrounder

    pcfg = load_pick_config()
    sim = KinematicPickRuntime(pcfg, sort_scene(pcfg, 0))
    sim.reset(0, tuple(pcfg.sort.stance_xy_yaw))
    seen: list[Any] = []

    def fake_execute(req, rt, run_dir=None):
        from agentic_humanoids.schemas import ExecutionResult, ExecutionStatus

        seen.append(req)
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=ExecutionStatus.SUCCEEDED,
                               metrics={"success": True}, provenance={"extra": {}})  # fmt: skip

    monkeypatch.setattr(es, "execute_skill", fake_execute)
    monkeypatch.setattr(ptools, "make_grounder", lambda cfg: HsvGrounder(open_px=0, min_area_px=10))
    cfg = load_perception_config(["localize.min_pixels=10", "tools.inspect.min_crop_px=16"])
    cam = _FakeCamera(cfg, _two_blob_frame(), _cam_graph())
    perceiver = SortCameraPerceiver(sim, cfg, ["basket"], backend="oracle", camera=cam)
    vlm_calls: list[str] = []

    def vlm(png, q):
        vlm_calls.append(q)
        return {"answer": "yes", "reason": "seen", "model": "stub"}

    env = ae.SkillToolEnv(PickRuntime.from_config(sim, pcfg=pcfg, walk=False), perceiver, vlm=vlm)
    return env, seen, sim, cam, vlm_calls


def test_two_locates_give_two_ids_and_a_repeat_merges(cam_env):
    env, _, _, _, _ = cam_env
    assert env.perception_tool_names() == ["locate", "inspect"]
    a, b = env.locate("the blue thing"), env.locate("the green thing")
    assert a.ok and b.ok, (a.message, b.message)
    assert (a.data["object"]["object_id"], b.data["object"]["object_id"]) == ("located_1", "located_2")
    assert sorted(env.perceiver.located) == ["located_1", "located_2"]
    assert a.data["object"]["point"] == "visible_surface_median"  # "thing" is not a graspable class
    again = env.locate("the blue thing")
    assert again.data["object"]["object_id"] == "located_1" and again.data["object"]["already_known"]
    assert sorted(env.perceiver.located) == ["located_1", "located_2"]


def test_perceive_merges_fixtures_and_located_in_the_current_pelvis_frame(cam_env):
    from agentic_humanoids.frames import Pose, make_robot_base
    from agentic_humanoids.perception.types import RobotState

    env, _, sim, cam, _ = cam_env
    p = env.perceiver
    pos = [1.0, 0.2, 0.9]
    p.add_located("located_1", pos, class_name="object", color_name="blue")

    def expect(pelvis):
        return make_robot_base(pelvis).inverse().apply(np.asarray(pos))

    g = env.perceive()
    ids = g.ids()
    assert "cube_red" in ids and "located_1" in ids and {"bucket_blue", "bucket_green", "bucket_red"} <= set(ids)
    assert np.allclose(g.get("located_1").centroid, expect(cam.frame.robot.pelvis_w), atol=1e-3)
    pelvis1 = Pose([0.3, -0.1, 0.78])  # the robot moved: the located object is re-expressed, not stale
    cam.frame.robot = RobotState(pelvis1, np.zeros(29))
    g1 = env.perceive()
    assert np.allclose(g1.get("located_1").centroid, expect(pelvis1), atol=1e-3)
    assert g1.get("located_1").distance_m == pytest.approx(float(np.hypot(*expect(pelvis1)[:2])), abs=1e-3)
    assert g1.get("located_1").reachable is True
    sim.attached = lambda: "located_1"  # held -> dropped
    assert "located_1" not in env.perceive().ids() and "located_1" not in p.located


def test_picked_located_object_is_forgotten(cam_env):
    env, seen, _, _, _ = cam_env
    assert env.locate("the green thing").ok
    pos = env.perceiver.world_target("located_1")["pos"]
    r = env.run_skill("pick_side_table", "located_1")
    assert r.ok and seen[-1].target.position == pytest.approx(pos)
    assert "located_1" not in env.perceiver.located
    again = env.run_skill("pick_side_table", "located_1")
    assert not again.ok and len(seen) == 1


def test_inspect_off_image_falls_back_to_the_frame_and_errors_are_structured(cam_env):
    env, _, _, _, vlm_calls = cam_env
    env.perceiver.add_located("located_1", [1.0, 0.0, 1.0])
    ok = env.inspect("located_1", "is it red?")
    assert ok.ok and ok.data["crop"] == "object"
    env.perceiver.add_located("located_2", [1.0, 0.0, 3.0])  # projects far above the image
    off = env.inspect("located_2", "is it there?")
    assert off.ok and off.data["crop"] == "frame_fallback" and "off the image" in off.data["crop_note"]
    assert env.perception_calls[-1]["crop_px"] == [0, 0, 64, 48]
    env.perceiver.add_located("located_3", [-1.0, 0.0, 1.0])  # behind the camera
    assert env.inspect("located_3", "?").data["crop_note"].startswith("the object is behind the camera")

    def broken(png, q):
        raise RuntimeError("vlm down")

    env.vlm = broken
    bad = env.inspect("located_1", "is it red?")
    assert not bad.ok and bad.error_code == "INTERNAL" and "vlm down" in bad.message
    assert len(vlm_calls) == 3


def test_crop_box_clamps_both_bounds():
    from agentic_humanoids.perception.tools import crop_box

    f = PerceptionFrame.synthetic_example()
    cfg = load_perception_config(["tools.inspect.min_crop_px=16", "tools.inspect.crop_margin_px=2"])
    left = crop_box(f, [1.0, 0.55, 1.0], 0.08, cfg)  # projects about 2 px left of the image: partly visible
    assert left is not None and left[0] == 0 and 0 < left[2] < 16
    assert crop_box(f, [1.0, 2.0, 1.0], 0.08, cfg) is None  # far off to the left: no overlap
    assert crop_box(f, [1.0, 2.0, 1.0], 0.08, load_perception_config(["tools.inspect.crop=frame"])) == [0, 0, 64, 48]


def test_locate_graspable_class_uses_the_tabletop_centre():
    from agentic_humanoids.perception.interop.grounders import HsvGrounder
    from agentic_humanoids.perception.localize_tabletop import synthetic_tabletop_frame
    from agentic_humanoids.perception.tools import locate

    cam = ["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5", "camera.cx=160", "camera.cy=120"]
    cfg = load_perception_config([*cam, "localize.min_pixels=10"])
    f = synthetic_tabletop_frame(3, cfg)
    gt = {o["object_id"]: np.asarray(o["pos_w"]) for o in f.extra["sim_gt"]["objects"]}
    g = HsvGrounder(open_px=0, min_area_px=10)
    r = locate(f, "the blue box", cfg, grounder=g)
    surf_cfg = load_perception_config([*cam, "localize.min_pixels=10", "tabletop.graspable_classes=[mug]"])
    surf = locate(f, "the blue box", surf_cfg, grounder=g)
    assert r["status"] == "ok" and r["point"] == "tabletop_centre" and r["yaw_rad"] is not None
    assert surf["point"] == "visible_surface_median" and surf["yaw_rad"] is None
    err_c = float(np.linalg.norm(np.asarray(r["position_w"]) - gt["box_blue"]))
    err_s = float(np.linalg.norm(np.asarray(surf["position_w"]) - gt["box_blue"]))
    print(f"locate box_blue: tabletop centre {1000 * err_c:.1f} mm, surface median {1000 * err_s:.1f} mm")
    assert err_c < err_s and err_c < 0.015
