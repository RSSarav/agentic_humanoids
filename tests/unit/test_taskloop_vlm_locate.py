"""Claude-vision locate (taskloop/perceive/vlm_locate.py, ``locate`` method ``claude``) and the VLM fallback of explore
step 0 (taskloop/steps.py ``_locate_retries`` / ``_c0``). No network, robot, GPU or model: a fake Claude that "sees"
the red pixels of the PNG it is sent, synthetic frames ray-cast through the same extrinsics chain, the colour grounder
(with a SAM stand-in that returns the red pixels inside the box prompt)."""

from __future__ import annotations

import asyncio
import io
import json
import math
import time

import numpy as np

from agentic_humanoids.common.events import EventEmitter, MemorySink
from agentic_humanoids.real.ask import LocalPerception, Primitives, grounder_for, synthetic_rgbd
from agentic_humanoids.schemas.ui_events import parse_event
from agentic_humanoids.taskloop import fakes
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.graph import SubtaskNode
from agentic_humanoids.taskloop.interfaces import NotFound, TargetObs
from agentic_humanoids.taskloop.loop_events import CLAUDE_BOX_COLOR, LoopEvents
from agentic_humanoids.taskloop.perceive import LivePerceiver, LowstateReader
from agentic_humanoids.taskloop.perceive.config import PerceiveConfig, VlmLocateCfg
from agentic_humanoids.taskloop.perceive.kinematics import BaseKinematics
from agentic_humanoids.taskloop.perceive.synthetic import Box, render_rgbd, table_scene
from agentic_humanoids.taskloop.perceive.vlm_locate import ClaudeBoxLocator, box_iou, grid_image, parse_box_reply
from agentic_humanoids.taskloop.steps import Steps

NOW = 1000.0
CUP = Box(lo=(0.41, -0.14, 0.75), hi=(0.49, -0.06, 0.87), rgb=(200, 30, 25))
CUP_CENTRE = (0.45, -0.10, 0.81)


def run(c):
    return asyncio.run(c)


def _red(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, int)
    return (rgb[..., 0] > 150) & (rgb[..., 1] < 80) & (rgb[..., 2] < 80)


class SeeingClaude:
    """``ask_image`` backend: decodes the PNG it gets, boxes the red pixels (in the SENT image's pixels), answers with
    ``label``; ``offset`` shifts the box (a wrong box); ``visible=False`` -> not visible."""

    def __init__(self, label: str = "certain", offset: tuple[float, float] = (0.0, 0.0), visible: bool = True) -> None:
        self.label, self.offset, self.visible, self.calls = label, offset, visible, []

    def ask_image(self, png, q, system=None, schema=None):
        from PIL import Image

        im = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
        self.calls.append({"q": q, "size": im.shape[:2], "schema": schema})
        ys, xs = np.nonzero(_red(im))
        if not self.visible or len(xs) == 0:
            return {"visible": False, "confidence": "certain", "reason": "only a table, no such object"}
        dx, dy = self.offset
        return {"visible": True, "box": [xs.min() + dx, ys.min() + dy, xs.max() + 1 + dx, ys.max() + 1 + dy],
                "point": [float(xs.mean() + dx), float(ys.mean() + dy)], "confidence": self.label, "reason": "red box on the table"}


class SamLikeGrounder:
    """The colour grounder for ``detect``, plus a SAM stand-in for ``segment``: the red pixels inside the box prompt."""

    name, use_sam = "hsv+sam-stand-in", True

    def __init__(self) -> None:
        self.g = grounder_for("hsv")
        self.boxes = []

    def ground(self, rgb, phrase):
        return self.g.ground(rgb, phrase)

    def _segmenter(self):
        outer = self

        class S:
            def segment(self, rgb, box, multimask=False):
                outer.boxes.append([float(v) for v in box])
                m = np.zeros(rgb.shape[:2], bool)
                x0, y0, x1, y1 = (int(round(v)) for v in box)
                m[y0:y1, x0:x1] = _red(rgb)[y0:y1, x0:x1]
                return m, 1.0

        return S()


def frame(w: int = 320, h: int = 240, boxes=(CUP,)):
    return render_rgbd(BaseKinematics(np.zeros(29), (0, 0, 0)), table_scene(list(boxes)), w=w, h=h, stamp=NOW - 0.1)


def perceiver(f, claude, grounder=None, pcfg=None, service=None):
    st = LowstateReader(lambda: {"q": np.zeros(29), "imu_rpy": [0, 0, 0], "stamp": NOW})
    pc = pcfg or PerceiveConfig()
    svc = service or LocalPerception(lambda: f, grounder or SamLikeGrounder())
    return LivePerceiver(svc, st, pcfg=pc, clock=lambda: NOW, vlm=None if claude is None else ClaudeBoxLocator(claude, pc.vlm_locate))


# ------------------------------------------------------------------------------------------------ contract helpers
def test_grid_image_and_parse_scale_back() -> None:
    png, s = grid_image(np.zeros((480, 640, 3), np.uint8), 320, 40)
    assert s == 0.5 and png[:4] == b"\x89PNG"
    r = parse_box_reply({"visible": True, "box": [10, 20, 50, 60], "point": [30, 40], "confidence": "certain", "reason": "x"}, 0.5, (640, 480))
    assert r["box"] == [20.0, 40.0, 100.0, 120.0] and r["point"] == [60.0, 80.0] and r["score"] == 0.6
    assert parse_box_reply({"visible": True, "box": [10, 20, 50, 60], "point": [300, 40], "confidence": "likely"}, 1.0, (640, 480))["point"] is None
    assert parse_box_reply({"visible": True, "box": "left", "confidence": "likely"}, 1.0, (64, 48))["error"].startswith("box 'left'")
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0


def test_segment_box_prompt_through_the_library() -> None:
    p = Primitives(synthetic_rgbd(), grounder_for("hsv"), {})
    s = p.call("segment", {"box": [60, 44, 100, 76]})   # through library.registry.call_entry (agent_parameters, required)
    assert s["det_id"] == "b1" and s["area_px"] == 320 and "error" not in s
    assert p.call("deproject", {"mask_id": s["mask_id"]})["distance_m"] == 0.7
    assert p.call("segment", {})["error"] == "give det_id or box"


# ------------------------------------------------------------------------------------------------ method claude
def test_claude_box_segment_3d_point_within_tolerance() -> None:
    f, claude, g = frame(), SeeingClaude("certain"), SamLikeGrounder()
    t = run(perceiver(f, claude, g).locate_rb("red box", method="claude"))
    assert isinstance(t, TargetObs), t
    assert t.method == "claude(box)+segment+deproject" and t.confidence == 0.6 and t.n_candidates == 1
    assert math.dist(t.point_rb, CUP_CENTRE) < 0.02, t.point_rb
    assert t.extents_m is not None and abs(t.extents_m[1] - 0.08) < 0.02 and abs(t.extents_m[2] - 0.12) < 0.025
    ev = t.evidence
    assert ev["claude"]["confidence"] == "certain" and ev["claude"]["reason"] == "red box on the table"
    assert ev["claude"]["mask_method"] == "SAM 2.1" and g.boxes and g.boxes[0] == ev["box"]   # SAM got Claude's box
    assert ev["vlm_iou"] > 0.8 and ev["vlm_disagree"] is False and ev["detector_score"] == 1.0
    assert [d.get("source") for d in ev["detections"]] == ["claude", "detector"] and ev["uv"] is not None
    assert len(claude.calls) == 1 and claude.calls[0]["size"] == (240, 320) and "grid lines every 80 px" in claude.calls[0]["q"]


def test_claude_box_downscaled_image_maps_back() -> None:
    f = frame(w=640, h=480)
    pc = PerceiveConfig(vlm_locate=VlmLocateCfg(image_max_side_px=320))
    claude = SeeingClaude("likely")
    t = run(perceiver(f, claude, pcfg=pc).locate_rb("red box", method="claude"))
    assert isinstance(t, TargetObs) and claude.calls[0]["size"] == (240, 320) and t.confidence == 0.3
    ys, xs = np.nonzero(_red(f["rgb"]))
    assert box_iou(t.evidence["box"], [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) > 0.85
    assert math.dist(t.point_rb, CUP_CENTRE) < 0.025


def test_old_service_without_box_prompt_falls_back_to_local_inner_box() -> None:
    f = frame()

    class OldService(LocalPerception):  # a perception server from before segment(box=...): det_id required
        def call(self, fid, tool, args, overrides=None):
            if tool == "segment" and "det_id" not in args:
                return {"error": "missing required argument det_id"}
            return super().call(fid, tool, args, overrides)

    svc = OldService(lambda: f, SamLikeGrounder())
    t = run(perceiver(f, SeeingClaude("certain"), service=svc).locate_rb("red box", method="claude"))
    assert isinstance(t, TargetObs) and t.evidence["claude"]["mask_method"].startswith("inner box, local")
    assert math.dist(t.point_rb, CUP_CENTRE) < 0.04, t.point_rb


def test_not_visible_timeout_and_failure_are_not_found() -> None:
    f = frame(boxes=())
    r = run(perceiver(f, SeeingClaude()).locate_rb("red box", method="claude"))
    assert isinstance(r, NotFound) and r.reason == "Claude: not visible (only a table, no such object)"
    assert r.evidence["claude"]["visible"] is False

    class Slow:
        def locate(self, rgb, phrase):
            time.sleep(2.0)
            return {"visible": True, "box": [1, 1, 50, 50], "confidence": "certain", "score": 0.6}

    p = perceiver(f, None, pcfg=PerceiveConfig(vlm_locate=VlmLocateCfg(timeout_s=0.2)))
    p.vlm = Slow()
    t0 = time.time()
    r = run(p.locate_rb("red box", method="claude"))
    assert isinstance(r, NotFound) and "no reply within 0.2 s" in r.reason and time.time() - t0 < 1.5

    class Broken:
        def ask_image(self, *a, **k):
            raise RuntimeError("claude not signed in")

    r = run(perceiver(f, Broken()).locate_rb("red box", method="claude"))
    assert isinstance(r, NotFound) and "Claude call failed: RuntimeError: claude not signed in" in r.reason
    assert isinstance(run(perceiver(f, None).locate_rb("red box", method="claude")), NotFound)   # no LLM configured


# ------------------------------------------------------------------------------------------------ C0 / fallback rule
def test_unsure_claude_is_settled_by_the_detectors_own_look_never_by_asking() -> None:
    st = Steps(perceiver(frame(), SeeingClaude("unsure")), None, None, None, None)
    r = run(st.locate(None, SubtaskNode(id="f", tool="locate"), {"object": "red box", "method": "claude"}))
    # Claude vision was unsure (below min_confidence): code looks again with the detector, which passes C0 by its own rule
    assert r.ok and r.gate.measured["resolved_by"] == "a second look on a fresh frame" and r.gate.measured["method"].startswith("detect")
    assert st.targets["red box"].method == "detect+segment+deproject" and not r.replan
    # the detector sees nothing either: still LOW_CONFIDENCE, with "another viewpoint" as the next step (no question)
    st2 = Steps(perceiver(frame(boxes=()), SeeingClaude("unsure")), None, None, None, None)
    r2 = run(st2.locate(None, SubtaskNode(id="f", tool="locate"), {"object": "red box", "method": "claude"}))
    assert not r2.ok and "red box" not in st2.targets and "ask" not in r2.failure.suggestion


def test_disagreeing_boxes_fail_c0_and_ask_nobody() -> None:
    # Claude boxes a patch of table 60 px left of the red box; the detector's best box is the red box: IoU 0
    st = Steps(perceiver(frame(), SeeingClaude("certain", offset=(-60, 0))), None, None, None, None)
    r = run(st.locate(None, SubtaskNode(id="f", tool="locate"), {"object": "red box", "method": "claude"}))
    assert not r.ok and r.failure.failure_code == "AMBIGUOUS" and not r.replan
    assert "disagree: IoU 0.0 < 0.3" in r.text and "red box" not in st.targets          # the detector alone does not settle it
    assert "explore" in r.failure.suggestion and "claude (second look)" in r.gate.measured["tried"]


def test_fallback_runs_once_after_the_detector_misses() -> None:
    found = TargetObs(phrase="bottle", point_rb=(0.45, 0.0, 0.8), confidence=0.6, frame_id="c", stamp=time.time(),
                      method="claude(box)+segment+deproject")  # fmt: skip
    per = fakes.FakePerceiver({"bottle": [None, None, None, found]})
    sink = MemorySink()
    st = Steps(per, None, None, None, None, events=LoopEvents(EventEmitter(sink, "r")))
    r = run(st.locate(None, SubtaskNode(id="f", tool="locate"), {"object": "bottle"}))
    assert r.ok, r.text
    assert [(c["method"], c["min_score"]) for c in per.calls if c["tool"] == "locate_rb"] == [
        (None, None), (None, 0.09), ("colour", 0.09), ("claude", None)]
    loc = [e for e in sink.events if e.kind == "skill_stage" and e.stage == "localize"]
    assert loc[-1].status == "ok" and "by claude(box)+segment+deproject" in loc[-1].summary
    # switched off: no Claude call
    per2 = fakes.FakePerceiver({"bottle": [None]})
    cfg = TaskloopConfig()
    cfg = cfg.model_copy(update={"perception": cfg.perception.model_copy(update={"vlm_fallback": False})})
    st2 = Steps(per2, None, None, None, None, cfg=cfg)
    run(st2.locate(None, SubtaskNode(id="f", tool="locate"), {"object": "bottle"}))
    assert all(c["method"] != "claude" for c in per2.calls if c["tool"] == "locate_rb")
    # explicit method=claude: one call, no retries
    per3 = fakes.FakePerceiver({"bottle": [None]})
    run(Steps(per3, None, None, None, None).locate(None, SubtaskNode(id="f", tool="locate"), {"object": "bottle", "method": "claude"}))
    assert [c["method"] for c in per3.calls if c["tool"] == "locate_rb"] == ["claude"]


def test_weak_detector_candidate_kept_when_claude_sees_nothing() -> None:
    weak = TargetObs(phrase="bottle", point_rb=(0.45, 0.0, 0.8), confidence=0.11, frame_id="d", stamp=time.time())
    per = fakes.FakePerceiver({"bottle": [weak, None]})
    st = Steps(per, None, None, None, None)
    r = run(st.locate(None, SubtaskNode(id="f", tool="locate"), {"object": "bottle"}))
    assert [c["method"] for c in per.calls if c["tool"] == "locate_rb"] == [None, "claude", None]   # + one second look
    assert not r.ok and r.failure.failure_code == "LOW_CONFIDENCE" and not r.replan   # not guessed, nobody asked
    assert "explore" in r.failure.suggestion


# ------------------------------------------------------------------------------------------------ chat card
def test_chat_card_shows_claude_box_and_reason(tmp_path) -> None:
    f = frame()
    p = perceiver(f, SeeingClaude("likely"))
    p.run_dir = tmp_path
    t = run(p.locate_rb("red box", method="claude"))
    sink = MemorySink()
    LoopEvents(EventEmitter(sink, "r")).perception("c", "locate", t, True)
    evs = [parse_event(json.dumps(e.model_dump(mode="json"))) for e in sink.events]
    cam = [e for e in evs if e.kind == "sensor_call"][0]
    ov = cam.media[0].overlays
    cl = [o for o in ov if o.source == "claude"]
    assert len(cl) == 1 and cl[0].color == CLAUDE_BOX_COLOR and "(chosen)" in cl[0].label and "likely" in cl[0].label
    assert any(o.source == "detector" for o in ov) and any(o.type == "point" for o in ov)
    assert "Claude (likely): red box on the table" in cam.media[0].caption
    assert cam.values["claude_confidence"] == "likely" and cam.values["vlm_iou"] > 0.8
    assert (tmp_path / t.evidence["image"]).exists()
