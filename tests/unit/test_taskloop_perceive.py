"""Track P of the task loop (src/agentic_humanoids/taskloop/perceive): robot_base kinematics, LivePerceiver (fresh frames,
current joints, extents, KnowNo), LowstateReader, the C0 / C1 / C2 gates (HERO, R11, R13) and the explore executor.
No robot, camera, GPU or LLM: synthetic frames ray-cast through the same extrinsics chain, fakes for the rest."""

from __future__ import annotations

import asyncio
import json
import math

import numpy as np
import pytest

from agentic_humanoids.real.ask import LocalPerception, grounder_for
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.fakes import FakeExecutor, FakeMotionGenerator, FakePerceiver, FakeStateReader, FakeUserAsker
from agentic_humanoids.taskloop.interfaces import (ExploreMove, GateLog, LocationHypothesis, NotFound, Perceiver, RobotStateObs,
                                                   StateReader, TargetObs, Vote)  # fmt: skip
from agentic_humanoids.taskloop.perceive import (ClaudeHypothesisRanker, ExploreSession, LivePerceiver, LowstateReader, PalmVerifier,
                                                 ambiguity_question, check_stance, check_target, handle_explore_tool, hands_from_suite,
                                                 load_perceive_config, npz_lowstate_source)  # fmt: skip
from agentic_humanoids.taskloop.perceive.kinematics import BaseKinematics, rpy_to_mat
from agentic_humanoids.taskloop.perceive.synthetic import Box, render_rgbd, table_scene

NOW = 1000.0
J = {n: i for i, n in enumerate(G1_JOINT_NAMES)}


def run(c):
    return asyncio.run(c)


def q_with(**angles: float) -> np.ndarray:
    q = np.zeros(29)
    for k, v in angles.items():
        q[J[f"{k}_joint"]] = v
    return q


def squat(depth: float = 0.5) -> np.ndarray:
    """Hips / knees / ankles bent symmetrically (pelvis lower, torso upright)."""
    return q_with(left_hip_pitch=-depth, right_hip_pitch=-depth, left_knee=2 * depth, right_knee=2 * depth,
                  left_ankle_pitch=-depth, right_ankle_pitch=-depth)  # fmt: skip


def perceiver_for(frames, q, rpy=(0.0, 0.0, 0.0), state_stamp=NOW, now=NOW, cfg=None, pcfg=None, ranker=None):
    """LivePerceiver over a list of synthetic frames (one per snapshot, the last repeats) and a fixed state."""
    seq = list(frames)

    def cam():
        return seq.pop(0) if len(seq) > 1 else seq[0]

    st = LowstateReader(lambda: {"q": np.asarray(q), "imu_rpy": list(rpy), "stamp": state_stamp})
    return LivePerceiver(LocalPerception(cam, grounder_for("hsv")), st, cfg=cfg, pcfg=pcfg, ranker=ranker, clock=lambda: now)


RED = (200, 30, 25)
CUP = Box(lo=(0.41, -0.14, 0.75), hi=(0.49, -0.06, 0.87), rgb=RED)
CUP_CENTRE = (0.45, -0.10, 0.81)


# ------------------------------------------------------------------------------------------------ kinematics
def test_camera_matches_hse_chain_and_follows_waist() -> None:
    from agentic_humanoids.perception.interop.extrinsics import hse_head_cam_in_pelvis

    for waist in ((0.0, 0.0, 0.0), (0.4, 0.0, 0.0), (0.0, 0.1, 0.15)):
        q = q_with(waist_yaw=waist[0], waist_roll=waist[1], waist_pitch=waist[2])
        k = BaseKinematics(q, (0.0, 0.0, 0.0))
        theirs = hse_head_cam_in_pelvis(waist)[:3, 3] + [0.0, 0.0, k.pelvis_height_m]
        assert np.linalg.norm(k.camera_pose().pos - theirs) < 0.004  # their pitch pivot height differs by 1 cm (doc'd)


def test_squat_lowers_pelvis_and_keeps_soles_on_floor() -> None:
    from agentic_humanoids.adapter.fk import foot_sole_height

    k0, k1 = BaseKinematics(np.zeros(29), (0, 0, 0)), BaseKinematics(squat(0.5), (0, 0, 0))
    assert k1.pelvis_height_m < k0.pelvis_height_m - 0.07  # measured 7.8 cm for 0.5 rad
    from agentic_humanoids.frames import mat_to_quat

    h = foot_sole_height(squat(0.5)[None], np.array([[0, 0, k1.pelvis_height_m]]), mat_to_quat(np.eye(3))[None])
    assert abs(min(h["left"][0], h["right"][0])) < 1e-9


def test_imu_yaw_is_dropped_roll_pitch_kept() -> None:
    a, b = BaseKinematics(np.zeros(29), (0.0, 0.0, 0.0)), BaseKinematics(np.zeros(29), (0.0, 0.0, 1.2))
    assert np.allclose(a.camera_pose().pos, b.camera_pose().pos)
    c = BaseKinematics(np.zeros(29), (0.0, math.radians(5), 0.0))
    assert c.camera_pose().pos[0] > a.camera_pose().pos[0] + 0.02
    assert np.allclose(rpy_to_mat(0.1, 0.2, 0.0)[2, :], rpy_to_mat(0.1, 0.2, 0.7)[2, :])


def test_inspire_palm_is_further_than_rubber_hand() -> None:
    q = q_with(right_shoulder_pitch=-0.6, right_elbow=0.2)
    k, kr = BaseKinematics(q, (0, 0, 0)), BaseKinematics(q, (0, 0, 0), palm_from="rubber")
    w = k.body("right_wrist_yaw_link").pos
    assert math.dist(k.palm("right"), w) == pytest.approx(math.hypot(0.1611, 0.012296, 0.000368), abs=1e-6)
    assert math.dist(kr.palm("right"), w) < math.dist(k.palm("right"), w)


# ------------------------------------------------------------------------------------------------ state reader
def test_lowstate_reader_quat_npz_and_protocol(tmp_path) -> None:
    from agentic_humanoids.frames import mat_to_quat

    quat = mat_to_quat(rpy_to_mat(0.02, -0.03, 0.5))
    r = LowstateReader(lambda: {"q": np.zeros(29), "imu_quat": quat}, clock=lambda: 7.0)
    s = run(r.read())
    assert isinstance(r, StateReader) and s.stamp == 7.0
    assert s.imu_rpy_rad == pytest.approx((0.02, -0.03, 0.5), abs=1e-9) and s.base_yaw_rad == pytest.approx(0.5)
    assert set(s.palm_rb) == {"left", "right"}
    p = tmp_path / "lowstate.npz"
    np.savez(p, q=squat(0.3), dq=np.zeros(29), imu_quat_wxyz=[1.0, 0, 0, 0], imu_rpy=[0, 0, 0])
    s2 = run(LowstateReader(npz_lowstate_source(p)).read())
    assert s2.q[J["left_knee_joint"]] == pytest.approx(0.6) and s2.source.startswith("lowstate.npz")
    with pytest.raises(ValueError, match="IMU"):
        run(LowstateReader(lambda: {"q": np.zeros(29)}).read())


def test_hands_from_suite_order() -> None:
    from agentic_humanoids.perception.sensors.registry import SensorContext, SensorSuite
    from agentic_humanoids.real.gripper import DEFAULTS, FakeModbus, InspireHand

    suite = SensorSuite(SensorContext(mode="real", real={"hands": {h: InspireHand(FakeModbus(), DEFAULTS) for h in ("left", "right")}}))
    s = run(LowstateReader(lambda: {"q": np.zeros(29), "imu_rpy": [0, 0, 0]}, hands=hands_from_suite(suite)).read())
    assert len(s.hand_force_n["right"]) == 6 and len(s.hand_angles["left"]) == 6


# ------------------------------------------------------------------------------------------------ locate
@pytest.mark.parametrize("q,rpy", [(np.zeros(29), (0, 0, 0)), (q_with(waist_yaw=-0.25), (0, 0, 0)), (squat(0.35), (0, 0.03, 0.4)),
                                   (q_with(waist_pitch=0.2), (0.01, 0, 0))])  # fmt: skip
def test_locate_round_trip_uses_current_joints(q, rpy) -> None:
    f = render_rgbd(BaseKinematics(q, rpy), table_scene([CUP]), w=320, h=240, stamp=NOW - 0.1)
    t = run(perceiver_for([f], q, rpy).locate_rb("red box"))
    assert isinstance(t, TargetObs), t
    assert math.dist(t.point_rb, CUP_CENTRE) < 0.02
    assert t.extents_m is not None and abs(t.extents_m[1] - 0.08) < 0.02 and abs(t.extents_m[2] - 0.12) < 0.025
    assert t.n_candidates == 1 and not t.evidence["ambiguous"] and t.evidence["frame_age_s"] == pytest.approx(0.1)


def test_locate_with_wrong_joints_misplaces_the_object() -> None:
    """The waist angle the frame was taken with matters: a state 0.3 rad off moves the point by > 10 cm."""
    q = q_with(waist_yaw=0.3)
    f = render_rgbd(BaseKinematics(q, (0, 0, 0)), table_scene([CUP]), w=320, h=240, stamp=NOW)
    t = run(perceiver_for([f], np.zeros(29)).locate_rb("red box"))
    assert isinstance(t, TargetObs) and math.dist(t.point_rb, CUP_CENTRE) > 0.10


def test_surface_point_option_and_standoff_from_extents() -> None:
    from agentic_humanoids.taskloop.interfaces import standoff_m
    from agentic_humanoids.taskloop.perceive.config import PerceiveConfig

    f = render_rgbd(BaseKinematics(np.zeros(29), (0, 0, 0)), table_scene([CUP]), w=320, h=240, stamp=NOW)
    pc = PerceiveConfig().model_copy(update={"locate": PerceiveConfig().locate.model_copy(update={"point": "surface"})})
    t = run(perceiver_for([f], np.zeros(29), pcfg=pc).locate_rb("red box"))
    assert t.point_rb[0] < CUP_CENTRE[0]  # the visible surface is in front of the centre
    s = standoff_m(t.extents_m[0], "power", TaskloopConfig())
    assert 0.06 <= s <= 0.08  # 8 cm deep cup: 4 cm half-depth + 3 cm clearance


def test_wide_thin_object_centre_is_not_pushed_behind_it() -> None:
    """Review fix: a 30 cm wide, 5 cm deep box seen from above keeps its measured depth (centre within 2 cm)."""
    box = Box(lo=(0.43, -0.25, 0.75), hi=(0.48, 0.05, 0.85), rgb=RED)
    f = render_rgbd(BaseKinematics(np.zeros(29), (0, 0, 0)), table_scene([box]), w=320, h=240, stamp=NOW)
    t = run(perceiver_for([f], np.zeros(29)).locate_rb("red box"))
    assert isinstance(t, TargetObs)
    assert math.dist(t.point_rb, (0.455, -0.10, 0.80)) < 0.02 and t.extents_m[0] < 0.08


def test_stale_unknown_time_and_skewed_state_are_refused() -> None:
    k = BaseKinematics(np.zeros(29), (0, 0, 0))
    f = render_rgbd(k, table_scene([CUP]), stamp=NOW - 3.0)
    r = run(perceiver_for([f], np.zeros(29)).locate_rb("red box"))
    assert isinstance(r, NotFound) and "old" in r.reason and r.frame_id
    f2 = render_rgbd(k, table_scene([CUP]), stamp=NOW) | {"received": None, "stamp": "synthetic"}
    assert "no arrival time" in run(perceiver_for([f2], np.zeros(29)).locate_rb("red box")).reason
    f3 = render_rgbd(k, table_scene([CUP]), stamp=NOW)
    assert "joint state" in run(perceiver_for([f3], np.zeros(29), state_stamp=NOW - 30).locate_rb("red box")).reason

    def boom():
        raise RuntimeError("ssh down")

    p = LivePerceiver(LocalPerception(lambda: f3, grounder_for("hsv")), LowstateReader(boom), clock=lambda: NOW)
    assert "joint state unavailable: RuntimeError: ssh down" in run(p.locate_rb("red box")).reason
    assert "unknown method" in run(p.locate_rb("red box", method="lidar")).reason


def test_future_frame_moving_robot_and_read_timeouts_are_refused() -> None:
    """Review fixes: a frame stamped in the future, a skewed state while moving, and hung state reads."""
    from agentic_humanoids.taskloop.perceive.config import PerceiveConfig

    k = BaseKinematics(np.zeros(29), (0, 0, 0))
    fut = render_rgbd(k, table_scene([CUP]), stamp=NOW + 3.0)
    r = run(perceiver_for([fut], np.zeros(29), state_stamp=NOW + 3.0).locate_rb("red box"))
    assert isinstance(r, NotFound) and "in the future" in r.reason
    f = render_rgbd(k, table_scene([CUP]), stamp=NOW)
    moving = LowstateReader(lambda: {"q": np.zeros(29), "dq": np.full(29, 0.5), "imu_rpy": [0, 0, 0], "stamp": NOW - 1.0})
    r2 = run(LivePerceiver(LocalPerception(lambda: f, grounder_for("hsv")), moving, clock=lambda: NOW).locate_rb("red box"))
    assert isinstance(r2, NotFound) and "robot moving" in r2.reason
    still = LowstateReader(lambda: {"q": np.zeros(29), "dq": np.zeros(29), "imu_rpy": [0, 0, 0], "stamp": NOW - 1.0})
    assert isinstance(run(LivePerceiver(LocalPerception(lambda: f, grounder_for("hsv")), still, clock=lambda: NOW).locate_rb("red box")), TargetObs)

    async def hang():
        await asyncio.sleep(10)

    pc = PerceiveConfig()
    pc = pc.model_copy(update={"state": pc.state.model_copy(update={"read_timeout_s": 0.05, "hands_timeout_s": 0.05})})
    with pytest.raises(RuntimeError, match="lowstate read timed out"):
        run(LowstateReader(hang, pcfg=pc).read())
    # a hung or faulted hand read degrades the state (hands unknown), never the joints / IMU the camera pose needs
    hr = LowstateReader(lambda: {"q": np.zeros(29), "imu_rpy": [0, 0, 0]}, hands=hang, pcfg=pc)
    s = run(hr.read())
    assert s.hand_force_n == {} and s.hand_angles == {} and len(s.q) == 29
    assert "hand sensor read timed out" in hr.last_hands_error and "hands unknown" in s.source

    def fault():
        raise RuntimeError("hand sensors SENSOR_FAULT")

    fr = LowstateReader(lambda: {"q": np.zeros(29), "imu_rpy": [0, 0, 0]}, hands=fault, pcfg=pc)
    s = run(fr.read())
    assert s.hand_force_n == {} and "SENSOR_FAULT" in fr.last_hands_error and s.palm_rb["right"] is not None
    p = LivePerceiver(LocalPerception(lambda: f, grounder_for("hsv")), LowstateReader(hang, pcfg=pc), clock=lambda: NOW)
    assert "timed out" in run(p.locate_rb("red box")).reason
    g, res = run(PalmVerifier(LowstateReader(hang, pcfg=pc), FakePerceiver()).verify("right", phrase="cup"))
    assert res is None and g.failure_code == "STATE_UNAVAILABLE"


def test_knowno_two_similar_candidates_are_ambiguous() -> None:
    other = Box(lo=(0.41, 0.16, 0.75), hi=(0.49, 0.24, 0.87), rgb=RED)
    f = render_rgbd(BaseKinematics(np.zeros(29), (0, 0, 0)), table_scene([CUP, other]), w=320, h=240, stamp=NOW)
    t = run(perceiver_for([f], np.zeros(29)).locate_rb("red box"))
    assert isinstance(t, TargetObs) and t.n_candidates == 2 and t.evidence["ambiguous"]
    g = check_target(t, TaskloopConfig(), now=NOW)
    assert not g.passed and g.failure_code == "AMBIGUOUS"
    q, opts = ambiguity_question(t)
    assert "2 possible" in q and len(opts) == 3 and opts[-1] == "none of these"
    assert any("left" in o for o in opts[:2]) and any("right" in o for o in opts[:2])


class _FakeService:
    """Scripted detect / segment / deproject service (duplicates, low scores, far depth)."""

    def __init__(self, dets, frame):
        self.dets, self.frame = dets, frame

    def snapshot(self):
        return "s1", self.frame

    def call(self, fid, tool, args, overrides=None):
        if tool == "detect":
            thr = (overrides or {}).get("min_score", 0.3)
            ds = [d for d in self.dets if d["score"] >= thr]
            return {"detections": [{"det_id": f"d{i}", "score": d["score"], "box": [0, 0, 1, 1]} for i, d in enumerate(ds)], "n": len(ds)}
        i = int(args.get("det_id", args.get("mask_id", "x0"))[1:])
        d = [d for d in self.dets if d["score"] >= 0][i]
        if tool == "segment":
            return {"mask_id": f"m{i}", "_masks": {f"m{i}": d["mask"]}}
        return {"xyz_cam_m": d["xyz"], "distance_m": float(np.linalg.norm(d["xyz"])), "depth_valid_frac": 1.0}


def test_duplicates_merge_low_score_and_workspace_rejection() -> None:
    frame = render_rgbd(BaseKinematics(np.zeros(29), (0, 0, 0)), table_scene([CUP]), stamp=NOW)
    mask = (frame["rgb"][..., 0] == 200) & (frame["rgb"][..., 1] == 30)
    xyz = [0.0, 0.0, 0.5]
    st = LowstateReader(lambda: {"q": np.zeros(29), "imu_rpy": [0, 0, 0], "stamp": NOW})
    dup = _FakeService([{"score": 0.8, "mask": mask, "xyz": xyz}, {"score": 0.75, "mask": mask, "xyz": xyz}], frame)
    t = run(LivePerceiver(dup, st, clock=lambda: NOW).locate_rb("cup"))
    assert isinstance(t, TargetObs) and t.n_candidates == 1 and t.second_score is None  # one object, two boxes
    weak = _FakeService([{"score": 0.1, "mask": mask, "xyz": xyz}], frame)
    p = LivePerceiver(weak, st, clock=lambda: NOW)
    r = run(p.locate_rb("cup"))
    assert isinstance(r, NotFound) and r.best_score == 0.1 and "0.1" in r.reason
    assert isinstance(run(p.locate_rb("cup", min_score=0.09)), TargetObs)  # explore step 0 lowers the threshold
    far = _FakeService([{"score": 0.9, "mask": np.zeros_like(mask), "xyz": [0.0, 0.0, 9.0]}], frame)
    r2 = run(LivePerceiver(far, st, clock=lambda: NOW).locate_rb("cup"))
    assert isinstance(r2, NotFound) and "workspace" in r2.reason


def test_colour_method_path() -> None:
    f = render_rgbd(BaseKinematics(np.zeros(29), (0, 0, 0)), table_scene([CUP]), w=320, h=240, stamp=NOW)
    t = run(perceiver_for([f], np.zeros(29)).locate_rb("red box", method="colour"))
    assert isinstance(t, TargetObs) and t.method.startswith("locate(colour)") and math.dist(t.point_rb, CUP_CENTRE) < 0.02


def test_visual_diff_and_hypotheses_image_only_first_look() -> None:
    k = BaseKinematics(np.zeros(29), (0, 0, 0))
    empty, seen = render_rgbd(k, table_scene([]), stamp=NOW), render_rgbd(k, table_scene([CUP]), stamp=NOW)

    class Backend:
        def __init__(self):
            self.calls = []

        def ask_image(self, png, q, system=None, schema=None):
            self.calls.append(("image", q))
            return {"hypotheses": [{"where": "left table", "reason": "r", "likelihood": 0.5, "suggested": {"kind": "turn", "magnitude": 20}}]}

        def ask_text(self, system, q):
            self.calls.append(("text", q))
            return json.dumps({"hypotheses": [{"where": "floor", "reason": "r", "likelihood": 0.9}]}), {}

    b = Backend()
    p = perceiver_for([empty, empty, seen], np.zeros(29), ranker=ClaudeHypothesisRanker(b))
    assert isinstance(p, Perceiver)
    r1 = run(p.locate_rb("red box"))
    assert isinstance(r1, NotFound)
    h1 = run(p.hypotheses("red box", []))
    h2 = run(p.hypotheses("red box", []))
    assert [c[0] for c in b.calls] == ["image", "text"] and h1[0].suggested.magnitude == 20 and h2[0].where == "floor"
    r2 = run(p.locate_rb("red box"))
    assert isinstance(r2, TargetObs)
    d = run(p.visual_diff(r1.frame_id, r2.frame_id))
    assert "red box: not found -> seen" in d and "% of pixels" in d


# ------------------------------------------------------------------------------------------------ gates
def test_c2_verify_with_fk_palm_and_gate_log(tmp_path) -> None:
    q = q_with(right_shoulder_pitch=-0.8, right_elbow=0.3)
    palm = BaseKinematics(q, (0, 0, 0)).palm("right")
    reader = LowstateReader(lambda: {"q": q, "imu_rpy": [0, 0, 0], "stamp": NOW})
    log = GateLog(tmp_path / "gate_verdicts.jsonl")
    tgt = TargetObs(phrase="cup", point_rb=(palm[0] + 0.05, palm[1], palm[2]), confidence=0.9, frame_id="f", stamp=NOW)
    v = PalmVerifier(reader, FakePerceiver(script={"cup": [tgt]}), log=log, clock=lambda: NOW)
    g, r = run(v.verify("right", phrase="cup", node_id="reach", secondary=[Vote(source="claude_image", sensor_kind="vlm", passed=True)]))
    assert not g.passed and r.decision == "ik_correct" and g.failure_code == "HERO_IK_CORRECT"
    assert r.shift_rb[0] == pytest.approx(0.08, abs=1e-6)  # -1.6 x (-0.05)
    rows = log.read()
    assert rows[-1]["gate_id"] == "C2_pregrasp" and rows[-1]["measured"]["error_m"] == 0.05 and rows[-1]["threshold"]["ik_max_m"] == 0.1
    ok = TargetObs(phrase="cup", point_rb=palm, confidence=0.9, frame_id="f", stamp=NOW)
    g2, r2 = run(PalmVerifier(reader, FakePerceiver(script={"cup": [ok]}), clock=lambda: NOW).verify("right", phrase="cup"))
    assert g2.passed and r2.decision == "pass"


def test_c2_fallback_target_and_refusal() -> None:
    pre = RobotStateObs(stamp=NOW - 3, q=[0.0] * 29)
    near = TargetObs(phrase="cup", point_rb=(0.37, -0.2, 0.9), confidence=0.9, frame_id="f", stamp=NOW - 3)  # palm 0.30 + standoff 0.07
    v = PalmVerifier(FakeStateReader(), FakePerceiver(), clock=lambda: NOW)  # re-locate fails (hand hides the cup)
    g, r = run(v.verify("right", phrase="cup", target=near, standoff_m=0.07, pre_state=pre))
    assert g.passed and r is not None and g.measured["target_source"].startswith("pre-motion target (3 s old")
    # a fallback target never drives a correction
    off = near.model_copy(update={"point_rb": (0.42, -0.2, 0.9)})
    g1, r1 = run(v.verify("right", phrase="cup", target=off, standoff_m=0.07, pre_state=pre))
    assert r1 is None and g1.failure_code == "FALLBACK_TARGET_ONLY" and not g1.passed
    # too old, no pre-motion state, or the base moved: not used at all
    g2, r2 = run(PalmVerifier(FakeStateReader(), FakePerceiver(), clock=lambda: NOW + 100).verify("right", phrase="cup", target=near, pre_state=pre))
    assert r2 is None and g2.failure_code == "TARGET_NOT_REPERCEIVED" and not g2.passed
    g3, r3 = run(v.verify("right", phrase="cup", target=near, standoff_m=0.07))
    assert r3 is None and "no pre-motion state" in g3.explanation
    turned = pre.model_copy(update={"base_yaw_rad": 0.3})
    g4, r4 = run(v.verify("right", phrase="cup", target=near, standoff_m=0.07, pre_state=turned))
    assert r4 is None and "base moved" in g4.explanation


def test_c2_palm_at_the_standoff_passes() -> None:
    """Review fix: C2 compares the palm with centre - standoff x approach, not with the object centre."""
    from agentic_humanoids.taskloop.interfaces import standoff_m

    cfg = TaskloopConfig()
    so = standoff_m(0.08, "power", cfg)
    centre = (0.30 + so, -0.2, 0.9)  # the fake right palm is at (0.30, -0.2, 0.9)
    t = TargetObs(phrase="cup", point_rb=centre, confidence=0.9, frame_id="f", stamp=NOW)
    g, r = run(PalmVerifier(FakeStateReader(), FakePerceiver(script={"cup": [t]}), clock=lambda: NOW).verify("right", phrase="cup", standoff_m=so))
    assert g.passed and r.decision == "pass" and r.norm_m < 1e-9
    assert g.measured["centre_rb"][0] == pytest.approx(centre[0], abs=1e-3) and g.measured["goal_rb"][0] == pytest.approx(0.30, abs=1e-3)
    # without the standoff the same palm would wrongly be pushed into the object
    g0, r0 = run(PalmVerifier(FakeStateReader(), FakePerceiver(script={"cup": [t]}), clock=lambda: NOW).verify("right", phrase="cup"))
    assert not g0.passed and r0.shift_rb[0] > 0


def test_r11_vlm_pass_cannot_override_geometric_fail_and_c1() -> None:
    t = TargetObs(phrase="cup", point_rb=(0.42, -0.2, 0.9), confidence=0.9, frame_id="f", stamp=NOW)  # 12 cm from the fake palm
    g, r = run(PalmVerifier(FakeStateReader(), FakePerceiver(script={"cup": [t]}), clock=lambda: NOW).verify(
        "right", phrase="cup", secondary=[Vote(source="claude_image", sensor_kind="vlm", passed=True)]))
    assert not g.passed and r.decision == "regenerate"
    far = t.model_copy(update={"point_rb": (0.9, 0.0, 0.8)})
    assert check_stance(far, TaskloopConfig()).failure_code == "OUTSIDE_STANCE_BAND"
    assert check_stance(t.model_copy(update={"point_rb": (0.4, 0.0, 0.8)}), TaskloopConfig()).passed


# ------------------------------------------------------------------------------------------------ explore
CUP_OBS = TargetObs(phrase="cup", point_rb=(0.5, 0.2, 0.8), confidence=0.8, frame_id="f9", stamp=0.0)


def hyp(kind: str, mag: float, p: float = 0.7) -> LocationHypothesis:
    return LocationHypothesis(where=f"{kind} {mag}", reason="", likelihood=p, suggested=ExploreMove(kind=kind, magnitude=mag))


def test_explore_caps_moves_and_displacement() -> None:
    cfg = TaskloopConfig()
    per = FakePerceiver(hypotheses=[hyp("back", 0.5)])
    gen, ex, ask = FakeMotionGenerator(), FakeExecutor(), FakeUserAsker(["on the shelf"])
    out = run(ExploreSession("cup", per, gen, ex, cfg=cfg, asker=ask).run())
    assert out.stop == "escalated" and out.moves_used == 4 and out.displacement_m == pytest.approx(2.0)
    assert len(ex.calls) == 4 and all(c["moves_robot"] for c in ex.calls) and out.answer == "on the shelf"
    assert "no suggested move within the caps" in out.steps[-1].visual_diff
    turns = run(ExploreSession("cup", FakePerceiver(hypotheses=[hyp("turn", -35)]), FakeMotionGenerator(), FakeExecutor()).run())
    assert turns.moves_used == cfg.explore.max_moves and turns.displacement_m == 0.0 and turns.stop == "escalated"


def test_explore_rejection_export_failure_and_infeasible_stop() -> None:
    h = [hyp("turn", 40)]
    rej = run(ExploreSession("cup", FakePerceiver(hypotheses=h), FakeMotionGenerator(), FakeExecutor(answers=[False])).run())
    assert rej.stop == "rejected" and rej.moves_used == 0
    ex = FakeExecutor()
    bad = run(ExploreSession("cup", FakePerceiver(hypotheses=h), FakeMotionGenerator(checks_ok=False), ex).run())
    assert bad.stop == "escalated" and ex.calls[0]["card"] is False and "export_refused" in bad.steps[-2].visual_diff
    g = FakeMotionGenerator(feasible=False)
    inf = run(ExploreSession("cup", FakePerceiver(hypotheses=h), g, FakeExecutor()).run())
    assert "INFEASIBLE" in inf.steps[-2].visual_diff and [c["tool"] for c in g.calls] == ["feasibility"]


def test_explore_rejection_or_breach_ends_the_session() -> None:
    """Review fix: after a rejected card or a monitor breach no later explore call generates or streams anything."""
    from agentic_humanoids.taskloop.interfaces import MonitorBreach

    a = {"object": "cup", "hypotheses": [{"where": "behind me", "reason": "came from there", "likelihood": 0.6}],
         "move": {"kind": "turn", "magnitude": 30}}
    # reject, then another tool call
    ex = FakeExecutor(answers=[False]); g = FakeMotionGenerator()
    s = ExploreSession("cup", FakePerceiver(), g, ex)
    assert run(handle_explore_tool(s, a)).stop == "rejected" and len(ex.calls) == 1
    n_gen = len(g.calls)
    o = run(handle_explore_tool(s, a))
    assert o.stop == "rejected" and len(ex.calls) == 1 and o.moves_used == 0 and len(g.calls) == n_gen
    assert o.steps[-1].visual_diff.startswith("REFUSED: explore session is rejected")
    # tilt breach, then another tool call
    ex = FakeExecutor(breach=MonitorBreach(monitor="tilt", value=15.0, threshold=12.0, t_s=1.0))
    s = ExploreSession("cup", FakePerceiver(), FakeMotionGenerator(), ex)
    assert run(handle_explore_tool(s, a)).stop == "stopped" and len(ex.calls) == 1
    assert run(handle_explore_tool(s, a)).stop == "stopped" and len(ex.calls) == 1
    # reject, then an invalid call, then a valid call
    ex = FakeExecutor(answers=[False])
    s = ExploreSession("cup", FakePerceiver(), FakeMotionGenerator(), ex)
    run(handle_explore_tool(s, a))
    assert run(handle_explore_tool(s, {"object": "cup"})).steps[-1].visual_diff.startswith("invalid call") and s.stop == "rejected"
    assert run(handle_explore_tool(s, a)).stop == "rejected" and len(ex.calls) == 1


def test_explore_specs_walk_level_and_look_lower() -> None:
    s = ExploreSession("cup", FakePerceiver(script={"cup": [CUP_OBS]}), FakeMotionGenerator(), FakeExecutor())
    st = run(s.move(ExploreMove(kind="walk", magnitude=1.2), [hyp("walk", 1.2)]))
    assert st.level == 3 and isinstance(st.result, TargetObs) and s.stop == "found"
    spec = s.spec_for(ExploreMove(kind="look_lower", magnitude=0.2))
    assert spec.walk is None and spec.kind == "explore" and "knees and hips" in spec.text and "20 cm" in spec.text
    assert s.spec_for(ExploreMove(kind="turn", magnitude=-75)).walk.dyaw_deg == -75


def test_explore_tool_call_and_gate_log(tmp_path) -> None:
    log = GateLog(tmp_path / "g.jsonl")
    s = ExploreSession("cup", FakePerceiver(script={"cup": [None, None, None, CUP_OBS]}), FakeMotionGenerator(), FakeExecutor(), log=log)
    a = {"object": "cup", "hypotheses": [{"where": "behind me", "reason": "came from there", "likelihood": 0.6}],
         "move": {"kind": "turn", "magnitude": 90}}
    o1 = run(handle_explore_tool(s, a))
    assert o1.stop == "running" and o1.moves_used == 1
    o2 = run(handle_explore_tool(s, a | {"move": {"kind": "turn", "magnitude": 90}}))
    assert o2.stop == "found" and o2.found.frame_id == "f9"
    assert [r["passed"] for r in log.read()] == [False, True] and log.read()[0]["gate_id"] == "explore_found"
    assert run(handle_explore_tool(s, a | {"object": "mug"})).steps[-1].visual_diff.startswith("invalid call")


def test_config_file_loads() -> None:
    c = load_perceive_config()
    assert c.camera.mount == "hse" and c.explore.text("sidestep", 0.25) == "side-step to the left 25 cm"
    assert isinstance(RobotStateObs(stamp=0.0, q=[0.0] * 29), RobotStateObs)
