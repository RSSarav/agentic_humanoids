"""Pre-freeze round (orchestrator): left-hand presses by mirroring, C3p fiducial placement, stroke follow, corrective
steps chosen by foot displacement. CPU only (kinematic fake, synthetic clips, the real walk bank when present)."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.frames import Pose, quat_from_yaw
from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
from agentic_humanoids.motiongen.ik.mirror import mirror_motion, mirror_point
from agentic_humanoids.orchestrator.config import load_orchestrator_config
from agentic_humanoids.orchestrator.fakes import TIP_LOCAL, KinematicRuntime, StraightWalkBank, make_fake_runtime, synthetic_press_clip
from agentic_humanoids.orchestrator.left_hand import MirroredSource, clip_side, press_hand, side_reach_box_y, side_standoff
from agentic_humanoids.orchestrator.regrounding import ListSource, plan_press_reach
from agentic_humanoids.schemas import CanonicalMotion, SkillRequest

pytestmark = []


class _Recorder:
    """Right-handed source that records what it was asked for."""

    name = "bank"
    last_error = None

    def __init__(self, clip: CanonicalMotion) -> None:
        self.clip, self.asked = clip, []

    def candidates(self, tp, side, k, *, seed=None, press_dir=None, **kw):
        self.asked.append((np.asarray(tp, float).copy(), side, None if press_dir is None else np.asarray(press_dir, float).copy()))
        return [(self.clip, "bank:x")] if side == "right" else []


def _stand_req(y: float, z: float = 1.0) -> SkillRequest:
    return SkillRequest(skill_id="press_button_stand", seed=0, target={"position": [0.47, y, z], "frame": "robot_base",
                        "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}})  # fmt: skip


# ----------------------------------------------------------------------------------------------- fix 1: left hand
def test_mirrored_source_asks_for_the_mirrored_target_and_mirrors_back():
    inner = _Recorder(synthetic_press_clip((0.47, -0.17, 0.19)))
    src = MirroredSource(inner)
    out = src.candidates(np.array([0.47, 0.17, 0.19]), "left", 3, press_dir=np.array([1.0, 0.1, 0.0]))
    tp, side, pd = inner.asked[-1]
    assert side == "right" and np.allclose(tp, [0.47, -0.17, 0.19]) and np.allclose(pd, [1.0, -0.1, 0.0])
    (m, lab), = out
    assert lab == "bank:x" and clip_side(m) == "left" and m.provenance["left_mirror"]["by"] == "orchestrator"
    assert m.contact_frame == inner.clip.contact_frame and [p.name for p in m.phases] == [p.name for p in inner.clip.phases]
    # right-hand requests pass through unchanged; an already left-handed clip is not mirrored again
    assert src.candidates(np.array([0.47, -0.17, 0.19]), "right", 1)[0][0] is inner.clip
    left_inner = _Recorder(mirror_motion(inner.clip))
    left_inner.candidates = lambda tp, side, k, **kw: [(left_inner.clip, "api1:j")]  # noqa: E731
    assert MirroredSource(left_inner).candidates(np.zeros(3), "left", 1)[0][0] is left_inner.clip


def test_mirrored_clip_puts_the_left_hand_at_the_mirrored_right_hand_position():
    m = synthetic_press_clip((0.47, -0.17, 0.19))
    mm = mirror_motion(m)
    r = ArmChain("right", TIP_LOCAL).tip_pos(np.asarray(m.q, float))
    tip_l = (TIP_LOCAL[0], -TIP_LOCAL[1], TIP_LOCAL[2])
    l = ArmChain("left", tip_l).tip_pos(np.asarray(mm.q, float))
    assert np.abs(l - mirror_point(r)).max() < 1e-4


def test_left_plan_with_a_right_handed_source():
    cfg = load_orchestrator_config()
    src = MirroredSource(ListSource([synthetic_press_clip((0.47, -0.17, 0.19))]))
    P = Pose([0.0, 0.0, 0.778])
    plan = plan_press_reach([0.47, 0.17, 0.97], [1, 0, 0], P, src, cfg)
    assert plan.ok and plan.side == "left" and plan.predicted_error_m < 0.01
    assert plan.tip_local[1] > 0  # the left hand's contact patch (y mirrored)
    # previous behaviour: right hand only
    old = plan_press_reach([0.47, 0.17, 0.97], [1, 0, 0], P, ListSource([synthetic_press_clip()]),
                           load_orchestrator_config(["press.allow_left_mirror=false"]))  # fmt: skip
    assert old.side == "right"
    # an explicit side wins over the rule
    assert plan_press_reach([0.47, 0.17, 0.97], [1, 0, 0], P, src, cfg, side="right").side == "right"


def test_press_hand_rules_and_side_geometry():
    cfg = load_orchestrator_config()
    p0 = Pose([0.0, 0.0, 0.78])
    assert press_hand(cfg, False, [0.47, 0.01, 1.0], [1, 0, 0], p0)["side"] == "left"
    assert press_hand(cfg, False, [0.47, -0.01, 1.0], [1, 0, 0], p0)["side"] == "right"
    assert press_hand(cfg, True, [1.6, 0.09, 1.0], [1, 0, 0], p0)["side"] == "right"   # below the walk-up threshold
    assert press_hand(cfg, True, [1.6, 0.12, 1.0], [1, 0, 0], p0)["side"] == "left"
    # walk-up: lateral offset in the WALL frame, not the robot's heading (bp_0: world y +0.36, wall yaw 0.27 -> right)
    yaw = 0.2712
    assert press_hand(cfg, True, [1.8267, 0.3572, 0.84], [np.cos(yaw), np.sin(yaw), 0], p0)["side"] == "right"
    assert press_hand(cfg, True, [1.8267, -0.3572, 0.84], [np.cos(yaw), -np.sin(yaw), 0], p0)["side"] == "left"
    # stand: the request pelvis frame (robot turned 90 deg left: a button at world -x is on its left)
    assert press_hand(cfg, False, [-0.2, 0.47, 1.0], [0, 1, 0], Pose([0, 0, 0.78], quat_from_yaw(np.pi / 2)))["side"] == "left"
    assert side_standoff(cfg, "left") == (0.45, 0.2) and side_reach_box_y(cfg, "left") == (0.06, 0.33)


def test_execute_skill_left_hand_on_the_fake_and_old_behaviour():
    rt = make_fake_runtime(clips=[synthetic_press_clip((0.47, -0.17, 0.19))])
    res = __import__("agentic_humanoids.orchestrator.execute_skill", fromlist=["execute_skill"]).execute_skill(_stand_req(0.17), rt)
    ex = res.provenance.extra
    assert res.status.value == "SUCCEEDED" and ex["press_hand"]["side"] == "left" and ex["workspace"]["arm"] == "left"
    assert ex["detector"]["activating_body"] == "left_wrist_yaw_link"
    from agentic_humanoids.orchestrator.execute_skill import execute_skill

    rt_old = make_fake_runtime(cfg=load_orchestrator_config(["press.allow_left_mirror=false"]), clips=[synthetic_press_clip((0.47, -0.17, 0.19))])
    r_old = execute_skill(_stand_req(0.17), rt_old)
    assert r_old.provenance.extra["press_hand"]["side"] == "right"
    assert r_old.provenance.extra["workspace"]["arm"] == "left"  # previous 037 rule (auto) kept with the switch off


def test_api1_source_serves_left_targets_by_mirroring():
    from agentic_humanoids.orchestrator.sources import Api1Source

    sent = []

    class Client:
        def generate_motion(self, req, timeout_s=None):
            sent.append(req["target"]["position"])
            raise RuntimeError("stop after the request")  # the request is what we check

    s = Api1Source(Client())
    with pytest.raises(RuntimeError):
        s.candidates(np.array([0.48, 0.16, 0.18]), "left", 1)
    assert sent[-1][1] == pytest.approx(-0.16)  # right-handed generator, mirrored target
    assert Api1Source(Client(), left_mirror=False).candidates(np.zeros(3), "left", 1) == []
    assert s.request_for([0.48, 0.16, 0.18], 0, side="left")["target"]["position"][1] == pytest.approx(-0.16)


def test_walkup_left_aims_for_the_mirrored_standoff():
    from agentic_humanoids.orchestrator.approach import standoff_state

    cfg = load_orchestrator_config()
    st_r = standoff_state(Pose([0, 0, 0.78]), [1.6, 0.25, 1.0], 0.0, cfg)
    st_l = standoff_state(Pose([0, 0, 0.78]), [1.6, 0.25, 1.0], 0.0, cfg, side="left")
    assert st_r.displacement[1] == pytest.approx(0.45) and st_l.displacement[1] == pytest.approx(0.05)


# ----------------------------------------------------------------------------------------------- fix 2: C3p fiducial
def test_marker_offset_for_view_keeps_the_fiducial_in_front_of_the_robot():
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.pelvis_pose import marker_landmark, marker_offset_for_view

    pc = load_perception_config()
    for y_btn, want in ((-0.2, 0.2), (0.2, -0.2)):
        o = marker_offset_for_view([0.4545, y_btn, 1.3], 0.0, Pose(), pc)
        assert o["lateral_m"] == want
        lm = marker_landmark([0.4545, y_btn, 1.3], 0.0, pc, 0.015, lateral_m=o["lateral_m"], height_m=o["height_m"])
        assert abs(lm.position_w[1]) < 1e-9  # straight ahead of the robot
    # a robot turned toward the button: the stance frame decides, not the world axes
    o = marker_offset_for_view([0.0, 0.4545, 1.0], np.pi / 2, Pose([0, 0, 0.78], quat_from_yaw(np.pi / 2)), pc)
    assert o["y_stance_m"] == pytest.approx(0.0, abs=1e-6)
    # candidates that would overlap the cap are not used (centre button at the marker height)
    o = marker_offset_for_view([0.4545, 0.0, 1.2], 0.0, Pose(), pc)
    assert not (o["lateral_m"] == 0.0 and abs(o["height_m"] - 1.2) < 0.1)


# ----------------------------------------------------------------------------------------------- fix 3: stroke follow
def _servo_setup(**over):
    from agentic_humanoids.orchestrator.drift_warp import ArmServo
    from agentic_humanoids.orchestrator.press_clip import insert_press_stroke

    cfg = load_orchestrator_config([f"{k}={v}" for k, v in over.items()])
    m, rep = insert_press_stroke(synthetic_press_clip((0.40, -0.18, 0.15)), "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0])
    sv = ArmServo(cfg, m, np.array(TIP_LOCAL), "right", np.array([0.46, -0.18, 0.93]), n_lead=0, press_dir_world=np.array([1.0, 0, 0]))
    return sv, m, rep


def _step_at(frame: int) -> int:
    return int(np.ceil(frame * 50 / 20)) + 1


def _state(m, frame: int, dx: float = 0.0):
    return {"q": np.asarray(m.q[frame], float), "root_pos": np.array([dx, 0.0, 0.78]), "root_quat": np.array([1.0, 0, 0, 0])}


def test_stroke_follow_moves_the_stroke_with_a_backward_pelvis_drift():
    sv, m, rep = _servo_setup()
    s0 = rep["contact_frame"] - rep["stroke_frames"]
    new = sv(None, _step_at(s0 - 1), _state(m, s0 - 1, dx=-0.006))  # pelvis 6 mm back at the stroke start
    assert new is not None and sv.stroke_log[-1]["kind"] == "stroke_start" and sv.stroke_log[-1]["swap"]
    assert sv.stroke_log[-1]["depth_vs_start_mm"] == pytest.approx(6.0, abs=0.3)
    c = sv.full.contact_frame
    tip = ArmChain("right", TIP_LOCAL).tip_pos(np.asarray(sv.full.q[c : c + 1], float))[0]
    assert tip[0] == pytest.approx(0.466, abs=1e-3)  # commanded 6 mm deeper in the pelvis frame
    # dwell: another 4 mm back -> depth only (lateral unchanged), bounded around the stroke-start command
    k = sv.frame_step(c) + 1
    new = sv(None, k, _state(sv.full, c, dx=-0.010))
    assert new is not None and sv.stroke_log[-1]["kind"] == "dwell"
    tip2 = ArmChain("right", TIP_LOCAL).tip_pos(np.asarray(sv.full.q[c : c + 1], float))[0]
    assert tip2[0] == pytest.approx(0.470, abs=1.5e-3) and abs(tip2[1] - tip[1]) < 1e-3 and abs(tip2[2] - tip[2]) < 1e-3
    k = sv.frame_step(c + 2) + 1
    sv(None, k, _state(sv.full, c + 2, dx=-0.200))  # a huge drift is clipped at stroke_max_extra_m
    assert sv.stroke_log[-1]["depth_vs_start_mm"] <= 30.0 + 1e-6


def test_stroke_follow_off_is_the_previous_servo():
    sv, m, rep = _servo_setup(**{"servo.stroke_follow": "false"})
    s0 = rep["contact_frame"] - rep["stroke_frames"]
    assert sv(None, _step_at(s0 - 1), _state(m, s0 - 1, dx=-0.006)) is None and sv.stroke_log == []
    assert sv.stroke_summary()["swaps"] == 0


def test_stroke_follow_deepens_the_press_on_the_fake_with_backward_drift():
    from agentic_humanoids.orchestrator.execute_skill import execute_skill

    deps = {}
    for flag in ("true", "false"):
        cfg = load_orchestrator_config([f"servo.stroke_follow={flag}"])
        rt = make_fake_runtime(cfg=cfg, drift_per_s=(-0.01, 0.0, 0.0), chain_swaps=True)
        res = execute_skill(_stand_req(-0.17), rt)
        assert res.status.value in ("SUCCEEDED", "TASK_FAILED")
        deps[flag] = res.metrics["depth_err_mm"]
        if flag == "true":
            assert res.provenance.extra["stroke_follow"]["swaps"] >= 1
    assert deps["true"] > deps["false"] + 2.0  # deeper (less negative depth error) when the stroke follows the pelvis


# ----------------------------------------------------------------------------------------------- fix 4: corrective step
class _FeetBank(StraightWalkBank):
    """Straight walk bank that also offers a foot-matched stop (records which one was used)."""

    def __init__(self) -> None:
        super().__init__()
        self.used = []

    def best(self, displacement, w_yaw=0.3, min_frac=0.5):
        self.used.append("pelvis")
        return super().best(displacement, w_yaw, min_frac)

    def best_feet(self, displacement, w_yaw=0.3, min_foot_move_m=0.05, max_feet_diff_m=0.08):
        self.used.append("feet")
        return super().best(displacement, w_yaw)

    def feet_index(self):
        return {"straight": [[0, float(self._cmd[0]), float(self._cmd[1]), 0.2, 0.2, 0.0]]}


def test_plan_approach_stop_by_feet_uses_the_foot_match():
    from agentic_humanoids.orchestrator.approach import plan_approach, standoff_state

    cfg = load_orchestrator_config()
    st = standoff_state(Pose([0, 0, 0.78]), [0.58, -0.2, 1.0], 0.0, cfg)
    b = _FeetBank()
    m, info = plan_approach(b, st, cfg, force=True, min_frac=0.0, max_walk_m=0.25, stop_by="feet")
    assert m is not None and b.used == ["feet"] and info["stop_by"] == "feet"
    b2 = _FeetBank()
    plan_approach(b2, st, cfg, force=True, min_frac=0.0, max_walk_m=0.25)  # default: the pelvis match (previous)
    assert b2.used == ["pelvis"]


def test_corrective_step_logs_measured_foot_displacement():
    from agentic_humanoids.orchestrator.execute_skill import _corrective_step

    rt = make_fake_runtime()
    rt.walk_bank = _FeetBank()
    e, seg = _corrective_step(rt.sim, rt, rt.cfg, np.array([0.58, -0.2, 1.0]), 0.0, 1.0, 0, 1.0, None)
    assert e["walk"] and e["stop_by"] == "feet" and "feet_moved_m" in e and e["feet_moved_m"] == pytest.approx(0.13, abs=0.01)


def test_real_walk_bank_excludes_half_steps():
    from agentic_humanoids.orchestrator.approach import WalkBank

    cfg = load_orchestrator_config()
    d = cfg.path(cfg.banks.walk_approach)
    if not d.is_dir() or not any(d.glob("*.npz")):
        pytest.skip("walk bank not present")
    wb = WalkBank(d, cache=cfg.path(cfg.runs_dir) / "bank" / "walk_index.json")
    rows = {int(r[0]): r for r in wb.feet_index().get("37_n.npz", [])}
    if 27 not in rows:
        pytest.skip("37_n not in this bank")
    assert rows[27][5] > 0.08  # bp_12 s0's stop: the left foot moved 0.27 m, the right 0.09 m (half a step)
    f, sf, _ = wb.best_feet([0.245, 0.222, -0.08])
    r = next(x for x in wb.feet_index()[f] if int(x[0]) == sf)
    assert r[3] >= 0.05 and r[4] >= 0.05 and r[5] <= 0.08


def test_fake_runtime_detector_side_names():
    rt = KinematicRuntime()
    assert rt.step_s == 0.02  # sanity: the step mapping the servo tests use


# ----------------------------------------------------------------------------------------------- eval requests
def test_ambiguous_motion_source_words_are_refused_unless_legacy():
    from agentic_humanoids.orchestrator.execute_skill import resolve_condition

    r = SkillRequest(skill_id="press_button_stand", target={"position": [0.47, -0.2, 1.0]}, options={"motion_source": "fresh"})
    err = resolve_condition(load_orchestrator_config(), r, "press_button_stand")[4]
    assert err is not None and err.detail["reason"] == "ambiguous_motion_source"
    c, _, label, _, err = resolve_condition(load_orchestrator_config(["regrounding.motion_source_aliases=legacy"]), r, "press_button_stand")
    assert err is None and c.regrounding.motion_source == "auto"
    ok = SkillRequest(skill_id="press_button_stand", target={"position": [0.47, -0.2, 1.0]}, options={"motion_source": "api1"})
    assert resolve_condition(load_orchestrator_config(), ok, "press_button_stand")[0].regrounding.motion_source == "api1"


def test_candidate_index_matches_the_api1_index_not_the_file_position():
    from agentic_humanoids.orchestrator.regrounding import _candidate_plan

    base = synthetic_press_clip((0.47, -0.17, 0.19))
    clips = [base.copy(provenance=dict(base.provenance) | {"api1_candidate": {"index": j}}) for j in (0, 2, 3)]  # API-1 dropped #1

    class Src:
        name = "api1"
        last_error = None

        def candidates(self, tp, side, k, **kw):
            return [(m, f"api1:job#{n}") for n, m in enumerate(clips)]

    cfg = load_orchestrator_config()
    P = Pose([0.0, 0.0, 0.778])
    tw = np.array([0.47 + 0.0175, -0.17, 0.97])
    from agentic_humanoids.orchestrator.geometry import to_pelvis

    p = _candidate_plan(Src(), "right", P, tw, to_pelvis(P, tw), np.array([1.0, 0, 0]), cfg, seed=0, candidate=(2, 4))
    assert p.candidate["label"] == "api1:job#1" and p.candidate["match"] == "api1_index"
    miss = _candidate_plan(Src(), "right", P, tw, to_pelvis(P, tw), np.array([1.0, 0, 0]), cfg, seed=0, candidate=(1, 4))
    assert miss.error.detail["reason"] == "candidate_missing"
    old = _candidate_plan(Src(), "right", P, tw, to_pelvis(P, tw), np.array([1.0, 0, 0]),
                          load_orchestrator_config(["regrounding.candidate_match=position"]), seed=0, candidate=(2, 4))  # fmt: skip
    assert old.candidate["label"] == "api1:job#2"


def test_dwell_push_stops_once_the_measured_hand_is_deep_enough():
    from agentic_humanoids.orchestrator.drift_warp import ArmServo
    from agentic_humanoids.orchestrator.press_clip import front_depths_q, insert_press_stroke

    cfg = load_orchestrator_config()
    m, rep = insert_press_stroke(synthetic_press_clip((0.40, -0.18, 0.15)), "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0])
    c = rep["contact_frame"]
    front_c = float(front_depths_q(np.asarray(m.q[c], float), "right", [1, 0, 0])[0])  # hand front at the press pose (pelvis x)

    def servo(face_x_pelvis):
        return ArmServo(cfg, m, np.array(TIP_LOCAL), "right", np.array([0.46, -0.18, 0.93]), n_lead=0,
                        face_world=np.array([face_x_pelvis, -0.18, 0.93]), press_dir_world=np.array([1.0, 0, 0]))  # fmt: skip

    s0 = rep["contact_frame"] - rep["stroke_frames"]
    # hand front 10 mm past the face with the pelvis 5 mm back (cap bottomed): the dwell does not push
    sv = servo(front_c - 0.015)
    sv(None, _step_at(s0 - 1), _state(m, s0 - 1))
    k = sv.frame_step(sv.full.contact_frame) + 1
    assert sv(None, k, _state(sv.full, sv.full.contact_frame, dx=-0.005)) is None and sv.stroke_log[-1].get("reached")
    # hand front 2 mm short of the face: push by the shortfall (8 mm needed past the face -> 10 mm deeper)
    sv = servo(front_c + 0.002)
    sv(None, _step_at(s0 - 1), _state(m, s0 - 1))
    k = sv.frame_step(sv.full.contact_frame) + 1
    assert sv(None, k, _state(sv.full, sv.full.contact_frame)) is not None
    assert sv.stroke_log[-1]["depth_vs_start_mm"] == pytest.approx(10.0, abs=1.0) and sv.stroke_log[-1]["hand_depth_mm"] == pytest.approx(-2.0, abs=0.5)
    # the first variant (follow) pushes with the pelvis regardless of the hand
    sv = ArmServo(load_orchestrator_config(["servo.stroke_dwell=follow"]), m, np.array(TIP_LOCAL), "right", np.array([0.46, -0.18, 0.93]),
                  n_lead=0, face_world=np.array([front_c - 0.012, -0.18, 0.93]), press_dir_world=np.array([1.0, 0, 0]))  # fmt: skip
    sv(None, _step_at(s0 - 1), _state(m, s0 - 1))
    k = sv.frame_step(sv.full.contact_frame) + 1
    assert sv(None, k, _state(sv.full, sv.full.contact_frame, dx=-0.005)) is not None


def test_mirrored_walk_bank_for_left_walkups():
    from agentic_humanoids.orchestrator.approach import MirroredWalkBank, WalkBank, walk_bank_for

    cfg = load_orchestrator_config()
    assert isinstance(walk_bank_for(StraightWalkBank(), "left", cfg), MirroredWalkBank)
    assert not isinstance(walk_bank_for(StraightWalkBank(), "left", load_orchestrator_config(["approach.left_walks=as_is"])), MirroredWalkBank)
    d = cfg.path(cfg.banks.walk_approach)
    if not d.is_dir() or not any(d.glob("*.npz")):
        pytest.skip("walk bank not present")
    wb = WalkBank(d, cache=cfg.path(cfg.runs_dir) / "bank" / "walk_index.json")
    mb = MirroredWalkBank(wb)
    need = np.array([1.0, -0.25, -0.1])  # walk forward and to the right (a left-hand standoff)
    f, sf, cost = mb.best(need)
    m = mb.motion(f, sf)
    disp = m.root_pos[-1, :2] - m.root_pos[0, :2]
    assert disp[1] < 0 and cost <= wb.best(need)[2] + 1e-9  # the mirrored bank matches a rightward need at least as well
    assert m.provenance["left_mirror"]["what"] == "walk-up clip"
