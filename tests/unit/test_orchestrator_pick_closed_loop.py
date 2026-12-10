"""orchestrator.pick closed-loop grasp (grasp_servo), approach correction (stance), grasp-point metrics, fast IK option.

CPU only: the kinematic fake runtime (``KinematicPickRuntime``, optional pelvis drift) and a stub API-1 with synthetic
clips. Grasp = attachment abstraction (SONIC's G1 has fixed Dex3 fingers); physics is the GPU run.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from agentic_humanoids.frames import Pose
from agentic_humanoids.orchestrator.pick.config import PRE_PLACE_FIX as EARLIER, load_pick_config
from agentic_humanoids.orchestrator.pick.execute import PickRuntime, execute_pick_skill
from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
from agentic_humanoids.orchestrator.pick.grasp import plan_side_back, solve_hand_pose
from agentic_humanoids.orchestrator.pick.grasp_servo import GraspServo, block_layout, make_pick_servo, phase_of, replan_tail
from agentic_humanoids.orchestrator.pick.metrics import grasp_point_errors
from agentic_humanoids.orchestrator.pick.reference import ARM_SLICE, build_pick_reference, palm_pelvis
from agentic_humanoids.orchestrator.pick.scenes import target_of, task_scene
from agentic_humanoids.orchestrator.pick.servo import PickServo
from agentic_humanoids.orchestrator.pick.stance import corrective_step, reverse_walk, stance_check
from agentic_humanoids.schemas import CanonicalMotion, Phase, SkillRequest, save_npz

OBJ = {"object_id": "mug", "shape": "cylinder", "size": (0.04, 0.10, 0.0), "pos": (0.61, -0.2, 0.911), "yaw": 0.0}


@pytest.fixture(scope="module")
def pcfg():
    return load_pick_config(["grasp.ik.restarts=12", *EARLIER])


def synth_clip(side: str = "right", T: int = 120, c: int = 54, root=(0.0, 0.0)) -> CanonicalMotion:
    m = CanonicalMotion.standing(T)
    q = np.asarray(m.q, dtype=np.float64).copy()
    s = np.clip((np.arange(T) - 20) / (c - 20), 0, 1)
    s = 3 * s**2 - 2 * s**3
    sh, el = (22, 25) if side == "right" else (15, 18)
    q[:, sh], q[:, el] = -1.1 * s, 0.4 * s
    rp = np.asarray(m.root_pos, dtype=np.float64).copy()
    rp[:, 0] += root[0]
    rp[:, 1] += root[1]
    rp[:, 2] = 0.778
    return m.copy(q=q.astype(np.float32), root_pos=rp.astype(np.float32), contact_frame=c, end_effector=f"{side}_rubber_hand",
                  phases=[Phase("hold", 0, 20), Phase("reach", 20, c), Phase("contact", c, c + 10), Phase("retract", c + 10, T)])  # fmt: skip


class StubApi1:
    def __init__(self, tmp_path) -> None:
        self.tmp, self.n = tmp_path, 0

    def __call__(self, req: dict):
        self.n += 1
        fp = req["target"]["frame_pose_world"]["pos"]
        side = "left" if req["end_effector"].startswith("left") else "right"
        p = self.tmp / f"clip{self.n}.npz"
        save_npz(synth_clip(side, root=(fp[0], fp[1])), p)
        return SimpleNamespace(state=SimpleNamespace(value="SUCCEEDED"), motion_path=str(p), error=None,
                               provenance=SimpleNamespace(extra={"source": "stub", "profile": "side_stand"}))  # fmt: skip


@pytest.fixture(scope="module")
def ref_plan(pcfg):
    g = plan_side_back(OBJ, Pose([0.26, 0.0, 0.0]), 0.86, pcfg, approach_w=[1, 0, 0])
    ref, info = build_pick_reference(synth_clip(root=(0.26, 0.0)), g, pcfg)
    return ref, info, g


# ---------------------------------------------------------------------------------------------------------- replan_tail
def test_block_layout_and_phase(ref_plan):
    _, info, _ = ref_plan
    L = block_layout(info)
    assert L["dwell"] == info["contact_frame"] and L["lift"] == info["lift_start"]
    assert [phase_of(info, L[p]) for p in ("settle", "descent", "stroke", "dwell")] == ["settle", "descent", "stroke", "dwell"]
    assert phase_of(info, L["lift"]) is None and phase_of(info, L["settle"] - 1) is None


@pytest.mark.parametrize("phase", ["settle", "descent", "stroke", "dwell"])
def test_replan_tail_moves_the_grasp_and_keeps_the_window(pcfg, ref_plan, phase):
    ref, info, _ = ref_plan
    L = block_layout(info)
    f = L[phase] + 2
    shift = np.array([0.0, 0.01, 0.02])
    wps = {k: np.asarray(v) + shift for k, v in info["waypoints_pelvis"].items()}
    new = replan_tail(ref, f, wps, info["rot_target_pelvis"], pcfg)
    c = new.contact_frame
    nb = new.provenance["pick_block"]
    g_end = block_layout(nb)["lift"] - 1  # last dwell frame: the palm holds the corrected grasp point
    assert np.linalg.norm(palm_pelvis("right", new.q[g_end]) - (np.asarray(info["waypoints_pelvis"]["grasp"]) + shift)) < 3e-3
    assert np.allclose(new.q[:f], ref.q[:f])  # the executed past is untouched
    assert new.provenance["grasp_window"]["open_frame"] == (c if f < info["contact_frame"] else info["contact_frame"])
    lift_end = palm_pelvis("right", new.q[block_layout(nb)["hold"]])
    assert abs(lift_end[2] - (np.asarray(info["waypoints_pelvis"]["lift"])[2] + shift[2])) < 3e-3
    arm = ARM_SLICE["right"]
    assert np.abs(np.diff(np.asarray(new.q, dtype=float)[f - 1 :, arm], axis=0)).max() <= pcfg.servo.max_joint_jump_rad


def test_replan_tail_extends_the_dwell(pcfg, ref_plan):
    ref, info, _ = ref_plan
    L = block_layout(info)
    new = replan_tail(ref, L["dwell"] + 1, info["waypoints_pelvis"], info["rot_target_pelvis"], pcfg, extra_dwell=12)
    nb = new.provenance["pick_block"]
    assert nb["counts"]["dwell"] == info["counts"]["dwell"] + 12 and new.num_frames == ref.num_frames + 12
    assert nb["lift_start"] == info["lift_start"] + 12 and new.contact_frame == info["contact_frame"]
    with pytest.raises(Exception):
        replan_tail(ref, L["lift"] + 1, info["waypoints_pelvis"], info["rot_target_pelvis"], pcfg)


# ---------------------------------------------------------------------------------------------------------- GraspServo
def test_servo_factory_keeps_the_settle_servo_selectable(pcfg, ref_plan):
    ref, _, g = ref_plan
    assert isinstance(make_pick_servo(pcfg.model_copy(update={"servo": pcfg.servo.model_copy(update={"mode": "settle"})}), ref, g, 0, 5), PickServo)
    assert isinstance(make_pick_servo(pcfg.model_copy(update={"servo": pcfg.servo.model_copy(update={"mode": "grasp"})}), ref, g, 0, 5), GraspServo)


def test_grasp_servo_corrects_in_the_stroke_with_lag_compensation(pcfg, ref_plan):
    ref, info, g = ref_plan
    L = block_layout(info)
    sv = GraspServo(pcfg, ref, g, n_lead=0)
    f = L["stroke"] + 10
    k = int(np.ceil(f * 50 / 20))
    lag = int(round(pcfg.servo.lag_s * 20))
    q = np.asarray(ref.q[f - lag], dtype=float).copy()  # the arm lags 0.15 s behind the command: no correction for that ...
    st = {"q": q, "root_pos": np.asarray(ref.root_pos[f], dtype=float), "root_quat": np.asarray(ref.root_quat[f], dtype=float)}
    assert sv(None, k, st) is None and sv.log[-1]["phase"] == "stroke" and np.linalg.norm(sv.log[-1]["err_mm"]) < 1.0
    st2 = dict(st, root_pos=st["root_pos"] + [-0.03, 0.0, 0.0])  # ... but the pelvis stepped back 3 cm: re-planned
    new = GraspServo(pcfg, ref, g, n_lead=0)(None, k, st2)
    assert new is not None


def test_grasp_servo_stops_once_attached(pcfg, ref_plan):
    ref, info, g = ref_plan
    sv = GraspServo(pcfg, ref, g, n_lead=0)
    rt = SimpleNamespace(attached=lambda: "mug")
    f = block_layout(info)["settle"] + 12
    st = {"q": np.asarray(ref.q[f], dtype=float), "root_pos": np.array([0.26, 0, 0.75]), "root_quat": np.array([1.0, 0, 0, 0])}
    assert sv(rt, int(np.ceil(f * 50 / 20)), st) is None and sv.stats()["attached_seen"]


def _table_rt(pcfg, tmp_path, *, layout=0, **fake):
    spec = task_scene(pcfg, "t061", layout=layout)
    rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, spec, **fake), pcfg=pcfg, walk=False, api1=StubApi1(tmp_path))
    tgt = target_of(pcfg, "t061", layout)[0]
    o = rt.sim.objects()[tgt]
    rt.sim.reset(0, (float(o["pos"][0]) - 0.30, 0.0, 0.0))
    return rt, tgt


def test_closed_loop_grasp_beats_the_settle_servo_under_drift(pcfg, tmp_path):
    out = {}
    for mode in ("settle", "grasp"):  # the fake tracks without lag (SONIC: 0.04-0.18 s): no lag compensation here
        cfg = pcfg.model_copy(update={"servo": pcfg.servo.model_copy(update={"mode": mode, "lag_s": 0.0})})
        rt, tgt = _table_rt(cfg, tmp_path / mode, drift_xy_mps=(0.0, 0.008))  # creeps away from the object (sideways)
        (tmp_path / mode).mkdir(exist_ok=True)
        o = rt.sim.objects()[tgt]
        res = execute_pick_skill(SkillRequest(skill_id="pick_side_table", object_id=tgt, target={"position": list(o["pos"]), "frame": "world"}), rt)
        out[mode] = res
    s, g = out["settle"].metrics, out["grasp"].metrics
    assert g["palm_grasp_mm_at_grasp"] < 15.0 < s["palm_grasp_mm_at_grasp"]  # measured: 8.0 vs 23.5 mm
    assert out["grasp"].status.value == "SUCCEEDED", out["grasp"].provenance.extra.get("failure_mode")
    assert out["grasp"].provenance.extra["servo_stats"]["swaps"] >= 1


# ---------------------------------------------------------------------------------------------------------- stance
def test_stance_check_reasons(pcfg):
    c = [0.62, -0.10, 0.91]
    assert stance_check(Pose([0.32, 0.10, 0.78]), c, pcfg)["reason"] == "ok"
    assert stance_check(Pose([0.0, 0.10, 0.78]), c, pcfg)["reason"] == "too_far"
    assert stance_check(Pose([0.42, 0.10, 0.78]), c, pcfg)["reason"] == "too_close"
    assert stance_check(Pose([0.32, -0.08, 0.78]), c, pcfg)["reason"] == "lateral"
    assert stance_check(Pose([0.32, 0.10, 0.78]), c, pcfg, face_yaw=0.6)["reason"] == "heading"


def test_corrective_steps_are_bounded_and_can_step_back(pcfg):
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.fakes import StraightWalkBank

    oc = load_orchestrator_config()
    pcfg = pcfg.model_copy(update={"approach": pcfg.approach.model_copy(update={"corrective": pcfg.approach.corrective.model_copy(update={"backward": True})})})
    m, info = corrective_step(StraightWalkBank(), [0.6, 0.0, 0.0], oc, pcfg)
    assert info["direction"] == "forward" and np.isclose(np.linalg.norm(info["commanded_xy"]), pcfg.approach.corrective.max_step_m, atol=1e-3)
    m, info = corrective_step(StraightWalkBank(), [-0.10, 0.05, 0.0], oc, pcfg)
    assert info["direction"] == "backward" and info["commanded_xy"][0] < -0.09 and m.root_pos[-1, 0] < m.root_pos[0, 0]
    assert corrective_step(StraightWalkBank(), [0.02, 0.0, 0.0], oc, pcfg)[1]["reason"] == "below_min_step"
    off = pcfg.model_copy(update={"approach": pcfg.approach.model_copy(update={"corrective": pcfg.approach.corrective.model_copy(update={"backward": False})})})
    assert corrective_step(StraightWalkBank(), [-0.10, 0.0, 0.0], oc, off)[0] is None
    r = reverse_walk(CanonicalMotion.standing(5), 0.0)
    assert r.num_frames == 5 and r.contact_frame is None


@pytest.mark.parametrize("walk_gain", [0.6, 1.6])
def test_approach_corrective_reaches_the_band_on_the_fake(pcfg, walk_gain, tmp_path):
    from agentic_humanoids.orchestrator.fakes import StraightWalkBank
    from agentic_humanoids.orchestrator.pick.stance import approach_corrective

    ac = pcfg.approach.model_copy(update={"walk_select": "reference", "corrective": pcfg.approach.corrective.model_copy(update={"backward": True})})
    pcfg = pcfg.model_copy(update={"approach": ac})
    spec = task_scene(pcfg, "t061", layout=0)
    rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, spec, walk_gain=walk_gain), pcfg=pcfg, walk=False, api1=StubApi1(tmp_path))
    rt.walk_bank = StraightWalkBank()
    rt.sim.reset(0, (-0.5, 0.0, 0.0))
    tgt = target_of(pcfg, "t061", 0)[0]
    extra: dict = {}
    ok, fail = approach_corrective(rt, np.asarray(rt.sim.objects()[tgt]["pos"]), extra, None, 0.0)
    assert ok and fail is None, extra["approach"][-1]
    if walk_gain > 1.0:  # the first walk overshoots: the robot steps back
        assert extra["approach_backward_steps"] >= 1


# ---------------------------------------------------------------------------------------------------------- metrics / IK
def test_grasp_point_errors_attach_and_closest():
    palm = np.array([[0.2, 0, 0], [0.05, 0, 0], [0.03, 0, 0], [0.01, 0, 0]])
    e = grasp_point_errors(palm, [0, 1, 1, 1], [-1, -1, 2, 2], 2, np.zeros(3))
    assert e["grasp_moment"] == "attach" and e["palm_grasp_mm_at_grasp"] == 30.0 and e["palm_grasp_mm_at_window_open"] == 50.0
    e2 = grasp_point_errors(palm, [0, 1, 1, 1], [-1] * 4, 2, np.zeros(3))
    assert e2["grasp_moment"] == "closest" and e2["palm_grasp_mm_at_grasp"] == 10.0
    assert grasp_point_errors(palm, [0] * 4, [-1] * 4, 2, np.zeros(3))["palm_grasp_mm_at_grasp"] is None


def test_ik_early_stop_matches_the_full_iterations(ref_plan):
    ref, info, _ = ref_plan
    rng = np.random.default_rng(0)
    q0 = np.asarray(ref.q[info["pre_grasp_frame"]], dtype=float)
    p0 = palm_pelvis("right", q0)
    Rt = np.asarray(info["rot_target_pelvis"], dtype=float)
    for _ in range(5):
        tgt = p0 + rng.uniform(-0.04, 0.04, 3)
        qa, ia = solve_hand_pose("right", q0, tgt, Rt, iters=200)
        qb, ib = solve_hand_pose("right", q0, tgt, Rt, iters=200, stop_rel=1e-6)
        assert abs(ia["pos_err_m"] - ib["pos_err_m"]) < 5e-4 and np.abs(qa - qb).max() < 0.02


# ---------------------------------------------------------------------------------------------------------- 083 place fallback
@pytest.mark.parametrize("fallback", ["none", "closest_reachable"])
def test_place_falls_back_to_the_closest_reachable_release_point(pcfg, tmp_path, fallback):
    cfg = pcfg.model_copy(update={"place": pcfg.place.model_copy(update={"release_heights_m": [2.0], "fallback": fallback})})  # 2 m: unreachable
    spec = task_scene(cfg, "t083", layout=0)
    rt = PickRuntime.from_config(KinematicPickRuntime(cfg, spec), pcfg=cfg, walk=False, api1=StubApi1(tmp_path))
    b = rt.sim.objects()["ball_red"]
    rt.sim.reset(0, (float(b["pos"][0]) - 0.30, 0.0, 0.0))
    pick = execute_pick_skill(SkillRequest(skill_id="pick_side_table", object_id="ball_red", target={"position": list(b["pos"]), "frame": "world"}), rt)
    assert pick.status.value == "SUCCEEDED" and rt.sim.attached() == "ball_red"
    res = execute_pick_skill(SkillRequest(skill_id="place", object_id="basket", target={"position": [0.36, -0.42, 0.15], "frame": "world"}), rt)
    ex = res.provenance.extra
    assert len(ex["place_tried"]) == 3 and all(t["error"] == "ik_place" for t in ex["place_tried"])  # none reachable at 2 m
    if fallback == "none":
        assert res.status.value == "ERROR" and ex["failure_mode"] == "ik"
    else:
        assert ex["place_release_mode"].startswith("closest_reachable"), ex.get("place_search")
        assert res.metrics["executed"] and res.metrics["release_from_centre_mm"] is not None


class LengthWalkBank:
    """Walk bank double: clip ``w<metres>`` walks straight that far (reference), whatever the stop frame."""

    def best(self, displacement, min_frac: float = 0.5):
        return None

    def motion(self, file: str, stop_frame: int, hold_s: float = 1.0) -> CanonicalMotion:
        from agentic_humanoids.orchestrator.fakes import StraightWalkBank

        b = StraightWalkBank()
        b.best([float(file[1:]), 0.0, 0.0])
        return b.motion("straight", 0, hold_s)


def test_calibrated_walks_land_in_the_band(pcfg, tmp_path):
    """SONIC-like fake (covers 60 % of every walk) + a measured table saying so: one walk lands in the band."""
    import json

    from agentic_humanoids.orchestrator.pick.stance import approach_corrective, calibrated_walk, load_walk_calibration

    rows = [{"clip": f"w{L:.2f}", "stop_frame": 0, "n": 5, "moved_dx_m": round(0.6 * L, 4), "moved_dy_m": 0.0, "moved_m": round(0.6 * L, 4),
             "spread_m": 0.01, "commanded_xy": [L, 0.0]} for L in (0.5, 0.8, 1.0, 1.3, 1.6)]  # fmt: skip
    (tmp_path / "calib.json").write_text(json.dumps({"prefixes": rows + [dict(rows[0], clip="bad", n=1)]}))
    ac = pcfg.approach.model_copy(update={"walk_select": "calibrated", "walk_calibration": str(tmp_path / "calib.json")})
    cfg = pcfg.model_copy(update={"approach": ac})
    assert [r["clip"] for r in load_walk_calibration(ac.walk_calibration, cfg)] == [r["clip"] for r in rows]  # n=1 dropped
    assert calibrated_walk(rows, [0.30, -0.2, 0.9], "right", cfg)[0] is None  # in the band already: stay
    assert calibrated_walk(rows, [0.45, -0.2, 0.9], "right", cfg)[0] is None  # every walk would overshoot below band_x[0]
    spec = task_scene(cfg, "t061", layout=0)
    rt = PickRuntime.from_config(KinematicPickRuntime(cfg, spec, walk_gain=0.6), pcfg=cfg, walk=False, api1=StubApi1(tmp_path))
    rt.walk_bank = LengthWalkBank()
    rt.sim.reset(0, (-0.5, 0.0, 0.0))
    tgt = target_of(cfg, "t061", 0)[0]
    extra: dict = {}
    ok, _ = approach_corrective(rt, np.asarray(rt.sim.objects()[tgt]["pos"]), extra, None, 0.0)
    assert ok and extra["approach_walks"] == 1, extra["approach"]
    assert abs(extra["approach_final"]["object_rb"][0] - cfg.approach.calib_target_x_m) < 0.1
    assert extra["walk_calibration"] == {"select": "calibrated", "path": ac.walk_calibration, "found": True, "rows": 5, "fallback": False}


def test_missing_walk_calibration_is_disclosed(pcfg, tmp_path, caplog):
    """walk_select: calibrated with no table (a fresh worktree's git-ignored runs/): the fallback is recorded + warned."""
    from agentic_humanoids.orchestrator.pick.stance import approach_corrective

    ac = pcfg.approach.model_copy(update={"walk_select": "calibrated", "walk_calibration": str(tmp_path / "missing.json")})
    cfg = pcfg.model_copy(update={"approach": ac})
    spec = task_scene(cfg, "t061", layout=0)
    rt = PickRuntime.from_config(KinematicPickRuntime(cfg, spec, walk_gain=0.6), pcfg=cfg, walk=False, api1=StubApi1(tmp_path))
    rt.walk_bank = LengthWalkBank()
    rt.sim.reset(0, (-0.5, 0.0, 0.0))
    extra: dict = {}
    with caplog.at_level("WARNING"):
        approach_corrective(rt, np.asarray(rt.sim.objects()[target_of(cfg, "t061", 0)[0]]["pos"]), extra, None, 0.0)
    assert extra["walk_calibration"] == {"select": "calibrated", "path": ac.walk_calibration, "found": False, "rows": 0, "fallback": True}
    assert any(r.getMessage() == "walk_calibration_missing" for r in caplog.records)
