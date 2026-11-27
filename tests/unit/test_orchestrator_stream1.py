"""Unit tests (CPU, kinematic fake simulator) for stream 1 of the orchestrator: C3+S2 as the API default with every
condition selectable, reach escalation + 037 workspace classification, approach robustness (140), posture gate, and the
experiment switches (C5 IK-only, E2 candidate_index, E4 target noise / true target, target_source=perception, C3p)."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.frames import Pose
from agentic_humanoids.orchestrator.approach import plan_approach, standoff_state
from agentic_humanoids.orchestrator.config import apply_condition, condition_label, load_orchestrator_config
from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction
from agentic_humanoids.orchestrator.execute_skill import EXECUTABLE_SKILLS, execute_skill, inject_target_noise
from agentic_humanoids.orchestrator.fakes import StraightWalkBank, make_fake_runtime, synthetic_press_clip
from agentic_humanoids.orchestrator.ik_reach import IkReachSource, ik_reach_motion, min_jerk
from agentic_humanoids.orchestrator.regrounding import ListSource, plan_press_reach, workspace_verdict
from agentic_humanoids.schemas import CanonicalMotion, SkillRequest

RB = {"pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}
STAND_Z = 0.778


def _req(pos=(0.47, -0.17, 0.97), skill="press_button_stand", **kw):
    return SkillRequest(skill_id=skill, target={"position": list(pos), "frame": "robot_base", "frame_pose_world": RB}, seed=0, **kw)


def _cfg(*ov):
    return load_orchestrator_config(list(ov))


# ---- (a) default condition + named conditions --------------------------------------------------------------------
def test_yaml_default_is_c3_s2_and_every_preset_gives_its_own_label():
    cfg = _cfg()
    assert condition_label(cfg, True, False) == "C3+S2" and cfg.condition is None
    for name in cfg.conditions:
        c, closed = apply_condition(cfg, name)
        walk_up = name == "C1"
        assert condition_label(c, closed, walk_up) == name, name


@pytest.mark.parametrize("name", ["C3", "C3+S2", "C4", "C5", "C1b", "C3+152"])
def test_named_condition_runs_and_is_recorded(name):
    res = execute_skill(_req(), make_fake_runtime(), condition=name)
    ex = res.provenance.extra
    assert res.error is None or res.error.code.value != "INVALID_REQUEST", res.error
    assert ex["condition"] == name and ex["condition_requested"] == name


def test_condition_from_request_options_and_from_config():
    r = execute_skill(_req(options={"condition": "C3"}), make_fake_runtime())
    assert r.provenance.extra["condition"] == "C3" and r.provenance.extra["online_correction"] == "none"
    r2 = execute_skill(_req(), make_fake_runtime(cfg=_cfg("condition=C1b")))
    assert r2.provenance.extra["condition"] == "C1b" and r2.provenance.extra["closed_loop"] is False


def test_unknown_or_mismatched_condition_is_invalid_request():
    r = execute_skill(_req(), make_fake_runtime(), condition="C9")
    assert r.status.value == "ERROR" and r.error.code.value == "INVALID_REQUEST" and r.error.detail["reason"] == "unknown_condition"
    r = execute_skill(_req(), make_fake_runtime(), condition="C1")  # C1 is walk-up; this is the stand skill
    assert r.error.detail["reason"] == "condition_mismatch" and r.error.detail["effective"] == "C1b"
    r = execute_skill(_req(options={"motion_source": "teleport"}), make_fake_runtime())
    assert r.error.detail["reason"] == "unknown_motion_source"


def test_api3_default_and_named_condition():
    rt = make_fake_runtime()
    rt.sim.reset(0)
    rt.sim.place_button([0.47, -0.17, 0.97], 0.0)
    for cond, want in ((None, "C3+S2"), ("C3", "C3")):
        ir = InstructionRuntime.from_orchestrator(rt, condition=cond)
        res = execute_instruction("Press the elevator button", None, ir, {"case_id": "direct_001"})
        assert res.step_results and res.step_results[-1].provenance.extra["condition"] == want


# ---- (b) reach escalation + 037 workspace ------------------------------------------------------------------------
def _clip_needing(dz: float) -> tuple[CanonicalMotion, list[float]]:
    """A synthetic clip + a button face whose pre-press point is ``dz`` above the clip's contact patch (pelvis at origin)."""
    patch = np.array([0.45, -0.18, 0.05])
    m = synthetic_press_clip(tuple(patch))
    cfg = _cfg()
    face_pelvis = patch + np.array([cfg.press.standoff_m - cfg.press.penetration_m, 0.0, dz])
    return m, [float(face_pelvis[0]), float(face_pelvis[1]), float(face_pelvis[2] + STAND_Z)]


def test_escalation_ext_radius_then_api1():
    cfg = _cfg()
    m, face = _clip_needing(0.27)
    P = Pose([0.0, 0.0, STAND_Z])
    plain = plan_press_reach(face, [1, 0, 0], P, ListSource([m]), cfg)  # no fallbacks: old behaviour (25 cm)
    assert not plain.ok and plain.escalation == []
    esc = plan_press_reach(face, [1, 0, 0], P, ListSource([m]), cfg, fallbacks={"api1": None})
    assert esc.ok and esc.radius_m == 0.30 and esc.escalation[0]["step"] == "ext_radius" and esc.escalation[0]["ok"]
    m2, face2 = _clip_needing(0.33)  # beyond 0.30 m: only a clip near the target (API-1) helps

    class Api1Fake:
        name, last_error = "api1", None

        def candidates(self, tp, side, k, *, seed=None, **kw):  # a clip whose hand lands at the target (here: IK-only)
            return [(m_, "api1:fake") for m_, _ in IkReachSource(cfg).candidates(tp, side, k, press_dir=kw.get("press_dir"))]

    out = plan_press_reach(face2, [1, 0, 0], P, ListSource([m2]), cfg, fallbacks={"api1": Api1Fake()})
    assert out.ok and out.source == "api1:fake" and [e["step"] for e in out.escalation] == ["ext_radius", "api1"]
    none = plan_press_reach(face2, [1, 0, 0], P, ListSource([m2]), cfg, fallbacks={"api1": None})
    assert not none.ok and none.error.detail["reason"] == "beyond_ik_reach"


def test_out_of_workspace_is_reported_and_never_executed():
    rt = make_fake_runtime()
    n0 = len(rt.sim.recorder.arrays().get("step", []))
    r = execute_skill(_req((0.47, -0.2, 1.45)), rt)
    ws = r.provenance.extra["workspace"]
    assert r.status.value == "ERROR" and r.error.code.value == "TARGET_UNREACHABLE" and r.error.detail["reason"] == "out_of_workspace"
    assert ws["reachable"] is False and ws["stance"] == "request"
    assert len(rt.sim.recorder.arrays().get("step", [])) == n0  # nothing moved
    off = execute_skill(_req((0.47, -0.2, 1.45)), make_fake_runtime(cfg=_cfg("reach.workspace_check=false")))
    assert off.error is None or off.error.detail.get("reason") != "out_of_workspace"


def test_workspace_verdict_matches_037_and_walkup_uses_standoff_stance():
    cfg = _cfg()
    assert workspace_verdict([0.47, -0.2, 1.30], [1, 0, 0], Pose(), cfg)["reachable"]
    assert not workspace_verdict([0.47, -0.2, 1.45], [1, 0, 0], Pose(), cfg)["reachable"]
    far = workspace_verdict([1.6, -0.2, 1.0], [1, 0, 0], Pose(), cfg)  # 1.6 m away from the request stance
    assert not far["reachable"]
    from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime

    rt = make_fake_runtime()
    rt = OrchestratorRuntime(sim=rt.sim, cfg=rt.cfg, press_source=rt.press_source, walk_bank=StraightWalkBank())
    r = execute_skill(_req((1.6, -0.2, 1.0), skill="press_button"), rt)
    assert r.provenance.extra["workspace"]["stance"] == "standoff" and r.provenance.extra["workspace"]["reachable"]


# ---- (c) approach robustness + posture gate ---------------------------------------------------------------------
def test_approach_gain_floor_aim_short_and_match_cost_cap():
    cfg = _cfg()
    st = standoff_state(Pose([0, 0, 0.78]), [1.6, -0.2, 1.0], 0.0, cfg)
    _, i0 = plan_approach(StraightWalkBank(), st, cfg, gain=0.3, iteration=0)
    assert i0["gain_used"] == cfg.approach.gain_min and i0["aimed_m"] == i0["distance_m"]
    _, i1 = plan_approach(StraightWalkBank(), st, cfg, gain=0.3, iteration=1)
    assert abs(i1["aimed_m"] - (i1["distance_m"] - cfg.approach.aim_short_m)) < 1e-3
    assert np.linalg.norm(i1["commanded_xy"]) <= 1.5 * i1["aimed_m"] + 1e-3  # at most 1.5x the need
    cfg_s = _cfg("approach.aim_short_m=0.05")
    near = standoff_state(Pose([0.0, 0.0, 0.78]), [0.45 + 0.16, -0.2, 1.0], 0.0, cfg_s)  # 0.16 m short, outside the box
    m_n, i_n = plan_approach(StraightWalkBank(), near, cfg_s, iteration=1)
    assert m_n is not None and i_n["walk"] and abs(i_n["aimed_m"] - cfg_s.approach.min_walk_m) < 1e-3  # aim-short never cancels a walk

    class BadBank(StraightWalkBank):
        def best(self, displacement, w_yaw=0.3, min_frac=0.5):
            super().best(displacement)
            return "fwd", 0, 0.9  # forward clip for a backward need: high match cost

    back = standoff_state(Pose([1.4, 0, 0.78]), [1.6, -0.2, 1.0], 0.0, cfg)  # stopped too close
    m, info = plan_approach(BadBank(), back, cfg, iteration=2)
    assert m is None and info["reason"] == "no_matching_walk" and info["match_cost_m"] == 0.9


def test_posture_gate_rejects_contorted_plans():
    r = execute_skill(_req(), make_fake_runtime(cfg=_cfg("regrounding.max_arm_correction_rad=0.001", "reach.escalation=[]")))
    assert r.error is not None and r.error.detail["reason"] == "contorted_ik"


# ---- (d) experiment switches ------------------------------------------------------------------------------------
def test_ik_reach_reference_endpoint_limits_and_phases():
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain, joint_limits
    from agentic_humanoids.orchestrator.ik_reach import PATCH_TIP_LOCAL, _patch_tip

    cfg = _cfg()
    tgt = np.array([0.41, -0.18, 0.25])
    m, info = ik_reach_motion(tgt, "right", np.zeros(29), STAND_Z, cfg.ik_reach)
    c = m.contact_frame
    q = np.asarray(m.q, dtype=np.float64)
    tip = _patch_tip(q[c], "right", np.array([1.0, 0, 0]))
    assert np.linalg.norm(ArmChain("right", tuple(tip)).tip_pos(q[c : c + 1])[0] - tgt) < 1e-3  # endpoint within 1 mm
    assert np.allclose(q[0], 0.0) and np.allclose(q[-1], 0.0)  # starts and ends at the standing pose
    lo, hi = joint_limits()
    assert np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9)
    from agentic_humanoids.motiongen.ik.correct import K

    speed = np.abs(np.diff(q, axis=0)).max(axis=0) * m.fps
    assert np.all(speed <= np.asarray(K.URDF_VELOCITY_LIMIT) + 1e-9)
    starts = [p.start for p in m.phases]
    assert starts == sorted(starts) and info["finger_cos"] > 0.9 and len(PATCH_TIP_LOCAL) == 3
    assert min_jerk(3).tolist() == [0.0, 0.5, 1.0]


def test_c5_runs_ik_only_reference():
    r = execute_skill(_req(options={"motion_source": "ik"}), make_fake_runtime(), condition="C5")
    assert r.status.value == "SUCCEEDED" and r.provenance.extra["condition"] == "C5"
    assert r.provenance.extra["motion_source"] == "ik:min_jerk" and r.metrics["pre_ik_error_mm"] < 5.0
    src = IkReachSource(_cfg())
    assert src.candidates(np.array([2.0, 0.0, 0.0]), "right", 1) == [] and src.last_error.detail["reason"] == "ik_reach_failed"


def test_candidate_index_executes_exactly_that_candidate():
    clips = [synthetic_press_clip((0.47, -0.17 + 0.01 * i, 0.19)) for i in range(3)]
    rt = make_fake_runtime(clips=clips)
    r = execute_skill(_req(num_candidates=3, options={"candidate_index": 1}), rt)
    m = r.metrics
    assert r.provenance.extra["motion_source"] == "list:1" and m["candidate_index"] == 1 and m["cand_feasible"] is True
    assert m["score_s2"] is not None and m["score_s2"] <= 0.0 and r.provenance.extra["escalation"] == []
    bad = execute_skill(_req(num_candidates=8, options={"candidate_index": 5}), make_fake_runtime(clips=clips))
    assert bad.status.value == "ERROR" and bad.metrics["cand_feasible"] is False and bad.error.detail["reason"] == "candidate_index_out_of_range"


def test_target_noise_plans_on_noisy_target_but_scores_and_places_true_target():
    true = [0.47, -0.17, 0.97]
    rt = make_fake_runtime()
    r = execute_skill(_req(true, options={"eval_target_robot_base": true, "target_noise": {"sigma_m": 0.02, "axis": "iso", "seed": 7}}), rt)
    ex = r.provenance.extra
    assert np.allclose(rt.sim.button["face_world"], true)  # the button is at the TRUE target
    assert ex["target_noise"]["layer"] == "target" and ex["true_target"]["planned_minus_true_mm"] > 1.0
    assert r.metrics["ee_err_true_mm_at_contact"] > r.metrics["ee_err_world_mm_at_contact"]  # planned target reached, true missed
    clean = execute_skill(_req(true), make_fake_runtime())
    assert clean.metrics["ee_err_true_mm_at_contact"] == clean.metrics["ee_err_world_mm_at_contact"]
    a, _ = inject_target_noise(true, {"sigma_m": 0.02, "axis": "z", "seed": 1})
    b, _ = inject_target_noise(true, {"sigma_m": 0.02, "axis": "z", "seed": 1})
    assert a == b and a[:2] == true[:2] and a[2] != true[2]


def test_target_source_perception_uses_the_perceived_button():
    from agentic_humanoids.perception.scene_graph import SceneGraph, SceneObject

    class Perceiver:
        tier = "fake"

        def perceive(self):
            return SceneGraph(stamp_s=0.0, objects=[SceneObject(object_id="button_1", class_name="button", color_name="red",
                                                                centroid=[0.48, -0.17, 0.97], extents=[0.015, 0.08, 0.08],
                                                                distance_m=1.1, bearing_deg=-19.5)])  # fmt: skip

    rt = make_fake_runtime()
    rt.target_perceiver = Perceiver()
    r = execute_skill(_req(options={"target_source": "perception"}), rt)
    assert r.provenance.extra["perceived_target"]["error_vs_request_mm"] == pytest.approx(10.0, abs=0.01)
    no = execute_skill(_req(options={"target_source": "perception"}), make_fake_runtime())
    assert no.error.detail["reason"] == "no_target_perceiver"


def test_c3p_by_name_uses_the_injected_pelvis_estimator():
    rt = make_fake_runtime()
    calls = []

    def est():
        calls.append(1)
        return rt.sim.pelvis_pose()

    rt.perception_pose = est
    r = execute_skill(_req(), rt, condition="C3p")
    assert r.provenance.extra["condition"] == "C3p" and calls and r.status.value == "SUCCEEDED"
    assert execute_skill(_req(), make_fake_runtime(), condition="C3p").error.detail["reason"] == "no_perception_pose"


def test_api1_source_all_candidates_and_library_transport(tmp_path):
    from agentic_humanoids.orchestrator.sources import Api1Source, LibraryApi1Client, make_api1_source
    from agentic_humanoids.schemas import save_npz
    from agentic_humanoids.schemas.api import MotionResult

    for i in range(3):
        save_npz(synthetic_press_clip((0.47, -0.17, 0.19 + 0.01 * i)), tmp_path / f"cand_{i}.npz")
    save_npz(synthetic_press_clip(), tmp_path / "motion.npz")

    class Client:
        def generate_motion(self, req, timeout_s=None):
            self.req = req
            return MotionResult(request_id="r", state="SUCCEEDED", motion_path=str(tmp_path / "motion.npz"), selected_index=1,
                                candidates=[{"index": i, "valid": True, "metrics": {"score_s1": -float(i), "score_s2": -0.01 * i,
                                                                                     "cand_feasible": True}} for i in range(3)])  # fmt: skip

    cl = Client()
    out = Api1Source(cl, mode="live").candidates(np.array([0.47, -0.17, 0.19]), "right", 3, all_candidates=True)
    assert [lab for _, lab in out] == ["api1:r#0", "api1:r#1", "api1:r#2"] and cl.req["options"]["save_candidates"] is True
    assert out[2][0].provenance["api1_candidate"]["score_s1"] == -2.0
    one = Api1Source(cl).candidates(np.array([0.47, -0.17, 0.19]), "right", 3)
    assert len(one) == 1 and one[0][0].provenance["api1_candidate"]["index"] == 1
    assert isinstance(make_api1_source(_cfg()).client, LibraryApi1Client)
    import importlib.util

    if importlib.util.find_spec("jax") is None:  # sonic env: live diffusion is refused up front, before any model load
        live = LibraryApi1Client().generate_motion({"skill_id": "press_button_stand", "options": {"mode": "live"},
                                                    "target": {"position": [0.3, -0.2, 1.0], "frame": "robot_base"}})  # fmt: skip
        assert live.state.value == "FAILED" and live.error.code.value in ("SERVICE_UNAVAILABLE", "GENERATION_FAILED")


def test_executable_skills_unchanged():
    assert EXECUTABLE_SKILLS == {"press_button": True, "press_button_stand": False}
