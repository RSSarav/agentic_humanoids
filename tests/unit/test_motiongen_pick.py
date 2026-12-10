"""Unit tests for the pick skills (issues 038/039/040): templates, reachability, grasp metrics, API-1 routing with a fake
pick engine (no GPU), pick bank, API-1 service checks. Run in .envs/sonic or .envs/trajgen:

    .envs/sonic/bin/python -m pytest -q tests/unit/test_motiongen_pick.py
"""
from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.common.errors import ErrorCode
from agentic_humanoids.motiongen.api import LoadedModels, generate_motion, generatable_skills, request_reachability
from agentic_humanoids.motiongen.hints import TEMPLATES, build_hint, spatial_norm
from agentic_humanoids.motiongen.pick.config import load_pick_config, profile_cfg, profile_spec
from agentic_humanoids.motiongen.profiles import bundle_for
from agentic_humanoids.motiongen.pick.hint_templates import ground_contact_frame
from agentic_humanoids.motiongen.pick.metrics import grasp_metrics
from agentic_humanoids.motiongen.pick.reach import check_pick_reachability, select_profile
from agentic_humanoids.motiongen.registry import load_registry
from agentic_humanoids.schemas import CanonicalMotion
from agentic_humanoids.schemas.api import MotionRequest

REG = load_registry()


# ------------------------------------------------------------------------------------------------------------ templates
@pytest.fixture(scope="module")
def up():
    pytest.importorskip("torch")
    from agentic_humanoids.motiongen.trajgen_env import ensure_trajgen_on_path

    ensure_trajgen_on_path()
    import utils.text_control_example as tce

    return tce


@pytest.mark.parametrize("index", [0, 7, 45, 123, 299])
def test_wrist_lift_stand_bit_exact_vs_upstream(up, index):
    """The side_stand template reproduces wrist_text_lift_real (text_control_example.py:1227) at its own grid points."""
    rm, rs = spatial_norm()
    text, ctl, ids = up.wrist_text_lift_real(196, rm, rs, index=index)
    raw = (ctl[0].reshape(196, 22, 3) * rs.reshape(22, 3) + rm.reshape(22, 3))
    target = raw[30, 21].astype(np.float64)
    spec = profile_spec(REG.get("pick_side_table"), "side_stand")
    ours = build_hint(spec, target)
    assert ours.text == text[0]
    assert ours.meta["joint_ids"] == [21, 19, 0] and ours.meta["t_contact"] == 30
    np.testing.assert_allclose(ours.hint, ctl[0], atol=2e-5)


def test_top_template_schedule():
    spec = profile_spec(REG.get("pick_top_table"), "top_stand")
    r = build_hint(spec, [-0.1, 1.1, 0.3])
    tp = load_pick_config()["hint_templates"]["wrist_top_lift_stand"]
    ctl, ids, t = TEMPLATES["wrist_top_lift_stand"](np.array([-0.1, 1.1, 0.3]), 196)
    assert list(ids) == [21, 19, 0] and t == tp["t_contact"]
    hover0 = t - tp["descend_frames"] - tp["hover_frames"]
    assert np.allclose(ctl[0, hover0, 1], 1.1 + tp["hover_m"])            # hover above the target
    assert np.allclose(ctl[0, t], [-0.1, 1.1, 0.3])                      # grasp at the target
    assert np.all(ctl[1, t - 10:t + 20, 1] > ctl[0, t, 1] + 0.15)        # elbow ABOVE the wrist (039)
    assert np.allclose(ctl[0, -1, 1], 1.1 + tp["lift_m"])               # lifted
    assert int(r.mask[:, 0].sum()) == 196 and r.text == REG.get("pick_top_table").text_prompt


def test_ground_template_pelvis_low_and_later_for_far_targets():
    ctl, ids, t = TEMPLATES["wrist_ground_pick"](np.array([-0.15, 0.3, 0.9]), 196)
    p = load_pick_config()["hint_templates"]["wrist_ground_pick"]
    assert list(ids) == [21, 0]
    assert ctl[1, t, 1] <= 0.6 and np.isclose(ctl[1, t, 2], 0.9 - p["pelvis_back_m"])   # spec 040: pelvis <= 0.6
    assert ground_contact_frame(0.5) <= ground_contact_frame(1.0) <= ground_contact_frame(1.5)
    assert np.allclose(ctl[0, -1], [-0.15, 0.3 + p["lift_m"], 0.9])


def test_every_profile_resolves_and_prompts_are_upstream_verbatim():
    from agentic_humanoids.motiongen.config import trajgen_root

    src = (trajgen_root() / "utils" / "text_control_example.py").read_text()
    pc = load_pick_config()
    for skill, sk in pc["skills"].items():
        assert bundle_for(skill)[1].pick_profile is not None and REG.get(skill).status == "experimental"
        for prof in sk["variants"].values():
            spec = profile_spec(REG.get(skill), prof)
            assert spec.hint_template in TEMPLATES
            assert f"'{spec.text_prompt}'" in src, (prof, spec.text_prompt)
    assert generatable_skills() >= set(pc["skills"])


# --------------------------------------------------------------------------------------------------------- reachability
@pytest.mark.parametrize("prof,target,ok", [
    ("side_stand", [0.30, -0.15, 0.92], True), ("side_stand", [0.48, -0.15, 0.92], False),
    ("side_stand", [0.30, -0.15, 0.55], False), ("top_stand", [0.30, -0.15, 0.92], True),
    ("side_approach", [1.10, -0.10, 0.92], True), ("side_approach", [2.60, -0.10, 0.92], False),
    ("ground", [0.70, -0.15, 0.30], True), ("ground", [0.70, -0.15, 0.05], False), ("ground", [0.7, 0.0, -0.1], False),
])
def test_reach_models(prof, target, ok):
    r = check_pick_reachability(prof, target)
    assert r["reachable"] is ok  # the verdict; the timing is reported, not bounded (wall clock depends on the host load)
    assert isinstance(r["check_ms"], (int, float)) and r["check_ms"] >= 0
    if not ok:
        assert r["reason"] in ("out_of_reach", "below_floor", "near_limit")


def test_auto_variant_prefers_stand_then_walks():
    assert select_profile("pick_side_table", [0.30, -0.15, 0.92])[:2] == ("stand", "side_stand")
    v, p, r = select_profile("pick_side_table", [1.00, -0.15, 0.92])
    assert (v, p) == ("approach", "side_approach") and r["auto_tried"] == ["stand", "approach"] and r["reachable"]
    with pytest.raises(ValueError):
        select_profile("pick_top_table", [0.3, -0.15, 0.9], "approach")


# -------------------------------------------------------------------------------------------------------- grasp metrics
def test_grasp_metrics_palm_down_is_top():
    from agentic_humanoids.adapter.joint_map import G1_JOINT_NAMES

    j = list(G1_JOINT_NAMES).index("right_wrist_roll_joint")
    tops = []
    for roll in (np.pi / 2, -np.pi / 2):
        m = CanonicalMotion.standing(40).copy(contact_frame=20, end_effector="right_rubber_hand")
        m.q[:, j] = roll
        tops.append(grasp_metrics(m))
    assert sorted(g["top_palm_down"] for g in tops) == [False, True]
    down = [g for g in tops if g["top_palm_down"]][0]
    assert down["palm_z"] < -0.99 and down["top"]
    side = grasp_metrics(CanonicalMotion.standing(40).copy(contact_frame=20, end_effector="right_rubber_hand"))
    assert not side["top"] and abs(side["pelvis_z_contact"] - 0.793) < 1e-3


# ------------------------------------------------------------------------------------------------- API-1 (fake engine)
class FakePickEngine:
    """CPU stand-in for PickEngine.run: the service FakeEngine's shoulder-pitch reach, with pick phases/fields."""

    def __init__(self, n_frames: int = 80):
        from agentic_humanoids.motiongen.service.fake import FakeEngine

        self.fe = FakeEngine(num_frames=n_frames)
        self.calls: list[dict] = []

    def run(self, target_xyz, skill_id, seed=0, num_candidates=8, *, profile=None, params=None, stage_hook=None, **kw):
        self.calls.append({"target": list(map(float, target_xyz)), "skill_id": skill_id, "profile": profile,
                           "text": kw.get("text")})  # text: a request prompt (absent = the profile's own text)
        T = self.fe.num_frames
        cands = []
        for i in range(num_candidates):
            c = self.fe._candidate(i, seed, profile_cfg(profile)["variant"], np.asarray(target_xyz, float))
            g = c["contact_frame"]
            c.update(phases=[("hold", 0, 10), ("blend", 10, 20), ("reach", 20, g), ("contact", g, g + 5),
                             ("retract", g + 5, T)], contact_end=g + 5, profile=profile, kind=profile_cfg(profile)["kind"],
                     pelvis_z_contact_m=float(c["root_pos"][g, 2]) + 0.035, retarget_meta={"pick_dist_hml_m": 0.05})
            cands.append(c)
        return {"candidates": cands, "timings": {"sample_s": 0.0, "retarget_s": 0.0, "refine_s": 0.0, "total_s": 0.0},
                "meta": {"hint": {"template": "fake"}, "sampling": {}, "n_accepted": num_candidates}}


@pytest.fixture()
def fake_models():
    return LoadedModels(engine=None, pick_engine=FakePickEngine())


def _fake_hand() -> np.ndarray:
    eng = FakePickEngine()
    c = eng.run([0.3, -0.15, 0.9], "pick_side_table", 0, 1, profile="side_stand")["candidates"][0]
    return np.asarray(c["hand_pos_robot_base"], float)


def _req(skill, pos, tmp_path, **opts):
    return {"request_id": "t-pick", "skill_id": skill, "seed": 0, "num_candidates": 3,
            "target": {"position": [float(v) for v in pos], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}},
            "options": {"out_dir": str(tmp_path), **opts}}


def test_live_side_stand_succeeds_and_reports_pre_post_ik(fake_models, tmp_path):
    hand = _fake_hand()
    tgt = hand + np.array([0.02, 0.03, 0.04])            # a few cm away: the 130 IK post-pass closes the gap
    assert check_pick_reachability("side_stand", tgt)["reachable"], tgt
    res = generate_motion(_req("pick_side_table", tgt, tmp_path, variant="stand"), models=fake_models)
    assert res.state.value == "SUCCEEDED", res.error
    ex = res.provenance.extra
    assert (ex["variant"], ex["profile"], ex["kind"], ex["grasp_mode"], ex["source"]) == ("stand", "side_stand", "side",
                                                                                        "attach", "live")
    c = res.candidates[res.selected_index]
    assert c.metrics["contact_error_pre_ik_m"] > 0.03 and c.ee_error_mm < 5.0
    assert "grasp" in c.metrics and c.metrics["profile"] == "side_stand"
    assert fake_models.pick_engine.calls[-1]["profile"] == "side_stand"
    from agentic_humanoids.schemas import load_npz

    from agentic_humanoids.motiongen.config import repo_root

    m = load_npz(repo_root() / res.motion_path if not res.motion_path.startswith("/") else res.motion_path)
    assert m.provenance["grasp_mode"] == "attach" and [p.name for p in m.phases][-2:] == ["contact", "retract"]
    assert m.provenance["task"] == "Pick"


def test_request_prompt_reaches_the_pick_engine(fake_models, tmp_path):
    """wave6: options.prompt (the agent's motion_prompt) replaces the pick profile's text in the legacy pick path;
    without one the engine is called exactly as before (no text keyword)."""
    tgt = _fake_hand() + np.array([0.02, 0.03, 0.04])
    prompt = "a person stands in place, reaches out with the right hand and grabs the cup from the side"
    res = generate_motion(_req("pick_side_table", tgt, tmp_path, variant="stand", prompt=prompt), models=fake_models)
    assert res.state.value == "SUCCEEDED", res.error
    assert fake_models.pick_engine.calls[-1]["text"] == prompt
    assert res.provenance.prompt == prompt and res.provenance.extra["prompt_source"] == "request"
    r0 = generate_motion(_req("pick_side_table", tgt, tmp_path, variant="stand"), models=fake_models)
    assert r0.state.value == "SUCCEEDED" and fake_models.pick_engine.calls[-1]["text"] is None
    assert r0.provenance.extra["prompt_source"] == "skill" and r0.provenance.prompt.startswith("a person stands in place")
    rb = generate_motion(_req("pick_side_table", tgt, tmp_path, variant="stand", prompt=prompt, mode="bank_only"),
                         models=fake_models)
    assert rb.error.code is ErrorCode.INVALID_REQUEST and rb.error.detail["reason"] == "prompt_needs_live_generation"


def test_left_arm_target_is_mirrored(fake_models, tmp_path):
    hand = _fake_hand() + np.array([0.0, 0.0, 0.03])
    tgt = hand * np.array([1.0, -1.0, 1.0])                 # y > 0 -> left arm, generated as the mirror image
    res = generate_motion(_req("pick_side_table", tgt, tmp_path, variant="stand"), models=fake_models)
    assert res.state.value == "SUCCEEDED", res.error
    assert res.provenance.extra["arm"] == "left" and fake_models.pick_engine.calls[-1]["target"][1] < 0
    assert res.candidates[res.selected_index].ee_error_mm < 5.0


def test_top_gate_rejects_side_grasps(fake_models, tmp_path):
    tgt = _fake_hand() + np.array([0.0, 0.0, 0.03])
    res = generate_motion(_req("pick_top_table", tgt, tmp_path), models=fake_models)
    assert res.state.value == "FAILED" and res.error.code is ErrorCode.NO_FEASIBLE_CANDIDATE
    assert all("grasp:not_top" in c.rejection_reasons for c in res.candidates)


def test_unreachable_and_bad_variant_answer_without_generation(fake_models, tmp_path):
    r = generate_motion(_req("pick_ground", [0.7, -0.15, 0.05], tmp_path), models=fake_models)
    assert r.error.code is ErrorCode.TARGET_UNREACHABLE and r.error.detail["profile"] == "ground"
    assert r.provenance.extra["source"] == "none" and fake_models.pick_engine.calls == []
    r = generate_motion(_req("pick_top_table", [0.3, -0.15, 0.9], tmp_path, variant="approach"), models=fake_models)
    assert r.error.code is ErrorCode.INVALID_REQUEST and r.error.detail["reason"] == "unknown_variant"
    rr = request_reachability(MotionRequest.model_validate(_req("pick_side_table", [0.48, -0.15, 0.92], tmp_path,
                                                                variant="stand")))  # fmt: skip
    assert rr["reachable"] is False and rr["profile"] == "side_stand"


# ---------------------------------------------------------------------------------------------------------------- bank
def test_pick_bank_roundtrip(fake_models, tmp_path, monkeypatch):
    from agentic_humanoids.motiongen.pick import api as papi
    from agentic_humanoids.motiongen.cache import MotionBank
    from agentic_humanoids.schemas import load_npz

    from agentic_humanoids.motiongen.config import repo_root

    tgt = _fake_hand() + np.array([0.0, 0.02, 0.03])
    res = generate_motion(_req("pick_side_table", tgt, tmp_path / "live", variant="stand"), models=fake_models)
    m = load_npz(repo_root() / res.motion_path if not res.motion_path.startswith("/") else res.motion_path)
    bank = MotionBank(tmp_path / "bank")
    bank.add(m, "pick_side_table:side_stand", "stand", tgt)
    bank.save()
    monkeypatch.setattr(papi, "bank_for", lambda pcfg=None: MotionBank(tmp_path / "bank"))
    q = tgt + np.array([0.02, -0.02, 0.0])
    r = generate_motion(_req("pick_side_table", q, tmp_path / "b", variant="stand", mode="bank_only"))
    assert r.state.value == "SUCCEEDED", r.error
    assert r.provenance.extra["source"] == "bank" and r.candidates[0].ee_error_mm < 20.0
    assert "grasp" in r.candidates[0].metrics
    r2 = generate_motion(_req("pick_side_table", q * np.array([1, -1, 1]), tmp_path / "c", variant="stand",
                              mode="bank_only"))  # mirror image -> left arm from the same right-handed entry
    assert r2.state.value == "SUCCEEDED" and r2.provenance.extra["arm"] == "left"
    r3 = generate_motion(_req("pick_top_table", q, tmp_path / "d", mode="bank_only"))
    assert r3.error.code is ErrorCode.GENERATION_FAILED and r3.error.detail["reason"] == "bank_miss"


# ------------------------------------------------------------------------------------------------------ API-1 service
def test_service_accepts_pick_skills_and_variant_option():
    from agentic_humanoids.motiongen.service.api import preflight
    from agentic_humanoids.motiongen.service.validation import check_request

    ok = MotionRequest(skill_id="pick_side_table", target={"position": [0.3, -0.15, 0.92]}, options={"variant": "stand"})
    assert check_request(ok) is None
    bad = MotionRequest(skill_id="pick_side_table", target={"position": [0.3, -0.15, 0.92]}, options={"variant": 3})
    assert check_request(bad).detail["errors"][0]["loc"] == "options.variant"
    assert check_request(MotionRequest(skill_id="reach", target={"position": [1, 0, 1]})).detail["reason"] == \
        "skill_not_generatable"
    g = MotionRequest(skill_id="pick_ground", target={"position": [0.7, -0.15, 0.05], "frame": "robot_base",
                                                      "frame_pose_world": {"pos": [0, 0, 0]}})
    e = preflight(g)
    assert e.code is ErrorCode.TARGET_UNREACHABLE and e.detail["profile"] == "ground"
    g2 = g.model_copy(update={"target": g.target.model_copy(update={"position": [0.7, -0.15, 0.3]})})
    assert preflight(g2) is None


# ------------------------------------------------------------------------------------------------------------ IK carry
def test_ik_carry_holds_the_correction_through_the_lift():
    from agentic_humanoids.adapter.fk import effector_pos
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.motiongen.pick.api import pick_ik_fn
    from agentic_humanoids.schemas import Phase

    T, c = 90, 35
    m = CanonicalMotion.standing(T)
    m.q[:, 22] = -0.7 * np.sin(np.linspace(0, np.pi / 2, T))         # reach, then keep raising (the lift)
    m = m.copy(contact_frame=c, end_effector="right_rubber_hand",
               phases=[Phase("reach", 15, c), Phase("contact", c, c + 10), Phase("retract", c + 10, T)])
    delta = np.array([0.03, -0.04, 0.05])
    tp = ArmChain("right").tip_pos(m.q[c:c + 1].astype(float))[0] + delta
    r = pick_ik_fn()(m, tp)
    assert r.ok and r.report["carry_frames"] == T - (c + 10) and r.report["carry_residual_max_m"] < 1e-3
    p0 = effector_pos(m.q.astype(float), m.root_pos, m.root_quat, "right_rubber_hand")
    p1 = effector_pos(r.motion.q.astype(float), m.root_pos, m.root_quat, "right_rubber_hand")
    for t in (c, c + 9, c + 20, T - 1):                              # shifted by the same delta from contact to the end
        np.testing.assert_allclose(p1[t] - p0[t], delta, atol=2e-3)
    assert np.abs(np.diff(r.motion.q.astype(float), axis=0)).max() < 0.2
    assert r.motion.provenance["ik_correction"]["mode"] == "pick_carry"


def test_top_fallback_turns_the_palm_down():
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.motiongen.pick.api import pick_ik_fn
    from agentic_humanoids.schemas import Phase

    T, c = 80, 35
    m = CanonicalMotion.standing(T)
    m.q[:, 22] = -0.8 * np.sin(np.linspace(0, np.pi / 2, T))
    m.q[:, 25] = 0.9                                                   # right elbow bent: forearm forward
    m.q[:, 26] = -0.6                                                  # wrist rolled ~35 deg (like generated grasps: palm z ~ -0.5)
    m = m.copy(contact_frame=c, end_effector="right_rubber_hand",
               phases=[Phase("reach", 15, c), Phase("contact", c, c + 10), Phase("retract", c + 10, T)])
    assert not grasp_metrics(m)["top"]
    tp = ArmChain("right").tip_pos(m.q[c:c + 1].astype(float))[0] + [0.0, 0.0, 0.02]
    r = pick_ik_fn(profile="top_stand")(m, tp)
    g = grasp_metrics(r.motion)
    assert r.ok and g["top_palm_down"] and g["palm_z"] < -0.95, (r.report.get("status"), g)
    assert r.report["residual_m"] < 0.005 and r.report["rot_target_deg"] > 30
    assert r.motion.provenance["ik_correction"]["palm_down"] is True
