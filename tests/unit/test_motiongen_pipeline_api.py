"""CPU tests of the generate_motion() library (047.1) with a stub generator: stage order, frames, mirroring, IK,
ranking, error mapping, determinism, cache and bank modes (135). No GPU, no model."""
import time

import numpy as np
import pytest

from agentic_humanoids.adapter.joint_map import DC_JOINT_NAMES, map_27_to_29
from agentic_humanoids.adapter.root import min_sole_z
from agentic_humanoids.frames import quat_from_yaw
from agentic_humanoids.motiongen.api import LoadedModels, generate_motion
from agentic_humanoids.motiongen.config import load_config
from agentic_humanoids.motiongen.convert import candidate_to_motion, ee_contact_point
from agentic_humanoids.motiongen.pipelines.button import ButtonRun
from agentic_humanoids.schemas import CanonicalMotion, load_npz

T = 205


def _synthetic(k: int, seed: int) -> dict:
    """A stand-in-place right-arm reach (DC 27-DoF layout) whose reach amplitude depends on (seed, k)."""
    cfg = load_config()
    init = np.array(cfg["refine"]["init_joint_angles"], np.float32)
    rng = np.random.default_rng(1000 * seed + k)
    q27 = np.tile(init, (T, 1))
    s = np.clip((np.arange(T) - 20) / 40.0, 0, 1)
    s = s**2 * (3 - 2 * s)
    r = np.clip((np.arange(T) - 80) / 40.0, 0, 1)
    r = r**2 * (3 - 2 * r)
    w = s - r
    q27[:, 20] = 0.35 + w * (-1.0 - 0.1 * k - 0.35 + 0.02 * rng.standard_normal())
    q27[:, 23] = 0.87 + w * (0.2 - 0.87)
    q29 = map_27_to_29(q27, DC_JOINT_NAMES, 0.0)
    m0 = CanonicalMotion(q=q29, root_pos=np.zeros((T, 3), np.float32),
                         root_quat=np.tile([1.0, 0, 0, 0], (T, 1)).astype(np.float32), fps=20.0)
    z = -min_sole_z(m0) - 0.035
    return {"q27": q27, "root_pos": np.tile([0, 0, z], (T, 1)).astype(np.float32),
            "root_quat_wxyz": np.tile([1.0, 0, 0, 0], (T, 1)).astype(np.float32), "contact_frame": 70, "fps": 20.0,
            "candidate_index": k, "seed": seed, "variant": "stand", "skill_id": "press_button_stand", "refined": True,
            "reject_reasons": [], "accepted": True, "hand_error_m": 0.0, "hit_pos_retarget": np.zeros(3),
            "provenance": {"model_sha256": "stub", "seed": seed}}


class StubEngine:
    """Stands in for ButtonEngine: returns synthetic candidates and counts calls."""

    def __init__(self, reject=()):
        self.calls = 0
        self.reject = set(reject)

    def run(self, target_xyz, frame="robot_base", variant="approach", seed=0, num_candidates=8, *, frame_ctx=None,
            params=None):
        self.calls += 1
        cands = []
        for k in range(num_candidates):
            c = _synthetic(k, seed)
            if k in self.reject:
                c["reject_reasons"], c["accepted"] = ["heading_too_large"], False
            cands.append(c)
        return ButtonRun(candidates=cands, timings={"sample_s": 0.0, "retarget_s": 0.0, "refine_s": 0.0, "total_s": 0.0,
                                                   "sampler_load_s": 0.0},
                         meta={"hint": {"robot_base": list(map(float, target_xyz))}, "sampling": {"seed": seed}})


def _hand(k=1, seed=0):
    return ee_contact_point(candidate_to_motion(_synthetic(k, seed), run_validation=False))


@pytest.fixture()
def cfg(tmp_path):
    ck = tmp_path / "ckpt.pt"
    ck.write_bytes(b"stub")
    return {"generation": {"out_dir": str(tmp_path / "req")}, "cache": {"dir": str(tmp_path / "cache")},
            "bank": {"dir": str(tmp_path / "bank"), "version": "t"}, "paths": {"checkpoint": str(ck)}}


def _req(pos, frame_pose=None, **kw):
    d = {"skill_id": "press_button_stand", "seed": 0, "num_candidates": 4,
         "target": {"position": list(map(float, pos)), "frame": "robot_base",
                    "frame_pose_world": frame_pose or {"pos": [0, 0, 0]}}}
    d.update(kw)
    return d


def test_request_errors_are_structured(cfg):
    eng = StubEngine()
    m = LoadedModels(engine=eng)
    cases = [({"skill_id": "fly", "target": {"position": [0.3, 0, 1]}}, "UNKNOWN_SKILL"),
             ({"skill_id": "press_button_stand", "target": {"position": [0.3, 0, 1]}, "num_candidates": 99},
              "INVALID_REQUEST"),
             ({"skill_id": "reach", "target": {"position": [0.3, 0, 1]}}, "INVALID_REQUEST"),
             ({"skill_id": "press_button_stand", "target": {"position": [0.3, 0, 1], "frame": "world"}},
              "INVALID_REQUEST"),
             (_req([0.3, -0.1, 1.0], options={"mode": "warp"}), "INVALID_REQUEST")]
    for d, code in cases:
        r = generate_motion(d, models=m, cfg=cfg)
        assert r.state.value == "FAILED" and r.error.code.value == code, (d, r.error)
        assert r.provenance.extra["source"] == "none"            # 135: source is present in every result
    assert eng.calls == 0


def test_unreachable_is_fast_and_does_not_sample(cfg):
    eng = StubEngine()
    t = time.time()
    r = generate_motion(_req([3.0, 0.0, 1.2]), models=LoadedModels(engine=eng), cfg=cfg)
    assert r.error.code.value == "TARGET_UNREACHABLE" and time.time() - t < 1.0 and eng.calls == 0
    assert r.provenance.extra["source"] == "none" and r.provenance.extra["mode"] == "live"
    r = generate_motion(_req([3.0, 0.0, 1.2], skill_id="press_button"), models=LoadedModels(engine=eng), cfg=cfg)
    assert r.error.code.value == "TARGET_UNREACHABLE" and eng.calls == 0


def test_end_to_end_stub_right_arm_ik_rank_and_save(cfg, tmp_path):
    from agentic_humanoids.motiongen.config import repo_root

    tgt = _hand(1) + np.array([0.02, 0.0, 0.03])
    eng = StubEngine(reject={3})
    r = generate_motion(_req(tgt), models=LoadedModels(engine=eng), cfg=cfg)
    assert r.state.value == "SUCCEEDED", r.error
    assert len(r.candidates) == 4 and not r.candidates[3].valid and r.candidates[3].rejection_reasons
    ok = [c for c in r.candidates if c.valid]
    assert r.selected_index == min(ok, key=lambda c: c.score).index
    sel = r.candidates[r.selected_index]
    assert sel.ee_error_mm < 5.0 and sel.metrics["contact_error_pre_ik_m"] > 0.01
    m = load_npz(repo_root() / r.motion_path if not r.motion_path.startswith("/") else r.motion_path)
    assert m.q.shape == (T, 29) and m.fps == 20.0 and np.all(m.q[:, 13:15] == 0)   # waist roll/pitch = 0
    assert np.allclose(m.root_quat[0], [1, 0, 0, 0], atol=1e-6) and m.end_effector == "right_rubber_hand"
    assert np.linalg.norm(ee_contact_point(m) - tgt) < 0.005
    st = r.provenance.extra["stage_timings"]
    for k in ("sample_s", "retarget_s", "refine_s", "import_s", "ik_s", "validate_s", "rank_ms", "total_s"):
        assert k in st
    assert r.provenance.extra["source"] == "live" and r.provenance.seed == 0 and r.provenance.config_hash


def test_left_arm_mirror_and_world_placement(cfg):
    tgt_r = _hand(1) + np.array([0.0, -0.0, 0.02])
    tgt_l = tgt_r * np.array([1, -1, 1])                       # y > 0 -> left arm
    pose = {"pos": [1.0, 2.0, 0.0], "quat_wxyz": quat_from_yaw(np.pi / 2).tolist()}
    r = generate_motion(_req(tgt_l, frame_pose=pose), models=LoadedModels(engine=StubEngine()), cfg=cfg)
    assert r.state.value == "SUCCEEDED", r.error
    from agentic_humanoids.motiongen.config import repo_root

    m = load_npz(repo_root() / r.motion_path)
    assert m.end_effector == "left_rubber_hand" and r.provenance.extra["arm"] == "left"
    want_w = np.array([1.0, 2.0, 0.0]) + np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ tgt_l
    assert np.allclose(m.target["world"], want_w, atol=1e-9)
    assert np.linalg.norm(ee_contact_point(m) - want_w) < 0.005


def test_same_seed_is_byte_identical(cfg):
    from agentic_humanoids.motiongen.config import repo_root

    tgt = _hand(1) + np.array([0.01, 0.0, 0.01])
    a = generate_motion(_req(tgt, request_id="a1"), models=LoadedModels(engine=StubEngine()), cfg=cfg)
    b = generate_motion(_req(tgt, request_id="b1"), models=LoadedModels(engine=StubEngine()), cfg=cfg)
    qa, qb = (load_npz(repo_root() / x.motion_path).q for x in (a, b))
    assert qa.tobytes() == qb.tobytes()


def test_all_rejected_is_no_feasible_candidate(cfg):
    r = generate_motion(_req(_hand(1)), models=LoadedModels(engine=StubEngine(reject={0, 1, 2, 3})), cfg=cfg)
    assert r.error.code.value == "NO_FEASIBLE_CANDIDATE" and len(r.candidates) == 4
    assert all(c.rejection_reasons for c in r.candidates)


def test_cache_hit_miss_and_corruption(cfg, tmp_path):
    from agentic_humanoids.motiongen.config import repo_root

    eng = StubEngine()
    tgt = _hand(1) + np.array([0.01, 0.0, 0.0])
    opts = {"mode": "cache_first"}
    a = generate_motion(_req(tgt, options=opts, request_id="c1"), models=LoadedModels(engine=eng), cfg=cfg)
    assert a.state.value == "SUCCEEDED" and eng.calls == 1 and a.provenance.extra["cache"]["status"] == "miss"
    t = time.time()
    b = generate_motion(_req(tgt, options=opts, request_id="c2"), models=LoadedModels(engine=eng), cfg=cfg)
    assert time.time() - t < 1.0 and eng.calls == 1
    assert b.provenance.extra["source"] == "cache" and b.selected_index == a.selected_index
    qa, qb = (load_npz(repo_root() / x.motion_path).q for x in (a, b))
    assert qa.tobytes() == qb.tobytes()
    # corrupt the stored npz -> falls through to live and reports it
    npz = next((tmp_path / "cache").rglob("motion_rb.npz"))
    npz.write_bytes(npz.read_bytes()[:-10] + b"0123456789")
    c = generate_motion(_req(tgt, options=opts, request_id="c3"), models=LoadedModels(engine=eng), cfg=cfg)
    assert c.state.value == "SUCCEEDED" and eng.calls == 2 and c.provenance.extra["source"] == "live"
    assert any(p.name.startswith(npz.parent.name + ".corrupt") for p in npz.parent.parent.iterdir())


def test_bank_mode_nearest_plus_ik(cfg, tmp_path):
    from agentic_humanoids.motiongen.cache import MotionBank
    from agentic_humanoids.motiongen.config import repo_root

    tgt = _hand(1)
    a = generate_motion(_req(tgt, request_id="bk"), models=LoadedModels(engine=StubEngine()), cfg=cfg)
    bank = MotionBank(tmp_path / "bank" / "t")
    bank.add(load_npz(repo_root() / a.motion_path), "press_button_stand", "stand", tgt)
    bank.save()
    eng = StubEngine()
    for q in (tgt + [0.03, 0.0, 0.02], (tgt + [0.0, -0.02, 0.0]) * [1, -1, 1]):     # right, then mirrored left
        t = time.time()
        r = generate_motion(_req(q, options={"mode": "bank_only"}), models=LoadedModels(engine=eng), cfg=cfg)
        assert r.state.value == "SUCCEEDED", r.error
        assert time.time() - t < 10.0 and eng.calls == 0
        assert r.provenance.extra["source"] == "bank" and r.provenance.extra["bank_distance_m"] > 0
        assert r.candidates[0].ee_error_mm <= 20.0
    far = generate_motion(_req([0.30, -0.30, 0.9], options={"mode": "bank_only"}), models=LoadedModels(engine=eng),
                          cfg=cfg)
    assert far.error.code.value == "GENERATION_FAILED" and far.error.detail["reason"] == "bank_miss"
    assert far.provenance.extra["source"] == "bank"


def test_bank_result_is_gated_like_live(cfg, tmp_path):
    """bank_only gates on the 135 contact-error bound (and 043/044 errors) instead of always succeeding."""
    from agentic_humanoids.motiongen.cache import MotionBank
    from agentic_humanoids.motiongen.config import repo_root

    tgt = _hand(1)
    a = generate_motion(_req(tgt, request_id="bk2"), models=LoadedModels(engine=StubEngine()), cfg=cfg)
    bank = MotionBank(tmp_path / "bank" / "t")
    bank.add(load_npz(repo_root() / a.motion_path), "press_button_stand", "stand", tgt)
    bank.save()
    q = tgt + [0.03, 0.0, 0.02]
    strict = {**cfg, "bank": {**cfg["bank"], "max_contact_error_m": 1e-9}}       # nothing can pass this bound
    r = generate_motion(_req(q, options={"mode": "bank_only"}), models=LoadedModels(engine=StubEngine()), cfg=strict)
    assert r.state.value == "FAILED" and r.error.code.value == "NO_FEASIBLE_CANDIDATE"
    assert r.candidates[0].valid is False and r.candidates[0].rejection_reasons[0].startswith("contact_error_exceeds")
    assert r.provenance.extra["source"] == "bank" and r.motion_path is None


def test_cache_is_shared_by_mirror_images(cfg):
    from agentic_humanoids.motiongen.config import repo_root

    eng = StubEngine()
    tgt = _hand(1) + np.array([0.01, 0.0, 0.0])
    opts = {"mode": "cache_first"}
    a = generate_motion(_req(tgt, options=opts, request_id="m1"), models=LoadedModels(engine=eng), cfg=cfg)
    b = generate_motion(_req(tgt * [1, -1, 1], options=opts, request_id="m2"), models=LoadedModels(engine=eng), cfg=cfg)
    assert a.state.value == b.state.value == "SUCCEEDED" and eng.calls == 1
    assert b.provenance.extra["source"] == "cache" and b.provenance.extra["arm"] == "left"
    m = load_npz(repo_root() / b.motion_path)
    assert m.end_effector == "left_rubber_hand"
    assert np.linalg.norm(ee_contact_point(m) - tgt * [1, -1, 1]) < 0.005
    # per-candidate contact points are reported in the left-arm request's frame (y mirrored), matching the motion
    sel = next(c for c in b.candidates if c.index == b.selected_index)
    assert np.allclose(sel.metrics["contact_point_rb"], ee_contact_point(m), atol=1e-4)
    assert b.provenance.extra["cache"]["points_mirrored"] is True


def test_generator_exceptions_map_to_generation_failed(cfg):
    class Boom(StubEngine):
        def run(self, *a, **k):
            raise ValueError("bad tensor inside retarget")

    class Empty(StubEngine):
        def run(self, *a, **k):
            return ButtonRun(candidates=[], timings={}, meta={"hint": {}, "sampling": {}})

    for eng, reason in ((Boom(), None), (Empty(), "no_candidates")):
        r = generate_motion(_req(_hand(1)), models=LoadedModels(engine=eng), cfg=cfg)
        assert r.error.code.value == "GENERATION_FAILED" and r.error.stage == "generate"
        if reason:
            assert r.error.detail["reason"] == reason


def test_e2_scores_exposed_per_candidate(cfg):
    r = generate_motion(_req(_hand(1) + [0.01, 0, 0]), models=LoadedModels(engine=StubEngine(reject={2})), cfg=cfg)
    for c in r.candidates:
        assert c.metrics["cand_feasible"] == c.valid and c.metrics["score_s2"] <= 0
        assert (c.metrics["score_s1"] is None) == (not c.valid)
    best = max((c for c in r.candidates if c.valid), key=lambda c: c.metrics["score_s1"])
    assert best.index == r.selected_index


def test_pre_ik_distance_filter_is_soft_when_ik_runs(cfg):
    class Far(StubEngine):
        def run(self, *a, **k):
            r = super().run(*a, **k)
            for c in r["candidates"]:
                c["reject_reasons"], c["accepted"] = ["hand_error_exceeds_max"], False
            return r

    tgt = _hand(1) + np.array([0.03, 0.0, 0.03])
    r = generate_motion(_req(tgt), models=LoadedModels(engine=Far()), cfg=cfg)
    assert r.state.value == "SUCCEEDED" and r.candidates[r.selected_index].metrics["pipeline_warnings"] == ["hand_error_exceeds_max"]
    r2 = generate_motion(_req(tgt, options={"ik_postpass": False}), models=LoadedModels(engine=Far()), cfg=cfg)
    assert r2.error.code.value == "NO_FEASIBLE_CANDIDATE"
