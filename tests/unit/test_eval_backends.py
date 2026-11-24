"""Issue 094 backends wired to the documented interfaces of API-2 (060.2/139) and the SONIC tracker (054), tested with fakes."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.eval.arms import load_arms
from agentic_humanoids.eval.backends.execute_skill_backend import ExecuteSkillBackend, build_request, outcome_from_execution
from agentic_humanoids.eval.backends.track_motion import TrackMotionBackend, add_joint_noise
from agentic_humanoids.eval.expand import ALL_PRESENT, expand
from agentic_humanoids.eval.protocol import load_protocol
from agentic_humanoids.eval.rundir import read_json
from agentic_humanoids.eval.worker import execute_one
from agentic_humanoids.schemas.api import ExecutionResult, SkillRequest

from _eval_helpers import store_fake_sets

ARMS = load_arms()
EXCL = load_protocol().exclusion_rule
CALLS: list = []


def _install_fake_api2(status="SUCCEEDED", error=None, metrics=None):
    mod = types.ModuleType("fake_api2_eval")

    def make_runtime(cfg):
        CALLS.append(("runtime", cfg))
        return types.SimpleNamespace(cfg=cfg, close=lambda: CALLS.append(("close", None)))

    def execute_skill(req, runtime):
        assert isinstance(req, SkillRequest)
        CALLS.append(("exec", req))
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=status, error=error,
                               metrics=metrics or {"ee_err_world_mm_at_contact": 25.0, "ee_err_pelvis_mm": 20.0, "fell": False, "mpjpe_l_mm": 21.0},
                               timings={"generation_s": 9.5, "execution_s": 8.0})  # fmt: skip

    mod.make_runtime, mod.execute_skill = make_runtime, execute_skill
    sys.modules["fake_api2_eval"] = mod
    return {"entry": "fake_api2_eval:execute_skill", "runtime_factory": "fake_api2_eval:make_runtime"}


def _spec(exp, arm, **f):
    rs = [r for r in expand(exp, "tiny", features=ALL_PRESENT).runs if r.arm == arm and all(r.factors.get(k) == v for k, v in f.items())]
    return rs[0]


@pytest.mark.parametrize("arm,closed,pose,skill", [("A", False, "none", "press_button"), ("Ab", False, "none", "press_button_stand"),
                                                   ("B", True, "gt", "press_button_stand"), ("D", True, "perception", "press_button_stand"),
                                                   ("I", True, "gt", "press_button_stand")])  # fmt: skip
def test_request_carries_the_arm_switches(arm, closed, pose, skill):
    spec = _spec("E1", arm)
    req, prov = build_request(spec, ARMS[arm])
    assert req.closed_loop is closed and req.options["pose_source"] == pose and req.skill_id == skill
    assert req.seed == spec.generation_seed and req.options["sim_seed"] == spec.sim_seed
    assert req.target.frame == "robot_base" and req.target.position == [spec.depth, spec.y, spec.z]
    assert req.options["end_effector"] == spec.hand and req.options["domain_randomization"] == (spec.dr == "on")
    assert req.options["ik_postpass"] == ARMS[arm].ik_postpass and prov["noise"] is None


def test_target_noise_is_paired_across_arms_and_truth_is_kept():
    noise = {"layer": "target", "axis": "iso", "seed": 95}
    a = _spec("E4", "A", sigma_cm=2)
    b = next(r for r in expand("E4", "tiny", features=ALL_PRESENT).runs if r.arm == "B" and r.cell == a.cell and r.generation_seed == a.generation_seed
             and r.dr == a.dr and r.factors["sigma_cm"] == 2)  # fmt: skip
    ra, pa = build_request(a, ARMS["A"], noise)
    rb, pb = build_request(b, ARMS["B"], noise)
    assert ra.target.position == rb.target.position != pa["true_target_robot_base"]
    assert ra.options["eval_target_robot_base"] == pa["true_target_robot_base"] == [a.depth, a.y, a.z]
    assert pa["noise"]["params"]["sigma_m"] == 0.02


def test_candidate_index_is_forwarded_for_e2():
    req, _ = build_request(_spec("E2", "H", candidate_index=1), ARMS["H"])
    assert req.options["candidate_index"] == 1 and req.num_candidates == 8


def test_backend_maps_success_and_renames_metrics(tmp_path):
    CALLS.clear()
    b = ExecuteSkillBackend(_install_fake_api2(), {"per_run_timeout_s": 600})
    b.setup(("on",))
    spec = _spec("E3", "B")
    r = execute_one(spec, ARMS["B"], b, tmp_path, EXCL)
    assert r["status"] == "ok"
    m = read_json(tmp_path / spec.run_id / "metrics.json")
    assert m["success"] is True and m["ee_err_world_at_contact_mm"] == 25.0 and m["ee_err_pelvis_at_contact_mm"] == 20.0
    assert m["generation_s"] == 9.5 and m["fell_int"] == 0
    assert CALLS[0] == ("runtime", {"domain_randomization": True, "push_events": False, "seed": 0})


@pytest.mark.parametrize("status,code,want_status,want_success", [
    ("TASK_FAILED", None, "ok", False), ("ABORTED", "ROBOT_FELL", "ok", False),
    ("ERROR", "TARGET_UNREACHABLE", "ok", False), ("ERROR", "INVALID_REQUEST", "error", None)])  # fmt: skip
def test_status_and_error_mapping(tmp_path, status, code, want_status, want_success):
    err = {"code": code, "message": "x", "stage": "orchestrator"} if code else None
    b = ExecuteSkillBackend(_install_fake_api2(status=status, error=err))
    b.setup(("on",))
    spec = _spec("E3", "B")
    r = execute_one(spec, ARMS["B"], b, tmp_path, EXCL)
    assert r["status"] == want_status and r["code"] == code
    m = read_json(tmp_path / spec.run_id / "metrics.json")
    assert (m or {}).get("success") is want_success


def test_sim_error_restarts_the_runtime_and_excludes(tmp_path):
    CALLS.clear()
    b = ExecuteSkillBackend(_install_fake_api2(status="ERROR", error={"code": "SIM_ERROR", "message": "physx", "stage": "sim"}))
    b.setup(("on",))
    r = execute_one(_spec("E3", "B"), ARMS["B"], b, tmp_path, EXCL)
    assert r == {"status": "error", "excluded": True, "attempts": 2, "code": "SIM_ERROR"}
    assert [c[0] for c in CALLS].count("runtime") >= 2 and ("close", None) in CALLS


def test_outcome_without_error_for_unknown_status_is_internal():
    o = outcome_from_execution({"status": "WEIRD", "metrics": {}}, None, enrich=False)
    assert o.error_code == "INTERNAL"


# ---- tracking-level backend ----------------------------------------------------------------------------------------
def _install_fake_tracker():
    from agentic_humanoids.eval.telemetry import _as_sim_dict, synthetic_telemetry

    mod = types.ModuleType("fake_sonic_eval")

    class Cfg:
        @classmethod
        def load(cls, overrides=None):
            o = cls()
            o.overrides = overrides
            return o

    class Tracker:
        def __init__(self, cfg):
            self.cfg, self.ref = cfg, None
            mod.LAST = self

        def reset(self, seed, reference=None):
            self.seed, self.ref = seed, reference

        def run_until_ref_done(self, max_s=30.0):
            return {"terminated": False, "ref_done": True}

        def save_telemetry(self, path):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **_as_sim_dict(synthetic_telemetry(T=40)))

        def close(self):
            mod.CLOSED = True

    mod.Cfg, mod.Tracker = Cfg, Tracker
    sys.modules["fake_sonic_eval"] = mod
    return mod


def test_track_backend_runs_scores_and_applies_joint_noise(tmp_path, monkeypatch):
    from agentic_humanoids.schemas.motion import CanonicalMotion, save_npz

    mod = _install_fake_tracker()
    arm = ARMS["R29"].model_copy(update={"motion_glob": str(tmp_path / "in" / "{sample_id}.npz")})
    spec = next(r for r in expand("R153", "full", features=ALL_PRESENT).runs if r.arm == "R29" and r.factors["joint_noise"] == "waist_0.10")
    save_npz(CanonicalMotion.standing(num_frames=20, fps=20.0), tmp_path / "in" / f"{spec.sample_id}.npz")
    b = TrackMotionBackend({"tracker": "fake_sonic_eval:Tracker", "tracker_config": "fake_sonic_eval:Cfg", "joint_groups": {"waist": [13, 14]}})
    assert b.preflight(spec, arm) is None
    b.setup(b.process_key(spec, arm))
    assert mod.LAST.cfg.overrides["use_encoder"] == "g1" and mod.LAST.cfg.overrides["domain_randomization"] == (spec.dr == "on")
    r = execute_one(spec, arm, b, tmp_path / "exp", EXCL)
    assert r["status"] == "ok"
    m = read_json(tmp_path / "exp" / spec.run_id / "metrics.json")
    assert m["success"] is True and "mpjpe_l_mm" in m and m["joint_noise"] == "waist_0.10"
    q = mod.LAST.ref["q"]
    assert np.all(q[:, 13:15] != CanonicalMotion.standing(num_frames=20, fps=20.0).q[:, 13:15])
    assert np.allclose(np.delete(q, [13, 14], axis=1), np.delete(CanonicalMotion.standing(num_frames=20, fps=20.0).q, [13, 14], axis=1))
    b.close()
    assert mod.CLOSED


def test_joint_noise_statistics_and_identity():
    q0 = np.zeros((20000, 29))
    q = add_joint_noise(q0, "unused6_0.03", {"unused6": [19, 20, 21, 26, 27, 28]}, np.random.default_rng(0))
    assert abs(q[:, 19].std() - 0.03) < 0.03 * 0.05 and np.all(q[:, :19] == 0)
    assert np.array_equal(add_joint_noise(q0, "none", {}, np.random.default_rng(0)), q0)


# ---- adapter to the orchestrator's API-2 as built (kinematic fake runtime, CPU) --------------------------------------
def _orch_backend(cache=None, specs=()):
    """Fake-runtime backend; generated-motion arms replay stored sets of the fake's synthetic press clip (amendment 3)."""
    pytest.importorskip("agentic_humanoids.orchestrator.fakes")
    if cache is not None:
        store_fake_sets(cache, specs, ARMS)
    b = ExecuteSkillBackend({"entry": "agentic_humanoids.orchestrator.execute_skill:execute_skill",
                             "runtime_factory": "agentic_humanoids.eval.backends.orchestrator_adapter:make_orchestrator_runtime",
                             "adapter": "orchestrator", "runtime": {"fake": True}, "enrich": False,
                             "candidate_cache": str(cache) if cache is not None else "/nonexistent_candidate_cache"},
                            {"noise": {"layer": "target", "axis": "iso", "seed": 95}})  # fmt: skip
    b.setup(("off",))
    return b


def test_orchestrator_adapter_applies_arm_switches_and_true_button(tmp_path):
    specs = {a: _spec("E1", a) for a in ("A", "B", "I")}
    b = _orch_backend(tmp_path / "cand", specs.values())
    for arm, pose, closed in (("A", "nominal", False), ("B", "gt", True), ("I", "gt", True)):
        spec = specs[arm]
        r = execute_one(spec, ARMS[arm], b, tmp_path, EXCL)
        assert r["status"] == "ok", r
        res = read_json(tmp_path / spec.run_id / "result.json")
        ex = res["provenance"]["extra"]
        assert ex["pose_source"] == pose and ex["closed_loop"] is closed and ex["ik_postpass"] is (arm != "I")
        assert ex["motion_source"].startswith("api1:") and b.last_request.options["motion_source"] == "api1"   # generated, never the bank
        m = read_json(tmp_path / spec.run_id / "metrics.json")
        assert m["motion_source_eval"] == "generated" and m["cand_set_skill"] == ("press_button" if arm == "A" else "press_button_stand")
        assert res["eval_provenance"]["button"]["button_face_world"] == [spec.depth, spec.y, spec.z]
        assert b.last_request.options["place_button"] is False
    b.close()


def test_orchestrator_adapter_keeps_button_at_true_target_under_noise(tmp_path):
    b = _orch_backend()
    spec = _spec("E4", "B", sigma_cm=2)
    execute_one(spec, ARMS["B"], b, tmp_path, EXCL)
    res = read_json(tmp_path / spec.run_id / "result.json")
    assert res["eval_provenance"]["button"]["button_face_world"] == [spec.depth, spec.y, spec.z]
    assert b.last_request.target.position != [spec.depth, spec.y, spec.z]


def test_orchestrator_adapter_refuses_switches_api2_lacks():
    b = ExecuteSkillBackend({"adapter": "orchestrator", "runtime": {}})
    for arm in ("L", "M", "E", "F", "D"):            # perception providers not in this runtime; agent / llm_xyz never
        assert "has no switch" in b.preflight(None, ARMS[arm]), arm
    for arm in ("A", "Ab", "B", "BS", "C", "G", "H", "I", "J", "K"):   # stream 1: ik / cache / candidate_index exist
        assert b.preflight(None, ARMS[arm]) is None, arm
    bp = ExecuteSkillBackend({"adapter": "orchestrator", "runtime": {"perception_pose": True, "target_perception": True}})
    assert bp.preflight(None, ARMS["D"]) is None and bp.preflight(None, ARMS["L"]) is None
    assert "target_source=agent" in bp.preflight(None, ARMS["M"])


# ---- 095 acceptance: EE error against the TRUE target, checked on a synthetic run dir --------------------------------
def _e4_smoke(arm, sigma, axis="iso", cell="z0.90_y-0.20_d0.30", g=0):
    return next(r for r in expand("E4", "smoke", features=ALL_PRESENT).runs
                if r.arm == arm and r.cell == cell and r.generation_seed == g and r.factors == {"sigma_cm": sigma, "noise_axis": axis})


def test_e4_ee_error_is_scored_against_the_true_target_in_the_run_dir(tmp_path):
    b = _orch_backend()
    out = {}
    for sigma in (0, 8):
        spec = _e4_smoke("A", sigma)
        assert execute_one(spec, ARMS["A"], b, tmp_path, EXCL)["status"] == "ok"
        rd = tmp_path / spec.run_id
        m, res = read_json(rd / "metrics.json"), read_json(rd / "result.json")
        noise = res["eval_provenance"]["noise"]
        assert noise["true_value"] == [spec.depth, spec.y, spec.z] and m["ee_err_ref"] == "true_target"
        # recompute from what the run dir holds: recorder telemetry + plan side + true button face (+ penetration)
        tel = np.load(rd / "orchestrator" / "telemetry.npz")
        tt = res["eval_provenance"]["true_target_ee"]
        side = read_json(rd / "orchestrator" / "plan.json")["side"]
        tip = tel["hand_tip"][int(m["contact_step"]), 1 if side == "right" else 0]
        true_contact = np.array(res["eval_provenance"]["button"]["button_face_world"]) + 0.0175 * np.array([1.0, 0.0, 0.0])
        assert tt["side"] == side and np.allclose(tt["target_world"], true_contact, atol=1e-6)
        assert m["ee_err_world_at_contact_mm"] == pytest.approx(1000 * np.linalg.norm(tip - true_contact), abs=0.01)
        out[sigma] = (m["ee_err_world_at_contact_mm"], m["ee_err_request_at_contact_mm"], float(np.linalg.norm(np.subtract(noise["noisy_value"], noise["true_value"]))))
    assert out[0][0] == pytest.approx(out[0][1], abs=0.01)          # no noise: true == request target
    ee_true, ee_req, off = out[8]
    assert off > 0.05 and ee_true - ee_req > 50.0                    # API-2's own value hides the 8 cm target error
    b.close()


def test_true_target_recompute_falls_back_and_says_so(tmp_path):
    o = outcome_from_execution({"status": "SUCCEEDED", "metrics": {"ee_err_world_mm_at_contact": 12.0}}, None,
                               {"true_target_ee": {"ee_err_mm": None, "reason": "no step recorder"}}, enrich=False)  # fmt: skip
    assert o.metrics["ee_err_world_at_contact_mm"] == 12.0 and o.metrics["ee_err_ref"] == "request_target"


def test_per_run_timeout_through_api2_is_a_timeout_result_not_internal(tmp_path):
    import time

    spec = _spec("E1", "A")
    b = _orch_backend(tmp_path / "cand", [spec])
    orig = b.runtime.sim.hold
    b.runtime.sim.hold = lambda *a, **k: (time.sleep(2.0), orig(*a, **k))[1]
    r = execute_one(spec, ARMS["A"], b, tmp_path, EXCL, timeout_s=0.5)
    assert r == {"status": "ok", "excluded": False, "attempts": 1, "code": "TIMEOUT"}
    m = read_json(tmp_path / spec.run_id / "metrics.json")
    assert m["success"] is False and m["error_code"] == "TIMEOUT" and m["timed_out"] is True
    b.runtime.sim.hold = orig
    b.close()


def test_runtime_seed_is_the_job_process_seed_and_distinct_per_job(tmp_path):
    from agentic_humanoids.eval.sweep import build_jobs
    from agentic_humanoids.eval.sweep_config import load_sweep_config

    plan = expand("E1", "smoke", features=ALL_PRESENT)
    jobs = build_jobs(plan.runs, ARMS, "execute_skill", {}, tmp_path / "E1_smoke", load_protocol(), load_sweep_config())
    assert {tuple(j["process_key"]) for j in jobs} == {("on",)} and len(jobs) == 12   # 140 runs (incl. optional arms) / 12
    assert len({j["process_seed"] for j in jobs}) == len(jobs)       # was: every DR-on worker seeded 1000 (one DR draw)
    CALLS.clear()
    b = ExecuteSkillBackend(_install_fake_api2(), jobs[1])
    b.setup(("on",))
    assert CALLS[0] == ("runtime", {"domain_randomization": True, "push_events": False, "seed": jobs[1]["process_seed"]})
