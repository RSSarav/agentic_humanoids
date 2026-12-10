"""M3 contract: ``free_motion`` end to end on the CPU.

API-1 takes a request with NO target and a free text (``MotionRequest.text``); the ``free`` profile bundle routes it to
the generator as a target-free job, and the ``FakeGenerator`` (standing in for DreamControl) gives candidates that go
through the ``Free`` importer, validation and ranking into one valid ``CanonicalMotion``. API-2 then runs the
``free_motion`` executor (generation through an injected API-1 client, tracking on the kinematic fake), and the agent
loop sees ``free_motion(text)`` as a loop tool when configured. CPU, any env:

    CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q tests/contract/test_free_motion.py
"""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.motiongen.api import LoadedModels, generate_motion
from agentic_humanoids.motiongen.generators.fake import FakeGenerator
from agentic_humanoids.schemas import load_npz
from agentic_humanoids.schemas.api import MotionRequest, SkillRequest

TEXT = "a person waves with the right hand"


def _gen(tmp_path, **kw):
    gen = FakeGenerator()
    req = {"request_id": kw.pop("rid", "f1"), "skill_id": "free_motion", "seed": 0, "num_candidates": 2,
           "options": {"out_dir": str(tmp_path), **kw.pop("options", {})}, **kw}
    return gen, generate_motion(req, models=LoadedModels(engine=None, generators={"dreamcontrol": gen}))


def test_fake_generator_gives_a_valid_canonical_motion_without_a_target(tmp_path):
    gen, res = _gen(tmp_path, text=TEXT)
    assert res.state.value == "SUCCEEDED", (res.error, [c.rejection_reasons for c in res.candidates])
    job = gen.calls[-1]
    assert job.target_gen_rb is None and job.text == TEXT and job.bundle == "free" and job.preset is None
    ex = res.provenance.extra
    assert ex["bundle"] == "free" and ex["target_free"] is True and ex["target_robot_base"] is None
    assert ex["reachability"] == {"reason": "none", "reachable": True}
    assert res.provenance.prompt == TEXT
    sel = res.candidates[res.selected_index]
    assert sel.valid and sel.ee_error_mm is None and "contact_error_m" not in sel.metrics and "ik" not in sel.metrics
    m = load_npz(res.motion_path)
    assert m.q.shape[1] == 29 and np.isfinite(m.q).all()
    assert m.provenance["task"] == "Free" and m.provenance["generation"]["text_prompt"] == TEXT
    assert m.target.get("target_free") is True and "world" not in m.target
    assert m.validation["passed"]
    assert m.provenance["grounded"]["offset_m"] == pytest.approx(0.035)   # the single ground fix


def test_motion_is_placed_at_the_requested_robot_pose(tmp_path):
    _, res = _gen(tmp_path, text=TEXT, options={"robot_base_pose_world": {"pos": [2.0, 1.0, 0.0]}})
    m = load_npz(res.motion_path)
    assert np.allclose(m.root_pos[0, :2], [2.0, 1.0], atol=0.05)
    assert m.target["frame_pose_world"]["pos"] == [2.0, 1.0, 0.0]


@pytest.mark.parametrize("kw,reason", [
    ({}, "missing_text"),
    ({"text": "a person bows", "target": {"position": [0.3, 0.0, 1.0]}}, "target_not_accepted"),
    ({"text": "x" * 201}, "text_too_long"),
])
def test_bad_free_requests_are_structured_errors(tmp_path, kw, reason):
    gen, res = _gen(tmp_path, **kw)
    assert res.state.value == "FAILED" and res.error.code.value == "INVALID_REQUEST"
    assert res.error.detail["reason"] == reason and gen.calls == []


def test_other_skills_still_need_a_target_and_refuse_text(tmp_path):
    r = generate_motion({"skill_id": "press_button_stand", "options": {"out_dir": str(tmp_path)}})
    assert r.error.detail["reason"] == "missing_target"
    r = generate_motion({"skill_id": "press_button_stand", "text": TEXT, "options": {"out_dir": str(tmp_path)},
                         "target": {"position": [0.3, -0.15, 1.0], "frame": "robot_base",
                                    "frame_pose_world": {"pos": [0, 0, 0]}}})
    assert r.error.detail["reason"] == "text_not_accepted"


def test_bank_only_is_refused_and_cache_first_is_keyed_by_text(tmp_path):
    _, r = _gen(tmp_path, text=TEXT, options={"mode": "bank_only"})
    assert r.error.detail["reason"] == "no_bank"
    cache = {"cache": {"dir": str(tmp_path / "cache")}}
    from agentic_humanoids.motiongen.config import load_config

    def run(text, rid):
        gen = FakeGenerator()
        res = generate_motion({"request_id": rid, "skill_id": "free_motion", "text": text, "seed": 0, "num_candidates": 1,
                               "options": {"out_dir": str(tmp_path), "mode": "cache_first"}},
                              models=LoadedModels(engine=None, generators={"dreamcontrol": gen}), cfg=cache)
        return res.provenance.extra["source"], len(gen.calls)

    assert load_config(cache)["cache"]["dir"] == str(tmp_path / "cache")
    assert run(TEXT, "c1") == ("live", 1)
    assert run(TEXT, "c2") == ("cache", 0)
    assert run("a person bows", "c3") == ("live", 1)


def test_service_fake_backend_refuses_text_only_with_a_clear_reason(tmp_path):
    """The HTTP service's ``fake`` engine replaces the reach engine only: a structured, non-retryable refusal."""
    from agentic_humanoids.motiongen.service.api import generate_motion as service_generate
    from agentic_humanoids.motiongen.service.api import load_models

    r = service_generate({"skill_id": "free_motion", "text": "a person bows", "num_candidates": 1, "seed": 0},
                         models=load_models("fake"), out_dir=str(tmp_path))
    assert r.state.value == "FAILED" and r.error.code.value == "GENERATION_FAILED"
    assert r.error.detail["reason"] == "text_only_unsupported" and r.error.retryable is False


def test_api2_free_motion_on_the_kinematic_fake(tmp_path):
    from agentic_humanoids.orchestrator.execute_skill import execute_skill, executor_path
    from agentic_humanoids.orchestrator.executors.free_motion import FakeApi1Client
    from agentic_humanoids.orchestrator.fakes import KinematicRuntime, make_fake_runtime

    from agentic_humanoids.orchestrator.executors import kind_for_skill
    from agentic_humanoids.orchestrator.skill_executors import get_skill_executor

    # dispatched as executor kind free_motion (configs/orchestrator_executors.yaml, = the catalogue's executor.kind)
    assert kind_for_skill("free_motion")[0].name == "free_motion" and get_skill_executor("free_motion") is None
    assert executor_path("free_motion") == "free_motion"
    rt = make_fake_runtime()
    client = FakeApi1Client(out_dir=tmp_path)
    rt.extra["free_motion_api1"] = client
    r = execute_skill(SkillRequest(skill_id="free_motion", options={"text": TEXT}, seed=3, request_id="w1"), rt,
                      run_dir=tmp_path / "run")
    assert r.status.value == "SUCCEEDED", r.error
    assert r.metrics["success"] is True and r.metrics["fell"] is False and r.metrics["duration_s"] > 2.0
    assert r.provenance.prompt == TEXT and r.provenance.extra["prompt_fidelity"] == "not measured"
    sent = client.requests[-1]
    assert isinstance(sent, MotionRequest) and sent.target is None and sent.text == TEXT and sent.seed == 3
    assert "pelvis_pose_world" in sent.options
    assert (tmp_path / "run" / "result.json").exists()
    # a fall is ABORTED with ROBOT_FELL (fall_guard)
    rt.sim = KinematicRuntime(fall_after_s=1.0)
    r = execute_skill(SkillRequest(skill_id="free_motion", options={"text": TEXT}), rt)
    assert r.status.value == "ABORTED" and r.error.code.value == "ROBOT_FELL"
    # request checks: no text
    r = execute_skill(SkillRequest(skill_id="free_motion"), rt)
    assert r.status.value == "ERROR" and r.error.detail["reason"] == "missing_text"


def test_generation_failure_is_an_api2_error(tmp_path):
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.fakes import make_fake_runtime
    from agentic_humanoids.schemas.api import MotionResult

    class Down:
        def generate_motion(self, req, timeout_s=None):
            return MotionResult(request_id=req.request_id, state="FAILED",
                                error={"code": "SERVICE_UNAVAILABLE", "message": "down", "stage": "generation"})

    rt = make_fake_runtime()
    rt.extra["free_motion_api1"] = Down()
    r = execute_skill(SkillRequest(skill_id="free_motion", options={"text": TEXT}), rt)
    assert r.status.value == "ERROR" and r.error.code.value == "SERVICE_UNAVAILABLE"


def test_agent_loop_tool_free_motion_text():
    from agentic_humanoids.agent.fake_sort import FakeSortExecutor
    from agentic_humanoids.agent.loop_config import LoopToolsConfig
    from agentic_humanoids.agent.semantics import load_agent_registry
    from agentic_humanoids.agent.tools import derive_tools

    reg = load_agent_registry("all_skills")
    assert not reg.is_enabled("free_motion")          # never a plan-mode step (plan_sequence has no text field)
    tools = derive_tools(reg, FakeSortExecutor().perceive(), LoopToolsConfig(skills=["pick_side_table", "place", "free_motion"]))
    t = {x.name: x for x in tools}["free_motion"]
    assert t.parameters["required"] == ["text"]
    assert t.parameters["properties"]["text"]["maxLength"] == 120
    assert "target_xyz" not in str(t.parameters)
