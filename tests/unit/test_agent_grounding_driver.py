"""Issue 075 (grounding) + driver behaviours (replan budget, user reply, llm-xyz ablation, TaskResult embedding)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from agent_helpers import CFG, P0, obj, scene

from agentic_humanoids.agent.driver import AgentDriver
from agentic_humanoids.agent.fixtures import GoldenSet
from agentic_humanoids.agent.grounding import ground, robot_base_pose_world
from agentic_humanoids.agent.llm.mock import MockProvider
from agentic_humanoids.agent.llm.replay import ReplayProvider
from agentic_humanoids.agent.models import AgentStatus, FailureRecord, RobotState, Subgoal
from agentic_humanoids.agent.semantics import load_agent_registry
from agentic_humanoids.frames import Pose
from agentic_humanoids.schemas import SceneObservation, SkillRequest, TaskResult

GS = GoldenSet.load()


def obs_with(pos_world_cam, pos_base_cam):
    return SceneObservation(stamp_s=0.0, depth=np.ones((2, 2)), instance_ids=np.zeros((2, 2)), K=np.eye(3),
                            T_world_cam=Pose(pos_world_cam), T_robot_base_cam=Pose(pos_base_cam))  # fmt: skip


def test_thirty_seeded_button_scenes_target_equals_scene_estimate_exactly():
    rng = np.random.default_rng(7)
    mock = MockProvider.from_registry(P0)
    for _i in range(30):
        c = [
            round(float(v), 3)
            for v in (rng.uniform(1.4, 1.8), rng.uniform(-0.4, 0.4), rng.uniform(0.9, 1.3))
        ]
        g = scene(obj("button_1", "button", c, "red"))
        base_w = rng.uniform(-1, 1, 3) * [1, 1, 0]
        cam_b = np.array([0.1, 0.0, 0.5])
        obs = obs_with(base_w + cam_b, cam_b)  # pure translation: robot_base origin = base_w
        res = AgentDriver(mock, registry=P0, cfg=CFG).run("Press the button", g)
        assert res.ok
        out = ground(res.plan.steps[0], g, observation=obs)
        assert out.ok
        assert max(abs(a - b) for a, b in zip(out.request.target.position, c, strict=True)) == 0.0
        assert np.allclose(out.request.target.frame_pose_world.pos, base_w, atol=1e-12)
        assert out.request.target.frame == "robot_base"
        SkillRequest.model_validate_json(
            out.request.model_dump_json()
        )  # round-trips through the 007 schema
        assert out.request.options["grounding"]["perception_tier"] == "gt"


def test_world_target_is_frame_pose_composed_with_target():
    g = scene(obj("button_1", "button", (1.6, 0.1, 1.2)))
    r = ground(
        Subgoal(step_id="s1", skill_id="press_button", object_id="button_1"),
        g,
        {"pos": [2.0, 1.0, 0.0]},
    )
    assert r.request.target.to_world().tolist() == pytest.approx([3.6, 1.1, 1.2])


def test_robot_base_pose_from_observation_with_rotation():
    q = [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]  # yaw +90 deg
    o = SceneObservation(stamp_s=0, depth=np.ones((2, 2)), instance_ids=np.zeros((2, 2)), K=np.eye(3),
                         T_world_cam=Pose([1, 2, 1.0], q), T_robot_base_cam=Pose([0.1, 0, 0.9]))  # fmt: skip
    p = robot_base_pose_world(o)
    ref = (Pose([1, 2, 1.0], q) @ Pose([0.1, 0, 0.9]).inverse()).to_dict()
    assert np.allclose(p.pos, ref["pos"]) and np.allclose(p.quat_wxyz, ref["quat_wxyz"], atol=1e-9)


MALFORMED_DECISIONS = [  # (step, scene, kwargs, expected code)
    (Subgoal(step_id="s1", skill_id="press_button", object_id="nope"), scene(), {"frame_pose_world": {"pos": [0, 0, 0]}}, "AGENT_INVALID_OUTPUT"),
    (Subgoal(step_id="s1", skill_id="press_button", object_id=None), scene(), {"frame_pose_world": {"pos": [0, 0, 0]}}, "AGENT_INVALID_OUTPUT"),
    (Subgoal(step_id="s1", skill_id="press_button", object_id="b"), scene(obj("b", "button", (1, 0, 1))), {}, "AGENT_INVALID_OUTPUT"),  # no pose
    (Subgoal(step_id="s1", skill_id="press_button"), scene(), {"frame_pose_world": {"pos": [0, 0, 0]}, "coordinate_source": "llm"}, "AGENT_INVALID_OUTPUT"),  # missing xyz
    (Subgoal(step_id="s1", skill_id="press_button"), scene(), {"frame_pose_world": {"pos": [0, 0, 0]}, "coordinate_source": "llm", "llm_xyz": [float("nan"), 0, 1]}, "INVALID_REQUEST"),
    (Subgoal(step_id="s1", skill_id="press_button"), scene(), {"frame_pose_world": {"pos": [0, 0, 0]}, "coordinate_source": "llm", "llm_xyz": [1, 2]}, "INVALID_REQUEST"),
    (Subgoal(step_id="s1", skill_id="press_button"), scene(), {"frame_pose_world": {"pos": [0, 0, 0]}, "coordinate_source": "llm", "llm_xyz": [math.inf, 0, 1]}, "INVALID_REQUEST"),
]  # fmt: skip


@pytest.mark.parametrize("i", range(len(MALFORMED_DECISIONS)))
def test_malformed_decisions_map_to_defined_error_codes_without_raising(i):
    step, g, kw, code = MALFORMED_DECISIONS[i]
    r = ground(step, g, **kw)
    assert not r.ok and r.error.code.value == code


def test_llm_coordinate_source_ablation_with_replay_round_trips():
    cfg = CFG.model_copy(update={"coordinate_source": "llm"})
    g = GS.scene("btn_far")

    class Store:
        def lookup_response(self, md):
            return {
                "tool_name": "select_skill",
                "skill_id": "press_button",
                "target_xyz": [1.6, 0.1, 1.2],
                "slow_down_factor": 1.5,
            }

    res = AgentDriver(ReplayProvider(store=Store()), registry=P0, cfg=cfg).run(
        "Press the button", g
    )
    assert res.ok and res.plan.llm_xyz == {"s1": [1.6, 0.1, 1.2]}
    step = res.plan.steps[0]
    r = ground(step, g, {"pos": [0, 0, 0]}, coordinate_source="llm", llm_xyz=res.plan.llm_xyz["s1"])
    assert (
        r.ok
        and r.request.options["grounding"]["perception_tier"] == "llm_xyz"
        and r.request.slow_down_factor == 1.5
    )
    SkillRequest.model_validate_json(r.request.model_dump_json())


def test_llm_never_supplies_coordinates_in_default_mode():
    for c in GS.cases.values():
        if c.category == "fault":
            continue
        assert "target_xyz" not in json.dumps(c.replay_response), c.case_id
        assert "target_xyz" not in json.dumps([f.replay_response for f in c.followups]), c.case_id


def test_replan_requires_a_retryable_failure_and_respects_the_budget():
    c = GS.get("direct_001")
    drv = AgentDriver(ReplayProvider(store=GS), registry=P0, cfg=CFG)
    fail_retry = FailureRecord(
        step_id="s1", skill_id="press_button", error_code="GENERATION_FAILED", retryable=True
    )
    fell = FailureRecord(step_id="s1", skill_id="press_button", error_code="ROBOT_FELL")
    r0 = drv.run(c.instruction, GS.scene(c), case_id=c.case_id, failures=[fell])
    assert (
        r0.error_code == "INVALID_REQUEST"
        and r0.errors[0].detail["cause"] == "replan_not_retryable"
        and r0.llm_calls == 0
    )
    r1 = drv.run(
        c.instruction, GS.scene(c), case_id=c.case_id, failures=[fail_retry], replans_used=1
    )
    assert r1.errors[0].detail["cause"] == "replan_budget_exhausted" and r1.llm_calls == 0
    cfg2 = CFG.model_copy(update={"max_replans": 0})
    assert AgentDriver(ReplayProvider(store=GS), registry=P0, cfg=cfg2).run(c.instruction, GS.scene(c), case_id=c.case_id, failures=[fail_retry]).errors[0].detail["cause"] == "replan_budget_exhausted"  # fmt: skip


def test_replan_uses_state_and_increments_replans_used():
    c = GS.get("multi_replan_001")
    drv = AgentDriver(ReplayProvider(store=GS), registry=P0, cfg=CFG)
    fr = FailureRecord(
        step_id="s2",
        skill_id="press_button",
        object_id="button_2",
        error_code="GENERATION_FAILED",
        retryable=True,
    )
    r = drv.run(
        c.instruction,
        GS.scene(c),
        case_id=c.case_id,
        turn=1,
        failures=[fr],
        replans_used=0,
        robot_state=RobotState(),
    )
    assert r.ok and r.replans_used == 1 and r.plan.steps[0].slow_down_factor == 1.5


def test_user_reply_resolves_the_ambiguity():
    c = GS.get("amb_008")
    drv = AgentDriver(ReplayProvider(store=GS), registry=P0, cfg=CFG)
    r1 = drv.run(c.instruction, GS.scene(c), case_id=c.case_id)
    assert r1.status is AgentStatus.CLARIFICATION
    r2 = drv.run(
        c.instruction,
        GS.scene(c),
        case_id=c.case_id,
        turn=1,
        user_reply="the right one",
        previous_question=r1.clarification.question,
    )
    assert r2.ok and r2.decisions[0].object_id == "button_2"


def test_ambiguity_policy_ask_vs_pick_nearest_and_assumptions_logged():
    c = GS.get("fault_029")  # model chose a non-nearest mug on an ambiguous instruction
    ask = AgentDriver(ReplayProvider(store=GS), registry=load_agent_registry("all_skills"), cfg=CFG.model_copy(update={"registry_profile": "all_skills"}))  # fmt: skip
    r_ask = ask.run(c.instruction, GS.scene(c), case_id=c.case_id)
    assert r_ask.status is AgentStatus.CLARIFICATION and r_ask.error_code == "AMBIGUOUS_INSTRUCTION"
    from agentic_humanoids.agent.pipeline import run_case

    out = run_case(c, GS)  # case policy = pick_nearest
    assert (
        out.task_status.value == "SUCCEEDED"
        and out.grounded_targets["mug_blue"] == GS.scene(c).get("mug_blue").centroid
    )
    assert any("pick_nearest" in a and "mug_blue" in a for a in out.assumptions)
    tr = out.results[0].to_task_result(c.instruction, "SUCCEEDED")
    assert (
        tr.provenance.extra["assumptions"] == out.results[0].assumptions
        and tr.provenance.prompt_version == "v1"
    )
    assert tr.provenance.extra["agent_source"] == "replay (pre-built outputs)"


def test_agent_result_embeds_in_task_result_and_round_trips():
    c = GS.get("direct_001")
    r = AgentDriver(ReplayProvider(store=GS), registry=P0, cfg=CFG).run(
        c.instruction, GS.scene(c), case_id=c.case_id
    )
    tr = r.to_task_result(c.instruction, "SUCCEEDED")
    assert [d.skill_id for d in tr.decisions] == ["press_button"]
    assert TaskResult.model_validate_json(tr.model_dump_json()) == tr
    err = AgentDriver(ReplayProvider(store=GS), registry=P0, cfg=CFG).run(
        "Press the button", GS.scene("btn_far"), case_id="fault_001"
    )
    assert err.to_task_result("x", "ERROR").errors[0].code.value == "UNKNOWN_SKILL"


def test_run_never_raises_on_garbage_provider():
    class Boom:
        name = "boom"

        def complete(self, *a, **k):
            raise RuntimeError("provider bug")

    r = AgentDriver(Boom(), registry=P0, cfg=CFG).run("x", scene())
    assert r.status is AgentStatus.ERROR and r.error_code == "INTERNAL"


def test_play_motion_grounds_to_a_clip_request_without_target_or_pose():
    step = Subgoal(step_id="s1", skill_id="play_motion", motion="squat_001__A359")
    r = ground(step, scene(obj("b", "button", (1, 0, 1))), seed=3)
    assert (
        r.ok
        and r.request.skill_id == "play_motion"
        and r.request.target is None
        and r.request.seed == 3
    )
    assert r.request.options["clip"] == "squat_001__A359"
    assert ground(step.model_copy(update={"object_id": "b"}), scene(obj("b", "button", (1, 0, 1)))).error.detail["cause"] == "unexpected_object_id"  # fmt: skip


def test_play_motion_request_is_accepted_by_the_api2_clip_validator():
    from agentic_humanoids.agent.motions import clip_names
    from agentic_humanoids.orchestrator.play_motion import validate_play_motion
    from agentic_humanoids.tracking.example_clips import list_example_clips

    for clip in clip_names():
        req = ground(Subgoal(step_id="s1", skill_id="play_motion", motion=clip), scene()).request
        if clip in list_example_clips():  # clips are absent on hosts without the SONIC submodule
            assert validate_play_motion(req) is None
