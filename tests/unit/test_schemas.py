"""Tests for API/scene/agent/telemetry schemas (issue 007)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from agentic_humanoids.common.errors import AHError, ErrorCode, timeout_error
from agentic_humanoids.frames import Pose, quat_from_yaw
from agentic_humanoids.schemas import (
    AgentDecision,
    AskClarificationCall,
    CandidateInfo,
    ExecutionResult,
    ExecutionStatus,
    JobState,
    MotionRequest,
    MotionResult,
    PoseModel,
    SceneGraph,
    SceneObject,
    SceneObservation,
    SelectSkillCall,
    SkillRequest,
    TargetSpec,
    TaskResult,
    TaskStatus,
    Timings,
    from_proposal_json,
)
from agentic_humanoids.schemas.api import MAX_NUM_CANDIDATES
from agentic_humanoids.schemas.telemetry import TELEMETRY_KEYS, validate_telemetry

ROOT = Path(__file__).resolve().parents[2]
POSE = {"pos": [1, 0, 0], "quat_wxyz": [1, 0, 0, 0]}


def _roundtrip(m):
    assert type(m).model_validate_json(m.model_dump_json()) == m
    assert type(m).model_validate(m.model_dump()) == m


def test_all_models_roundtrip():
    req = MotionRequest(
        skill_id="press_button",
        target={
            "position": [0.5, 0, 1],
            "frame": "robot_base",
            "frame_pose_world": POSE,
            "approach_normal": [-1, 0, 0],
        },
        seed=4,
        initial_q=[0.0] * 29,
    )
    _roundtrip(req)
    res = MotionResult(
        request_id=req.request_id,
        state="SUCCEEDED",
        motion_path="a.npz",
        candidates=[CandidateInfo(index=0, score=1.0), CandidateInfo(index=1, valid=False)],
        selected_index=0,
        timings=Timings(generation_s=3.0),
    )
    _roundtrip(res)
    _roundtrip(MotionResult(request_id="r", state="TIMED_OUT", error=timeout_error("slow")))
    sk = SkillRequest(skill_id="kick_ball", target={"position": [1, 0, 0]})
    _roundtrip(sk)
    ex = ExecutionResult(
        request_id="r",
        skill_id="s",
        status="SUCCEEDED",
        metrics={"fell": False, "mpjpe_l_mm": 40.0},
    )
    _roundtrip(ex)
    tr = TaskResult(
        instruction="press",
        status="SUCCEEDED",
        decisions=[AgentDecision(skill_id="s")],
        step_results=[ex],
    )
    _roundtrip(tr)
    g = SceneGraph(
        stamp_s=1.0,
        objects=[
            SceneObject(
                object_id="b1",
                class_name="button",
                centroid=[1, 0, 1],
                extents=[0.1, 0.1, 0.1],
                distance_m=1.0,
                bearing_deg=0,
            )
        ],
    )
    _roundtrip(g)
    assert '"class"' in g.model_dump_json(by_alias=True)
    assert SceneGraph.model_validate_json(g.model_dump_json(by_alias=True)) == g
    _roundtrip(SelectSkillCall(skill_id="x"))
    _roundtrip(AskClarificationCall(question="?"))


def test_defaults_and_limits():
    r = MotionRequest(skill_id="s", target={"position": [0, 0, 0]})
    assert r.num_candidates == 8 and r.slow_down_factor == 1.0 and r.schema_version == "1"
    assert MAX_NUM_CANDIDATES == 32
    assert (
        MotionRequest(
            skill_id="s", target={"position": [0, 0, 0]}, num_candidates=32
        ).num_candidates
        == 32
    )
    assert [s.value for s in JobState] == [
        "QUEUED",
        "RUNNING",
        "SUCCEEDED",
        "FAILED",
        "CANCELLED",
        "TIMED_OUT",
    ]
    assert {s.value for s in ExecutionStatus} == {"SUCCEEDED", "TASK_FAILED", "ABORTED", "ERROR"}
    assert {s.value for s in TaskStatus} == {
        "SUCCEEDED",
        "TASK_FAILED",
        "NEEDS_CLARIFICATION",
        "ABORTED",
        "ERROR",
    }


@pytest.mark.parametrize(
    "kw",
    [
        {"slow_down_factor": 0.5},
        {"slow_down_factor": 3.5},
        {"num_candidates": 0},
        {"num_candidates": 33},
        {"target": {"position": [float("nan"), 0, 0]}},
        {"target": {"position": [0, 0]}},
        {"target": {"position": [0, 0, 0], "frame": "bogus"}},
        {"target": {"position": [0, 0, 0], "frame": "robot_base"}},  # bare xyz in non-world frame
        {"skill_id": ""},
        {"extra": 1},
        {"initial_q": [0.0] * 5},
    ],
)
def test_rejections(kw):
    base = {"skill_id": "s", "target": {"position": [0, 0, 0]}}
    base.update(kw)
    with pytest.raises(ValidationError):
        MotionRequest(**base)


def test_result_consistency():
    with pytest.raises(ValidationError):
        MotionResult(request_id="r", state="SUCCEEDED")
    with pytest.raises(ValidationError):
        MotionResult(request_id="r", state="FAILED")
    with pytest.raises(ValidationError):
        MotionResult(request_id="r", state="SUCCEEDED", motion_path="a", motion_b64="b")
    with pytest.raises(ValidationError):
        MotionResult(request_id="r", state="SUCCEEDED", motion_b64="x" * (4 * 1024 * 1024 + 1))
    with pytest.raises(ValidationError):
        ExecutionResult(request_id="r", skill_id="s", status="ERROR")
    with pytest.raises(ValidationError):
        TaskResult(instruction="x", status="NEEDS_CLARIFICATION")
    assert JobState.TIMED_OUT.terminal and not JobState.QUEUED.terminal


def test_target_to_world():
    t = TargetSpec(
        position=[1, 0, 0.5],
        frame="robot_base",
        frame_pose_world=PoseModel.from_pose(Pose([2, 3, 0], quat_from_yaw(np.pi / 2))),
    )
    assert np.allclose(t.to_world(), [2, 4, 0.5])
    with pytest.raises(ValidationError):
        PoseModel(pos=[0, 0, 0], quat_wxyz=[2, 0, 0, 0])


def test_proposal_json():
    d = {
        "skill_prompt": "Press Button",
        "target_coordinate": [0.5, 0, 1.0],
        "slow_down_factor": 2.0,
    }
    req = from_proposal_json(d, frame_pose_world=POSE, registry={"press button": "press_button"})
    assert req.skill_id == "press_button" and req.slow_down_factor == 2.0
    assert from_proposal_json(d, frame_pose_world=POSE).skill_id == "press_button"
    with pytest.raises(AHError) as e:
        from_proposal_json(d, frame_pose_world=POSE, registry={"x": "y"})
    assert e.value.code is ErrorCode.UNKNOWN_SKILL
    with pytest.raises(AHError) as e:
        from_proposal_json({**d, "slow_down_factor": 9}, frame_pose_world=POSE)
    assert e.value.code is ErrorCode.INVALID_REQUEST
    with pytest.raises(AHError):
        from_proposal_json({"skill_prompt": "x"}, frame_pose_world=POSE)
    assert req.to_motion_request().request_id == req.request_id
    with pytest.raises(AHError):
        SkillRequest(skill_id="x").to_motion_request()


def test_scene_graph_get_and_observation_npz(tmp_path):
    g = SceneGraph(
        stamp_s=0,
        objects=[
            SceneObject(
                object_id="a",
                class_name="c",
                centroid=[0, 0, 0],
                extents=[1, 1, 1],
                distance_m=0,
                bearing_deg=0,
            )
        ],
    )
    assert g.get("a").class_name == "c" and g.ids() == ["a"]
    with pytest.raises(AHError):
        g.get("zzz")
    obs = SceneObservation(
        stamp_s=2.0,
        sim_step=7,
        depth=np.random.rand(5, 4),
        instance_ids=np.ones((5, 4)),
        K=np.eye(3),
        normals=np.zeros((5, 4, 3)),
        rgb=np.zeros((5, 4, 3)),
        T_world_cam=Pose([1, 2, 3], quat_from_yaw(0.3)),
        T_robot_base_cam=Pose(),
    )
    obs.save_npz(tmp_path / "o.npz")
    o2 = SceneObservation.load_npz(tmp_path / "o.npz")
    assert np.array_equal(o2.depth, obs.depth) and o2.sim_step == 7 and o2.rgb.dtype == np.uint8
    assert o2.T_world_cam.almost_equal(obs.T_world_cam, 1e-12)
    with pytest.raises(ValueError):
        SceneObservation(
            stamp_s=0,
            depth=np.zeros((2, 2)),
            instance_ids=np.zeros((3, 3)),
            K=np.eye(3),
            T_world_cam=Pose(),
            T_robot_base_cam=Pose(),
        )


def test_telemetry_spec():
    T = 4
    d = {k: np.zeros((T,) + v[0]) for k, v in TELEMETRY_KEYS.items()}
    assert validate_telemetry(d) == T
    bad = dict(d)
    bad["robot_q"] = np.zeros((T, 28))
    with pytest.raises(AHError):
        validate_telemetry(bad)
    bad = dict(d)
    bad["ref_q"] = np.zeros((T + 1, 29))
    with pytest.raises(AHError):
        validate_telemetry(bad)
    bad = dict(d)
    del bad["robot_q"]
    with pytest.raises(AHError):
        validate_telemetry(bad)


def test_json_schema_export_uses_this_checkout(tmp_path):
    """The exporter must import the models from this checkout's ``src``, not from an ``agentic_humanoids`` that comes
    first on the interpreter's path (an editable install of another worktree, here a decoy on ``PYTHONPATH``)."""
    import os

    decoy = tmp_path / "agentic_humanoids"
    decoy.mkdir()
    (decoy / "__init__.py").write_text("raise ImportError('decoy agentic_humanoids imported')\n")
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/tools/export_json_schemas.py"), "--check"],
                       capture_output=True, text=True, env=env)  # fmt: skip
    assert "decoy" not in r.stderr and r.returncode == 0, r.stdout + r.stderr


def test_json_schema_golden():
    """schemas/json/*.json equal the exporter output (regenerate: see schemas/json/README.md)."""
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/tools/export_json_schemas.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, (
        r.stdout + r.stderr + "\nIf the schema change is intended, regenerate the goldens: "
        ".envs/sonic/bin/python scripts/tools/export_json_schemas.py (see schemas/json/README.md)"
    )
