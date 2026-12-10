"""Perception-agent integration (issue 075): ``object_id`` -> numeric target computed from the scene graph.

The LLM only chooses ``(skill_id, object_id)``. ``ground()`` copies the perception estimate (centroid + normal, in
``robot_base``) and attaches ``frame_pose_world`` (the measured robot_base pose in the world at observation time) so
re-grounding (139) can recover the world-frame target. Errors are returned as structured objects, never raised.

A step that names a ``motion`` (``play_motion``) has no object and no target: it becomes
``SkillRequest(skill_id, options={"clip": motion}, target=None)``.

``coordinate_source="llm"`` (H5 ablation only) takes the model-emitted xyz verbatim after finite/shape checks and
marks ``provenance.perception_tier="llm_xyz"``.

Example:
    >>> from agentic_humanoids.agent.models import Subgoal
    >>> from agentic_humanoids.schemas import SceneGraph
    >>> g = SceneGraph.model_validate({"stamp_s": 1.5, "objects": [{"object_id": "button_1", "class": "button",
    ...      "centroid": [1.6, 0.1, 1.2], "extents": [.04, .04, .02], "normal": [-1, 0, 0], "distance_m": 1.6, "bearing_deg": 4}]})
    >>> r = ground(Subgoal(step_id="s1", skill_id="press_button", object_id="button_1"), g, {"pos": [2.0, 0, 0]})
    >>> r.ok, r.request.target.position, r.request.target.frame
    (True, [1.6, 0.1, 1.2], 'robot_base')
    >>> r.request.options["grounding"]["coordinate_source"]
    'perception'
    >>> m = ground(Subgoal(step_id="s1", skill_id="play_motion", motion="squat_001__A359"), g)
    >>> m.request.options["clip"], m.request.target
    ('squat_001__A359', None)
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import Field

from agentic_humanoids.agent.models import Subgoal
from agentic_humanoids.common.errors import ErrorInfo, agent_invalid_output, invalid_request
from agentic_humanoids.frames import Pose
from agentic_humanoids.schemas import SceneGraph, SceneObservation, SkillRequest, TargetSpec
from agentic_humanoids.schemas.api import PoseModel
from agentic_humanoids.schemas.base import AHModel

__all__ = ["GroundResult", "ground", "robot_base_pose_world"]


class GroundResult(AHModel):
    """``SkillRequest`` or a typed error (exactly one of the two is set).

    Example:
        >>> GroundResult(error=agent_invalid_output("x")).ok
        False
    """

    request: SkillRequest | None = None
    error: ErrorInfo | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True iff a request was produced.

        Example:
            >>> GroundResult().ok
            False
        """
        return self.request is not None and self.error is None


def robot_base_pose_world(observation: SceneObservation) -> PoseModel:
    """World pose of the ``robot_base`` frame from an observation (``T_world_cam`` o ``T_robot_base_cam``^-1).

    Example:
        >>> import numpy as np
        >>> from agentic_humanoids.frames import Pose
        >>> o = SceneObservation(stamp_s=0, depth=np.ones((2, 2)), instance_ids=np.zeros((2, 2)), K=np.eye(3),
        ...     T_world_cam=Pose([2.0, 0, 1.0]), T_robot_base_cam=Pose([0.1, 0, 0.9]))
        >>> [round(v, 3) for v in robot_base_pose_world(o).pos]
        [1.9, 0.0, 0.1]
    """
    t = observation.T_world_cam @ observation.T_robot_base_cam.inverse()
    d = t.to_dict()
    return PoseModel(pos=list(map(float, d["pos"])), quat_wxyz=list(map(float, d["quat_wxyz"])))


def _pose_model(p: Any) -> PoseModel | None:
    if p is None:
        return None
    if isinstance(p, PoseModel):
        return p
    if isinstance(p, Pose):
        d = p.to_dict()
        return PoseModel(pos=list(map(float, d["pos"])), quat_wxyz=list(map(float, d["quat_wxyz"])))
    return PoseModel.model_validate(p)


def _ground_motion(step: Subgoal, scene_graph: SceneGraph, seed: int | None) -> GroundResult:
    """Request for a clip-playing step: ``options["clip"]`` only, no target (play_motion needs no object)."""
    if step.object_id is not None:
        return GroundResult(error=agent_invalid_output(f"{step.skill_id} takes no object_id (got {step.object_id!r})", stage="ground", detail={"cause": "unexpected_object_id", "object_id": step.object_id}))  # fmt: skip
    prov = {
        "step_id": step.step_id,
        "stamp_s": scene_graph.stamp_s,
        "coordinate_source": "named_clip",
    }
    try:
        req = SkillRequest(
            skill_id=step.skill_id, slow_down_factor=step.slow_down_factor, seed=seed,
            target=None, options={"clip": step.motion, "grounding": prov},
        )  # fmt: skip
    except Exception as exc:
        return GroundResult(
            error=invalid_request(f"cannot build SkillRequest: {exc}", stage="ground")
        )
    return GroundResult(request=req)


def ground(
    step: Subgoal,
    scene_graph: SceneGraph,
    frame_pose_world: Any = None,
    *,
    observation: SceneObservation | None = None,
    coordinate_source: str = "perception",
    llm_xyz: list[float] | None = None,
    held_object_id: str | None = None,
    perception_tier: str = "gt",
    seed: int | None = None,
) -> GroundResult:
    """Build the API-2 ``SkillRequest`` for one subgoal.

    ``frame_pose_world``: PoseModel / ``Pose`` / dict, or derived from ``observation``; missing -> typed error.
    Errors: unknown ``object_id`` / missing pose / missing xyz -> ``AGENT_INVALID_OUTPUT``; non-finite or
    mis-shaped xyz -> ``INVALID_REQUEST``. A step with ``motion`` set needs neither pose nor object (see module doc).

    Example:
        >>> from agentic_humanoids.agent.models import Subgoal
        >>> from agentic_humanoids.schemas import SceneGraph
        >>> g = SceneGraph(stamp_s=0.0)
        >>> ground(Subgoal(step_id="s1", skill_id="press_button", object_id="nope"), g, {"pos": [0, 0, 0]}).error.code.value
        'AGENT_INVALID_OUTPUT'
        >>> ground(Subgoal(step_id="s1", skill_id="press_button"), g, {"pos": [0, 0, 0]},
        ...        coordinate_source="llm", llm_xyz=[float("nan"), 0, 1]).error.code.value
        'INVALID_REQUEST'
    """
    if step.motion is not None:
        return _ground_motion(step, scene_graph, seed)
    try:
        pose = (
            _pose_model(frame_pose_world)
            if frame_pose_world is not None
            else (robot_base_pose_world(observation) if observation is not None else None)
        )
    except Exception as exc:  # malformed pose
        return GroundResult(
            error=agent_invalid_output(f"bad frame_pose_world: {exc}", stage="ground")
        )
    if pose is None:
        return GroundResult(error=agent_invalid_output("no observation pose: cannot attach frame_pose_world", stage="ground", detail={"cause": "missing_pose"}))  # fmt: skip
    prov: dict[str, Any] = {
        "object_id": step.object_id, "step_id": step.step_id, "stamp_s": scene_graph.stamp_s,
        "coordinate_source": coordinate_source,
    }  # fmt: skip
    normal = None
    if coordinate_source == "llm":
        if llm_xyz is None:
            return GroundResult(error=agent_invalid_output("llm coordinate source but no target_xyz", stage="ground", detail={"cause": "missing_xyz"}))  # fmt: skip
        if len(llm_xyz) != 3 or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in llm_xyz
        ):
            return GroundResult(error=invalid_request("target_xyz must be 3 finite numbers", stage="ground", detail={"cause": "non_finite_target"}))  # fmt: skip
        pos = [float(v) for v in llm_xyz]
        prov["perception_tier"] = "llm_xyz"
    else:
        if step.object_id is None:
            return GroundResult(error=agent_invalid_output("subgoal has no object_id", stage="ground", detail={"cause": "missing_object_id"}))  # fmt: skip
        match = [o for o in scene_graph.objects if o.object_id == step.object_id]
        if not match:
            return GroundResult(error=agent_invalid_output(f"unknown object_id {step.object_id!r}", stage="ground", detail={"cause": "object_not_in_scene_graph", "object_id": step.object_id}))  # fmt: skip
        pos, normal = list(match[0].centroid), match[0].normal
        prov["perception_tier"] = perception_tier
    options: dict[str, Any] = {"grounding": prov}
    if held_object_id:
        options["held_object_id"] = held_object_id
    if step.motion_prompt:  # the agent's text for the motion generator (API-2 forwards it to API-1 options.prompt)
        options["motion_prompt"] = " ".join(step.motion_prompt.split())
    try:
        req = SkillRequest(
            skill_id=step.skill_id,
            object_id=step.object_id,
            slow_down_factor=step.slow_down_factor,
            seed=seed,
            target=TargetSpec(
                position=pos, frame="robot_base", frame_pose_world=pose, approach_normal=normal
            ),
            options=options,
        )
    except Exception as exc:
        return GroundResult(
            error=invalid_request(f"cannot build SkillRequest: {exc}", stage="ground")
        )
    return GroundResult(request=req)
