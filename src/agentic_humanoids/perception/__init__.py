"""Perception: torso RGB-D camera -> 3D targets -> scene graph in ``robot_base`` (issues 018.1/018.2/068-071/143/154),
tabletop grasp targets (071, ``localize_tabletop``) and the C3p perceived-pelvis estimator (``make_pelvis_pose_provider``).

Pluggable backends (ADR-14): ``gt``, ``oracle``, ``learned``, ``hybrid``; selected by ``configs/perception.yaml: backend``.
Pure-numpy core (camera, FK, localization, scene graph, backends gt/oracle) runs in any env; Isaac RTX capture and the
learned models need the sonic env + a GPU; the MuJoCo twin needs EGL.

Example:
    >>> from agentic_humanoids.perception import load_perception_config, make_backend, PerceptionFrame
    >>> b = make_backend(load_perception_config(["localize.min_pixels=10"]), "oracle")
    >>> b.observe(PerceptionFrame.synthetic_example()).ids()
    ['button_1']
"""

from agentic_humanoids.perception.backends import (
    PerceptionBackend,
    PerceptionResult,
    available_backends,
    make_backend,
)
from agentic_humanoids.perception.camera import CameraModel, camera_pose_world
from agentic_humanoids.perception.config import PerceptionConfig, load_perception_config
from agentic_humanoids.perception.localize import TargetEstimate, estimate_from_mask
from agentic_humanoids.perception.localize_tabletop import GraspTarget, TabletopResult, localize_tabletop
from agentic_humanoids.perception.pelvis_pose import (
    Landmark,
    PelvisEstimate,
    button_landmarks,
    estimate_pelvis_pose,
    make_pelvis_pose_provider,
)
from agentic_humanoids.perception.scene_graph import build_scene_graph, require_object, summarize, to_json
from agentic_humanoids.perception.types import GTObject, PerceptionFrame, RobotState

__all__ = [
    "CameraModel", "GTObject", "GraspTarget", "Landmark", "PelvisEstimate", "TabletopResult", "button_landmarks",
    "estimate_pelvis_pose", "localize_tabletop", "make_pelvis_pose_provider", "PerceptionBackend", "PerceptionConfig", "PerceptionFrame", "PerceptionResult",
    "RobotState", "TargetEstimate", "available_backends", "build_scene_graph", "camera_pose_world",
    "estimate_from_mask", "load_perception_config", "make_backend", "require_object", "summarize", "to_json",
]
