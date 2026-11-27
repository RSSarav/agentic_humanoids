"""Interop with the teammate perception skill API (humanoid_skill_execution@c14f5de).

Adapted from humanoid_skill_execution@c14f5de. Their repo (``submodules/humanoid_skill_execution``)
is read-only for us and never imported at runtime: ``hse_schema`` is a vendored copy of their data contract and
Protocols; ``hse_reference`` loads their original code for parity tests and the eval script only.

=================== ================================================================================================
module              what it provides
=================== ================================================================================================
``hse_schema``      their ``RGBDFrame``, ``CameraIntrinsics``, ``Detection2D``, ``LiftedPoint``, ``PlaneEstimate``,
                    ``SkillSpec``, ``TargetResult`` / ``TargetStatus`` and the five Protocols; ``to_api`` (copy <-> theirs)
``convert``         PerceptionFrame <-> RGBDFrame (depth 0 <-> NaN, -0.5 px intrinsics, base frame), Candidate ->
                    Detection2D, Detection2D -> mask, TablePlane / RansacPlane -> PlaneEstimate, errors -> TargetStatus,
                    SceneGraph <-> TargetResult
``grounders``       ``HsvGrounder`` (model-free colour masks), ``OpenVocabGrounder`` (OWLv2 / Grounding DINO + SAM 2.1)
``lifter``          ``MaskPlaneLifter`` (``estimate_from_mask`` as their Lifter)
``planes``          ``TablePlaneEstimator`` (our table fit; RANSAC + height band without a mask), ``ransac_surface_mask``
``locator``         ``SimFrameSource`` (FrameSource), ``PipelineTargetLocator`` (TargetLocator over our backends),
                    ``ComposedTargetLocator`` (their pipeline from any Protocol components)
``backend``         ``GrounderBackend`` (any Grounder as our mask source; not registered), ``make_grounder_backend``
``extrinsics``      their head-camera ``T_base_cam`` vs our torso-camera chain (documentation / parity only)
``hsv_ransac``      opt-in backend ``hsv_ransac``: SimFrameSource -> HsvGrounder -> ``RansacPlaneLifter`` -> their
                    ComposedTargetLocator (imported lazily by ``make_backend``; not imported by this package)
``config``          ``configs/perception/interop.yaml``
=================== ================================================================================================

Importing this package has no side effects (no backend registration, nothing loaded from ``submodules/``); it is not
re-exported from ``agentic_humanoids.perception``.

Example:
    >>> from agentic_humanoids.perception.interop import PipelineTargetLocator, TargetStatus, load_interop_config
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> loc = PipelineTargetLocator("gt", PerceptionFrame.synthetic_example)
    >>> r = loc.locate("button", load_interop_config().skill_spec("any"))
    >>> r.status is TargetStatus.OK, r.to_target_loc()
    (True, [1.07, 0.0, 0.24, 1.0, 0.0, 0.0, 0.0])
"""

from agentic_humanoids.perception.interop.backend import GrounderBackend, make_grounder_backend
from agentic_humanoids.perception.interop.config import InteropConfig, load_interop_config
from agentic_humanoids.perception.interop.convert import (
    candidate_to_detection2d,
    detection2d_to_mask,
    error_to_status,
    from_rgbd_frame,
    intrinsics_from_K,
    pose_of_base,
    result_to_scene_object,
    scene_graph_to_result,
    table_plane_to_estimate,
    to_rgbd_frame,
)
from agentic_humanoids.perception.interop.grounders import HsvGrounder, OpenVocabGrounder
from agentic_humanoids.perception.interop.hse_schema import (
    CameraIntrinsics,
    Detection2D,
    FrameSource,
    Grounder,
    Lifter,
    LiftedPoint,
    PlaneEstimate,
    PlaneEstimator,
    RGBDFrame,
    SkillSpec,
    TargetLocator,
    TargetResult,
    TargetStatus,
    to_api,
)
from agentic_humanoids.perception.interop.lifter import MaskPlaneLifter
from agentic_humanoids.perception.interop.locator import ComposedTargetLocator, PipelineTargetLocator, SimFrameSource
from agentic_humanoids.perception.interop.planes import TablePlaneEstimator, ransac_surface_mask

__all__ = [
    "CameraIntrinsics", "ComposedTargetLocator", "Detection2D", "FrameSource", "Grounder", "GrounderBackend",
    "HsvGrounder", "InteropConfig", "Lifter", "LiftedPoint", "MaskPlaneLifter", "OpenVocabGrounder",
    "PipelineTargetLocator", "PlaneEstimate", "PlaneEstimator", "RGBDFrame", "SimFrameSource", "SkillSpec",
    "TablePlaneEstimator", "TargetLocator", "TargetResult", "TargetStatus", "candidate_to_detection2d",
    "detection2d_to_mask", "error_to_status", "from_rgbd_frame", "intrinsics_from_K", "load_interop_config",
    "make_grounder_backend", "pose_of_base", "ransac_surface_mask", "result_to_scene_object", "scene_graph_to_result",
    "table_plane_to_estimate", "to_api", "to_rgbd_frame",
]
