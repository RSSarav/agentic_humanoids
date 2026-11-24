"""Perception-facing schemas: ``SceneObservation`` (sensor frame data) and ``SceneGraph`` (issue 007/018/070).

``SceneObservation`` holds numpy arrays (depth, normals, instance ids, optional rgb) plus camera geometry.
Camera convention is **OpenCV optical** (x right, y down, z forward); ``T_world_cam`` / ``T_robot_base_cam`` map
camera-frame points into world / robot_base. Arrays persist via :meth:`SceneObservation.save_npz`.

``SceneGraph`` is the JSON the agent sees: objects expressed in ``robot_base``.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.schemas.scene import SceneObservation, SceneGraph, SceneObject
    >>> from agentic_humanoids.frames import Pose
    >>> obs = SceneObservation(stamp_s=1.0, sim_step=50, depth=np.ones((4, 6), np.float32),
    ...     instance_ids=np.zeros((4, 6), np.int32), K=np.eye(3), T_world_cam=Pose(), T_robot_base_cam=Pose())
    >>> obs.height, obs.width
    (4, 6)
    >>> g = SceneGraph(stamp_s=1.0, objects=[SceneObject(object_id="button_1", class_name="button",
    ...     centroid=[0.5, 0, 1], extents=[0.04, 0.04, 0.02], distance_m=0.5, bearing_deg=0.0)])
    >>> g.get("button_1").class_name
    'button'
"""

from __future__ import annotations

import os
from typing import Any, Literal

import numpy as np
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from agentic_humanoids.common.errors import AHError, invalid_request
from agentic_humanoids.frames.pose import Pose
from agentic_humanoids.schemas.base import AHModel, Finite, SchemaVersion, Vec3

__all__ = ["SceneObservation", "SceneObject", "SceneGraph", "RobotSummary"]


class SceneObservation(BaseModel):
    """One camera capture (depth/normals/ids/optional rgb) with its calibration and poses.

    Shapes: ``depth (H,W) float32 m`` (inf/0 = no hit), ``normals (H,W,3) float32`` (camera frame, optional),
    ``instance_ids (H,W) int32`` (0 = background), ``rgb (H,W,3) uint8`` (optional), ``K (3,3)``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    schema_version: SchemaVersion = "1"
    stamp_s: float
    sim_step: int = 0
    depth: np.ndarray
    instance_ids: np.ndarray
    K: np.ndarray
    T_world_cam: Pose
    T_robot_base_cam: Pose
    normals: np.ndarray | None = None
    rgb: np.ndarray | None = None
    camera_convention: Literal["opencv"] = "opencv"
    meta: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """Coerce dtypes and check shapes."""
        d = np.asarray(self.depth, dtype=np.float32)
        if d.ndim != 2:
            raise ValueError("depth must be (H, W)")
        self.depth = d
        h, w = d.shape
        self.instance_ids = np.asarray(self.instance_ids, dtype=np.int32)
        if self.instance_ids.shape != (h, w):
            raise ValueError("instance_ids must match depth shape")
        self.K = np.asarray(self.K, dtype=np.float64)
        if self.K.shape != (3, 3):
            raise ValueError("K must be (3, 3)")
        if self.normals is not None:
            self.normals = np.asarray(self.normals, dtype=np.float32)
            if self.normals.shape != (h, w, 3):
                raise ValueError("normals must be (H, W, 3)")
        if self.rgb is not None:
            self.rgb = np.asarray(self.rgb, dtype=np.uint8)
            if self.rgb.shape != (h, w, 3):
                raise ValueError("rgb must be (H, W, 3)")

    @property
    def height(self) -> int:
        """Image height in pixels."""
        return int(self.depth.shape[0])

    @property
    def width(self) -> int:
        """Image width in pixels."""
        return int(self.depth.shape[1])

    def save_npz(self, path: str | os.PathLike) -> None:
        """Save arrays + poses (no pickle).

        Example:
            >>> import tempfile, os
            >>> o = SceneObservation(stamp_s=0, depth=np.ones((2, 2)), instance_ids=np.zeros((2, 2)),
            ...     K=np.eye(3), T_world_cam=Pose(), T_robot_base_cam=Pose())
            >>> p = os.path.join(tempfile.mkdtemp(), "o.npz"); o.save_npz(p)
            >>> SceneObservation.load_npz(p).depth.shape
            (2, 2)
        """
        import json

        arrs: dict[str, Any] = {
            "depth": self.depth,
            "instance_ids": self.instance_ids,
            "K": self.K,
            "meta_json": np.array(
                json.dumps(
                    {
                        "schema_version": self.schema_version,
                        "stamp_s": self.stamp_s,
                        "sim_step": self.sim_step,
                        "T_world_cam": self.T_world_cam.to_dict(),
                        "T_robot_base_cam": self.T_robot_base_cam.to_dict(),
                        "meta": self.meta,
                    }
                )
            ),
        }
        if self.normals is not None:
            arrs["normals"] = self.normals
        if self.rgb is not None:
            arrs["rgb"] = self.rgb
        np.savez_compressed(str(path), **arrs)

    @classmethod
    def load_npz(cls, path: str | os.PathLike) -> SceneObservation:
        """Inverse of :meth:`save_npz`."""
        import json

        with np.load(str(path), allow_pickle=False) as z:
            m = json.loads(str(z["meta_json"]))
            if m.get("schema_version") != "1":
                raise AHError(invalid_request("unsupported SceneObservation version"))
            return cls(
                stamp_s=m["stamp_s"],
                sim_step=m["sim_step"],
                depth=z["depth"],
                instance_ids=z["instance_ids"],
                K=z["K"],
                normals=z["normals"] if "normals" in z else None,
                rgb=z["rgb"] if "rgb" in z else None,
                T_world_cam=Pose.from_dict(m["T_world_cam"]),
                T_robot_base_cam=Pose.from_dict(m["T_robot_base_cam"]),
                meta=m.get("meta", {}),
            )


class SceneObject(AHModel):
    """One object in the scene graph (``robot_base`` frame, metres).

    Example:
        >>> SceneObject(object_id="mug_red", class_name="mug", color_name="red", centroid=[0.4, 0.1, 0.8],
        ...             extents=[0.08, 0.08, 0.1], distance_m=0.45, bearing_deg=14.0).reachable is None
        True
    """

    object_id: str = Field(min_length=1)
    class_name: str = Field(
        validation_alias=AliasChoices("class_name", "class"), serialization_alias="class"
    )
    color_name: str | None = None
    centroid: Vec3
    extents: Vec3
    normal: Vec3 | None = None
    distance_m: Finite = Field(ge=0)
    bearing_deg: Finite
    reachable: bool | None = None
    visible_fraction: Finite = Field(default=1.0, ge=0, le=1)


class RobotSummary(AHModel):
    """Robot state summary inside a scene graph.

    Example:
        >>> RobotSummary(pelvis_height=0.79, heading_rad=0.0).pelvis_height
        0.79
    """

    pelvis_height: Finite = 0.79
    heading_rad: Finite = 0.0


class SceneGraph(AHModel):
    """What the agent sees: objects in ``robot_base`` plus robot summary. Deterministic order = given order.

    Example:
        >>> SceneGraph(stamp_s=0.0).frame
        'robot_base'
    """

    schema_version: SchemaVersion = "1"
    stamp_s: Finite
    frame: Literal["robot_base"] = "robot_base"
    objects: list[SceneObject] = Field(default_factory=list)
    robot: RobotSummary = Field(default_factory=RobotSummary)

    def get(self, object_id: str) -> SceneObject:
        """Look up an object by id.

        Raises:
            AHError: ``PERCEPTION_FAILED`` is *not* used here; unknown id -> ``INVALID_REQUEST``.
        """
        for o in self.objects:
            if o.object_id == object_id:
                return o
        raise AHError(invalid_request(f"unknown object_id {object_id!r}", stage="agent"))

    def ids(self) -> list[str]:
        """All object ids in order."""
        return [o.object_id for o in self.objects]
