"""Perception data types: the file-in/file-out frame (``PerceptionFrame``) and per-object estimates.

A ``PerceptionFrame`` is what a capture writes and what every backend reads (``sim_state`` in
``PerceptionBackend.observe``). It wraps the foundation ``SceneObservation`` (rgb, depth, ids, K, poses) and adds
the simulator robot state and the ground-truth object list. Backends may only use the fields their tier allows:

========== =================================================================================
gt         ``gt_objects`` + ``robot`` (no sensing)
oracle     ``obs.depth`` + ``obs.instance_ids`` + ``labels`` (oracle segmentation) + camera poses
learned    ``obs.rgb`` + ``obs.K`` + camera poses (+ a monocular depth model)
hybrid     ``obs.rgb`` + ``obs.depth`` (or ``labels`` for the oracle-mask cell) + camera poses
========== =================================================================================

Example:
    >>> import numpy as np, tempfile, os
    >>> from agentic_humanoids.frames import Pose
    >>> f = PerceptionFrame.synthetic_example()
    >>> p = os.path.join(tempfile.mkdtemp(), "f.npz"); f.save(p)
    >>> g = PerceptionFrame.load(p)
    >>> g.gt_objects[0].object_id, g.labels[1], g.obs.depth.shape
    ('button_1', 'button_1', (48, 64))
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.frames import Pose, make_robot_base
from agentic_humanoids.schemas.scene import SceneObservation


class GTObject(BaseModel):
    """Ground truth of one task object, world frame (from the simulator; only ``gt`` and evaluation read it).

    ``position_w`` is the task point (button: centre of the cap's rest face; box prop: centre of the face toward the
    robot); ``normal_w`` points toward the robot. ``extents`` is the object-frame box size (x = into the object along
    ``-normal_w``, y lateral, z up), the sim ground-truth convention; the scene graph turns it into a robot_base AABB.

    Example:
        >>> GTObject(object_id="button_1", class_name="button", position_w=[1, 0, 1.1]).normal_w
        [-1.0, 0.0, 0.0]
    """

    model_config = ConfigDict(extra="forbid")
    object_id: str
    class_name: str
    color_name: str | None = None
    position_w: list[float] = Field(min_length=3, max_length=3)
    normal_w: list[float] = Field(default_factory=lambda: [-1.0, 0.0, 0.0], min_length=3, max_length=3)
    extents: list[float] = Field(default_factory=lambda: [0.015, 0.08, 0.08], min_length=3, max_length=3)


@dataclass
class RobotState:
    """Simulator robot state at capture time (world, wxyz, MuJoCo joint order).

    Example:
        >>> RobotState(Pose([0, 0, 0.76]), np.zeros(29)).robot_base_w().pos.tolist()
        [0.0, 0.0, 0.0]
    """

    pelvis_w: Pose
    q: np.ndarray

    def robot_base_w(self) -> Pose:
        """Yaw-only ``robot_base`` frame of this pelvis pose (z = 0).

        Example:
            >>> RobotState(Pose([0.5, 0.2, 0.76]), np.zeros(29)).robot_base_w().pos.tolist()
            [0.5, 0.2, 0.0]
        """
        return make_robot_base(self.pelvis_w)


@dataclass
class PerceptionFrame:
    """One capture: observation + robot state + ground truth + segmentation labels.

    Attributes:
        obs: foundation ``SceneObservation`` (``instance_ids`` uses our object index, 0 = background).
        robot: simulator robot state.
        gt_objects: ground-truth task objects.
        labels: instance index -> object id (``button_1``, ``wall_1``, ``robot``, ``ground``).
        source: ``isaac_rtx`` | ``mujoco_twin`` | ``synthetic``.
        frame_id: stable id (e.g. ``f007``).
        extra: free-form JSON-serialisable diagnostics (e.g. the simulator's own camera pose ``sim_camera_w``, the
            per-frame 068 guard ``extrinsics_dev``, the capture ``cell``).

    Example:
        >>> f = PerceptionFrame.synthetic_example()
        >>> f.source, f.frame_id, f.obs.rgb.shape, f.labels
        ('synthetic', 'syn000', (48, 64, 3), {1: 'button_1', 2: 'wall_1'})
    """

    obs: SceneObservation
    robot: RobotState
    gt_objects: list[GTObject]
    labels: dict[int, str]
    source: str = "synthetic"
    frame_id: str = "f000"
    extra: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | os.PathLike) -> None:
        """Write one ``.npz`` (arrays + JSON metadata, no pickle).

        Example:
            >>> import tempfile
            >>> p = os.path.join(tempfile.mkdtemp(), "f.npz"); PerceptionFrame.synthetic_example().save(p)
            >>> sorted(np.load(p).files)
            ['K', 'depth', 'instance_ids', 'meta_json', 'rgb']
        """
        self.obs.meta = {
            **{k: v for k, v in self.obs.meta.items() if k != "perception"},
            "perception": {
                "robot": {"pelvis_w": self.robot.pelvis_w.to_dict(), "q": [float(x) for x in self.robot.q]},
                "gt_objects": [o.model_dump() for o in self.gt_objects],
                "labels": {str(k): v for k, v in self.labels.items()},
                "source": self.source,
                "frame_id": self.frame_id,
                "extra": self.extra,
            },
        }
        self.obs.save_npz(path)

    @staticmethod
    def load(path: str | os.PathLike) -> PerceptionFrame:
        """Inverse of :meth:`save`.

        Example:
            >>> import tempfile
            >>> p = os.path.join(tempfile.mkdtemp(), "f.npz"); PerceptionFrame.synthetic_example().save(p)
            >>> g = PerceptionFrame.load(p)
            >>> g.frame_id, g.robot.pelvis_w.pos.tolist(), g.gt_objects[0].position_w
            ('syn000', [-0.08, 0.0, 0.76], [0.99, 0.0, 1.0])
        """
        obs = SceneObservation.load_npz(path)
        m = obs.meta["perception"]
        return PerceptionFrame(
            obs=obs,
            robot=RobotState(Pose.from_dict(m["robot"]["pelvis_w"]), np.asarray(m["robot"]["q"], np.float64)),
            gt_objects=[GTObject(**o) for o in m["gt_objects"]],
            labels={int(k): v for k, v in m["labels"].items()},
            source=m.get("source", "synthetic"),
            frame_id=m.get("frame_id", "f000"),
            extra=m.get("extra", {}),
        )

    def label_index(self, object_id: str) -> int | None:
        """Instance index of ``object_id`` (None if absent).

        Example:
            >>> PerceptionFrame.synthetic_example().label_index("button_1")
            1
        """
        for k, v in self.labels.items():
            if v == object_id:
                return k
        return None

    @staticmethod
    def synthetic_example(width: int = 64, height: int = 48) -> PerceptionFrame:
        """A tiny analytic frame: wall plane at z=1 m, a 0.1 m square button patch 1 cm proud at the centre.

        Example:
            >>> f = PerceptionFrame.synthetic_example()
            >>> int((f.obs.instance_ids == 1).sum()) > 0, float(f.obs.depth.max())
            (True, 1.0)
        """
        fx = 0.5 * width / np.tan(np.radians(27.5))
        K = np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1.0]])
        depth = np.ones((height, width), np.float32)
        ids = np.full((height, width), 2, np.int32)
        cols, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        x = (cols - width / 2) / fx
        y = (rows - height / 2) / fx
        cap = (np.abs(x * 0.99) < 0.05) & (np.abs(y * 0.99) < 0.05)
        depth[cap] = 0.99
        ids[cap] = 1
        rgb = np.full((height, width, 3), 190, np.uint8)
        rgb[cap] = (230, 50, 25)
        # camera at world (0,0,1) looking along world +x (OpenCV axes: x=-y_w, y=-z_w, z=x_w)
        from agentic_humanoids.perception.camera import LINK_FROM_CV

        T_wc = Pose([0.0, 0.0, 1.0]) @ Pose.from_rotation(LINK_FROM_CV)
        pelvis = Pose([-0.08, 0.0, 0.76])
        T_rb_c = make_robot_base(pelvis).inverse() @ T_wc
        obs = SceneObservation(stamp_s=0.0, sim_step=0, depth=depth, instance_ids=ids, K=K, rgb=rgb,
                               T_world_cam=T_wc, T_robot_base_cam=T_rb_c)
        gt = [GTObject(object_id="button_1", class_name="button", color_name="red", position_w=[0.99, 0.0, 1.0],
                       extents=[0.01, 0.1, 0.1])]
        return PerceptionFrame(obs=obs, robot=RobotState(pelvis, np.zeros(29)), gt_objects=gt,
                               labels={1: "button_1", 2: "wall_1"}, source="synthetic", frame_id="syn000")
