"""Attachment-grasp abstraction (issue 141, ADR-08) - the pure state machine.

SONIC's G1 asset has fixed Dex3 fingers (``main.urdf``: every hand joint ``type="fixed"``) and its action covers the
29 body joints only, so a physical finger grasp is impossible without breaking the checkpoint. Instead, while the
motion is in its grasp window, the object nearest to the palm point is **attached** when

* the palm point is within ``epsilon_m`` of the object's surface (box / sphere / cylinder, oriented), and
* the palm-object relative speed is below ``max_rel_speed_mps``;

from then on the object keeps its attach-time pose relative to the palm (kinematic follow, written by
``grasp_isaac.IsaacAttachDriver``) until the grasp window ends (**detach** = release). Events carry
``grasp_mode="attach"`` and must be disclosed in every result ("attachment grasp").

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.frames import Pose
    >>> g = AttachGrasp(GraspConfig(), {"box": ("box", (0.06, 0.06, 0.1))})
    >>> box = {"box": Pose([0.5, 0, 0.9])}
    >>> g.update(0, False, Pose([0.5, 0, 0.97]), np.zeros(3), box, {"box": np.zeros(3)})   # window closed
    []
    >>> [e.kind for e in g.update(1, True, Pose([0.5, 0, 0.97]), np.zeros(3), box, {"box": np.zeros(3)})]
    ['attach']
    >>> np.round(g.object_target(Pose([0.5, 0, 1.17])).pos, 3).tolist()      # palm lifted 0.2 m
    [0.5, 0.0, 1.1]
    >>> [e.kind for e in g.update(2, False, Pose([0.5, 0, 1.17]), np.zeros(3), box, {"box": np.zeros(3)})]
    ['detach']
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel

from agentic_humanoids.frames import Pose

from .paths import repo_root

DEFAULT_YAML = repo_root() / "configs" / "sim" / "grasp.yaml"


class GraspConfig(BaseModel):
    """Attachment-grasp parameters (``configs/sim/grasp.yaml``).

    Example:
        >>> GraspConfig.from_yaml().epsilon_m
        0.04
    """

    grasp_mode: str = "attach"
    epsilon_m: float = 0.04
    max_rel_speed_mps: float = 0.25
    apply_weight: bool = True
    palm_offset_m: tuple[float, float, float] = (0.0415, -0.003, 0.0)
    gravity_off_while_attached: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_YAML) -> GraspConfig:
        """Load the YAML config.

        Example:
            >>> GraspConfig.from_yaml().grasp_mode
            'attach'
        """
        with open(path) as f:
            return cls(**(yaml.safe_load(f) or {}))


@dataclass
class GraspEvent:
    """One attach / detach event (logged into telemetry).

    Attributes:
        step: control step.
        kind: "attach" or "detach".
        object_id: object concerned.
        distance_m: palm-to-surface distance at the event.
        rel_speed_mps: palm-object relative speed at the event.
        grasp_mode: always "attach" (disclosure).

    Example:
        >>> GraspEvent(3, 'attach', 'box', 0.01, 0.0).grasp_mode
        'attach'
    """

    step: int
    kind: str
    object_id: str
    distance_m: float
    rel_speed_mps: float
    grasp_mode: str = "attach"

    def to_dict(self) -> dict:
        """JSON-ready dict.

        Example:
            >>> GraspEvent(3, 'detach', 'box', 0.01, 0.0).to_dict()['kind']
            'detach'
        """
        return asdict(self)


def surface_distance(point_w: np.ndarray, shape: str, size, pose_w: Pose) -> float:
    """Distance from a world point to the surface of a primitive (0 inside).

    Args:
        point_w: (3,) world point.
        shape: "box" (size = edge lengths), "sphere" (size[0] = radius), "cylinder" (radius, height; axis = z).
        size: shape size.
        pose_w: object pose (centre).

    Example:
        >>> surface_distance(np.array([0, 0, 0.2]), "box", (0.1, 0.1, 0.1), Pose())
        0.15
        >>> round(surface_distance(np.array([0.1, 0, 0]), "sphere", (0.04, 0, 0), Pose()), 3)
        0.06
    """
    p = pose_w.inverse().apply(np.asarray(point_w, float))
    s = np.asarray(size, float)
    if shape == "box":
        return float(np.round(np.linalg.norm(np.maximum(np.abs(p) - s / 2, 0.0)), 12))
    if shape == "sphere":
        return float(max(np.linalg.norm(p) - s[0], 0.0))
    if shape == "cylinder":
        radial = max(np.linalg.norm(p[:2]) - s[0], 0.0)
        axial = max(abs(p[2]) - s[1] / 2, 0.0)
        return float(np.hypot(radial, axial))
    raise ValueError(f"unknown shape {shape!r}")


class AttachGrasp:
    """Per-environment attach/detach state machine (pure; see module docstring).

    Args:
        cfg: grasp configuration.
        objects: graspable object_id -> (shape, size).

    Example:
        >>> AttachGrasp(None, {'box': ('box', (0.1, 0.1, 0.1))}).attached is None
        True
    """

    def __init__(self, cfg: GraspConfig | None, objects: dict[str, tuple[str, tuple]]) -> None:
        self.cfg = cfg or GraspConfig()
        self.objects = dict(objects)
        self.attached: str | None = None
        self.rel: Pose | None = None
        self.events: list[GraspEvent] = []

    def reset(self) -> None:
        """Drop any attachment and clear the event log.

        Example:
            >>> g = AttachGrasp(None, {}); g.reset(); g.events
            []
        """
        self.attached, self.rel, self.events = None, None, []

    def palm_point(self, hand_pose_w: Pose) -> np.ndarray:
        """World position of the palm point for a hand-body pose (``palm_offset_m`` in the hand frame).

        Example:
            >>> AttachGrasp(GraspConfig(), {}).palm_point(Pose([1.0, 0, 1.0])).round(4).tolist()
            [1.0415, -0.003, 1.0]
        """
        return hand_pose_w.apply(np.asarray(self.cfg.palm_offset_m, float))

    def update(self, step: int, grasp_active: bool, palm_pose_w: Pose, palm_vel_w: np.ndarray,
               obj_poses_w: dict[str, Pose], obj_vels_w: dict[str, np.ndarray]) -> list[GraspEvent]:
        """Advance one control step; returns the events of this step (also appended to ``events``).

        Args:
            step: control step index.
            grasp_active: True inside the motion's grasp window.
            palm_pose_w: palm pose (the frame the object is welded to; its origin is the palm point).
            palm_vel_w: (3,) palm linear velocity.
            obj_poses_w: object_id -> pose (graspable objects).
            obj_vels_w: object_id -> (3,) linear velocity.

        Example:
            >>> g = AttachGrasp(GraspConfig(), {'b': ('sphere', (0.04, 0, 0))})
            >>> [e.kind for e in g.update(0, True, Pose([0, 0, 0.06]), np.zeros(3), {'b': Pose()}, {})]
            ['attach']
        """
        out: list[GraspEvent] = []
        pp = palm_pose_w.pos
        if self.attached is None and grasp_active:
            best = None
            for oid, (shape, size) in self.objects.items():
                if oid not in obj_poses_w:
                    continue
                d = surface_distance(pp, shape, size, obj_poses_w[oid])
                v = float(np.linalg.norm(np.asarray(palm_vel_w) - np.asarray(obj_vels_w.get(oid, np.zeros(3)))))
                if d <= self.cfg.epsilon_m and v <= self.cfg.max_rel_speed_mps and (best is None or d < best[1]):
                    best = (oid, d, v)
            if best is not None:
                self.attached = best[0]
                self.rel = palm_pose_w.inverse() @ obj_poses_w[best[0]]
                out.append(GraspEvent(step, "attach", best[0], best[1], best[2], self.cfg.grasp_mode))
        elif self.attached is not None and not grasp_active:
            oid = self.attached
            pose = obj_poses_w.get(oid, self.object_target(palm_pose_w))
            shape, size = self.objects[oid]
            v = float(np.linalg.norm(np.asarray(palm_vel_w) - np.asarray(obj_vels_w.get(oid, np.zeros(3)))))
            out.append(GraspEvent(step, "detach", oid, surface_distance(pp, shape, size, pose), v,
                                  self.cfg.grasp_mode))
            self.attached, self.rel = None, None
        self.events.extend(out)
        return out

    def object_target(self, palm_pose_w: Pose) -> Pose:
        """Pose the attached object must have for the current palm pose (``palm @ rel``).

        Example:
            >>> g = AttachGrasp(GraspConfig(), {'b': ('sphere', (0.04, 0, 0))})
            >>> _ = g.update(0, True, Pose([0, 0, 0.06]), np.zeros(3), {'b': Pose()}, {})
            >>> g.object_target(Pose([0, 0, 0.26])).pos.round(3).tolist()
            [0.0, 0.0, 0.2]
        """
        if self.rel is None:
            raise RuntimeError("no object attached")
        return palm_pose_w @ self.rel


def grasp_window_from_phases(phases: list, start_phase: str = "contact", release_frame: int | None = None,
                             n_frames: int | None = None) -> tuple[int, int]:
    """Grasp window ``[start, end)`` in motion frames: from the start of ``start_phase`` to ``release_frame``
    (default: the end of the motion).

    Example:
        >>> grasp_window_from_phases([["reach", 20, 37], ["contact", 37, 38], ["retract", 38, 215]])
        (37, 215)
        >>> grasp_window_from_phases([["contact", 37, 38], ["retract", 38, 215]], release_frame=120)
        (37, 120)
    """
    start = next(int(s) for name, s, _ in phases if name == start_phase)
    end = release_frame if release_frame is not None else (n_frames or max(int(e) for _, _, e in phases))
    return start, int(end)
