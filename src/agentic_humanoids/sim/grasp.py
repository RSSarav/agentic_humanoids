"""Attachment-grasp abstraction (issue 141, ADR-08) - the pure state machine.

SONIC's G1 asset has fixed Dex3 fingers (``main.urdf``: every hand joint ``type="fixed"``) and its action covers the
29 body joints only, so a physical finger grasp is impossible without breaking the checkpoint. Instead, while the
motion is in its grasp window, the object nearest to the palm point is **attached** when

* ``attach_rule: surface`` (default): the palm point is within ``epsilon_m`` of the object's surface (box / sphere /
  cylinder, oriented), on any side of the hand (also beside the BACK of the hand); or
  ``attach_rule: region``: the object's centre lies inside the palm-side grasp region ``region_palm_m`` (a box in the
  palm frame, between the fixed fingers and the thumb; y is mirrored for the left hand, whose palm faces -y), and
* the palm-object relative speed is below ``max_rel_speed_mps``;

from then on the object keeps a pose relative to the palm (kinematic follow, written by ``grasp_isaac.IsaacAttachDriver``)
until the grasp window ends (**detach** = release). With ``snap: true`` that pose is blended over ``snap_blend_s`` from
the attach-time pose to a canonical in-hand pose (:func:`canonical_rel`: object centre ``snap_pocket_x_m`` along the
fingers, its palm-side face ``snap_gap_m`` off the palm surface, faces aligned with the palm), so the held object
visibly sits in the hand; the attach event reports the attach distance and the snap displacement. Events carry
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
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel

from agentic_humanoids.frames import Pose, mat_to_quat, quat_to_mat

from .paths import repo_root

DEFAULT_YAML = repo_root() / "configs" / "sim" / "grasp.yaml"


class GraspConfig(BaseModel):
    """Grasp parameters (``configs/sim/grasp.yaml``): ``grasp_mode`` (``attach`` = the attachment abstraction below,
    ``physics`` = articulated Dex3 finger grasp, :mod:`.finger_grasp`) and the numbers of each mode.

    Example:
        >>> GraspConfig.from_yaml().epsilon_m, GraspConfig.from_yaml().physics_contact_min_n
        (0.04, 0.5)
    """

    grasp_mode: Literal["attach", "physics"] = "attach"
    physics_region_palm_m: tuple[tuple[float, float, float], tuple[float, float, float]] = ((0.0, -0.01, -0.08), (0.20, 0.15, 0.08))
    physics_contact_min_n: float = 0.5
    epsilon_m: float = 0.04
    max_rel_speed_mps: float = 0.25
    apply_weight: bool = True
    palm_offset_m: tuple[float, float, float] = (0.0415, -0.003, 0.0)
    gravity_off_while_attached: bool = True
    attach_rule: Literal["surface", "region"] = "surface"
    region_palm_m: tuple[tuple[float, float, float], tuple[float, float, float]] = ((0.04, 0.020, -0.044), (0.17, 0.12, 0.044))
    region_max_gap_m: float | None = 0.025
    snap: bool = False
    snap_pocket_x_m: float = 0.085
    snap_palm_surface_m: float = 0.020
    snap_gap_m: float = 0.005
    snap_blend_s: float = 0.3
    snap_keep_z: bool = False
    max_snap_m: float | None = None
    max_snap_deg: float | None = None
    snap_limit: Literal["refuse", "flag"] = "refuse"
    dt_s: float = 0.02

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
        rule: attach rule used (``surface`` | ``region``).
        obj_in_palm_m: attach: object centre in the palm frame at the attach step.
        snap_m / snap_deg: attach: displacement / rotation from the attach-time pose to the canonical in-hand pose
            (None without ``snap``).
        snap_over_limit: attach: the snap exceeded ``max_snap_m`` / ``max_snap_deg`` (possible only with
            ``snap_limit: flag``; ``refuse`` does not attach then and counts a ``snap`` refusal).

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
    rule: str = "surface"
    obj_in_palm_m: list | None = None
    snap_m: float | None = None
    snap_deg: float | None = None
    snap_over_limit: bool = False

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


def primitive_half_extents(shape: str, size) -> np.ndarray:
    """Half extents (x, y, z) of a primitive in its own frame (sphere: radius; cylinder: radius, radius, height / 2).

    Example:
        >>> primitive_half_extents("box", (0.06, 0.06, 0.1)).tolist(), primitive_half_extents("cylinder", (0.04, 0.1, 0)).tolist()
        ([0.03, 0.03, 0.05], [0.04, 0.04, 0.05])
    """
    s = np.asarray(size, float)
    if shape == "box":
        return s[:3] / 2
    if shape == "sphere":
        return np.full(3, s[0])
    if shape == "cylinder":
        return np.array([s[0], s[0], s[1] / 2])
    raise ValueError(f"unknown shape {shape!r}")


def in_region(obj_in_palm, side: str, region, half_y: float | None = None, palm_surface_m: float = 0.020,
              max_gap_m: float | None = None) -> bool:
    """True when an object centre (palm frame) lies in the palm-side grasp region (a right-hand box; y is mirrored for
    the left hand, whose palm faces -y).

    With ``half_y`` (the object's extent along the palm normal) and ``max_gap_m``, the centre must also be close to the
    palm: its palm-side face at most ``max_gap_m`` off the palm surface (``y <= palm_surface_m + half_y + max_gap_m``).

    Example:
        >>> box = ((0.04, 0.020, -0.044), (0.17, 0.12, 0.044))
        >>> in_region([0.09, 0.06, 0.0], "right", box), in_region([0.09, -0.04, 0.0], "right", box), in_region([0.09, -0.06, 0.0], "left", box)
        (True, False, True)
        >>> in_region([0.09, 0.081, 0.0], "right", box, half_y=0.03, max_gap_m=0.025), in_region([0.09, 0.06, 0.05], "right", box)
        (False, False)
    """
    p = np.asarray(obj_in_palm, float).copy()
    if side == "left":
        p[1] = -p[1]
    lo, hi = np.asarray(region[0], float), np.asarray(region[1], float).copy()
    if half_y is not None and max_gap_m is not None:
        hi[1] = min(hi[1], palm_surface_m + float(half_y) + float(max_gap_m))
    return bool(np.all(p >= lo) and np.all(p <= hi))


def _nearest_axis_rotation(R: np.ndarray) -> np.ndarray:
    """The proper signed permutation matrix (faces aligned with the frame axes) nearest to ``R``."""
    import itertools

    best, best_d = np.eye(3), -np.inf
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            for i, (j, sg) in enumerate(zip(perm, signs)):
                M[i, j] = sg
            if np.linalg.det(M) < 0:
                continue
            d = float(np.trace(M.T @ R))
            if d > best_d:
                best, best_d = M, d
    return best


def extent_along_y(shape: str, size, R: np.ndarray) -> float:
    """Half extent of a primitive with rotation ``R`` (object -> palm frame) along the palm normal (frame y).

    Example:
        >>> from agentic_humanoids.frames import quat_from_yaw, quat_to_mat
        >>> R = quat_to_mat(quat_from_yaw(0.5))
        >>> round(extent_along_y("cylinder", (0.04, 0.1, 0), R), 4), round(extent_along_y("box", (0.06, 0.06, 0.1), R), 4)
        (0.04, 0.0407)
    """
    half = primitive_half_extents(shape, size)
    if shape == "sphere":
        return float(half[0])
    if shape == "cylinder":
        ay = abs(float(R[1, 2]))  # axis component along y
        return float(half[0] * np.sqrt(max(0.0, 1.0 - ay * ay)) + half[2] * ay)
    return float(np.abs(R[1]) @ half)


def _axis_align(R: np.ndarray) -> np.ndarray:
    """``R`` turned by the smallest rotation that puts its z axis (a cylinder's axis) on the nearest signed frame axis."""
    z = R[:, 2]
    k = int(np.argmax(np.abs(z)))
    t = np.zeros(3)
    t[k] = np.sign(z[k]) or 1.0
    v, c = np.cross(z, t), float(np.clip(z @ t, -1.0, 1.0))
    if np.linalg.norm(v) < 1e-12:
        return R.copy()
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (np.eye(3) + K + K @ K / (1.0 + c)) @ R


def canonical_rel(shape: str, size, rel0: Pose, side: str, cfg: GraspConfig) -> Pose:
    """Canonical in-hand pose of an object in the palm frame: faces aligned with the palm (boxes: the axis-aligned
    rotation nearest the attach-time one; cylinders: only their axis is put on the nearest palm axis, the turn about it
    is kept (symmetry); spheres keep theirs), centre ``snap_pocket_x_m`` along the
    fingers and in the middle of the hand plate (z = 0; with ``snap_keep_z`` at its attach-time z), its palm-side face ``snap_gap_m`` off the palm surface
    (``snap_palm_surface_m`` from the palm point, toward +y for the right hand, -y for the left).

    Example:
        >>> c = canonical_rel("box", (0.06, 0.06, 0.1), Pose([0.1, 0.05, 0.01]), "right", GraspConfig())
        >>> c.pos.round(3).tolist(), c.quat.round(3).tolist()
        ([0.085, 0.055, 0.0], [1.0, 0.0, 0.0, 0.0])
        >>> canonical_rel("box", (0.06, 0.06, 0.1), Pose([0.1, -0.05, 0.0]), "left", GraspConfig()).pos.round(3).tolist()
        [0.085, -0.055, 0.0]
        >>> canonical_rel("box", (0.06, 0.06, 0.1), Pose([0.1, 0.07, -0.02]), "right", GraspConfig(snap_keep_z=True)).pos.round(3).tolist()
        [0.085, 0.055, -0.02]
        >>> from agentic_humanoids.frames import quat_from_yaw
        >>> r0 = Pose([0.1, 0.07, 0.0], quat_from_yaw(-0.55)); snap_size(r0, canonical_rel("cylinder", (0.04, 0.1, 0), r0, "right", GraspConfig()))[1]
        0.0
    """
    R0 = quat_to_mat(rel0.quat)
    if shape == "sphere":
        R = R0
    elif shape == "cylinder":  # symmetric about its own axis: only tilt the axis onto the nearest palm axis
        R = _axis_align(R0)
    else:
        R = _nearest_axis_rotation(R0)
    half_y = extent_along_y(shape, size, R)  # object extent along the palm normal
    sgn = -1.0 if side == "left" else 1.0
    z = float(rel0.pos[2]) if cfg.snap_keep_z else 0.0  # snap_keep_z: no move across the plate (the region bounds |z|)
    pos = np.array([cfg.snap_pocket_x_m, sgn * (cfg.snap_palm_surface_m + cfg.snap_gap_m + half_y), z])
    return Pose(pos, mat_to_quat(R))


def snap_size(rel0: Pose, rel1: Pose) -> tuple[float, float]:
    """Snap displacement (m) and rotation (deg) from the attach-time relative pose ``rel0`` to the in-hand pose ``rel1``.

    Example:
        >>> snap_size(Pose([0.1, 0.05, 0.0]), Pose([0.085, 0.055, 0.0]))
        (0.01581, 0.0)
    """
    snap_m = round(float(np.linalg.norm(np.asarray(rel1.pos) - np.asarray(rel0.pos))), 5)
    dq = abs(float(np.clip(np.asarray(rel1.quat) @ np.asarray(rel0.quat), -1.0, 1.0)))
    return snap_m, round(float(np.degrees(2 * np.arccos(min(1.0, dq)))), 2)


def blend_pose(a: Pose, b: Pose, t: float) -> Pose:
    """Smoothstep blend from ``a`` (t = 0) to ``b`` (t = 1): position lerp, quaternion slerp.

    Example:
        >>> blend_pose(Pose([0, 0, 0]), Pose([0.1, 0, 0]), 0.5).pos.round(3).tolist()
        [0.05, 0.0, 0.0]
    """
    t = float(np.clip(t, 0.0, 1.0))
    t = t * t * (3 - 2 * t)
    qa, qb = np.asarray(a.quat, float), np.asarray(b.quat, float)
    if qa @ qb < 0:
        qb = -qb
    d = float(np.clip(qa @ qb, -1.0, 1.0))
    if d > 0.9995:
        q = qa + t * (qb - qa)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - t) * th) * qa + np.sin(t * th) * qb) / np.sin(th)
    return Pose(np.asarray(a.pos) + t * (np.asarray(b.pos) - np.asarray(a.pos)), q / np.linalg.norm(q))


class AttachGrasp:
    """Per-environment attach/detach state machine (pure; see module docstring).

    Args:
        cfg: grasp configuration.
        objects: graspable object_id -> (shape, size).
        side: grasping hand (the ``region`` rule and the snap pose mirror y for ``left``).

    Example:
        >>> AttachGrasp(None, {'box': ('box', (0.1, 0.1, 0.1))}).attached is None
        True
    """

    def __init__(self, cfg: GraspConfig | None, objects: dict[str, tuple[str, tuple]], side: str = "right") -> None:
        self.cfg = cfg or GraspConfig()
        self.objects = dict(objects)
        self.side = side
        self.attached: str | None = None
        self.rel: Pose | None = None
        self.events: list[GraspEvent] = []
        self.refusals: dict[str, int] = {"region": 0, "speed": 0, "snap": 0}
        self._rel0: Pose | None = None
        self._rel1: Pose | None = None
        self._k = 0

    def reset(self) -> None:
        """Drop any attachment and clear the event log and the refusal counts.

        Example:
            >>> g = AttachGrasp(None, {}); g.reset(); g.events
            []
        """
        self.attached, self.rel, self.events = None, None, []
        self.refusals = {"region": 0, "speed": 0, "snap": 0}
        self._rel0 = self._rel1 = None
        self._k = 0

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
            why: set[str] = set()
            for oid, (shape, size) in self.objects.items():
                if oid not in obj_poses_w:
                    continue
                d = surface_distance(pp, shape, size, obj_poses_w[oid])
                v = float(np.linalg.norm(np.asarray(palm_vel_w) - np.asarray(obj_vels_w.get(oid, np.zeros(3)))))
                rel0 = palm_pose_w.inverse() @ obj_poses_w[oid]
                near = False
                if self.cfg.attach_rule == "region":
                    half = primitive_half_extents(shape, size)
                    half_y = extent_along_y(shape, size, quat_to_mat(rel0.quat))
                    ok = in_region(rel0.pos, self.side, self.cfg.region_palm_m, half_y, self.cfg.snap_palm_surface_m,
                                   self.cfg.region_max_gap_m)
                    r = float(np.max(half))  # "near": the object overlaps the region box (centre within its extent)
                    grown = (tuple(np.asarray(self.cfg.region_palm_m[0]) - r), tuple(np.asarray(self.cfg.region_palm_m[1]) + r))
                    near = not ok and in_region(rel0.pos, self.side, grown)
                else:
                    ok = d <= self.cfg.epsilon_m
                if not ok:
                    if near:
                        why.add("region")  # at the hand, but not in the palm pocket
                    continue
                if v > self.cfg.max_rel_speed_mps:
                    why.add("speed")
                    continue
                rel1, sm, sd, over = rel0, None, None, False
                if self.cfg.snap:
                    rel1 = canonical_rel(shape, size, rel0, self.side, self.cfg)
                    sm, sd = snap_size(rel0, rel1)
                    over = (self.cfg.max_snap_m is not None and sm > self.cfg.max_snap_m) or (
                        self.cfg.max_snap_deg is not None and sd > self.cfg.max_snap_deg)
                    if over and self.cfg.snap_limit == "refuse":
                        why.add("snap")
                        continue
                if best is None or d < best[1]:
                    best = (oid, d, v, rel0, rel1, sm, sd, bool(over))
            if best is None:
                for k in why:
                    self.refusals[k] += 1
            else:
                oid, d, v, rel0, rel1, snap_m, snap_deg, over = best
                self.attached = oid
                self._rel0, self._rel1, self._k = rel0, rel1, 0
                self.rel = rel0
                out.append(GraspEvent(step, "attach", oid, d, v, self.cfg.grasp_mode, self.cfg.attach_rule,
                                      np.round(rel0.pos, 5).tolist(), snap_m, snap_deg, over))  # fmt: skip
        elif self.attached is not None and not grasp_active:
            oid = self.attached
            pose = obj_poses_w.get(oid, self.object_target(palm_pose_w))
            shape, size = self.objects[oid]
            v = float(np.linalg.norm(np.asarray(palm_vel_w) - np.asarray(obj_vels_w.get(oid, np.zeros(3)))))
            out.append(GraspEvent(step, "detach", oid, surface_distance(pp, shape, size, pose), v,
                                  self.cfg.grasp_mode, self.cfg.attach_rule))
            self.attached, self.rel = None, None
            self._rel0 = self._rel1 = None
        elif self.attached is not None and self._rel1 is not None and self.rel is not self._rel1:
            self._k += 1  # snap blend toward the canonical in-hand pose
            n = max(1, int(round(self.cfg.snap_blend_s / self.cfg.dt_s)))
            self.rel = self._rel1 if self._k >= n else blend_pose(self._rel0, self._rel1, self._k / n)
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
