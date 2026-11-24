"""Vendored copy of the teammate's perception skill API (data contract + component Protocols). Pure numpy.

Adapted from humanoid_skill_execution@c14f5de (``perception/api/schema.py`` and
``perception/api/interfaces.py``). Class names,
fields, validation and methods are kept **identical** so a component written against their API works unchanged on these
objects (their Protocols are structural) and :func:`to_api` can rebuild every object as the class of their own module
(``to_api(result, their_api_module)``) when an executor compares enum identity. Our runtime never imports
``submodules/`` (see ``interop/hse_reference.py`` for the verification-only loader used by tests and the eval script).

Additions: docstring examples, ``__all__``, :func:`to_api`. Nothing else differs from c14f5de
(``tests/unit/test_perception_interop.py`` checks field-by-field parity when the submodule is present).

Their frame conventions (lengths in metres):

* **base frame**: the robot root frame when the skill starts, x forward, y left, z up -- the frame DreamControl's
  ``target_loc`` is expressed in (``rel_pose_object``, relative to the **pelvis**). Our converters take an explicit base
  (``pelvis`` | ``robot_base`` | ``world``); the locator defaults to ``pelvis``.
* **camera frame**: optical, x right, y down, z forward (same as ours, ADR-06).
* **pixels**: ``(u, v)`` = (column, row) **integer-centre** convention (pixel ``u`` covers ``[u - 0.5, u + 0.5)``,
  RealSense/OpenCV ``ppx``). Ours is continuous (centre ``u + 0.5``, ``cx = W / 2``), so their ``cx = ours - 0.5`` and
  their ``uv = ours - 0.5`` (``interop.convert``).

Example:
    >>> import numpy as np
    >>> k = CameraIntrinsics(615.0, 615.0, 319.5, 239.5, 640, 480)
    >>> f = RGBDFrame(np.zeros((480, 640, 3), np.uint8), np.full((480, 640), 2.0, np.float32), k, np.eye(4), 0.0)
    >>> f.points_base(np.eye(480, 640, dtype=bool) & False).shape, TargetStatus("ok") is TargetStatus.OK
    ((0, 3), True)
"""

from __future__ import annotations

import dataclasses
import enum
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

HSE_COMMIT = "c14f5de"

__all__ = [
    "CameraIntrinsics", "Detection2D", "FrameSource", "Grounder", "HSE_COMMIT", "Lifter", "LiftedPoint",
    "PlaneEstimate", "PlaneEstimator", "RGBDFrame", "SkillSpec", "TargetLocator", "TargetResult", "TargetStatus",
    "to_api",
]


# ----------------------------------------------------------------------------- schema (their schema.py)
@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics valid for an image of exactly ``width`` x ``height`` (integer-centre pixels).

    Example:
        >>> CameraIntrinsics(615.0, 615.0, 319.5, 239.5, 640, 480).K[0].tolist()
        [615.0, 0.0, 319.5]
        >>> CameraIntrinsics(615.0, 615.0, 319.5, 239.5, 640, 480).scaled(320, 240).fx
        307.5
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError(f"focal lengths must be positive, got fx={self.fx}, fy={self.fy}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"image size must be positive, got {self.width}x{self.height}")

    @property
    def K(self) -> np.ndarray:
        """3x3 matrix.

        Example:
            >>> CameraIntrinsics(1.0, 2.0, 3.0, 4.0, 8, 8).K.tolist()
            [[1.0, 0.0, 3.0], [0.0, 2.0, 4.0], [0.0, 0.0, 1.0]]
        """
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def scaled(self, width: int, height: int) -> CameraIntrinsics:
        """Intrinsics for the same camera after resizing the image to ``width`` x ``height`` (their formula, kept
        as is; our detectors map boxes back to the original image, so we never call it).

        Example:
            >>> CameraIntrinsics(600.0, 600.0, 320.0, 240.0, 640, 480).scaled(320, 240).cx
            160.0
        """
        sx, sy = width / self.width, height / self.height
        return CameraIntrinsics(fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx, cy=self.cy * sy, width=width,
                                height=height)


@dataclass(frozen=True, eq=False)
class RGBDFrame:
    """One aligned RGB-D capture plus the camera pose at capture time.

    ``depth_m`` is registered to ``rgb``; invalid depth is NaN, never 0. ``T_base_cam`` maps camera points to the base
    frame (``p_base = T_base_cam @ [p_cam, 1]``).

    Example:
        >>> k = CameraIntrinsics(1.0, 1.0, 0.5, 0.5, 2, 2)
        >>> f = RGBDFrame(np.zeros((2, 2, 3), np.uint8), np.array([[1.0, np.nan], [1.0, 1.0]]), k, np.eye(4), 0.0)
        >>> f.points_base().tolist()
        [[-0.5, -0.5, 1.0], [-0.5, 0.5, 1.0], [0.5, 0.5, 1.0]]
        >>> try:
        ...     RGBDFrame(f.rgb, np.zeros((2, 2)), k, np.eye(4), 0.0)
        ... except ValueError as e:
        ...     str(e)
        'depth_m contains zeros; mark invalid depth as NaN'
    """

    rgb: np.ndarray  # (H, W, 3) uint8, RGB order
    depth_m: np.ndarray  # (H, W) float, meters, NaN = invalid
    intrinsics: CameraIntrinsics
    T_base_cam: np.ndarray  # (4, 4) float64, rigid transform
    stamp: float  # seconds, same clock as the robot state
    camera_id: str = "head"

    def __post_init__(self) -> None:
        h, w = self.intrinsics.height, self.intrinsics.width
        if self.rgb.shape != (h, w, 3) or self.rgb.dtype != np.uint8:
            raise ValueError(f"rgb must be ({h}, {w}, 3) uint8, got {self.rgb.shape} {self.rgb.dtype}")
        if self.depth_m.shape != (h, w) or not np.issubdtype(self.depth_m.dtype, np.floating):
            raise ValueError(f"depth_m must be ({h}, {w}) float, got {self.depth_m.shape} {self.depth_m.dtype}")
        if np.any(self.depth_m == 0):
            raise ValueError("depth_m contains zeros; mark invalid depth as NaN")
        _check_rigid_transform(self.T_base_cam, "T_base_cam")

    def points_base(self, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Back-project valid depth pixels (optionally under ``mask``) to an (N, 3) base-frame cloud.

        Example:
            >>> k = CameraIntrinsics(1.0, 1.0, 0.0, 0.0, 1, 1)
            >>> T = np.eye(4); T[:3, 3] = [0.0, 0.0, 1.0]
            >>> RGBDFrame(np.zeros((1, 1, 3), np.uint8), np.full((1, 1), 2.0), k, T, 0.0).points_base().tolist()
            [[0.0, 0.0, 3.0]]
        """
        valid = np.isfinite(self.depth_m)
        if mask is not None:
            valid &= np.asarray(mask, dtype=bool)
        v, u = np.nonzero(valid)
        z = self.depth_m[v, u].astype(np.float64)
        k = self.intrinsics
        p_cam = np.stack([(u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z], axis=1)
        return p_cam @ self.T_base_cam[:3, :3].T + self.T_base_cam[:3, 3]


@dataclass(frozen=True, eq=False)
class Detection2D:
    """A grounded object hypothesis in image space (``RGBDFrame.rgb`` resolution, integer-centre pixels).

    Example:
        >>> Detection2D((10.0, 5.0), 0.9, "red mug").uv
        (10.0, 5.0)
        >>> try:
        ...     Detection2D((0.0, 0.0), 1.5)
        ... except ValueError as e:
        ...     str(e)
        'score must be in [0, 1], got 1.5'
    """

    uv: Tuple[float, float]  # point to lift: (column, row)
    score: float  # in [0, 1], comparable across detections of one call only
    label: str = ""
    box: Optional[np.ndarray] = None  # (4,) x_min, y_min, x_max, y_max
    mask: Optional[np.ndarray] = None  # (H, W) bool

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {self.score}")
        if self.box is not None and np.shape(self.box) != (4,):
            raise ValueError(f"box must have shape (4,), got {np.shape(self.box)}")


@dataclass(frozen=True, eq=False)
class LiftedPoint:
    """A detection back-projected to 3D in the camera frame.

    Example:
        >>> LiftedPoint(np.array([0.0, 0.0, 1.2]), 1.2, 350).depth_std_m != LiftedPoint(np.zeros(3), 0, 0).depth_std_m
        True
    """

    p_cam: np.ndarray  # (3,) meters, camera optical frame
    depth_m: float  # robust depth estimate used for the lift
    num_valid_px: int  # how many valid depth pixels supported the estimate
    depth_std_m: float = float("nan")  # spread of depth over the support region


@dataclass(frozen=True, eq=False)
class PlaneEstimate:
    """A support plane ``normal @ p + offset = 0`` in the base frame, normal oriented upward (``normal[2] >= 0``).

    Example:
        >>> p = PlaneEstimate(np.array([0.0, 0.0, 1.0]), -0.86, 1000, 0.9, 0.001)
        >>> p.height_at(0.5, 0.0), p.signed_distance([0.5, 0.0, 0.96]).round(3)
        (0.86, 0.1)
    """

    normal: np.ndarray  # (3,) unit vector, base frame
    offset: float  # meters
    num_inliers: int
    inlier_ratio: float  # inliers / valid points considered, in [0, 1]
    rmse_m: float  # inlier distance to the plane
    stamp: float = float("nan")  # stamp of the frame this came from

    def __post_init__(self) -> None:
        n = np.asarray(self.normal, dtype=np.float64).reshape(3)
        if not np.isclose(np.linalg.norm(n), 1.0, atol=1e-6) or n[2] < 0:
            raise ValueError(f"normal must be a unit vector with z >= 0, got {self.normal!r}")
        object.__setattr__(self, "normal", n)

    def signed_distance(self, p_base: np.ndarray) -> np.ndarray:
        """Height of base-frame point(s) above the plane, in meters.

        Example:
            >>> PlaneEstimate(np.array([0.0, 0.0, 1.0]), -1.0, 3, 1.0, 0.0).signed_distance([[0, 0, 1.5]]).tolist()
            [0.5]
        """
        return np.asarray(p_base, dtype=np.float64) @ self.normal + self.offset

    def height_at(self, x: float, y: float) -> float:
        """Base-frame z of the plane at (x, y). Raises for a vertical plane.

        Example:
            >>> PlaneEstimate(np.array([0.0, 0.0, 1.0]), -0.2, 3, 1.0, 0.0).height_at(1.0, 2.0)
            0.2
        """
        nx, ny, nz = self.normal
        if nz < 1e-6:
            raise ValueError("plane is vertical; height is undefined")
        return -(nx * x + ny * y + self.offset) / nz


@dataclass(frozen=True, eq=False)
class SkillSpec:
    """What a DreamControl skill accepts as a target: the trained base-frame box ``bounds`` (3, 2), an optional fixed
    z and a base-frame grasp offset.

    Example:
        >>> s = SkillSpec("button_press", [[0.43, 0.54], [-0.27, -0.04], [0.13, 0.29]])
        >>> s.contains([0.45, -0.2, 0.2]), s.contains([1.2, 0.0, 0.3])
        (True, False)
    """

    name: str
    bounds: np.ndarray  # (3, 2) [[x_min, x_max], [y_min, y_max], [z_min, z_max]]
    fixed_z: Optional[float] = None  # override z, as the trained policy expects
    grasp_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))  # base frame

    def __post_init__(self) -> None:
        b = np.asarray(self.bounds, dtype=np.float64)
        if b.shape != (3, 2) or np.any(b[:, 0] > b[:, 1]):
            raise ValueError(f"bounds must be (3, 2) with min <= max, got {self.bounds!r}")
        object.__setattr__(self, "bounds", b)
        object.__setattr__(self, "grasp_offset", np.asarray(self.grasp_offset, dtype=np.float64).reshape(3))

    def contains(self, p_base: np.ndarray) -> bool:
        """True if ``p_base`` lies inside ``bounds`` (inclusive).

        Example:
            >>> SkillSpec("x", [[0, 1], [0, 1], [0, 1]]).contains([1.0, 0.5, 0.0])
            True
        """
        p = np.asarray(p_base, dtype=np.float64).reshape(3)
        return bool(np.all(p >= self.bounds[:, 0]) and np.all(p <= self.bounds[:, 1]))


class TargetStatus(enum.Enum):
    """Outcome of a target query.

    Example:
        >>> [s.value for s in TargetStatus]
        ['ok', 'not_found', 'low_confidence', 'no_depth', 'out_of_distribution']
    """

    OK = "ok"
    NOT_FOUND = "not_found"  # grounder returned no usable detection
    LOW_CONFIDENCE = "low_confidence"  # best detection below threshold
    NO_DEPTH = "no_depth"  # no valid depth at the detection
    OUT_OF_DISTRIBUTION = "out_of_distribution"  # outside SkillSpec.bounds


@dataclass(frozen=True, eq=False)
class TargetResult:
    """Output of a target query, never silently clamped: ``raw_base`` = perceived point, ``target_base`` = after the
    skill adaptation (grasp offset, fixed z), both in the base frame.

    Example:
        >>> r = TargetResult(TargetStatus.OK, "button_press", "button", np.array([0.45, -0.2, 0.2]))
        >>> r.ok, r.to_target_loc()
        (True, [0.45, -0.2, 0.2, 1.0, 0.0, 0.0, 0.0])
        >>> TargetResult(TargetStatus.NOT_FOUND, "button_press", "button").ok
        False
    """

    status: TargetStatus
    skill: str
    query: str
    target_base: Optional[np.ndarray] = None  # (3,)
    raw_base: Optional[np.ndarray] = None  # (3,)
    confidence: float = 0.0
    detection: Optional[Detection2D] = None
    stamp: float = float("nan")  # stamp of the frame this came from
    debug: dict[str, Any] = field(default_factory=dict)  # annotated image, depth stats, ...

    def __post_init__(self) -> None:
        has_target = self.target_base is not None
        if self.status in (TargetStatus.OK, TargetStatus.OUT_OF_DISTRIBUTION) and not has_target:
            raise ValueError(f"status {self.status.value} requires target_base")

    @property
    def ok(self) -> bool:
        """True for ``TargetStatus.OK``.

        Example:
            >>> TargetResult(TargetStatus.NO_DEPTH, "s", "q").ok
            False
        """
        return self.status is TargetStatus.OK

    def to_target_loc(self, allow_out_of_distribution: bool = False) -> list[float]:
        """DreamControl's ``TARGET_LOC``: [x, y, z, qw, qx, qy, qz], identity rotation; raises without a usable target.

        Example:
            >>> r = TargetResult(TargetStatus.OUT_OF_DISTRIBUTION, "s", "q", np.array([1.0, 0.0, 0.3]))
            >>> r.to_target_loc(allow_out_of_distribution=True)
            [1.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]
        """
        allowed = self.ok or (allow_out_of_distribution and self.status is TargetStatus.OUT_OF_DISTRIBUTION)
        if not allowed or self.target_base is None:
            raise ValueError(f"no usable target for '{self.query}' ({self.skill}): status={self.status.value}")
        x, y, z = (float(v) for v in self.target_base)
        return [x, y, z, 1.0, 0.0, 0.0, 0.0]


def _check_rigid_transform(T: np.ndarray, name: str, atol: float = 1e-4) -> None:
    T = np.asarray(T)
    if T.shape != (4, 4):
        raise ValueError(f"{name} must be (4, 4), got {T.shape}")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=atol) or not np.isclose(np.linalg.det(R), 1.0, atol=atol):
        raise ValueError(f"{name} rotation block is not a proper rotation")
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=atol):
        raise ValueError(f"{name} last row must be [0, 0, 0, 1]")


# ----------------------------------------------------------------------------- interfaces (their interfaces.py)
@runtime_checkable
class FrameSource(Protocol):
    """Produces aligned RGB-D frames with the camera pose at capture time.

    Example:
        >>> class S:
        ...     def get_frame(self): ...
        >>> isinstance(S(), FrameSource)
        True
    """

    def get_frame(self) -> RGBDFrame:
        """Block until a fresh frame is available. Raise on sensor failure."""
        ...


@runtime_checkable
class Grounder(Protocol):
    """Open-vocabulary 2D grounding: text query -> image-space detections (sorted by descending score).

    Example:
        >>> class G:
        ...     def ground(self, rgb, query): return []
        >>> isinstance(G(), Grounder)
        True
    """

    def ground(self, rgb: np.ndarray, query: str) -> Sequence[Detection2D]:
        """Return detections sorted by descending score; empty if none (pixels of ``rgb`` as passed in)."""
        ...


@runtime_checkable
class Lifter(Protocol):
    """Back-projects a detection to a 3D point in the camera frame (None without valid depth).

    Example:
        >>> class L:
        ...     def lift(self, frame, detection): return None
        >>> isinstance(L(), Lifter)
        True
    """

    def lift(self, frame: RGBDFrame, detection: Detection2D) -> Optional[LiftedPoint]:
        """Return None if there is no valid depth to support the detection."""
        ...


@runtime_checkable
class PlaneEstimator(Protocol):
    """Finds the dominant support surface (table, floor) in a frame, in the base frame.

    Example:
        >>> class P:
        ...     def estimate(self, frame, mask=None): return None
        >>> isinstance(P(), PlaneEstimator)
        True
    """

    def estimate(self, frame: RGBDFrame, mask: Optional[np.ndarray] = None) -> Optional[PlaneEstimate]:
        """Return the plane in the base frame, or None if no plane is supported."""
        ...


@runtime_checkable
class TargetLocator(Protocol):
    """End-to-end entry point used by the skill executor; never raises for perception failures.

    Example:
        >>> class T:
        ...     def locate(self, query, skill): ...
        >>> isinstance(T(), TargetLocator)
        True
    """

    def locate(self, query: str, skill: SkillSpec) -> TargetResult:
        """Find ``query`` and return a target for ``skill`` (failures via ``TargetResult.status``)."""
        ...


# ----------------------------------------------------------------------------- conversion between API copies
def to_api(obj: Any, api: Any) -> Any:
    """Rebuild ``obj`` (any schema object, also nested, or a list/tuple/dict of them) as the same-named class of
    ``api`` (a module or namespace, e.g. their ``perception.api`` that the executor already imported). Enums map by
    value; other values pass through. ``to_api(x, hse_schema)`` converts their objects back to ours.

    Example:
        >>> import types, sys
        >>> here = sys.modules[__name__]
        >>> r = TargetResult(TargetStatus.OK, "s", "q", np.array([0.5, 0.0, 0.2]))
        >>> to_api(r, here).status is TargetStatus.OK, to_api([TargetStatus.NO_DEPTH], here)
        (True, [<TargetStatus.NO_DEPTH: 'no_depth'>])
    """
    if isinstance(obj, enum.Enum):
        cls = getattr(api, type(obj).__name__, None)
        return obj if cls is None else cls(obj.value)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        cls = getattr(api, type(obj).__name__, None)
        if cls is None:
            return obj
        kw = {f.name: to_api(getattr(obj, f.name), api) for f in dataclasses.fields(obj) if f.init}
        return cls(**kw)
    if isinstance(obj, list):
        return [to_api(v, api) for v in obj]
    if isinstance(obj, tuple) and not hasattr(obj, "_fields"):
        return tuple(to_api(v, api) for v in obj)
    if isinstance(obj, dict):
        return {k: to_api(v, api) for k, v in obj.items()}
    return obj
