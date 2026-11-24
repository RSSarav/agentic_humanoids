"""Coordinate frames and transforms between them (issue 006, ADR-06).

Frames (all right-handed, SI units, quaternions wxyz):

======== =========================================================================================
world    Isaac Lab env origin; z-up, x-forward at spawn.
robot_base  yaw-only frame at the pelvis xy projected to z=0, x = pelvis heading. **Captured at request
         time** (the frame for agent/user targets). Zero roll/pitch by construction.
pelvis   full 6-DoF pose of the ``pelvis`` link.
camera   OpenCV optical: x right, y down, z forward (the API convention).
camera_usd  Isaac/USD camera: looks along -z, y up (x right). ``p_cv = diag(1,-1,-1) p_usd``.
hml3d    HumanML3D: y-up, z-forward. Robot world = ``HML3D_TO_ROBOT @ hml3d`` with
         ``HML3D_TO_ROBOT = [[0,0,1],[1,0,0],[0,1,0]]`` (DreamControl
         ``TrajGen/sample/Pick_sim/retarget.py:62-64``). Its origin is the first-frame pelvis projection.
dc_gen   DreamControl generation world (z-up, x-forward, robot starts near the origin); defaults to
         ``robot_base`` at segment start unless the context overrides it.
======== =========================================================================================

A :class:`FrameContext` holds the poses needed to resolve frames at one timestamp. Every transform goes
through ``world``: ``p_to = T_w_to^-1 (T_w_from p_from)``.

ASCII (looking down on the robot; z up out of the page)::

        world x ->          robot_base x (pelvis heading)
        ^ y                       ^
        |   R = pelvis            |  hml3d: x_hml -> robot y,  z_hml -> robot x,  y_hml -> robot z

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.frames import Pose, FrameContext, Frame, transform_point, quat_from_yaw
    >>> ctx = FrameContext(pelvis_w=Pose([1.0, 2.0, 0.8], quat_from_yaw(np.pi / 2)))
    >>> np.round(transform_point([1.0, 0.0, 0.5], Frame.ROBOT_BASE, Frame.WORLD, ctx), 6).tolist()
    [1.0, 3.0, 0.5]
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from agentic_humanoids.common.errors import AHError, invalid_request
from agentic_humanoids.frames.pose import Pose, quat_from_yaw, quat_yaw

__all__ = [
    "Frame",
    "FrameContext",
    "HML3D_TO_ROBOT",
    "CV_FROM_USD",
    "make_robot_base",
    "yaw_only",
    "frame_pose_world",
    "transform_point",
    "transform_points",
    "transform_vector",
    "transform_pose",
    "world_from_hml3d",
    "hml3d_from_world",
    "cv_from_usd_camera",
    "usd_from_cv_camera",
    "cv_pose_from_usd_pose",
]


class Frame(str, Enum):
    """Frame identifiers (string values are what crosses API boundaries).

    Example:
        >>> Frame("robot_base") is Frame.ROBOT_BASE
        True
    """

    WORLD = "world"
    ROBOT_BASE = "robot_base"
    PELVIS = "pelvis"
    CAMERA = "camera"  # OpenCV optical
    CAMERA_USD = "camera_usd"
    HML3D = "hml3d"
    DC_GEN = "dc_gen"


#: robot world = HML3D_TO_ROBOT @ hml3d (DC retarget.py:62-64). Proper rotation (det = +1).
HML3D_TO_ROBOT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
#: p_cv = CV_FROM_USD @ p_usd (USD camera looks along -z, y up; OpenCV looks along +z, y down).
CV_FROM_USD = np.diag([1.0, -1.0, -1.0])


def yaw_only(pose: Pose) -> Pose:
    """Keep only the heading of ``pose`` (zero roll/pitch), same xy, **z set to 0**.

    Example:
        >>> p = Pose([1, 2, 0.8], quat_from_yaw(0.3)); yaw_only(p).pos.tolist()
        [1.0, 2.0, 0.0]
    """
    return Pose([pose.pos[0], pose.pos[1], 0.0], quat_from_yaw(float(quat_yaw(pose.quat))))


def make_robot_base(pelvis_w: Pose) -> Pose:
    """``robot_base`` pose in world from the pelvis pose in world (yaw-only, z = 0).

    Example:
        >>> from agentic_humanoids.frames.pose import quat_from_axis_angle, quat_mul, quat_to_mat
        >>> tilt = quat_mul(quat_from_yaw(0.5), quat_from_axis_angle([0, 1, 0], 0.3))  # pitched pelvis
        >>> rb = make_robot_base(Pose([0, 0, 0.7], tilt))
        >>> np.allclose(quat_to_mat(rb.quat)[2], [0, 0, 1])   # no roll/pitch
        True
    """
    return yaw_only(pelvis_w)


@dataclass(frozen=True)
class FrameContext:
    """Poses (in world) needed to resolve frames at one timestamp.

    Attributes:
        pelvis_w: pelvis link pose in world (required for ``pelvis`` / ``robot_base``).
        camera_w: **OpenCV** camera pose in world (required for ``camera`` / ``camera_usd``).
        robot_base_w: captured-at-request-time ``robot_base`` pose; if None it is derived from ``pelvis_w``.
        hml3d_origin_w: world pose of the HML3D origin (default identity: HML3D axes mapped, origin at world 0).
        dc_gen_w: world pose of the DC generation frame; default = ``robot_base``.

    Example:
        >>> ctx = FrameContext(pelvis_w=Pose([0, 0, 0.8]))
        >>> ctx.robot_base().pos.tolist()
        [0.0, 0.0, 0.0]
    """

    pelvis_w: Pose | None = None
    camera_w: Pose | None = None
    robot_base_w: Pose | None = None
    hml3d_origin_w: Pose | None = None
    dc_gen_w: Pose | None = None

    def robot_base(self) -> Pose:
        """The ``robot_base`` pose in world (captured value, else derived from the pelvis)."""
        if self.robot_base_w is not None:
            return self.robot_base_w
        if self.pelvis_w is None:
            raise AHError(
                invalid_request("robot_base needs pelvis_w or robot_base_w in FrameContext")
            )
        return make_robot_base(self.pelvis_w)

    def freeze_robot_base(self) -> FrameContext:
        """Return a copy with ``robot_base_w`` captured now (call once at request time).

        Example:
            >>> c = FrameContext(pelvis_w=Pose([1, 0, 0.8])).freeze_robot_base()
            >>> c.robot_base_w.pos.tolist()
            [1.0, 0.0, 0.0]
        """
        return FrameContext(
            self.pelvis_w, self.camera_w, self.robot_base(), self.hml3d_origin_w, self.dc_gen_w
        )


def frame_pose_world(frame: Frame | str, ctx: FrameContext | None = None) -> Pose:
    """Pose ``T_world_frame`` of ``frame`` expressed in world (maps frame-coordinates to world).

    Raises:
        AHError: INVALID_REQUEST if the context lacks the pose the frame needs.

    Example:
        >>> frame_pose_world("world").pos.tolist()
        [0.0, 0.0, 0.0]
        >>> ctx = FrameContext(pelvis_w=Pose([0, 0, 0.8]))
        >>> frame_pose_world(Frame.PELVIS, ctx).pos.tolist()
        [0.0, 0.0, 0.8]
    """
    f = Frame(frame)
    ctx = ctx or FrameContext()
    if f is Frame.WORLD:
        return Pose.identity()
    if f is Frame.PELVIS:
        if ctx.pelvis_w is None:
            raise AHError(invalid_request("frame 'pelvis' needs pelvis_w in FrameContext"))
        return ctx.pelvis_w
    if f is Frame.ROBOT_BASE:
        return ctx.robot_base()
    if f in (Frame.CAMERA, Frame.CAMERA_USD):
        if ctx.camera_w is None:
            raise AHError(invalid_request(f"frame '{f.value}' needs camera_w in FrameContext"))
        return (
            ctx.camera_w
            if f is Frame.CAMERA
            else ctx.camera_w @ Pose.from_rotation(CV_FROM_USD).inverse()
        )
    if f is Frame.HML3D:
        return (ctx.hml3d_origin_w or Pose.identity()) @ Pose.from_rotation(HML3D_TO_ROBOT)
    if f is Frame.DC_GEN:
        return ctx.dc_gen_w if ctx.dc_gen_w is not None else ctx.robot_base()
    raise AHError(invalid_request(f"unknown frame {frame!r}"))  # pragma: no cover


def transform_points(
    points, from_frame: Frame | str, to_frame: Frame | str, ctx: FrameContext | None = None
):
    """Transform points ``(..., 3)`` between frames.

    Example:
        >>> ctx = FrameContext(pelvis_w=Pose([2, 0, 0.8]))
        >>> transform_points([[3, 0, 0.5]], "world", "robot_base", ctx).tolist()
        [[1.0, 0.0, 0.5]]
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[-1] != 3 or not np.isfinite(pts).all():
        raise AHError(invalid_request("points must be finite with last dim 3"))
    if Frame(from_frame) is Frame(to_frame):
        return pts.copy()
    t_w_from = frame_pose_world(from_frame, ctx)
    t_w_to = frame_pose_world(to_frame, ctx)
    return (t_w_to.inverse() @ t_w_from).apply(pts)


def transform_point(
    p, from_frame: Frame | str, to_frame: Frame | str, ctx: FrameContext | None = None
):
    """Transform one point (3,) between frames; see :func:`transform_points`.

    Example:
        >>> ctx = FrameContext(pelvis_w=Pose([0, 0, 0.8], quat_from_yaw(np.pi / 2)))
        >>> np.round(transform_point([0, 1, 0], "world", "robot_base", ctx), 6).tolist()
        [1.0, 0.0, 0.0]
    """
    return transform_points(np.asarray(p, dtype=np.float64).reshape(3), from_frame, to_frame, ctx)


def transform_vector(
    v, from_frame: Frame | str, to_frame: Frame | str, ctx: FrameContext | None = None
):
    """Rotate a free vector (direction, normal, velocity) between frames (no translation).

    Example:
        >>> ctx = FrameContext(pelvis_w=Pose([5, 5, 0.8], quat_from_yaw(np.pi / 2)))
        >>> np.round(transform_vector([1, 0, 0], "robot_base", "world", ctx), 6).tolist()
        [0.0, 1.0, 0.0]
    """
    t_w_from = frame_pose_world(from_frame, ctx)
    t_w_to = frame_pose_world(to_frame, ctx)
    return t_w_to.inverse().rotate(t_w_from.rotate(np.asarray(v, dtype=np.float64)))


def transform_pose(
    pose: Pose, from_frame: Frame | str, to_frame: Frame | str, ctx: FrameContext | None = None
) -> Pose:
    """Re-express ``pose`` (given in ``from_frame``) in ``to_frame``.

    Example:
        >>> ctx = FrameContext(pelvis_w=Pose([1, 0, 0.8]))
        >>> transform_pose(Pose([0, 0, 0]), "robot_base", "world", ctx).pos.tolist()
        [1.0, 0.0, 0.0]
    """
    t_w_from = frame_pose_world(from_frame, ctx)
    t_w_to = frame_pose_world(to_frame, ctx)
    return t_w_to.inverse() @ t_w_from @ pose


def world_from_hml3d(points, origin_w: Pose | None = None):
    """HumanML3D points ``(..., 3)`` -> robot world. Without ``origin_w`` this is exactly DC's ``rot_mat``.

    Example:
        >>> world_from_hml3d([1.0, 2.0, 3.0]).tolist()   # x=z_hml, y=x_hml, z=y_hml
        [3.0, 1.0, 2.0]
    """
    return transform_points(points, Frame.HML3D, Frame.WORLD, FrameContext(hml3d_origin_w=origin_w))


def hml3d_from_world(points, origin_w: Pose | None = None):
    """Inverse of :func:`world_from_hml3d`.

    Example:
        >>> hml3d_from_world([3.0, 1.0, 2.0]).tolist()
        [1.0, 2.0, 3.0]
    """
    return transform_points(points, Frame.WORLD, Frame.HML3D, FrameContext(hml3d_origin_w=origin_w))


def cv_from_usd_camera(points_usd):
    """Points in the Isaac/USD camera frame (-z forward, y up) -> OpenCV optical (+z forward, y down).

    Example:
        >>> cv_from_usd_camera([0, 0, -1.0]).tolist()   # USD forward axis -> CV +z
        [0.0, 0.0, 1.0]
    """
    return np.asarray(points_usd, dtype=np.float64) @ CV_FROM_USD.T


def usd_from_cv_camera(points_cv):
    """Inverse of :func:`cv_from_usd_camera` (the matrix is its own inverse).

    Example:
        >>> usd_from_cv_camera([0, 0, 1.0]).tolist()
        [0.0, 0.0, -1.0]
    """
    return np.asarray(points_cv, dtype=np.float64) @ CV_FROM_USD.T


def cv_pose_from_usd_pose(pose_w_usd: Pose) -> Pose:
    """World pose of a USD-convention camera -> world pose of the same camera in OpenCV convention.

    Example:
        >>> p = cv_pose_from_usd_pose(Pose())      # USD camera aligned with world axes
        >>> np.round(p.rotate([0, 0, 1]), 6).tolist()   # CV +z (forward) points along world -z
        [0.0, 0.0, -1.0]
    """
    return pose_w_usd @ Pose.from_rotation(CV_FROM_USD)
