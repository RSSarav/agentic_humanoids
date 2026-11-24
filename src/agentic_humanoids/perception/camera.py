"""Pinhole camera model + torso mount (issues 018.1/068): intrinsics, (back-)projection, extrinsics.

Conventions (ADR-06): the camera frame is **OpenCV optical** (x right, y down, z forward). Pixel ``(col, row)``
covers the continuous image square ``[col, col+1) x [row, row+1)``; its centre is ``(col + 0.5, row + 0.5)``, and
``K`` maps camera points to continuous image coordinates (``cx = W/2`` = optical axis through the image centre,
as both Isaac/USD and MuJoCo render). Depth is the **z distance** (``distance_to_image_plane``), not the ray length.

The mount is a fixed offset on ``torso_link`` (x fwd, y left, z up) pitched nose-down by ``pitch_deg``; the
camera pose is recomputed from the pelvis pose and waist angles at every capture (``camera_pose_world``).

Example:
    >>> import numpy as np
    >>> cam = CameraModel.from_config(CameraConfig())
    >>> uv = cam.project(np.array([[0.0, 0.0, 2.0]]))      # a point on the optical axis
    >>> uv.tolist()
    [[320.0, 240.0]]
    >>> cam.backproject(uv, np.array([2.0])).tolist()
    [[0.0, 0.0, 2.0]]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentic_humanoids.frames import Pose, quat_from_axis_angle
from agentic_humanoids.perception.config import CameraConfig
from agentic_humanoids.perception.kinematics import torso_in_world

#: Columns = OpenCV camera axes (x right, y down, z fwd) expressed in a link frame (x fwd, y left, z up).
LINK_FROM_CV = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclass(frozen=True)
class CameraModel:
    """Intrinsics of a pinhole camera (no distortion).

    Example:
        >>> CameraModel(640, 480, 615.0, 615.0, 320.0, 240.0).hfov_deg.__round__(1)
        55.0
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @staticmethod
    def from_config(cfg: CameraConfig) -> CameraModel:
        """Build from :class:`CameraConfig`.

        Example:
            >>> CameraModel.from_config(CameraConfig()).K[0].tolist()
            [615.0, 0.0, 320.0]
        """
        return CameraModel(cfg.width, cfg.height, cfg.fx, cfg.fy, cfg.cx, cfg.cy)

    @staticmethod
    def from_K(K, width: int, height: int) -> CameraModel:
        """Build from a 3x3 matrix.

        Example:
            >>> CameraModel.from_K(np.diag([500.0, 500.0, 1.0]), 64, 48).fx
            500.0
        """
        K = np.asarray(K, dtype=np.float64)
        return CameraModel(int(width), int(height), float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))

    @property
    def K(self) -> np.ndarray:
        """3x3 intrinsic matrix (continuous-pixel convention, see module doc).

        Example:
            >>> CameraModel(640, 480, 615.0, 615.0, 320.0, 240.0).K.tolist()
            [[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]]
        """
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def hfov_deg(self) -> float:
        """Horizontal field of view in degrees.

        Example:
            >>> round(CameraModel(640, 480, 615.0, 615.0, 320.0, 240.0).hfov_deg, 2)
            54.98
        """
        return float(np.degrees(2.0 * np.arctan(self.width / (2.0 * self.fx))))

    @property
    def vfov_deg(self) -> float:
        """Vertical field of view in degrees (MuJoCo's ``fovy``).

        Example:
            >>> round(CameraModel(640, 480, 615.0, 615.0, 320.0, 240.0).vfov_deg, 2)
            42.64
        """
        return float(np.degrees(2.0 * np.arctan(self.height / (2.0 * self.fy))))

    def project(self, p_cam) -> np.ndarray:
        """Camera points (N,3) -> continuous image coordinates (N,2) ``(u, v)``; points behind give NaN.

        Example:
            >>> CameraModel(640, 480, 615.0, 615.0, 320.0, 240.0).project([[0.1, -0.05, 1.0]]).round(2).tolist()
            [[381.5, 209.25]]
        """
        p = np.atleast_2d(np.asarray(p_cam, dtype=np.float64))
        z = p[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * p[:, 0] / z + self.cx
            v = self.fy * p[:, 1] / z + self.cy
        out = np.stack([u, v], axis=1)
        out[z <= 0] = np.nan
        return out

    def backproject(self, uv, depth) -> np.ndarray:
        """Continuous image coordinates (N,2) + z-depth (N,) -> camera points (N,3).

        Example:
            >>> cam = CameraModel(640, 480, 615.0, 615.0, 320.0, 240.0)
            >>> cam.backproject([[381.5, 209.25]], [1.0]).round(6).tolist()
            [[0.1, -0.05, 1.0]]
        """
        uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
        z = np.asarray(depth, dtype=np.float64).reshape(-1)
        x = (uv[:, 0] - self.cx) / self.fx * z
        y = (uv[:, 1] - self.cy) / self.fy * z
        return np.stack([x, y, z], axis=1)

    def backproject_pixels(self, rows, cols, depth) -> np.ndarray:
        """Integer pixel indices + z-depth -> camera points, using pixel centres (+0.5).

        Example:
            >>> cam = CameraModel(4, 2, 1.0, 1.0, 2.0, 1.0)
            >>> cam.backproject_pixels([0], [1], [2.0]).tolist()      # centre (1.5, 0.5)
            [[-1.0, -1.0, 2.0]]
        """
        uv = np.stack([np.asarray(cols, np.float64) + 0.5, np.asarray(rows, np.float64) + 0.5], axis=1)
        return self.backproject(uv, depth)

    def in_image(self, uv, margin_px: float = 0.0) -> np.ndarray:
        """Boolean (N,) - continuous coordinates inside the image with a margin.

        Example:
            >>> CameraModel(640, 480, 615.0, 615.0, 320.0, 240.0).in_image([[1, 1], [700, 10]]).tolist()
            [True, False]
        """
        uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
        ok = np.isfinite(uv).all(axis=1)
        ok &= (uv[:, 0] >= margin_px) & (uv[:, 0] <= self.width - margin_px)
        ok &= (uv[:, 1] >= margin_px) & (uv[:, 1] <= self.height - margin_px)
        return ok


def mount_pose_in_link(cfg: CameraConfig) -> Pose:
    """OpenCV-camera pose in its parent link: translation ``mount_pos``, nose-down pitch, optical axes.

    Example:
        >>> p = mount_pose_in_link(CameraConfig(pitch_deg=0.0, mount_pos=[0.1, 0.0, 0.4]))
        >>> np.round(p.rotate([0, 0, 1]), 6).tolist()   # optical axis = link +x (forward)
        [1.0, 0.0, 0.0]
    """
    q_pitch = quat_from_axis_angle([0.0, 1.0, 0.0], np.radians(cfg.pitch_deg))
    return Pose(cfg.mount_pos, q_pitch) @ Pose.from_rotation(LINK_FROM_CV)


def isaac_world_convention_offset(cfg: CameraConfig) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """(pos, quat wxyz) for Isaac Lab ``CameraCfg.OffsetCfg(convention="world")`` (+x fwd, +z up) on the link.

    Example:
        >>> pos, rot = isaac_world_convention_offset(CameraConfig(pitch_deg=0.0))
        >>> [round(v, 6) for v in rot]
        [1.0, 0.0, 0.0, 0.0]
    """
    q = quat_from_axis_angle([0.0, 1.0, 0.0], np.radians(cfg.pitch_deg))
    return tuple(float(v) for v in cfg.mount_pos), tuple(float(v) for v in q)


def camera_pose_world(pelvis_w: Pose, q29, cfg: CameraConfig) -> Pose:
    """``T_world_cam`` (OpenCV) = ``T_world_pelvis * FK_waist(q) * T_torso_cam``.

    Example:
        >>> cam = camera_pose_world(Pose([0.0, 0.0, 0.76]), np.zeros(29), CameraConfig(pitch_deg=0.0))
        >>> np.round(cam.pos, 4).tolist()
        [0.076, 0.0, 1.224]
    """
    return torso_in_world(pelvis_w, q29) @ mount_pose_in_link(cfg)
