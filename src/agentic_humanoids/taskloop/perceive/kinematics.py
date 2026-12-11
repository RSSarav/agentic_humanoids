"""``robot_base`` kinematics from the MEASURED joints and pelvis IMU: pelvis, head camera and Inspire palm points.

``robot_base`` (``frames.transforms``): yaw-only, at the pelvis xy projected onto the floor, x = pelvis heading,
z up from the foot soles. So the pelvis sits at ``(0, 0, h)`` with the IMU roll / pitch (yaw removed), and ``h`` comes
from leg FK: the lower foot sole is put at z = 0 (works standing tall and in the ``look_lower`` squat). Everything else
is the numpy FK of the SONIC G1-29 MJCF (``adapter.fk.fk_bodies``):

* head camera = ``torso_link`` (waist yaw / roll / pitch FK on the measured joints; the D435 is fixed to the torso)
  x the mount of ``camera.mount`` (``hse`` = ``perception.interop.extrinsics.hse_mount_override``: the real D435 at
  47.6 deg nose-down) + the (uncalibrated) ``pitch_correction_deg`` / ``mount_offset_m``;
* palm = ``*_wrist_yaw_link`` x ``palm_centre_m`` of ``configs/real/inspire_hand_model.yaml`` (R4 HERO: hand position by
  FK on measured joints + the Inspire palm offset), or the rubber-hand point (``state.palm_from: rubber``).

Pure numpy (any env).

Example (zero pose, level IMU; the G1's zero elbow holds the forearm forward):
    >>> import numpy as np
    >>> k = BaseKinematics(np.zeros(29), (0.0, 0.0, 0.0))
    >>> round(k.pelvis_height_m, 3), [round(v, 3) for v in k.camera_pose().pos]
    (0.792, [0.054, 0.018, 1.266])
    >>> [round(v, 3) for v in k.palm("right")]
    [0.361, -0.136, 0.887]
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, mat_to_quat

__all__ = ["BaseKinematics", "rpy_to_mat", "quat_to_rpy", "camera_config", "palm_offsets", "cam_points_to_rb"]


def rpy_to_mat(roll: float, pitch: float, yaw: float = 0.0) -> np.ndarray:
    """``Rz(yaw) Ry(pitch) Rx(roll)`` (the Unitree IMU convention).

    Example:
        >>> np.round(rpy_to_mat(0.0, 0.0, np.pi / 2) @ [1, 0, 0], 6).tolist()
        [0.0, 1.0, 0.0]
    """
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def quat_to_rpy(q_wxyz: Any) -> tuple[float, float, float]:
    """Roll, pitch, yaw (rad) of a wxyz quaternion (inverse of :func:`rpy_to_mat`).

    Example:
        >>> [round(v, 3) for v in quat_to_rpy(mat_to_quat(rpy_to_mat(0.1, -0.2, 0.3)))]
        [0.1, -0.2, 0.3]
    """
    w, x, y, z = (float(v) for v in np.asarray(q_wxyz, float) / np.linalg.norm(q_wxyz))
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(roll), float(pitch), float(yaw)


def camera_config(mount: str = "hse", pitch_correction_deg: float = 0.0, mount_offset_m: Any = (0.0, 0.0, 0.0)) -> Any:
    """The head camera's ``perception.config.CameraConfig`` (mount on ``torso_link``; intrinsics come from each frame).

    Example:
        >>> c = camera_config("hse", 1.0); [round(v, 4) for v in c.mount_pos], round(c.pitch_deg, 2)
        ([0.0576, 0.0175, 0.4299], 48.6)
    """
    from agentic_humanoids.perception.config import CameraConfig, load_perception_config
    from agentic_humanoids.perception.interop.extrinsics import hse_mount_override

    base = CameraConfig(**hse_mount_override()) if mount == "hse" else load_perception_config().camera
    pos = [float(a) + float(b) for a, b in zip(base.mount_pos, mount_offset_m)]
    return base.model_copy(update={"mount_pos": pos, "pitch_deg": float(base.pitch_deg) + float(pitch_correction_deg)})


@lru_cache(maxsize=4)
def palm_offsets(palm_from: str = "inspire") -> dict[str, tuple[float, float, float]]:
    """Palm point per hand in its ``*_wrist_yaw_link`` frame: Inspire ``palm_centre_m`` or the rubber-hand point.

    Example:
        >>> palm_offsets()["right"], palm_offsets("rubber")["left"]
        ((0.1611, 0.012296, 0.000368), (0.0415, 0.003, 0.0))
    """
    if palm_from == "rubber":
        from agentic_humanoids.adapter.fk import RUBBER_HAND_OFFSET

        return {h: tuple(float(v) for v in RUBBER_HAND_OFFSET[h]) for h in ("left", "right")}  # type: ignore[misc]
    from agentic_humanoids.real.hand_model import load_hand_model

    hm = load_hand_model()
    return {h: tuple(float(v) for v in hm.hands[h].palm_centre_m) for h in ("left", "right")}  # type: ignore[misc]


def cam_points_to_rb(points_cam: Any, T_rb_cam: Pose) -> np.ndarray:
    """OpenCV camera-frame points ``(N, 3)`` -> ``robot_base``.

    Example:
        >>> cam_points_to_rb([[0, 0, 1.0]], Pose([0, 0, 1.0])).tolist()
        [[0.0, 0.0, 2.0]]
    """
    return np.asarray(T_rb_cam.apply(np.atleast_2d(np.asarray(points_cam, float))), float)


class BaseKinematics:
    """FK of one measured state in ``robot_base`` (module docstring). ``imu_rpy`` = pelvis IMU roll / pitch / yaw (rad;
    the yaw is dropped: ``robot_base`` is yaw-only).

    Example: see the module docstring, and (2 deg nose-down pitch moves the camera ~1.6 cm forward):
        >>> k = BaseKinematics(np.zeros(29), (0.0, np.radians(2.0), 0.0)); round(float(k.camera_pose().pos[0]), 3)
        0.07
    """

    def __init__(self, q29: Any, imu_rpy: Any, cam_cfg: Any = None, palm_from: str = "inspire") -> None:
        from agentic_humanoids.adapter import fk

        q = np.asarray(q29, float).reshape(-1)
        if q.shape[0] != 29:
            raise ValueError(f"expected 29 joint angles, got {q.shape[0]}")
        self.q = q
        r = rpy_to_mat(float(imu_rpy[0]), float(imu_rpy[1]), 0.0)
        quat = mat_to_quat(r)
        sole = fk.foot_sole_height(q[None], np.zeros((1, 3)), quat[None])
        self.pelvis_height_m = float(-min(sole["left"][0], sole["right"][0]))
        self.pos, self.rot = (a[0] for a in fk.fk_bodies(q[None], np.array([[0.0, 0.0, self.pelvis_height_m]]), quat[None]))
        self._idx = {n: i for i, n in enumerate(fk.BODY_NAMES)}
        self.cam_cfg = cam_cfg if cam_cfg is not None else camera_config()
        self.palm_from = palm_from

    def body(self, name: str) -> Pose:
        """Pose of an MJCF body in ``robot_base``.

        Example:
            >>> [round(v, 3) for v in BaseKinematics(np.zeros(29), (0, 0, 0)).body("torso_link").pos]
            [-0.004, 0.0, 0.836]
        """
        i = self._idx[name]
        return Pose(self.pos[i], mat_to_quat(self.rot[i]))

    def camera_pose(self) -> Pose:
        """``T_robot_base_cam`` (OpenCV optical) = torso_link x mount.

        Example: see the module docstring.
        """
        from agentic_humanoids.perception.camera import mount_pose_in_link

        return self.body("torso_link") @ mount_pose_in_link(self.cam_cfg)

    def palm(self, hand: str) -> tuple[float, float, float]:
        """Palm point of ``hand`` in ``robot_base`` (m).

        Example: see the module docstring.
        """
        w = self._idx[f"{hand}_wrist_yaw_link"]
        p = self.pos[w] + self.rot[w] @ np.asarray(palm_offsets(self.palm_from)[hand], float)
        return (float(p[0]) + 0.0, float(p[1]) + 0.0, float(p[2]) + 0.0)
