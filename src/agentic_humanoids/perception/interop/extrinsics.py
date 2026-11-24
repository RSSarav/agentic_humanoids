"""Their head-camera chain vs our torso-camera chain (documentation / parity check only). Pure numpy.

Adapted from humanoid_skill_execution@c14f5de (``perception/skills/g1_camera.py: T_base_cam``):
the real G1's D435 on ``g1_29dof.urdf`` -- waist yaw at the pelvis, roll at (-0.0039635, 0, 0.035), pitch 0.019 above,
camera at (0.0576235, 0.01753, 0.41987) in ``torso_link`` pitched 0.8308 rad (47.6 deg) nose-down. **Never applied to our
frames**: our sim runs SONIC's ``rev_1_0`` model (roll and pitch both at z = 0.044) with the ``torso_cam`` mount
(``configs/perception.yaml: camera``, mount [0.08, 0, 0.42], 5 deg pitch; user decision). :func:`compare_chains` reports
the difference; with :func:`hse_mount_override` our FK reproduces their camera to 0 mm at zero waist and within a few mm
under waist roll / pitch (different pivot heights).

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.perception.config import CameraConfig
    >>> d = compare_chains((0.0, 0.0, 0.0), CameraConfig())
    >>> d["pos_mm"], d["rot_deg"]
    (30.1, 42.6)
    >>> compare_chains((0.0, 0.0, 0.0), CameraConfig(**hse_mount_override()))["pos_mm"]
    0.0
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.perception.camera import mount_pose_in_link
from agentic_humanoids.perception.config import CameraConfig
from agentic_humanoids.perception.kinematics import torso_in_pelvis

#: their constants (g1_29dof.urdf, c14f5de)
HSE_ROLL_JOINT = (-0.0039635, 0.0, 0.035)
HSE_PITCH_ABOVE_ROLL_M = 0.019
HSE_CAM_IN_TORSO = (0.0576235, 0.01753, 0.41987)
HSE_CAM_PITCH_RAD = 0.8307767239493009
_LINK_FROM_OPTICAL = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])


def _rot(axis: str, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    T = np.eye(4)
    T[i, i] = T[j, j] = c
    T[i, j], T[j, i] = -s, s
    return T


def _shift(x: float, y: float, z: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = x, y, z
    return T


def hse_head_cam_in_pelvis(waist_q) -> np.ndarray:
    """Their ``T_base_cam(waist_q)`` (4x4, optical camera in the pelvis frame) for waist (yaw, roll, pitch) in rad.

    Example:
        >>> np.round(hse_head_cam_in_pelvis((0.0, 0.0, 0.0))[:3, 3], 4).tolist()
        [0.0537, 0.0175, 0.4739]
    """
    yaw, roll, pitch = (float(v) for v in waist_q)
    torso_cam = _shift(*HSE_CAM_IN_TORSO) @ _rot("y", HSE_CAM_PITCH_RAD) @ _LINK_FROM_OPTICAL
    return (_rot("z", yaw) @ _shift(*HSE_ROLL_JOINT) @ _rot("x", roll) @ _shift(0.0, 0.0, HSE_PITCH_ABOVE_ROLL_M)
            @ _rot("y", pitch) @ torso_cam)


def our_cam_in_pelvis(waist_q, cam: CameraConfig) -> np.ndarray:
    """Our ``T_pelvis_cam`` (4x4, OpenCV optical): ``kinematics.torso_in_pelvis`` then ``camera.mount_pose_in_link``.

    Example:
        >>> np.round(our_cam_in_pelvis((0.0, 0.0, 0.0), CameraConfig())[:3, 3], 4).tolist()
        [0.076, 0.0, 0.464]
    """
    yaw, roll, pitch = (float(v) for v in waist_q)
    return (torso_in_pelvis(yaw, roll, pitch) @ mount_pose_in_link(cam)).matrix()


def hse_mount_override() -> dict:
    """``CameraConfig`` fields that put our mount on their D435 pose: their camera position with the pitch-joint
    height difference folded in (their pitch pivot is 0.054 above the pelvis, ours 0.044), and their 47.6 deg pitch.

    Example:
        >>> o = hse_mount_override(); [round(v, 5) for v in o["mount_pos"]], round(o["pitch_deg"], 2)
        ([0.05762, 0.01753, 0.42987], 47.6)
    """
    dz = HSE_ROLL_JOINT[2] + HSE_PITCH_ABOVE_ROLL_M - 0.044
    return {"mount_pos": [HSE_CAM_IN_TORSO[0], HSE_CAM_IN_TORSO[1], HSE_CAM_IN_TORSO[2] + dz],
            "pitch_deg": float(np.degrees(HSE_CAM_PITCH_RAD))}


def compare_chains(waist_q, cam: CameraConfig) -> dict:
    """Position (mm) and rotation (deg) difference between their head camera and our camera, both in the pelvis frame.

    Example:
        >>> compare_chains((0.0, 0.0, 0.3), CameraConfig(**hse_mount_override()))
        {'pos_mm': 3.0, 'rot_deg': 0.0}
    """
    a, b = hse_head_cam_in_pelvis(waist_q), our_cam_in_pelvis(waist_q, cam)
    dR = a[:3, :3].T @ b[:3, :3]
    ang = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
    return {"pos_mm": round(1000.0 * float(np.linalg.norm(a[:3, 3] - b[:3, 3])), 1), "rot_deg": round(ang, 1) + 0.0}


