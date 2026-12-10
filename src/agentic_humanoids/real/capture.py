"""Real capture -> ``PerceptionFrame``: the input every existing perception backend reads.

A capture is two files written on the robot by ``scripts/real/robot_capture.sh``: ``rgbd.npz`` (D435i colour + aligned
depth in metres + intrinsics ``K``) and ``lowstate.npz`` (29 joint angles in motor/MuJoCo order + the pelvis IMU
quaternion, wxyz). This module only computes what the simulator would otherwise provide, the pelvis pose and the
camera pose, and hands everything to the existing pipeline:

* **World frame** = the frame the stand-press motions are written in (``motiongen`` bank: pelvis over the origin in
  DreamControl's stance, x = pelvis heading, z = 0 at the soles). The feet do not move between capture and execution,
  so the pelvis is placed from them: ``pelvis_xy = foot midpoint of the stance - measured foot midpoint`` (both relative
  to the pelvis in a gravity-levelled heading frame, ``adapter.fk.foot_sole_points``). The robot can therefore be
  captured hanging relaxed in the gantry or standing on any SONIC reference frame.
* **Pelvis orientation** = the IMU quaternion with its yaw removed (gravity gives roll/pitch).
* **Camera** = ``perception.camera.camera_pose_world`` with the real head D435 mount
  (``perception.interop.extrinsics.hse_mount_override``) plus ``configs/real/g1_real.yaml: perception.pitch_correction_deg``,
  and the capture's own intrinsics.

Example:
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cap = synthetic_capture()
    >>> f = frame_from_capture(cap, load_real_config())
    >>> f.source, f.obs.rgb.shape, round(float(f.robot.pelvis_w.pos[2]), 3)
    ('real_d435i', (480, 640, 3), 0.778)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agentic_humanoids.adapter import g1_kinematics as K
from agentic_humanoids.adapter.fk import foot_sole_points
from agentic_humanoids.frames import Pose, mat_to_quat, quat_to_mat
from agentic_humanoids.real.config import RealConfig

__all__ = ["Capture", "load_capture", "pelvis_pose_from_state", "camera_config", "frame_from_capture",
           "dc_stance_q29", "synthetic_capture", "DC_STANCE_27"]

#: DreamControl's real-press stance (``Button_Press_real1/refine_motions.py`` ``init_joint_angles``, 27 DC joints);
#: every clip of the ``dc_real_v1`` bank stands in it.
DC_STANCE_27 = (-0.2, 0., 0., 0.42, -0.23, 0., -0.2, 0., 0., 0.42, -0.23, 0., 0., 0.35, 0.16, 0., 0.87, 0., 0., 0.,
                0.35, -0.16, 0., 0.87, 0., 0., 0.)
_SOLE_RADIUS = K.FOOT_SPHERES["left_ankle_roll_link"][1]


@dataclass
class Capture:
    """One robot capture: ``rgb`` (H, W, 3) uint8 RGB, ``depth_m`` (H, W), ``K`` (3, 3), ``q29`` (motor order),
    ``imu_quat_wxyz`` (pelvis IMU)."""

    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    q29: np.ndarray
    imu_quat_wxyz: np.ndarray
    stamp: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


def load_capture(rgbd_npz: str, lowstate_npz: str) -> Capture:
    """Read the two capture files.

    Example:
        >>> import os, tempfile
        >>> c = synthetic_capture(); d = tempfile.mkdtemp()
        >>> np.savez(os.path.join(d, "rgbd.npz"), rgb=c.rgb, depth_m=c.depth_m, K=c.K)
        >>> np.savez(os.path.join(d, "lowstate.npz"), q=c.q29, imu_quat_wxyz=c.imu_quat_wxyz)
        >>> load_capture(os.path.join(d, "rgbd.npz"), os.path.join(d, "lowstate.npz")).q29.shape
        (29,)
    """
    a, b = np.load(rgbd_npz), np.load(lowstate_npz)
    return Capture(rgb=np.asarray(a["rgb"], np.uint8), depth_m=np.asarray(a["depth_m"], np.float64),
                   K=np.asarray(a["K"], float), q29=np.asarray(b["q"], float).reshape(29),
                   imu_quat_wxyz=np.asarray(b["imu_quat_wxyz"], float).reshape(4),
                   stamp=str(a["stamp"]) if "stamp" in a.files else "",
                   meta={k: b[k].tolist() for k in b.files if k not in ("q", "imu_quat_wxyz")})  # tau, dq, ... kept  # fmt: skip


def dc_stance_q29() -> np.ndarray:
    """The bank's stance as 29 joints (waist roll/pitch 0).

    Example:
        >>> dc_stance_q29()[[0, 3, 4, 13]].tolist()
        [-0.2, 0.42, -0.23, 0.0]
    """
    q = np.asarray(DC_STANCE_27, float)
    return np.concatenate([q[:13], [0.0, 0.0], q[13:]])


def _level(imu_quat_wxyz) -> np.ndarray:
    R = quat_to_mat(np.asarray(imu_quat_wxyz, float))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R


def _soles(q29, R) -> np.ndarray:
    p = foot_sole_points(np.asarray(q29, float)[None], np.zeros((1, 3)), mat_to_quat(R)[None])
    return np.concatenate([p["left"][0], p["right"][0]])


def pelvis_pose_from_state(q29, imu_quat_wxyz) -> tuple[Pose, dict]:
    """Pelvis pose in the motion's world frame (see module doc) and diagnostics.

    Example:
        >>> p, d = pelvis_pose_from_state(dc_stance_q29(), [1.0, 0, 0, 0])
        >>> np.round(p.pos, 3).tolist(), d["tilt_deg"]
        ([0.0, 0.0, 0.778], 0.0)
    """
    R = _level(imu_quat_wxyz)
    s = _soles(q29, R)
    s0 = _soles(dc_stance_q29(), np.eye(3))
    h = -(s[:, 2].min() - _SOLE_RADIUS)
    xy = s0[:, :2].mean(0) - s[:, :2].mean(0)
    dz = abs(float(s[:4, 2].min() - s[4:, 2].min()))
    diag = {"pelvis_height_m": round(float(h), 4), "pelvis_xy_from_feet_m": np.round(xy, 4).tolist(),
            "tilt_deg": round(float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), 2),
            "feet_height_diff_m": round(dz, 4)}
    return Pose([float(xy[0]), float(xy[1]), float(h)], mat_to_quat(R)), diag


def camera_config(K_: np.ndarray, shape: tuple[int, int], cfg: RealConfig):
    """``perception.config.CameraConfig`` of the real head D435i (mount from the G1 URDF, intrinsics from the capture).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> c = camera_config(np.array([[607.1, 0, 323.7], [0, 607.6, 241.0], [0, 0, 1]]), (480, 640), load_real_config())
        >>> round(c.pitch_deg, 1), c.fx, c.width
        (47.6, 607.1, 640)
    """
    from agentic_humanoids.perception.config import CameraConfig
    from agentic_humanoids.perception.interop.extrinsics import hse_mount_override

    m = hse_mount_override()
    return CameraConfig(name="head_d435i", mount_pos=m["mount_pos"], pitch_deg=m["pitch_deg"] + cfg.perception.pitch_correction_deg,
                        fx=float(K_[0, 0]), fy=float(K_[1, 1]), cx=float(K_[0, 2]), cy=float(K_[1, 2]),
                        width=int(shape[1]), height=int(shape[0]))  # fmt: skip


def frame_from_capture(cap: Capture, cfg: RealConfig, frame_id: str = "real000"):
    """Build the ``PerceptionFrame`` (no ground truth, no labels) the existing backends read.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> f = frame_from_capture(synthetic_capture(), load_real_config())
        >>> np.round(f.obs.T_world_cam.pos, 2).tolist(), f.gt_objects, f.extra["robot"]["tilt_deg"]
        ([0.05, 0.02, 1.25], [], 0.0)
    """
    from agentic_humanoids.frames import make_robot_base
    from agentic_humanoids.perception.camera import camera_pose_world
    from agentic_humanoids.perception.types import PerceptionFrame, RobotState
    from agentic_humanoids.schemas import SceneObservation

    from agentic_humanoids.real.encoder_offsets import corrected

    q = corrected(cap.q29, cfg)  # raw rt/lowstate readings -> true angles (encoders.offsets_deg)
    pelvis, diag = pelvis_pose_from_state(q, cap.imu_quat_wxyz)
    cam = camera_config(cap.K, cap.depth_m.shape, cfg)
    T_w_cam = camera_pose_world(pelvis, q, cam)
    rb = make_robot_base(pelvis)
    depth = np.where(np.isfinite(cap.depth_m) & (cap.depth_m > 0), cap.depth_m, np.inf).astype(np.float32)
    obs = SceneObservation(stamp_s=0.0, depth=depth, instance_ids=np.zeros(depth.shape, np.int32), K=np.asarray(cap.K, float),
                           T_world_cam=T_w_cam, T_robot_base_cam=rb.inverse() @ T_w_cam, rgb=np.asarray(cap.rgb, np.uint8),
                           meta={"camera": cam.model_dump(), "stamp": cap.stamp})  # fmt: skip
    return PerceptionFrame(obs=obs, robot=RobotState(pelvis, q), gt_objects=[], labels={},
                           source="real_d435i", frame_id=frame_id, extra={"robot": diag, **cap.meta})  # fmt: skip


def synthetic_capture(box_near_face=(0.32, -0.15, 0.95), size_m: float = 0.10, cfg: RealConfig | None = None,
                      table: bool = True) -> Capture:
    """Rendered stand-in for a real capture (tests, dry runs): the robot in the bank stance, a grey background at 1.4 m,
    a red-orange cube whose near-face centre is ``box_near_face`` (world = motion frame) standing on a beige table top
    (``table``), D435i-like intrinsics.

    Example:
        >>> c = synthetic_capture(); c.rgb.shape, round(float(c.depth_m.max()), 1), int((c.rgb[..., 0] > 200).sum()) > 500
        ((480, 640, 3), 0.7, True)
    """
    from agentic_humanoids.perception.camera import camera_pose_world
    from agentic_humanoids.real.config import load_real_config

    cfg = cfg or load_real_config()
    Kc = np.array([[607.1, 0, 323.7], [0, 607.6, 241.0], [0, 0, 1.0]])
    q, quat = dc_stance_q29(), np.array([1.0, 0, 0, 0])
    pelvis, _ = pelvis_pose_from_state(q, quat)
    T = camera_pose_world(pelvis, q, camera_config(Kc, (480, 640), cfg)).matrix()
    vs, us = np.mgrid[0:480, 0:640]
    rays_c = np.stack([(us + 0.5 - Kc[0, 2]) / Kc[0, 0], (vs + 0.5 - Kc[1, 2]) / Kc[1, 1], np.ones(us.shape)], -1)
    rays = rays_c @ T[:3, :3].T
    o = T[:3, 3]
    size = np.broadcast_to(np.asarray(size_m, float), (3,))  # a cube, or a box's [depth, width, height]
    lo = np.asarray(box_near_face, float) - [0.0, size[1] / 2, size[2] / 2]
    hi = lo + size
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / rays, (hi - o) / rays
        tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
    hit = (tmax >= tmin) & (tmin > 0)
    depth = np.full((480, 640), 1.4)
    rgb = np.full((480, 640, 3), 120, np.uint8)
    if table:  # unsaturated wooden-table top under the cube, from 0.12 m ahead of the pelvis to 1.2 m
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = (lo[2] - o[2]) / rays[..., 2]
        pt = o + tt[..., None] * rays
        on = (tt > 0) & (pt[..., 0] > 0.12) & (pt[..., 0] < 1.2) & (np.abs(pt[..., 1]) < 0.6)
        depth[on] = tt[on]
        rgb[on] = (200, 180, 150)
    depth[hit] = tmin[hit]  # ray z component is 1 in the camera frame, so t is the z depth
    rgb[hit] = (235, 45, 20)
    from agentic_humanoids.real.encoder_offsets import offsets_rad

    # what the robot's encoders would read (true angle + encoders.offsets_deg), so frame_from_capture recovers ``q``
    return Capture(rgb=rgb, depth_m=depth, K=Kc, q29=q + offsets_rad(cfg), imu_quat_wxyz=quat, stamp="synthetic")
