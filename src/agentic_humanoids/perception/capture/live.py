"""Live torso-camera grabs from a running SONIC tracker (sonic env, GPU): one ``PerceptionFrame`` per call.

Use it in any process that built its ``SonicTracker`` after ``isaac_scene.install_capture_patches`` (so the scene has
``perception_camera``): ``RtxCapture`` (the spike) and the orchestrator (live perception for API-3).

Example (GPU)::

    install_capture_patches(cfg.camera, ButtonSceneConfig.from_yaml(), (700.0, 35.0))
    tr = SonicTracker(TrackerConfig.load(overrides={"gpu": 0}))
    cam = LiveTorsoCamera(tr, cfg)
    frame = cam.grab("live000", gt=[])            # PerceptionFrame(source="isaac_rtx")
    graph = make_backend(cfg, "oracle").observe(frame)
"""

from __future__ import annotations

import time

import numpy as np

from agentic_humanoids.frames import Pose, make_robot_base
from agentic_humanoids.perception.calibration import extrinsics_check
from agentic_humanoids.perception.camera import CameraModel, camera_pose_world
from agentic_humanoids.perception.capture.isaac_scene import CAMERA_KEY, WORKSPACE_KEY
from agentic_humanoids.perception.capture.labels import map_segmentation
from agentic_humanoids.perception.config import PerceptionConfig
from agentic_humanoids.perception.types import GTObject, PerceptionFrame, RobotState
from agentic_humanoids.schemas.scene import SceneObservation

CONTROL_DT = 0.02  # SONIC control step (50 Hz)


def normals_to_camera(normals, T_world_cam: Pose, frame: str) -> np.ndarray:
    """Isaac ``normals`` annotator output (H,W,3) -> camera-frame (OpenCV) unit normals; no-hit pixels stay 0.

    Example:
        >>> from agentic_humanoids.perception.camera import LINK_FROM_CV
        >>> T = Pose([0.0, 0.0, 1.0]) @ Pose.from_rotation(LINK_FROM_CV)      # camera looking along world +x
        >>> (normals_to_camera(np.array([[[-1.0, 0.0, 0.0]]]), T, "world") + 0.0).tolist()   # wall facing the camera
        [[[0.0, 0.0, -1.0]]]
    """
    n = np.asarray(normals, np.float64)[..., :3]
    if frame == "world":
        n = n @ T_world_cam.inverse().matrix()[:3, :3].T
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return np.where(norm > 1e-6, n / np.maximum(norm, 1e-6), 0.0).astype(np.float32)


class LiveTorsoCamera:
    """Reads the torso camera + simulator robot state of a live ``SonicTracker``.

    Args:
        tracker: a constructed ``tracking.SonicTracker`` whose scene contains ``perception_camera``.
        cfg: perception config (camera, labels).

    Example (GPU, inside a process that ran ``install_capture_patches`` before building the tracker)::

        cam = LiveTorsoCamera(tracker, load_perception_config())
        cam.model.K[0].tolist(), cam.origin.tolist()     # ([615.0, 0.0, 320.0], [0.0, 0.0, 0.0])
    """

    def __init__(self, tracker, cfg: PerceptionConfig) -> None:
        self.tr, self.cfg = tracker, cfg
        self.scene = tracker.mc._env.scene
        self.cam = self.scene[CAMERA_KEY]
        self.origin = self.scene.env_origins[0].detach().cpu().numpy().astype(np.float64)
        self.model = CameraModel.from_config(cfg.camera)

    def robot(self) -> RobotState:
        """Simulator pelvis pose (env-local, wxyz) + 29 joint angles (MuJoCo order).

        Example (GPU, SONIC stand; values from runs/perception/m3b frame f004)::

            r = cam.robot()
            r.pelvis_w.pos.round(4).tolist(), r.q.shape       # ([0.0166, 0.0043, 0.7614], (29,))
        """
        s = self.tr.robot_state()
        return RobotState(Pose(s["root_pos"], s["root_quat"]), np.asarray(s["q"], np.float64))

    def sim_links(self, names: tuple[str, ...] = ("pelvis", "torso_link")) -> dict:
        """Simulator link poses (env-local, wxyz) + waist joint angles by Isaac name (068 cross-check).

        Example (GPU, SONIC stand; values from runs/perception/m3b frame f004)::

            d = cam.sim_links()
            sorted(d), round(d["waist_q"]["waist_yaw_joint"], 4)   # (['pelvis', 'torso_link', 'waist_q'], -0.0245)
        """
        d = self.tr.robot.data
        bn = [str(b) for b in d.body_names]
        jn = [str(j) for j in d.joint_names]
        out: dict = {}
        for n in names:
            if n in bn:
                i = bn.index(n)
                out[n] = Pose(d.body_link_pos_w[0, i].detach().cpu().numpy() - self.origin,
                              d.body_link_quat_w[0, i].detach().cpu().numpy()).to_dict()
        out["waist_q"] = {j: float(d.joint_pos[0, jn.index(j)]) for j in
                          ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") if j in jn}
        return out

    def grab(self, frame_id: str, gt: list[GTObject], cell: dict | None = None) -> PerceptionFrame:
        """Camera buffers (last render) + robot state now -> ``PerceptionFrame`` (extrinsics by waist FK).

        Also runs the 068 guard on THIS frame: ``extra["extrinsics_dev"] = {pos_mm, rot_deg, ok}`` (FK camera vs Isaac's
        rendered camera, limits ``capture.max_extrinsic_dev_*``); backends turn ``ok=False`` into a warning error.
        Normals (Isaac ``normals`` annotator) are stored in the camera frame when the camera has that output.

        Example (GPU, SONIC stand; values from runs/perception/m3b frame f004)::

            f = cam.grab("f004", gt=[], cell={"step": 160})
            f.source, f.obs.rgb.shape, f.labels            # ('isaac_rtx', (480, 640, 3), {1: 'button_1', 2: 'wall_1', ...})
            f.extra["extrinsics_dev"]                      # {'pos_mm': 0.006, 'rot_deg': 0.0, 'ok': True}
        """
        cell = cell or {}
        t0 = time.perf_counter()
        data = self.cam.data
        rgb = data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        depth = data.output["distance_to_image_plane"][0, ..., 0].detach().cpu().numpy().astype(np.float32)
        normals_raw = data.output["normals"][0].detach().cpu().numpy() if "normals" in data.output.keys() else None
        seg = data.output["instance_id_segmentation_fast"][0, ..., 0].detach().cpu().numpy()
        info = data.info[0].get("instance_id_segmentation_fast") or {}
        id_to_labels = {str(k): str(v) for k, v in (info.get("idToLabels") or {}).items()}
        idx, labels = map_segmentation(seg.astype(np.int64), id_to_labels, self.cfg.capture.seg_labels)
        sim_cam = Pose(data.pos_w[0].detach().cpu().numpy() - self.origin, data.quat_w_ros[0].detach().cpu().numpy())
        K_isaac = data.intrinsic_matrices[0].detach().cpu().numpy().tolist()
        read_ms = 1000.0 * (time.perf_counter() - t0)
        robot = self.robot()
        T_wc = camera_pose_world(robot.pelvis_w, robot.q, self.cfg.camera)
        T_rb_c = make_robot_base(robot.pelvis_w).inverse() @ T_wc
        step = int(cell.get("step", 0))
        normals = None
        if normals_raw is not None:
            normals = normals_to_camera(normals_raw, T_wc, self.cfg.capture.normals_frame)
            normals[depth <= 0] = 0.0
        obs = SceneObservation(stamp_s=step * CONTROL_DT, sim_step=step, depth=depth, instance_ids=idx, K=self.model.K,
                               rgb=rgb, normals=normals, T_world_cam=T_wc, T_robot_base_cam=T_rb_c)
        extra = {"sim_camera_w": sim_cam.to_dict(), "K_isaac": K_isaac, "cell": cell, "read_ms": read_ms,
                 "renderer": "isaac_rtx", "raw_id_labels": id_to_labels, "sim_links_w": self.sim_links(),
                 "normals_frame_raw": self.cfg.capture.normals_frame if normals_raw is not None else None}
        frame = PerceptionFrame(obs=obs, robot=robot, gt_objects=gt, labels=labels, source="isaac_rtx",
                                frame_id=frame_id, extra=extra)
        dev = extrinsics_check(frame)
        if dev:
            cc = self.cfg.capture
            dev["ok"] = bool(dev["pos_mm"] <= cc.max_extrinsic_dev_mm and dev["rot_deg"] <= cc.max_extrinsic_dev_deg)
            frame.extra["extrinsics_dev"] = dev
        return frame


class LiveWorkspaceCamera:
    """Reads the world-fixed workspace RGB-D camera (wave6 completion check) of a live ``SonicTracker`` built after
    ``install_capture_patches(..., workspace=ws)``. Places the camera at construction (``place_workspace_camera``).

    Extrinsics are the configured look-at pose (env-local world); every grab also reports the pose Isaac rendered
    (``extra["sim_camera_w"]``) and the deviation (``extra["extrinsics_dev"]``: ``pos_mm``, ``rot_deg``).

    Example (GPU)::

        wcam = LiveWorkspaceCamera(tracker, cfg.workspace_camera)
        f = wcam.grab("ws000"); f["rgb"].shape, f["T_world_cam"].pos.tolist()   # ((480, 848, 3), [0.25, 0.0, 2.4])
    """

    def __init__(self, tracker, ws) -> None:
        from agentic_humanoids.perception.capture.isaac_scene import place_workspace_camera
        from agentic_humanoids.sim.cameras.world_camera import look_at_quat

        self.tr, self.ws = tracker, ws
        self.scene = tracker.mc._env.scene
        self.cam = self.scene[WORKSPACE_KEY]
        self.origin = self.scene.env_origins[0].detach().cpu().numpy().astype(np.float64)
        self.placed = place_workspace_camera(self.cam, ws, self.origin)
        self.K = ws.K()
        self.T_world_cam = Pose(np.asarray(ws.eye_m, np.float64), look_at_quat(ws.eye_m, ws.target_m, ws.up))

    def grab(self, frame_id: str) -> dict:
        """``{frame_id, rgb, depth, K, T_world_cam, extra}`` of the last render (call after a short hold).

        Example (GPU): see the class docstring.
        """
        from agentic_humanoids.frames import quat_to_mat

        d = self.cam.data
        rgb = d.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        depth = d.output["distance_to_image_plane"][0, ..., 0].detach().cpu().numpy().astype(np.float32)
        sim = Pose(d.pos_w[0].detach().cpu().numpy() - self.origin, d.quat_w_ros[0].detach().cpu().numpy())
        dp = 1000.0 * float(np.linalg.norm(sim.pos - self.T_world_cam.pos))
        R = quat_to_mat(sim.quat).T @ quat_to_mat(self.T_world_cam.quat)
        rot = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))
        extra = {"sim_camera_w": sim.to_dict(), "extrinsics_dev": {"pos_mm": round(dp, 3), "rot_deg": round(rot, 4)},
                 "renderer": "isaac_rtx", "camera": self.ws.name}  # fmt: skip
        return {"frame_id": frame_id, "rgb": rgb, "depth": depth, "K": self.K, "T_world_cam": self.T_world_cam, "extra": extra}
