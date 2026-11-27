"""MuJoCo EGL render twin of a capture (issue 018.2; fallback + cross-check for the Isaac RTX camera).

The twin loads SONIC's G1 MJCF (the render module's ``mjcf_path``), adds the button wall (box) and cap (cylinder)
with the geometry of ``sim.button_urdf``, the perception box props, and a world camera whose pose is the frame's
``T_world_cam`` (waist FK, same ``configs/perception.yaml: camera``) and whose ``fovy`` comes from ``fy``. Appearance
comes from the same config as the RTX capture: cap / wall albedo ``capture.cap_rgb`` / ``wall_rgb``, prop ``objects.*.rgb``
(sRGB-encoded, see ``srgb_encode``),
a directional key light along the robot heading tilted ``capture.key_light_down_deg``, and ``twin`` light levels
(no specular, so nothing saturates). For each state it renders
RGB, z-depth and geom segmentation, and returns a ``PerceptionFrame`` with ``source="mujoco_twin"`` (same robot state
and ground truth as the source frame), so every backend runs unchanged on either renderer.

Needs ``MUJOCO_GL=egl`` and a GPU (``MUJOCO_EGL_DEVICE_ID``). Synthetic and geometrically exact by construction.

Example (GPU, EGL)::

    twin = MujocoTwin(load_perception_config(), ButtonSceneConfig.from_yaml())
    tf = twin.render_frame(PerceptionFrame.load("runs/perception/rtx_v2/frames/f004.npz"))
    tf.obs.rgb.shape, tf.labels[1]          # ((480, 640, 3), 'button_1')
"""

from __future__ import annotations

import os
import time

import numpy as np

from agentic_humanoids.frames import Pose, mat_to_quat, quat_from_axis_angle, quat_from_yaw, quat_mul, quat_to_mat
from agentic_humanoids.perception.camera import CameraModel
from agentic_humanoids.perception.capture.labels import map_segmentation
from agentic_humanoids.perception.config import PerceptionConfig
from agentic_humanoids.perception.types import PerceptionFrame
from agentic_humanoids.schemas.scene import SceneObservation

#: OpenCV optical -> MuJoCo/OpenGL camera axes (MuJoCo looks along -z with +y up).
MJCAM_FROM_CV = np.diag([1.0, -1.0, -1.0])
PARK = np.array([0.0, 0.0, -40.0])


def srgb_encode(rgb_linear) -> list[float]:
    """Linear albedo -> sRGB-encoded colour. Isaac RTX shades in linear space and writes sRGB; MuJoCo's fixed-function
    shading writes the material colour as is, so the twin uses the sRGB-encoded config albedo.

    Example:
        >>> [round(v, 3) for v in srgb_encode([0.85, 0.08, 0.05])]
        [0.931, 0.313, 0.248]
    """
    c = np.clip(np.asarray(rgb_linear, float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055).tolist()


def prop_box_pose(position_w, normal_w, extents) -> tuple[np.ndarray, np.ndarray]:
    """World (centre, quat wxyz) of a box prop from its GT face centre, face normal and object-frame extents.

    Example:
        >>> c, q = prop_box_pose([1.0, 0.3, 1.0], [-1.0, 0.0, 0.0], [0.06, 0.08, 0.1])
        >>> c.round(3).tolist(), (q.round(3) + 0.0).tolist()
        ([1.03, 0.3, 1.0], [1.0, 0.0, 0.0, 0.0])
    """
    n = np.asarray(normal_w, float)
    yaw = float(np.arctan2(-n[1], -n[0]))
    return np.asarray(position_w, float) - n * float(extents[0]) / 2.0, quat_from_yaw(yaw)


def wall_and_cap_poses(face_w, yaw: float, button_cfg) -> dict[str, tuple[np.ndarray, np.ndarray, list[float]]]:
    """World (pos, quat wxyz, MuJoCo half-size) of the wall box and cap cylinder for a face centre + wall yaw.

    Example:
        >>> from agentic_humanoids.sim.config import ButtonSceneConfig
        >>> d = wall_and_cap_poses([1.0, 0.0, 1.1], 0.0, ButtonSceneConfig())
        >>> np.round(d["wall"][0], 3).tolist(), np.round(d["cap"][0], 3).tolist()
        ([1.065, 0.0, 0.6], [1.015, 0.0, 1.1])
    """
    w, b = button_cfg.wall, button_cfg.button
    q_yaw = quat_from_yaw(yaw)
    R = quat_to_mat(q_yaw)
    face = np.asarray(face_w, float)
    wall_c = face + R @ np.array([b.protrusion_m + w.thickness_m / 2, 0.0, (w.above_m - w.below_m) / 2])
    cap_c = face + R @ np.array([b.cap_length_m / 2, 0.0, 0.0])
    q_cap = quat_mul(q_yaw, quat_from_axis_angle([0.0, 1.0, 0.0], np.pi / 2))  # cylinder axis z -> wall x
    return {"wall": (wall_c, q_yaw, [w.thickness_m / 2, w.width_m / 2, (w.above_m + w.below_m) / 2]),
            "cap": (cap_c, q_cap, [b.radius_m, b.cap_length_m / 2, 0.0])}


def mujoco_camera_quat(T_world_cam: Pose) -> np.ndarray:
    """wxyz of a MuJoCo camera (looks along -z, y up) equal to an OpenCV camera pose.

    Example:
        >>> from agentic_humanoids.perception.camera import LINK_FROM_CV
        >>> q = mujoco_camera_quat(Pose.from_rotation(LINK_FROM_CV))     # CV camera looking along world +x
        >>> np.round(quat_to_mat(q) @ [0, 0, -1], 6).tolist()             # MuJoCo forward (-z) -> world +x
        [1.0, 0.0, 0.0]
    """
    return mat_to_quat(quat_to_mat(T_world_cam.quat) @ MJCAM_FROM_CV)


class MujocoTwin:
    """MuJoCo scene: G1 + button wall + perception props + torso camera (world camera re-posed per frame).

    Args:
        cfg: perception config (camera, capture colours, objects, twin lights, seg labels).
        button_cfg: ``sim.config.ButtonSceneConfig`` (wall / cap geometry).
        hand: robot hand geometry of the render module (``render.scene.apply_hand``: ``dex3`` | ``rubber``); None (the
            default) = the MJCF as shipped, unchanged. Demo replays use ``dex3`` (the hand that touches the cap in Isaac).

    Example (EGL, GPU; numbers from the M3B run)::

        twin = MujocoTwin(load_perception_config(), ButtonSceneConfig.from_yaml())
        sorted(twin.mocap), twin.prop_ids    # (['block_1', 'block_2', 'cap', 'wall'], ['block_1', 'block_2'])
    """

    def __init__(self, cfg: PerceptionConfig, button_cfg, hand: str | None = None) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco

        from agentic_humanoids.render.config import load_config, mjcf_path

        self.mj, self.cfg, self.button_cfg = mujoco, cfg, button_cfg
        c = cfg.camera
        self.cam_model = CameraModel.from_config(c)
        spec = mujoco.MjSpec.from_file(mjcf_path(load_config()))
        if hand is not None:
            from agentic_humanoids.render.scene import apply_hand

            apply_hand(spec, load_config({"hand": hand}))
        spec.visual.global_.offwidth = max(c.width, 640)
        spec.visual.global_.offheight = max(c.height, 480)
        tc = cfg.twin
        d0 = wall_and_cap_poses([2.0, 0.0, 1.0], 0.0, button_cfg)
        geoms = [("wall", cfg.capture.wall_rgb, mujoco.mjtGeom.mjGEOM_BOX, d0["wall"]),
                 ("cap", cfg.capture.cap_rgb, mujoco.mjtGeom.mjGEOM_CYLINDER, d0["cap"])]
        self.prop_ids = [oid for oid, m in cfg.objects.items() if m.shape == "box" and m.rgb is not None]
        for oid in self.prop_ids:
            m = cfg.objects[oid]
            geoms.append((oid, m.rgb, mujoco.mjtGeom.mjGEOM_BOX, (PARK, np.array([1.0, 0, 0, 0]),
                                                                  [v / 2 for v in m.extents])))
        for name, rgb, gtype, (pos, quat, size) in geoms:
            mat = spec.add_material(name=f"twin_{name}_mat")
            mat.rgba, mat.specular, mat.shininess, mat.reflectance = [*srgb_encode(rgb), 1.0], tc.specular, 0.0, 0.0
            body = spec.worldbody.add_body(name=f"twin_{name}", mocap=True, pos=list(pos), quat=list(quat))
            body.add_geom(name=f"twin_{name}_geom", type=gtype, size=list(size), material=f"twin_{name}_mat",
                          contype=0, conaffinity=0)
        spec.worldbody.add_camera(name=c.name, pos=[0, 0, 1], quat=[1, 0, 0, 0], fovy=self.cam_model.vfov_deg)
        hl = spec.visual.headlight
        hl.ambient, hl.diffuse, hl.specular = [tc.headlight_ambient] * 3, [tc.headlight_diffuse] * 3, [0.0] * 3
        down = np.radians(cfg.capture.key_light_down_deg)  # same frontal key light direction as the RTX capture
        light = spec.worldbody.add_light(pos=[-2.0, 0.0, 3.0], dir=[float(np.cos(down)), 0.0, -float(np.sin(down))])
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        light.diffuse, light.specular, light.ambient = [tc.key_diffuse] * 3, [0.0] * 3, [0.0] * 3
        light.castshadow = False
        self.model = spec.compile()
        self.model.vis.map.znear = c.clip_near_m / max(self.model.stat.extent, 1e-6)
        self.model.vis.map.zfar = c.clip_far_m / max(self.model.stat.extent, 1e-6)
        self.data = mujoco.MjData(self.model)
        self.cam_id = self.model.camera(c.name).id
        self.mocap = {n: int(self.model.body_mocapid[self.model.body(f"twin_{n}").id])
                      for n in ("wall", "cap", *self.prop_ids)}
        self.renderer = mujoco.Renderer(self.model, c.height, c.width)
        self.id_to_label = self._geom_labels()

    def _geom_labels(self) -> dict[str, str]:
        """Geom id -> label string that the capture ``seg_labels`` rules understand (same rules as RTX)."""
        m, mj = self.model, self.mj
        out = {}
        pelvis = m.body("pelvis").id
        for g in range(m.ngeom):
            name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or ""
            b = m.geom_bodyid[g]
            root = b
            while root not in (0, pelvis):
                root = m.body_parentid[root]
            if name == "twin_cap_geom":
                out[str(g)] = "ButtonScene/button_cap"
            elif name == "twin_wall_geom":
                out[str(g)] = "ButtonScene/button_base"
            elif name.startswith("twin_") and name[5:-5] in self.prop_ids:
                out[str(g)] = f"Prop_{name[5:-5]}"
            elif name == "floor":
                out[str(g)] = "/World/ground"
            elif root == pelvis:
                out[str(g)] = f"/Robot/{mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b)}"
        return out

    def _set_state(self, frame: PerceptionFrame) -> None:
        d = self.data
        d.qpos[:3] = frame.robot.pelvis_w.pos
        d.qpos[3:7] = frame.robot.pelvis_w.quat
        d.qpos[7:36] = frame.robot.q
        g = frame.gt_objects[0]
        n = np.asarray(g.normal_w, float)
        yaw = float((frame.extra.get("cell") or {}).get("wall_yaw", np.arctan2(-n[1], -n[0])))
        for name, (pos, quat, _) in wall_and_cap_poses(g.position_w, yaw, self.button_cfg).items():
            d.mocap_pos[self.mocap[name]] = pos
            d.mocap_quat[self.mocap[name]] = quat
        placed = {o.object_id: o for o in frame.gt_objects}
        for oid in self.prop_ids:
            if oid in placed:
                pos, quat = prop_box_pose(placed[oid].position_w, placed[oid].normal_w, placed[oid].extents)
            else:
                pos, quat = PARK, np.array([1.0, 0.0, 0.0, 0.0])
            d.mocap_pos[self.mocap[oid]] = pos
            d.mocap_quat[self.mocap[oid]] = quat
        self.model.cam_pos[self.cam_id] = frame.obs.T_world_cam.pos
        self.model.cam_quat[self.cam_id] = mujoco_camera_quat(frame.obs.T_world_cam)
        self.mj.mj_kinematics(self.model, d)
        self.mj.mj_camlight(self.model, d)  # camera/light poses are not part of mj_kinematics

    def render_arrays(self, frame: PerceptionFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rgb uint8 HxWx3, z-depth float32 HxW metres, geom-id int32 HxW) for the frame's state and camera.

        Example (EGL, GPU; M3B frame f004)::

            rgb, depth, seg = twin.render_arrays(PerceptionFrame.load("runs/perception/m3b/rtx/frames/f004.npz"))
            rgb.shape, depth.dtype, seg.dtype        # ((480, 640, 3), dtype('float32'), dtype('int32'))
        """
        self._set_state(frame)
        r = self.renderer
        r.update_scene(self.data, camera=self.cam_id)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=self.cam_id)
        depth = r.render().astype(np.float32).copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=self.cam_id)
        seg = r.render()[..., 0].astype(np.int32).copy()
        r.disable_segmentation_rendering()
        depth[(depth <= 0) | (depth >= self.cfg.camera.clip_far_m * 0.999)] = 0.0
        return rgb, depth, seg

    def render_frame(self, frame: PerceptionFrame) -> PerceptionFrame:
        """A twin ``PerceptionFrame`` (same robot state, camera pose and ground truth; MuJoCo pixels).

        Example (EGL, GPU; M3B frame f004)::

            tf = twin.render_frame(PerceptionFrame.load("runs/perception/m3b/rtx/frames/f004.npz"))
            tf.source, tf.labels[1], round(tf.extra["render_ms"])    # ('mujoco_twin', 'button_1', 27)  (ms vary)
        """
        t0 = time.perf_counter()
        rgb, depth, seg = self.render_arrays(frame)
        idx, labels = map_segmentation(seg, self.id_to_label, self.cfg.capture.seg_labels)
        o = frame.obs
        obs = SceneObservation(stamp_s=o.stamp_s, sim_step=o.sim_step, depth=depth, instance_ids=idx, K=o.K, rgb=rgb,
                               T_world_cam=o.T_world_cam, T_robot_base_cam=o.T_robot_base_cam)
        extra = {"cell": frame.extra.get("cell"), "renderer": "mujoco_egl", "render_ms": 1000.0 * (time.perf_counter() - t0),
                 "twin_of": frame.frame_id}
        return PerceptionFrame(obs=obs, robot=frame.robot, gt_objects=frame.gt_objects, labels=labels,
                               source="mujoco_twin", frame_id=frame.frame_id, extra=extra)

    def render_overview(self, frame: PerceptionFrame, azimuth: float = 45.0, elevation: float = -15.0,
                        distance: float = 3.2) -> np.ndarray:
        """Third-person RGB (H x W) of the frame's state, looking at the midpoint of pelvis and button (demo only).

        Example (EGL, GPU)::

            twin.render_overview(frame).shape        # (480, 640, 3)
        """
        self._set_state(frame)
        cam = self.mj.MjvCamera()
        mid = 0.5 * (np.asarray(frame.robot.pelvis_w.pos) + np.asarray(frame.gt_objects[0].position_w))
        cam.lookat[:] = [mid[0], mid[1], 0.9]
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        self.renderer.update_scene(self.data, camera=cam)
        return self.renderer.render().copy()

    def render_state(self, pelvis_pos, pelvis_quat, q, T_world_cam: Pose, face_w, yaw: float,
                     cap_travel_m: float = 0.0) -> np.ndarray:
        """Torso-camera RGB (H x W x 3) of a robot state and a button pose, without a ``PerceptionFrame`` (demo replays
        of recorded telemetry: pelvis pose wxyz, 29 joints, camera pose from ``camera_pose_world`` with the same camera
        config). The cap is pushed ``cap_travel_m`` into the wall; perception props are parked.

        Example (EGL, GPU)::

            T = camera_pose_world(Pose(z["root_pos"][i], z["root_quat"][i]), z["q"][i], pcfg.camera)
            twin.render_state(z["root_pos"][i], z["root_quat"][i], z["q"][i], T, z["button_pos"], 0.0).shape   # (480, 640, 3)
        """
        d = self.data
        d.qpos[:3], d.qpos[3:7], d.qpos[7:36] = pelvis_pos, pelvis_quat, q
        for name, (pos, quat, _) in wall_and_cap_poses(face_w, yaw, self.button_cfg).items():
            if name == "cap":
                pos = pos + quat_to_mat(quat_from_yaw(yaw)) @ np.array([float(cap_travel_m), 0.0, 0.0])
            d.mocap_pos[self.mocap[name]] = pos
            d.mocap_quat[self.mocap[name]] = quat
        for oid in self.prop_ids:
            d.mocap_pos[self.mocap[oid]] = PARK
        self.model.cam_pos[self.cam_id] = T_world_cam.pos
        self.model.cam_quat[self.cam_id] = mujoco_camera_quat(T_world_cam)
        self.mj.mj_kinematics(self.model, d)
        self.mj.mj_camlight(self.model, d)
        self.renderer.update_scene(d, camera=self.cam_id)
        return self.renderer.render().copy()

    def close(self) -> None:
        """Free the EGL context.

        Example (EGL, GPU)::

            twin.close()
        """
        try:
            self.renderer.close()
        except Exception:  # noqa: BLE001
            pass
