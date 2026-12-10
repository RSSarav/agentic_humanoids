"""Isaac-side patches for the RTX perception capture (sonic env, Isaac Lab 2.3.2; no submodule edits).

``install_capture_patches(cam_cfg, button_cfg)`` must be called BEFORE SONIC's eval script creates its
``AppLauncher`` (i.e. before constructing ``SonicTracker``). It wraps ``AppLauncher.__init__`` so that

1. ``enable_cameras=True`` is forced (headless -> Isaac Lab picks ``isaaclab.python.headless.rendering.kit``),
2. after the app starts, the sim module's button wall is injected (``sim.scene_builder.install_scene_patch``) and
3. an Isaac Lab ``CameraCfg`` is appended to SONIC's ``MySceneCfg`` as ``scene["perception_camera"]``, a child prim of
   ``Robot/<parent_link>`` (so the renderer moves it with the torso), with RGB, ``distance_to_image_plane`` and
   ``instance_id_segmentation_fast`` (raw int ids + ``idToLabels`` prim paths) and ``normals``, plus an optional
   frontal key light and optional perception props (static, collision-free boxes parked out of view; see
   ``perception_props``).

Example (sonic env, GPU; see ``rtx_capture.py``)::

    install_capture_patches(load_perception_config().camera, ButtonSceneConfig.from_yaml())
    tr = SonicTracker(...)                       # SONIC builds the env with button wall + torso camera
    cam = tr.mc._env.scene["perception_camera"]
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.perception.camera import isaac_world_convention_offset
from agentic_humanoids.perception.config import CameraConfig

CAMERA_KEY = "perception_camera"
DATA_TYPES = ["rgb", "distance_to_image_plane", "normals", "instance_id_segmentation_fast"]
#: wave6 world-fixed workspace RGB-D camera (``configs/perception.yaml: workspace_camera``; completion check)
WORKSPACE_KEY = "perception_workspace_camera"
WORKSPACE_DATA_TYPES = ["rgb", "distance_to_image_plane"]
PARK_POS = (0.0, 0.0, -40.0)  # where perception props wait while not used by a capture case


def perception_props(cfg) -> list:
    """``sim.scene_builder.PropSpec`` for every box object of ``configs/perception.yaml: objects`` that has an ``rgb``
    (static, no collision, parked below the ground). Size = object-frame extents (x into the object, y, z).

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> [(p.name, p.size, p.collision) for p in perception_props(load_perception_config())]   # + C3p marker
        [('block_1', (0.06, 0.08, 0.1), False), ('block_2', (0.06, 0.1, 0.08), False), ('marker_1', (0.002, 0.12, 0.12), False)]
    """
    from agentic_humanoids.sim.scene_builder import PropSpec

    return [PropSpec(name=oid, shape="box", size=tuple(float(v) for v in m.extents), pos=PARK_POS, static=True,
                     collision=False, color=tuple(float(v) for v in m.rgb))
            for oid, m in cfg.objects.items() if m.shape == "box" and m.rgb is not None]


def make_camera_cfg(cam: CameraConfig, data_types: list[str] | None = None):
    """Isaac Lab ``CameraCfg`` for the torso camera (exact K via ``PinholeCameraCfg.from_intrinsic_matrix``).

    Example (sonic env with the Isaac app running)::

        cfg = make_camera_cfg(CameraConfig()); cfg.width, cfg.offset.convention     # (640, 'world')
    """
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    pos, rot = isaac_world_convention_offset(cam)
    K = [cam.fx, 0.0, cam.cx, 0.0, cam.fy, cam.cy, 0.0, 0.0, 1.0]
    spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
        intrinsic_matrix=K, width=cam.width, height=cam.height, clipping_range=(cam.clip_near_m, cam.clip_far_m))
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{cam.parent_link}/{cam.name}",
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="world"),
        spawn=spawn, data_types=list(data_types or DATA_TYPES), width=cam.width, height=cam.height,
        colorize_instance_id_segmentation=False, update_latest_camera_pose=True,
        depth_clipping_behavior="zero", update_period=0.0,
    )


def make_workspace_camera_cfg(ws):
    """Isaac Lab ``CameraCfg`` of the world-fixed workspace camera (RGB + z-depth; ``ros`` = OpenCV optical, look-at
    pose). Spawned under the env namespace at ``eye_m``; SONIC's env prim is not translated to the env origin, so
    :func:`place_workspace_camera` moves it to ``eye_m + origin`` after launch (as ``sim.cameras.place_world_camera``).

    Example (sonic env with the Isaac app running)::

        c = make_workspace_camera_cfg(WorkspaceCameraConfig(enabled=True)); c.width, c.offset.convention   # (848, 'ros')
    """
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    from agentic_humanoids.sim.cameras.world_camera import look_at_quat

    K = ws.K()
    spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
        intrinsic_matrix=K.reshape(-1).tolist(), width=ws.width, height=ws.height, clipping_range=(ws.clip_near_m, ws.clip_far_m))
    rot = tuple(float(v) for v in look_at_quat(ws.eye_m, ws.target_m, ws.up))
    return CameraCfg(prim_path="{ENV_REGEX_NS}/PerceptionWorkspaceCam",
                     offset=CameraCfg.OffsetCfg(pos=tuple(float(v) for v in ws.eye_m), rot=rot, convention="ros"),
                     spawn=spawn, data_types=list(WORKSPACE_DATA_TYPES), width=ws.width, height=ws.height,
                     update_period=0.0, update_latest_camera_pose=True, depth_clipping_behavior="zero")  # fmt: skip


def place_workspace_camera(camera, ws, origin_w) -> dict:
    """Write the workspace camera's world pose (``eye_m`` + env origin, look-at orientation, ``ros`` convention).

    Example (sonic env, GPU)::

        place_workspace_camera(scene[WORKSPACE_KEY], ws, origin)["set"]["pos_w"]    # [-19.75, -76.0, 2.404] on clifford
    """
    import torch

    from agentic_humanoids.sim.cameras.world_camera import look_at_quat

    pos = np.add(ws.eye_m, origin_w)
    quat = look_at_quat(ws.eye_m, ws.target_m, ws.up)
    dev = camera.data.pos_w.device
    camera.set_world_poses(positions=torch.tensor(pos[None], dtype=torch.float32, device=dev),
                           orientations=torch.tensor(quat[None], dtype=torch.float32, device=dev), convention="ros")
    return {"set": {"pos_w": [round(float(v), 4) for v in pos], "quat_w_ros": [round(float(v), 4) for v in quat]}}


def key_light_quat(down_deg: float) -> tuple[float, float, float, float]:
    """wxyz of a USD DistantLight (emits along its -z) shining along world +x, tilted ``down_deg`` downward.

    Example:
        >>> from agentic_humanoids.frames import quat_rotate
        >>> np.round(quat_rotate(key_light_quat(30.0), [0, 0, -1]), 3).tolist()
        [0.866, 0.0, -0.5]
    """
    from agentic_humanoids.frames import quat_from_axis_angle

    return tuple(float(v) for v in quat_from_axis_angle([0.0, 1.0, 0.0], -np.radians(90.0 - down_deg)))


def make_key_light_cfg(intensity: float, down_deg: float):
    """Frontal key light (SONIC's default sun is top-down and leaves vertical walls dark).

    Example (sonic env)::

        make_key_light_cfg(2500.0, 35.0).prim_path       # '/World/perceptionKeyLight'
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    return AssetBaseCfg(prim_path="/World/perceptionKeyLight",
                        spawn=sim_utils.DistantLightCfg(color=(1.0, 1.0, 1.0), intensity=float(intensity)),
                        init_state=AssetBaseCfg.InitialStateCfg(rot=key_light_quat(down_deg)))


def style_button_scene(cap_rgb, wall_rgb, env_ns: str = "/World/envs/env_0") -> None:
    """Bind preview-surface materials to the button cap and wall (call after the env exists).

    Isaac's URDF importer does not carry the URDF ``<material>`` colours, so without this the cap renders in the
    wall's grey and no RGB detector can see it.

    Example (sonic env, live stage)::

        style_button_scene([0.85, 0.08, 0.05], [0.8, 0.8, 0.76])
    """
    import isaaclab.sim as sim_utils

    for name, rgb in (("button_cap", cap_rgb), ("button_base", wall_rgb)):
        mat = f"/World/Looks/perception_{name}"
        cfg = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(float(c) for c in rgb), roughness=0.6)
        cfg.func(mat, cfg)
        sim_utils.bind_visual_material(f"{env_ns}/ButtonScene/{name}", mat)


def place_marker(prop_handle, button_face_w, wall_yaw: float, cfg, protrusion_m: float | None = None, env_id: int = 0, *,
                 lateral_m: float | None = None, height_m: float | None = None):
    """Put the C3p fiducial (``pelvis_estimator.marker``) on the button wall next to a button and return its
    ``pelvis_pose.Landmark`` (call after every ``set_button`` / ``place_button``). ``prop_handle`` =
    ``sim.scene_handle.PropSceneHandle(scene, [marker_id])`` of a scene built with ``props=perception_props(cfg)``.
    ``lateral_m`` / ``height_m`` override the configured wall offset (``pelvis_pose.marker_offset_for_view``).

    Example (sonic env, live scene)::

        lm = place_marker(PropSceneHandle(scene, ["marker_1"]), [0.6, -0.2, 1.0], 0.0, pcfg)
        lm.object_id, lm.position_w.round(3).tolist()        # ('marker_1', [0.613, 0.0, 1.2])
    """
    from agentic_humanoids.perception.pelvis_pose import marker_landmark

    lm = marker_landmark(button_face_w, wall_yaw, cfg, protrusion_m, lateral_m=lateral_m, height_m=height_m)
    prop_handle.write_pose(lm.object_id, [env_id], [lm.prop_pose_w.pos], [lm.prop_pose_w.quat], set_vel=False)
    return lm


def install_capture_patches(cam: CameraConfig, button_cfg, key_light: tuple[float, float] | None = None,
                            props: list | None = None, workspace=None) -> None:
    """Wrap ``AppLauncher.__init__`` (force cameras on; after start-up add button wall + cameras to the scene).

    Args:
        cam: torso camera config.
        button_cfg: ``sim.config.ButtonSceneConfig``, or None for a scene without the button wall (tabletop capture).
        key_light: optional ``(intensity, down_deg)`` of a frontal distant light.
        props: optional ``PropSpec`` list (``perception_props(cfg)``) added through ``sim.scene_builder``.
        workspace: optional ``WorkspaceCameraConfig`` (wave6): also add the world-fixed workspace RGB-D camera
            (``scene[WORKSPACE_KEY]``; place it after launch with :func:`place_workspace_camera`).

    Example (sonic env, before ``SonicTracker()``)::

        install_capture_patches(CameraConfig(), ButtonSceneConfig.from_yaml())
    """
    from isaaclab.app import AppLauncher

    orig = AppLauncher.__init__

    def patched(self_, launcher_args=None, **kwargs):
        if launcher_args is not None and hasattr(launcher_args, "enable_cameras"):
            launcher_args.enable_cameras = True
        elif isinstance(launcher_args, dict):
            launcher_args["enable_cameras"] = True
        else:
            kwargs["enable_cameras"] = True
        orig(self_, launcher_args, **kwargs)
        from gear_sonic.envs.manager_env import modular_tracking_env_cfg as m

        from agentic_humanoids.sim.scene_builder import install_scene_patch

        install_scene_patch(button_cfg, list(props or []))
        scene_init = m.MySceneCfg.__init__

        def init(scene_self, config, **kw):
            scene_init(scene_self, config, **kw)
            setattr(scene_self, CAMERA_KEY, make_camera_cfg(cam))
            if workspace is not None:
                setattr(scene_self, WORKSPACE_KEY, make_workspace_camera_cfg(workspace))
                print(f"[perception.capture] added {WORKSPACE_KEY} at {list(workspace.eye_m)}", flush=True)
            if key_light is not None:
                scene_self.perception_key_light = make_key_light_cfg(*key_light)
            print(f"[perception.capture] added {CAMERA_KEY} on {cam.parent_link}", flush=True)

        m.MySceneCfg.__init__ = init

    AppLauncher.__init__ = patched
