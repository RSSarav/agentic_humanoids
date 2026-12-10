"""World-fixed third-person RGB camera for the agent UI (ticket M0c): config, pose math, Isaac Lab hook.

The camera is fixed in the world (env-local) frame and looks at the robot and the table. Its pose comes from
``configs/ui.yaml`` (``video.world_camera``: ``eye_m``, ``target_m``, ``up``) through a look-at rotation. The same pose
drives both video sources:

* ``isaac_rtx``: :func:`make_world_camera_cfg` is an Isaac Lab ``CameraCfg`` (RGB only, ``ros`` = OpenCV optical
  convention) added to SONIC's ``MySceneCfg`` as ``scene["ui_world_camera"]`` by the app hook of
  :func:`world_camera_app_hook` (pass it to ``SonicTracker(app_hooks=[...])`` with ``enable_cameras: true``); after
  launch :func:`place_world_camera` moves it to ``eye_m + tracker.origin`` (the env origin is not the Isaac origin);
* ``mujoco_egl``: :func:`mujoco_orbit` turns the same eye/target into MuJoCo's distance/azimuth/elevation so the
  ``render.scene.Scene`` replica shows the same view.

Everything except :func:`make_world_camera_cfg` and :func:`world_camera_app_hook` is pure numpy/pydantic (any env).

Example:
    >>> cfg = load_video_config()
    >>> cfg.source in ("mujoco_egl", "isaac_rtx", "replay_mp4"), cfg.world_camera.width, cfg.world_camera.height
    (True, 1280, 720)
    >>> R = look_at_rotation([2.0, 0.0, 1.0], [0.0, 0.0, 1.0])     # camera on +x looking back at the origin
    >>> np.round(R[:, 2], 6).tolist()                              # optical axis (+z_cv) = world -x
    [-1.0, 0.0, 0.0]
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_humanoids.frames import mat_to_quat
from agentic_humanoids.sim.cameras.settings import RecordConfig, RtxConfig

__all__ = ["CAMERA_KEY", "CAMERA_KEYS", "camera_set", "cameras_app_hook","TableConfig", "ProbeConfig", "WorldCameraConfig", "VideoConfig", "load_video_config",
           "look_at_rotation", "look_at_quat", "intrinsics", "project", "mujoco_orbit", "capture_due",
           "make_world_camera_cfg", "world_camera_app_hook", "place_world_camera", "hide_debug_markers", "table_prop",
           "follow_pose"]

#: scene key of the camera inside SONIC's Isaac Lab scene (``tracker.isaac_scene[CAMERA_KEY]``)
CAMERA_KEY = "ui_world_camera"
#: ``(scene key, prim name)`` of every run-video camera, by :func:`camera_set` name
CAMERA_KEYS = {"world": (CAMERA_KEY, "UiWorldCamera"), "closeup": ("ui_closeup_camera", "UiCloseupCamera"),
               "hand": ("ui_hand_camera", "UiHandCamera")}
VIDEO_SOURCES = ("mujoco_egl", "isaac_rtx", "replay_mp4")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WorldCameraConfig(_Strict):
    """``video.world_camera`` of ``configs/ui.yaml``.

    ``enabled`` is used by the optional close-up / hand cameras (``video.closeup_camera``, ``video.hand_camera``); the
    world camera is always on when recording. ``follow: palm`` makes the camera move with the grasping hand: ``eye_m``
    and ``target_m`` are then offsets (world axes, metres) from the palm point, re-applied before every capture
    (:func:`follow_pose`).

    Example:
        >>> WorldCameraConfig().width, WorldCameraConfig().height, WorldCameraConfig().every_n_steps
        (1280, 720, 2)
    """

    enabled: bool = True
    eye_m: tuple[float, float, float] = (-1.3, -2.4, 1.8)
    target_m: tuple[float, float, float] = (0.5, 0.0, 0.7)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    width: int = Field(1280, gt=0)
    height: int = Field(720, gt=0)
    hfov_deg: float = Field(60.0, gt=1.0, lt=179.0)
    clip_near_m: float = Field(0.05, gt=0.0)
    clip_far_m: float = Field(50.0, gt=0.0)
    every_n_steps: int = Field(2, ge=1)
    jpeg_quality: int = Field(95, ge=1, le=100)
    renders_per_capture: int = Field(1, ge=1)
    hide_debug_markers: bool = True
    gate_rendering: bool = True
    follow: Literal["none", "palm"] = "none"


class TableConfig(_Strict):
    """Visual table box of the probe scene (``video.probe.table``).

    Example:
        >>> TableConfig().center_m[2] * 2 == TableConfig().size_m[2]   # stands on the floor
        True
    """

    size_m: tuple[float, float, float] = (0.6, 1.0, 0.75)
    center_m: tuple[float, float, float] = (1.05, 0.0, 0.375)
    rgb: tuple[float, float, float] = (0.55, 0.4, 0.25)


class ProbeConfig(_Strict):
    """``video.probe``: the clip and scene of ``scripts/ui/probe_world_camera.py``.

    Example:
        >>> ProbeConfig().clip
        'macarena_001__A545'
    """

    clip: str = "macarena_001__A545"
    lead_in_s: float = 1.0
    extra_hold_s: float = 1.0
    settle_steps: int = 50
    repeats: int = Field(3, ge=1)
    order: Literal["shuffled_rounds", "given"] = "shuffled_rounds"
    order_seed: int = 0
    baseline: str = "ref"
    table: TableConfig = TableConfig()


class VideoConfig(_Strict):
    """``video`` block of ``configs/ui.yaml``. ``fallback_source`` is what a consumer uses on hosts where Isaac RTX
    rendering does not work (driver 595.91 segfaults in Kit's scenedb plugin) or without ``AH_ISOLATE=bwrap``.

    Run videos (``record``, ``rtx``, ``closeup_camera``, ``presets``, ``scene_presets``): every Isaac runtime records
    ``<run>/video/`` with these cameras (``sim.cameras.run_video``). A preset is a partial override of
    ``world_camera`` / ``closeup_camera`` that frames one scene family; ``scene_presets`` maps a scene kind (e.g. the pick
    task's ``scene``) to a preset.

    ``fps`` is derived: ``50 / world_camera.every_n_steps`` (sim real time); a given ``fps`` must agree.

    Example:
        >>> VideoConfig(source="isaac_rtx").fps, VideoConfig(source="isaac_rtx").fallback_source
        (25.0, 'mujoco_egl')
        >>> VideoConfig(world_camera={"every_n_steps": 5}).fps
        10.0
        >>> try:
        ...     VideoConfig(fps=30.0)
        ... except ValueError as e:
        ...     print("disagrees with 50 / world_camera.every_n_steps = 25.0" in str(e))
        True
        >>> VideoConfig().closeup_camera.enabled, VideoConfig().record.enabled
        (True, True)
    """

    source: Literal["mujoco_egl", "isaac_rtx", "replay_mp4"] = "mujoco_egl"
    fallback_source: Literal["mujoco_egl", "replay_mp4"] = "mujoco_egl"
    fps: float | None = Field(None, gt=0.0)   # derived from world_camera.every_n_steps when None
    world_camera: WorldCameraConfig = WorldCameraConfig()
    closeup_camera: WorldCameraConfig = WorldCameraConfig()
    hand_camera: WorldCameraConfig = WorldCameraConfig(follow="palm")
    presets: dict[str, dict[str, dict[str, Any]]] = {}
    scene_presets: dict[str, str] = {}
    record: RecordConfig = RecordConfig()
    rtx: RtxConfig = RtxConfig()
    probe: ProbeConfig = ProbeConfig()

    @model_validator(mode="after")
    def _derive_fps(self) -> VideoConfig:
        from agentic_humanoids.sim.cameras.run_video import video_fps

        fps = video_fps(self.world_camera.every_n_steps)
        if self.fps is not None and abs(self.fps - fps) > 1e-6:
            raise ValueError(f"video.fps {self.fps} disagrees with 50 / world_camera.every_n_steps = {fps}; drop video.fps")
        self.fps = fps
        return self


def camera_set(vc: VideoConfig, preset: str | None = None, closeup: bool | None = None) -> dict[str, WorldCameraConfig]:
    """Cameras of a run video: ``{"world": ..., "closeup": ..., "hand": ...}`` with ``vc.presets[preset]`` applied.

    The close-up is included when ``closeup`` (default ``vc.record.closeup``) is true, the preset defines a
    ``closeup_camera`` (a scene without a workspace preset gets the world camera only) and the merged config is
    ``enabled``. The hand camera (follows the grasping palm) likewise needs ``vc.record.hand`` and a preset
    ``hand_camera``.

    Raises:
        KeyError: unknown preset.

    Example:
        >>> vc = VideoConfig(presets={"t": {"world_camera": {"hfov_deg": 50.0}, "closeup_camera": {"eye_m": [1, -1, 1.5]}}})
        >>> cs = camera_set(vc, "t"); sorted(cs), cs["world"].hfov_deg, cs["closeup"].eye_m
        (['closeup', 'world'], 50.0, (1.0, -1.0, 1.5))
        >>> sorted(camera_set(vc, None)), sorted(camera_set(vc, "t", closeup=False))
        (['world'], ['world'])
    """
    p = {} if preset is None else vc.presets[preset]

    def merged(base: WorldCameraConfig, upd: dict | None) -> WorldCameraConfig:
        return WorldCameraConfig(**(base.model_dump() | dict(upd or {})))

    out = {"world": merged(vc.world_camera, p.get("world_camera"))}
    use_close = vc.record.closeup if closeup is None else closeup
    if use_close and "closeup_camera" in p:
        cc = merged(vc.closeup_camera, p["closeup_camera"])
        if cc.enabled:
            out["closeup"] = cc
    if vc.record.hand and "hand_camera" in p:
        hc = merged(vc.hand_camera, p["hand_camera"])
        if hc.enabled:
            out["hand"] = hc
    return out


def follow_pose(cfg: WorldCameraConfig, point: Sequence[float] | None) -> tuple[np.ndarray, np.ndarray]:
    """Eye and look-at target (env-local world) of a camera: fixed cameras (and a follow camera without a point) use
    ``eye_m`` / ``target_m`` as given; ``follow: palm`` adds them to ``point`` (the palm point).

    Example:
        >>> c = WorldCameraConfig(follow="palm", eye_m=(0.5, 0.0, 0.3), target_m=(0.0, 0.0, 0.0))
        >>> [v.tolist() for v in follow_pose(c, [0.4, -0.2, 1.0])]
        [[0.9, -0.2, 1.3], [0.4, -0.2, 1.0]]
        >>> follow_pose(WorldCameraConfig(), [1, 2, 3])[0].tolist()
        [-1.3, -2.4, 1.8]
    """
    eye, tgt = np.asarray(cfg.eye_m, dtype=np.float64), np.asarray(cfg.target_m, dtype=np.float64)
    if cfg.follow == "none" or point is None:
        return eye, tgt
    p = np.asarray(point, dtype=np.float64)
    return p + eye, p + tgt


def load_video_config(path: str | Path | None = None, overrides: Sequence[str] | None = None) -> VideoConfig:
    """Validated ``video`` block of ``configs/ui.yaml`` (other top-level keys belong to the UI server and are ignored).

    Args:
        path: YAML path (default ``configs/ui.yaml``).
        overrides: dotted ``key=value`` overrides relative to the file, e.g. ``video.world_camera.every_n_steps=10``.

    Example:
        >>> load_video_config(overrides=["video.world_camera.every_n_steps=10"]).world_camera.every_n_steps
        10
    """
    from agentic_humanoids.common.config import load_config_dict

    raw = load_config_dict(str(path) if path is not None else "ui", overrides)
    return VideoConfig(**(raw.get("video") or {}))


# ---------------------------------------------------------------------------------------------- pose math (pure)
def look_at_rotation(eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    """``R_world_cam`` (3x3) of an OpenCV optical camera at ``eye`` looking at ``target``: columns are the camera
    x (image right), y (image down) and z (optical axis) axes in world coordinates. No roll: x is horizontal.

    Raises:
        ValueError: eye == target, or the view direction is parallel to ``up``.

    Example:
        >>> R = look_at_rotation([0.0, -3.0, 1.0], [0.0, 0.0, 1.0])   # on -y, looking along +y
        >>> np.round(R, 6).tolist()                                    # x = +x (right), y = -z (down), z = +y
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
    """
    e, t, u = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    z = t - e
    n = np.linalg.norm(z)
    if n < 1e-9:
        raise ValueError("look_at_rotation: eye and target coincide")
    z = z / n
    x = np.cross(z, u)
    nx = np.linalg.norm(x)
    if nx < 1e-9:
        raise ValueError("look_at_rotation: view direction is parallel to up")
    x = x / nx
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def look_at_quat(eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    """wxyz quaternion of :func:`look_at_rotation` (Isaac Lab ``OffsetCfg(convention="ros")`` = OpenCV optical).

    Example:
        >>> np.round(look_at_quat([0.0, -3.0, 1.0], [0.0, 0.0, 1.0]), 6).tolist()
        [0.707107, -0.707107, 0.0, 0.0]
    """
    return mat_to_quat(look_at_rotation(eye, target, up))


def intrinsics(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """Pinhole K (3x3) with square pixels and the principal point at the image centre.

    Example:
        >>> np.round(intrinsics(640, 480, 90.0), 3).tolist()
        [[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]]
    """
    f = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def project(cfg: WorldCameraConfig, points_w) -> np.ndarray:
    """Pixel coordinates (N, 2) of world points in the configured camera (NaN behind the camera).

    Example:
        >>> c = WorldCameraConfig()
        >>> np.round(project(c, [c.target_m]), 3).tolist()       # the look-at point is the image centre
        [[640.0, 360.0]]
    """
    p = np.atleast_2d(np.asarray(points_w, dtype=np.float64))
    R = look_at_rotation(cfg.eye_m, cfg.target_m, cfg.up)
    pc = (p - np.asarray(cfg.eye_m)) @ R  # world -> camera: R^T (p - eye)
    K = intrinsics(cfg.width, cfg.height, cfg.hfov_deg)
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
    uv[pc[:, 2] <= 0] = np.nan
    return uv


def mujoco_orbit(eye: Sequence[float], target: Sequence[float]) -> dict:
    """MuJoCo free-camera parameters (``distance``, ``azimuth``, ``elevation`` in degrees, ``lookat``) that put the
    camera at ``eye`` looking at ``target`` (MuJoCo: forward = (cos el cos az, cos el sin az, sin el)).

    Example:
        >>> o = mujoco_orbit([2.0, 0.0, 2.0], [0.0, 0.0, 0.0])
        >>> round(o["distance"], 4), round(o["azimuth"], 1), round(o["elevation"], 1)
        (2.8284, 180.0, -45.0)
    """
    e, t = np.asarray(eye, dtype=np.float64), np.asarray(target, dtype=np.float64)
    d = t - e
    dist = float(np.linalg.norm(d))
    return {"distance": dist, "azimuth": float(np.degrees(np.arctan2(d[1], d[0]))),
            "elevation": float(np.degrees(np.arcsin(d[2] / dist))), "lookat": t.tolist()}


def capture_due(step: int, every_n: int) -> bool:
    """True when control step ``step`` (1-based count since the recorder started) is a capture step.
    ``every_n <= 0`` disables captures.

    Example:
        >>> [s for s in range(1, 13) if capture_due(s, 5)]
        [5, 10]
        >>> capture_due(5, 0)
        False
    """
    return every_n > 0 and step % every_n == 0


def table_prop(t: TableConfig) -> dict:
    """``sim.scene_builder.PropSpec`` kwargs (``TrackerConfig.props`` entry) of the visual probe table: static, no
    collision, so it never perturbs tracking.

    Example:
        >>> p = table_prop(TableConfig()); p["name"], p["collision"], p["size"]
        ('ui_table', False, (0.6, 1.0, 0.75))
    """
    return {"name": "ui_table", "shape": "box", "size": tuple(t.size_m), "pos": tuple(t.center_m), "static": True,
            "collision": False, "color": tuple(t.rgb)}


# ---------------------------------------------------------------------------------------------- Isaac (sonic env)
def make_world_camera_cfg(cfg: WorldCameraConfig, prim_name: str = "UiWorldCamera"):
    """Isaac Lab ``CameraCfg`` of the world camera (RGB only, prim under the env namespace).

    The spawn offset lands in Isaac's *world* frame, not env-local: SONIC's env origins come from the terrain
    (measured on clifford: env 0 origin (-20, -76, 0.004)) and the env prim itself is not translated, so a camera spawned
    at ``eye_m`` looks at empty ground. Call :func:`place_world_camera` after launch to put it at ``eye_m + origin``.

    Example (sonic env with the Isaac app running)::

        c = make_world_camera_cfg(WorldCameraConfig()); c.width, c.offset.convention, c.data_types   # (1280, 'ros', ['rgb'])
    """
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    K = intrinsics(cfg.width, cfg.height, cfg.hfov_deg)
    spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
        intrinsic_matrix=K.reshape(-1).tolist(), width=cfg.width, height=cfg.height,
        clipping_range=(cfg.clip_near_m, cfg.clip_far_m))
    rot = tuple(float(v) for v in look_at_quat(cfg.eye_m, cfg.target_m, cfg.up))
    return CameraCfg(prim_path="{ENV_REGEX_NS}/" + prim_name,
                     offset=CameraCfg.OffsetCfg(pos=tuple(float(v) for v in cfg.eye_m), rot=rot, convention="ros"),
                     spawn=spawn, data_types=["rgb"], width=cfg.width, height=cfg.height, update_period=0.0,
                     update_latest_camera_pose=True)


def place_world_camera(camera, cfg: WorldCameraConfig, origin_w: Sequence[float], point: Sequence[float] | None = None,
                       spawned: bool = True) -> dict:
    """Write the camera's world pose at runtime (``eye_m`` + env origin, look-at orientation, ``ros`` convention).
    A ``follow`` camera is placed relative to ``point`` (env-local; :func:`follow_pose`). ``spawned=False`` skips
    reading back the spawn pose (per-capture moves of a follow camera).

    Returns the pose Isaac reported at spawn and the pose written (``camera.data`` refreshes only on the next sensor
    update, so the written pose is returned, not re-read). Required after every launch; see :func:`make_world_camera_cfg`.

    Example (sonic env, GPU)::

        p = place_world_camera(tr.isaac_scene[CAMERA_KEY], wc, tr.origin)
        p["spawned"]["pos_w"], p["set"]["pos_w"]        # ([-1.3, -2.4, 1.8], [-21.3, -78.4, 1.804]) on clifford
    """
    import torch

    d = camera.data
    spawn = None
    if spawned:
        spawn = {"pos_w": [round(float(v), 4) for v in d.pos_w[0].tolist()],
                 "quat_w_ros": [round(float(v), 4) for v in d.quat_w_ros[0].tolist()]}
    eye, tgt = follow_pose(cfg, point)
    pos_np = np.add(eye, origin_w)
    quat_np = look_at_quat(eye, tgt, cfg.up)
    dev = d.pos_w.device
    camera.set_world_poses(positions=torch.tensor(pos_np[None], dtype=torch.float32, device=dev),
                           orientations=torch.tensor(quat_np[None], dtype=torch.float32, device=dev), convention="ros")
    return {"spawned": spawn, "set": {"pos_w": [round(float(v), 4) for v in pos_np],
                                        "quat_w_ros": [round(float(v), 4) for v in quat_np]}}


def hide_debug_markers(tracker) -> bool:
    """Turn off SONIC's motion-command debug markers (reference body spheres drawn into every RTX image).

    Returns what the command term's ``set_debug_vis(False)`` returned (True = it has a debug-vis implementation).

    Example (sonic env, GPU)::

        hide_debug_markers(tr)         # True; frames no longer show the yellow/red reference spheres
    """
    return bool(tracker.mc.set_debug_vis(False))


def world_camera_app_hook(cfg: WorldCameraConfig) -> Callable[[], None]:
    """App hook for ``SonicTracker(app_hooks=[...])``: after Kit starts, wrap SONIC's ``MySceneCfg.__init__`` so the
    scene gains ``scene[CAMERA_KEY]``. Needs ``TrackerConfig.enable_cameras = True`` (RTX rendering kit).

    Example (sonic env, GPU, bwrap on clifford)::

        tr = SonicTracker(TrackerConfig.load(overrides={"enable_cameras": True}),
                          app_hooks=[world_camera_app_hook(load_video_config().world_camera)])
        tr.isaac_scene[CAMERA_KEY].data.output["rgb"].shape          # torch.Size([1, 720, 1280, 3])
    """
    return cameras_app_hook({"world": cfg})


def cameras_app_hook(cams: dict[str, WorldCameraConfig]) -> Callable[[], None]:
    """App hook adding every camera of :func:`camera_set` to SONIC's scene (keys and prims from :data:`CAMERA_KEYS`).

    Example (sonic env, GPU, bwrap on clifford)::

        cams = camera_set(load_video_config(), "tabletop")
        tr = SonicTracker(TrackerConfig.load(overrides={"enable_cameras": True}), app_hooks=[cameras_app_hook(cams)])
        sorted(k for k in tr.isaac_scene.keys() if k.startswith("ui_"))   # ['ui_closeup_camera', 'ui_world_camera']
    """
    cams = dict(cams)

    def hook() -> None:
        from gear_sonic.envs.manager_env import modular_tracking_env_cfg as m

        scene_init = m.MySceneCfg.__init__

        def init(scene_self, *a, **kw):
            scene_init(scene_self, *a, **kw)
            for name, c in cams.items():
                key, prim = CAMERA_KEYS[name]
                setattr(scene_self, key, make_world_camera_cfg(c, prim))
                print(f"[sim.cameras] added {key} eye={list(c.eye_m)} target={list(c.target_m)} {c.width}x{c.height}",
                      flush=True)

        m.MySceneCfg.__init__ = init

    return hook
