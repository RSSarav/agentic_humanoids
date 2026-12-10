"""Isaac RTX cameras for run videos and the agent UI (M0c world camera, wave-2 run videos) + MuJoCo EGL replica fallback.

Example:
    >>> from agentic_humanoids.sim.cameras import load_video_config, CAMERA_KEY, camera_set
    >>> vc = load_video_config()
    >>> CAMERA_KEY, vc.world_camera.width, sorted(camera_set(vc, "tabletop"))
    ('ui_world_camera', 1280, ['closeup', 'hand', 'world'])
"""

from agentic_humanoids.sim.cameras.overlay import BannerLine, attached_text, base_lines, burn_banner
from agentic_humanoids.sim.cameras.run_video import RunVideoRecorder, finalize_run_video, video_fps
from agentic_humanoids.sim.cameras.session import ReplicaRecorder, VideoSession, attachment_hook
from agentic_humanoids.sim.cameras.settings import PREVIEW_LABEL, REPLAY_LABEL, RecordConfig, RtxConfig, resolve_source, rtx_available
from agentic_humanoids.sim.cameras.world_camera import (
    CAMERA_KEY,
    CAMERA_KEYS,
    ProbeConfig,
    TableConfig,
    VideoConfig,
    WorldCameraConfig,
    camera_set,
    cameras_app_hook,
    capture_due,
    hide_debug_markers,
    intrinsics,
    load_video_config,
    look_at_quat,
    look_at_rotation,
    make_world_camera_cfg,
    mujoco_orbit,
    place_world_camera,
    project,
    table_prop,
    world_camera_app_hook,
)

__all__ = ["CAMERA_KEY", "CAMERA_KEYS", "PREVIEW_LABEL", "REPLAY_LABEL", "BannerLine", "ProbeConfig", "RecordConfig",
           "ReplicaRecorder", "RtxConfig", "RunVideoRecorder", "TableConfig", "VideoConfig", "VideoSession",
           "WorldCameraConfig", "attached_text", "attachment_hook", "base_lines", "burn_banner", "camera_set",
           "cameras_app_hook", "capture_due", "finalize_run_video", "hide_debug_markers", "intrinsics", "load_video_config",
           "look_at_quat", "look_at_rotation", "make_world_camera_cfg", "mujoco_orbit", "place_world_camera", "project",
           "resolve_source", "rtx_available", "table_prop", "video_fps", "world_camera_app_hook"]
