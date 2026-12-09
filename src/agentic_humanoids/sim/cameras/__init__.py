"""World-fixed third-person camera for the agent UI (ticket M0c): Isaac RTX camera + MuJoCo EGL replica.

Example:
    >>> from agentic_humanoids.sim.cameras import load_video_config, CAMERA_KEY
    >>> CAMERA_KEY, load_video_config().world_camera.width
    ('ui_world_camera', 640)
"""

from agentic_humanoids.sim.cameras.world_camera import (
    CAMERA_KEY,
    ProbeConfig,
    TableConfig,
    VideoConfig,
    WorldCameraConfig,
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

__all__ = ["CAMERA_KEY", "ProbeConfig", "TableConfig", "VideoConfig", "WorldCameraConfig", "capture_due", "hide_debug_markers", "intrinsics",
           "load_video_config", "look_at_quat", "look_at_rotation", "make_world_camera_cfg", "mujoco_orbit", "place_world_camera", "project",
           "table_prop", "world_camera_app_hook"]
