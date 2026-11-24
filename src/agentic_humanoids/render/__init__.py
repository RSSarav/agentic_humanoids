"""MuJoCo EGL offscreen replay of humanoid motions (module ``render``, runs in the sonic env).

Public API (pure numpy, no CanonicalMotion dependency)::

    from agentic_humanoids.render import render_motion, render_compare, render_telemetry

See ``README.md`` in this directory.
"""
from .core import render_motion, render_compare, render_telemetry, side_by_side, render_frames, MotionArrays
from .scene import fk_body_positions
from .joints import MJ_JOINT_ORDER, dc27_to_29, reorder_joints
from .quat import (quat_normalize, quat_xyzw_to_wxyz, quat_wxyz_to_xyzw,
                   quat_slerp_resample, rotmat_to_quat_wxyz, quat_rotate)
from .video import write_video
from .canonical import render_canonical

__all__ = [
    "render_motion", "render_compare", "render_frames", "MotionArrays", "fk_body_positions", "render_telemetry", "side_by_side", "MJ_JOINT_ORDER",
    "dc27_to_29", "reorder_joints", "quat_normalize", "quat_xyzw_to_wxyz", "quat_wxyz_to_xyzw",
    "quat_slerp_resample", "rotmat_to_quat_wxyz", "quat_rotate", "write_video", "render_canonical",
]
