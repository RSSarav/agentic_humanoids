"""Offscreen PNG of the 3D view's robot (``ui.sim3d.RobotModel``): the same compiled model, the same drawn geoms and
the same forward kinematics as the page, rendered by MuJoCo (EGL, headless) instead of three.js. For checking what
the page will show without a browser (``scripts/ui/sim3d_snapshot.py``).

Example (needs ``mujoco`` with EGL and the SONIC MJCF)::

    >>> from agentic_humanoids.ui.sim3d import RobotModel
    >>> img = snapshot(RobotModel(), {"root_pos": [0, 0, 0.793], "root_quat_wxyz": [1, 0, 0, 0], "q": [0.0] * 29},
    ...                width=160, height=120)                                                    # doctest: +SKIP
    >>> img.shape, img.dtype                                                                      # doctest: +SKIP
    ((120, 160, 3), dtype('uint8'))
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

__all__ = ["snapshot", "label"]

#: the page darkens near-black materials to this grey (static/sim3d.js) so they stay visible on its light background
DARK_RGB = (0.18, 0.18, 0.2)


def snapshot(robot: Any, row: dict[str, Any], *, width: int = 640, height: int = 640, lookat: Any = None,
             distance: float = 2.4, azimuth: float = 150.0, elevation: float = -12.0) -> np.ndarray:  # fmt: skip
    """RGB image (``height`` x ``width`` x 3, uint8) of ``robot`` posed by one state row; only the geoms the page
    draws are visible (with the page's colours). ``lookat`` defaults to the pelvis. Camera angles in degrees
    (MuJoCo free camera: azimuth about +z, elevation below the horizon negative).

    Example: see the module docstring.
    """
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    m = robot._model()
    qpos = robot.qpos(row)
    if qpos is None:
        raise ValueError("the row has no q / root_pos / root_quat_wxyz")
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    saved = m.geom_rgba.copy()
    try:
        drawn = np.zeros(m.ngeom, bool)
        drawn[robot._geoms] = True
        m.geom_rgba[~drawn, 3] = 0.0
        dark = drawn & (m.geom_rgba[:, :3].sum(axis=1) < 0.3)
        m.geom_rgba[dark, :3] = DARK_RGB
        m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, width), max(m.vis.global_.offheight, height)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = np.asarray(lookat if lookat is not None else d.qpos[0:3], float)
        cam.distance, cam.azimuth, cam.elevation = float(distance), float(azimuth), float(elevation)
        opt = mujoco.MjvOption()
        with mujoco.Renderer(m, height, width) as r:
            r.update_scene(d, camera=cam, scene_option=opt)
            return r.render().copy()
    finally:
        m.geom_rgba[:] = saved


def label(img: np.ndarray, text: str) -> np.ndarray:
    """``img`` with ``text`` written in its top-left corner (black on a white band; PIL).

    Example:
        >>> label(np.zeros((40, 200, 3), np.uint8), "hello").shape
        (40, 200, 3)
    """
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    lines = text.split("\n")
    dr.rectangle([0, 0, im.width, 14 * len(lines) + 6], fill=(255, 255, 255))
    for i, t in enumerate(lines):
        dr.text((6, 3 + 14 * i), t, fill=(0, 0, 0))
    return np.asarray(im)
