"""Synthetic head-camera frames for tests and dry runs: axis-aligned boxes and the floor, given in ``robot_base``,
ray-cast through the camera pose of a measured state (:class:`.kinematics.BaseKinematics`). Because the frame is made
with the same extrinsics chain :mod:`.locate` inverts, a located point can be checked against the known box.

Example (a red box 0.45 m ahead on a 0.75 m table, zero pose):
    >>> import numpy as np
    >>> from agentic_humanoids.taskloop.perceive.kinematics import BaseKinematics
    >>> k = BaseKinematics(np.zeros(29), (0, 0, 0))
    >>> f = render_rgbd(k, [Box(lo=(0.41, -0.04, 0.75), hi=(0.49, 0.04, 0.87), rgb=(200, 30, 25))], stamp=10.0)
    >>> f["rgb"].shape, int((f["rgb"][..., 0] == 200).sum()) > 50, f["received"]
    ((120, 160, 3), True, 10.0)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from pydantic import BaseModel

__all__ = ["Box", "render_rgbd", "table_scene"]


class Box(BaseModel):
    """An axis-aligned box in ``robot_base`` (m) with its colour.

    Example:
        >>> Box(lo=(0, 0, 0), hi=(1, 1, 1)).rgb
        (200, 30, 25)
    """

    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    rgb: tuple[int, int, int] = (200, 30, 25)


def _K(w: int, h: int, hfov_deg: float) -> np.ndarray:
    f = 0.5 * w / np.tan(np.radians(hfov_deg / 2))
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def render_rgbd(kin: Any, boxes: list[Box], w: int = 160, h: int = 120, hfov_deg: float = 69.0, floor_rgb: tuple[int, int, int] = (120, 120, 120),
                far_m: float = 6.0, stamp: float | None = None) -> dict[str, Any]:  # fmt: skip
    """The rgbd dict of :mod:`agentic_humanoids.real.head_camera` (``rgb``, ``depth_m`` optical z, ``K``, ``received``)
    seen from ``kin.camera_pose()``; no hit -> depth 0 (invalid), grey.

    Example: see the module docstring.
    """
    K = _K(w, h, hfov_deg)
    T = kin.camera_pose()
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    dc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    d = T.rotate(dc)  # rb direction with optical z = 1
    o = T.pos
    t = np.full(len(d), np.inf)
    col = np.tile(np.array([170, 170, 170], np.uint8), (len(d), 1))
    down = d[:, 2] < -1e-9
    tf = np.where(down, -o[2] / np.where(down, d[:, 2], -1.0), np.inf)
    hit = down & (tf < far_m)
    t[hit], col[hit] = tf[hit], floor_rgb
    with np.errstate(divide="ignore", invalid="ignore"):
        for b in boxes:
            lo, hi = np.asarray(b.lo, float), np.asarray(b.hi, float)
            t1, t2 = (lo - o) / d, (hi - o) / d
            tn = np.nanmax(np.minimum(t1, t2), 1)
            tx = np.nanmin(np.maximum(t1, t2), 1)
            hb = (tn <= tx) & (tn > 0) & (tn < t)
            t[hb], col[hb] = tn[hb], b.rgb
    depth = np.where(np.isfinite(t), t, 0.0).astype(np.float32).reshape(h, w)
    return {"rgb": col.reshape(h, w, 3), "depth_m": depth, "K": K, "width": w, "height": h,
            "stamp": "synthetic", "received": time.time() if stamp is None else float(stamp), "source": "synthetic"}  # fmt: skip


def table_scene(objects: list[Box], table_x: tuple[float, float] = (0.30, 0.90), table_y: tuple[float, float] = (-0.6, 0.6),
                table_h: float = 0.75) -> list[Box]:  # fmt: skip
    """``objects`` on a grey table top (a 2 cm slab at ``table_h``).

    Example:
        >>> [b.hi[2] for b in table_scene([])]
        [0.75]
    """
    return [Box(lo=(table_x[0], table_y[0], table_h - 0.02), hi=(table_x[1], table_y[1], table_h), rgb=(150, 150, 150)), *objects]
