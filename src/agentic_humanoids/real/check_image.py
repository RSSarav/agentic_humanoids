"""Perception check image for one real capture: what the planner saw, drawn on the head-camera picture.

Draws, with the existing ``perception.visualize`` helpers, the detected box (outline of its projected 3D corners and its
centre), the press point on the near face and the hand target, plus a text strip with the numbers. The operator looks
at it before anything is copied to the robot: the outline must sit on the real box.

Example:
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> f = PerceptionFrame.synthetic_example()
    >>> img = check_image(f, {"box_center": [0.99, 0.0, 1.0], "box_extents_m": [0.1, 0.1, 0.1], "box_yaw_rad": 0.0,
    ...                       "press_point": [0.94, 0.0, 1.0], "hand_target": [0.925, 0.0, 1.0]}, ["box_1 ok"])
    >>> img.shape[1], img.dtype.name
    (64, 'uint8')
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = ["box_corners", "check_image", "save_check_image"]

_BOX, _PRESS, _HAND = (40, 230, 60), (255, 220, 0), (0, 200, 255)


def box_corners(center: Sequence[float], extents: Sequence[float], yaw: float) -> np.ndarray:
    """The 8 corners (8, 3) of a yawed box.

    Example:
        >>> c = box_corners([0, 0, 1], [0.2, 0.1, 0.4], 0.0)
        >>> c.min(0).round(2).tolist(), c.max(0).round(2).tolist()
        ([-0.1, -0.05, 0.8], [0.1, 0.05, 1.2])
    """
    s = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * np.asarray(extents, float)
    c, n = np.cos(yaw), np.sin(yaw)
    return s @ np.array([[c, -n, 0.0], [n, c, 0.0], [0.0, 0.0, 1.0]]).T + np.asarray(center, float)


def check_image(frame: Any, plan: dict[str, Any], lines: Sequence[str] = ()) -> np.ndarray:
    """Head-camera image with the box outline (green), press point (yellow) and hand target (blue); text below.

    ``frame``: the ``PerceptionFrame`` the planner used (``RealTabletopPerceiver.frame``); ``plan``: the step's plan
    dict (motion frame = the frame's world). Missing plan keys are skipped.

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> check_image(PerceptionFrame.synthetic_example(), {}, ["no box"]).shape[0] > 48
        True
    """
    from agentic_humanoids.perception.visualize import draw_markers, project_world, text_panel

    rgb = np.asarray(frame.obs.rgb, np.uint8)
    boxes, marks = [], []
    if plan.get("box_center") is not None:
        uv = project_world(frame, box_corners(plan["box_center"], plan.get("box_extents_m") or [0.1] * 3,
                                              float(plan.get("box_yaw_rad") or 0.0)))  # fmt: skip
        uv = uv[np.all(np.isfinite(uv), axis=1)]
        if len(uv):
            boxes.append(([*uv.min(0).tolist(), *uv.max(0).tolist()], _BOX))
        marks.append((project_world(frame, [plan["box_center"]])[0], _BOX, "box"))
    for key, col, label in (("press_point", _PRESS, "press"), ("hand_target", _HAND, "hand")):
        if plan.get(key) is not None:
            marks.append((project_world(frame, [plan[key]])[0], col, label))
    img = draw_markers(rgb, marks, boxes, size=7 if rgb.shape[1] >= 320 else 3)
    if not lines:
        return img
    panel = text_panel([(t, (230, 230, 230)) for t in lines], img.shape[1], 8 + 18 * len(lines))
    return np.concatenate([img, panel], axis=0)


def save_check_image(path: str | Path, frame: Any, plan: dict[str, Any], lines: Sequence[str] = ()) -> Path:
    """Write :func:`check_image` as a PNG; returns the path.

    Example:
        >>> import tempfile, os
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> p = save_check_image(os.path.join(tempfile.mkdtemp(), "c.png"), PerceptionFrame.synthetic_example(), {})
        >>> p.suffix, p.stat().st_size > 0
        ('.png', True)
    """
    from PIL import Image

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(check_image(frame, plan, lines)).save(p)
    return p
