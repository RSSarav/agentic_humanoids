"""Overlays for perception demo clips: project world estimates into a frame and draw markers/boxes/text. Pure numpy+PIL.

Example:
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> f = PerceptionFrame.synthetic_example()
    >>> uv = project_world(f, [[0.99, 0.0, 1.0]]); np.round(uv, 1).tolist()
    [[32.0, 24.0]]
    >>> img = draw_markers(f.obs.rgb, [(uv[0], (0, 255, 0), "gt")]); img.shape
    (48, 64, 3)
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.perception.camera import CameraModel
from agentic_humanoids.perception.types import PerceptionFrame

#: marker colours per variant (RGB)
COLORS = {"gt": (40, 220, 60), "oracle": (40, 120, 255), "hybrid": (255, 200, 0), "hybrid_box": (255, 140, 0),
          "hybrid_gdino": (0, 220, 220), "learned": (230, 40, 230), "oracle_mask+mono_depth": (160, 80, 255)}


def project_world(frame: PerceptionFrame, pts_w) -> np.ndarray:
    """World points (N,3) -> continuous pixel coordinates (N,2) in this frame's camera (NaN behind the camera).

    Example:
        >>> f = PerceptionFrame.synthetic_example(); project_world(f, [[-5.0, 0.0, 1.0]]).tolist()
        [[nan, nan]]
    """
    o = frame.obs
    p_c = o.T_world_cam.inverse().apply(np.atleast_2d(np.asarray(pts_w, float)))
    return CameraModel.from_K(o.K, o.width, o.height).project(p_c)


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def draw_markers(img: np.ndarray, markers: list, boxes: list | None = None, scale: float = 1.0, size: int = 7) -> np.ndarray:
    """Draw ``(uv, rgb, label)`` crosses and ``(box_xyxy, rgb)`` rectangles; returns a new uint8 image.

    Example:
        >>> out = draw_markers(np.zeros((20, 20, 3), np.uint8), [((10.0, 10.0), (255, 0, 0), None)], size=3)
        >>> out.shape, out[10, 10].tolist(), out[0, 0].tolist()
        ((20, 20, 3), [255, 0, 0], [0, 0, 0])
    """
    from PIL import Image, ImageDraw

    im = Image.fromarray(np.asarray(img, np.uint8).copy())
    d = ImageDraw.Draw(im)
    for box, col in boxes or []:
        d.rectangle([v * scale for v in box], outline=tuple(col), width=2)
    for uv, col, label in markers:
        if uv is None or not np.all(np.isfinite(uv)):
            continue
        u, v = float(uv[0]) * scale, float(uv[1]) * scale
        d.line([u - size, v, u + size, v], fill=tuple(col), width=2)
        d.line([u, v - size, u, v + size], fill=tuple(col), width=2)
        if label:
            d.text((u + size + 2, v - size - 2), label, fill=tuple(col), font=_font(11))
    return np.asarray(im)


def text_panel(lines: list[tuple[str, tuple[int, int, int]]], width: int, height: int, size: int = 14) -> np.ndarray:
    """Dark panel with coloured text lines.

    Example:
        >>> text_panel([("hello", (255, 255, 255))], 100, 30).shape
        (30, 100, 3)
    """
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (width, height), (18, 18, 22))
    d = ImageDraw.Draw(im)
    y = 4
    for s, col in lines:
        d.text((6, y), s, fill=tuple(col), font=_font(size))
        y += size + 4
    return np.asarray(im)


def resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """PIL bilinear resize to (height, width, 3).

    Example:
        >>> resize(np.zeros((48, 64, 3), np.uint8), 32, 24).shape
        (24, 32, 3)
    """
    from PIL import Image

    return np.asarray(Image.fromarray(np.asarray(img, np.uint8)).resize((width, height), Image.BILINEAR))
