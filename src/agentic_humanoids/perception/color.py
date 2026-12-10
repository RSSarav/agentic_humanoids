"""Colour names from RGB pixels (scene-graph ``color_name`` for learned backends). Pure numpy.

Median RGB -> HSV; low saturation gives white/grey/black, otherwise a hue bin.

Example:
    >>> import numpy as np
    >>> color_name(np.array([[230, 50, 25], [220, 40, 30]], np.uint8))
    'red'
    >>> color_name(np.array([[128, 128, 130]], np.uint8))
    'grey'
"""

from __future__ import annotations

import colorsys
from typing import Any

import numpy as np

#: (upper hue bound in degrees, name); hue in [0, 360).
HUE_BINS = ((15, "red"), (40, "orange"), (70, "yellow"), (160, "green"), (200, "cyan"), (255, "blue"),
            (290, "purple"), (335, "pink"), (360, "red"))


def color_name(pixels) -> str | None:
    """Name of the median colour of ``pixels`` ((N,3) or (H,W,3) uint8); None if empty.

    Example:
        >>> color_name(np.array([[20, 40, 200]], np.uint8)), color_name(np.zeros((0, 3), np.uint8))
        ('blue', None)
    """
    p = np.asarray(pixels).reshape(-1, 3)
    if len(p) == 0:
        return None
    r, g, b = (np.median(p, axis=0) / 255.0).tolist()
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.15:
        return "black"
    if s < 0.25:
        return "white" if v > 0.85 else "grey"
    hue = h * 360.0
    for bound, name in HUE_BINS:
        if hue < bound:
            return name
    return "red"


def dominant_color_name(pixels, cc: Any = None) -> str | None:
    """Colour name of an object instance (P1 multi-instance ids): the median hue of its *saturated* pixels
    (s >= ``cc.min_sat``, v >= ``cc.min_val``) when they are at least ``cc.min_frac`` of the mask, else :func:`color_name`
    of all pixels. A lit top face of a blue cube is pale (s < 0.25) and reads ``white`` in the plain median. ``cc`` =
    ``perception.config.InstanceColorConfig`` (``configs/perception.yaml: learned.instance_color``; None: its defaults).

    Example:
        >>> px = np.array([[180, 205, 235]] * 6 + [[40, 70, 200]] * 4, np.uint8)   # pale top face + saturated side
        >>> color_name(px), dominant_color_name(px)
        ('white', 'blue')
        >>> dominant_color_name(np.array([[128, 128, 130]], np.uint8))
        'grey'
    """
    if cc is None:
        from agentic_humanoids.perception.config import InstanceColorConfig

        cc = InstanceColorConfig()
    p = np.asarray(pixels).reshape(-1, 3)
    if len(p) == 0:
        return None
    f = p.astype(np.float64) / 255.0
    mx, mn = f.max(axis=1), f.min(axis=1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0.0)
    keep = (sat >= cc.min_sat) & (mx >= cc.min_val)
    if keep.sum() < max(1, cc.min_frac * len(p)):
        return color_name(p)
    q = p[keep]
    r, g, b = (np.median(q, axis=0) / 255.0).tolist()
    h, _, _ = colorsys.rgb_to_hsv(r, g, b)
    hue = h * 360.0
    for bound, name in HUE_BINS:
        if hue < bound:
            return name
    return "red"
