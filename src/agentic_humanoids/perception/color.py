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
