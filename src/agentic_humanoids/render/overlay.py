"""Text / bar overlays drawn with Pillow on rendered RGB frames (basic issue-057 overlays).

Every MuJoCo frame says what it is (``kind_label``, white on red, top-right): this module renders kinematic poses, never
a physics simulation. Use :data:`REPLAY_LABEL` for replays of recorded Isaac / SONIC runs (debug only: the run's own
video is the Isaac RTX camera, ``<run>/video/``), :data:`PREVIEW_LABEL` for DreamControl references before tracking,
and :data:`KINEMATIC_LABEL` (the default) otherwise.

Example:
    >>> out = draw_overlay(np.zeros((60, 200, 3), np.uint8), ["t=0.00s"], kind_label=REPLAY_LABEL)
    >>> bool((out[:20, -40:, 0] > 150).any())          # red label top-right
    True
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from agentic_humanoids.common.video_labels import KINEMATIC_LABEL, PREVIEW_LABEL, REPLAY_LABEL  # noqa: F401

_FONTS: dict = {}


def _font(size: int):
    if size not in _FONTS:
        try:
            _FONTS[size] = ImageFont.load_default(size=size)
        except TypeError:  # old Pillow: fixed bitmap font
            _FONTS[size] = ImageFont.load_default()
    return _FONTS[size]


def draw_overlay(img: np.ndarray, lines: Sequence[str] = (), bar: Optional[Tuple[float, str]] = None,
                 title: Optional[str] = None, font_size: int = 12, title_bottom: bool = False,
                 rgb: Tuple[int, int, int] = (255, 255, 255), kind_label: Optional[str] = None) -> np.ndarray:
    """Draw ``lines`` top-left, optional centred ``title`` (top, or bottom if ``title_bottom``), and a horizontal progress ``bar`` bottom.

    ``bar`` = (fraction in 0..1, caption). ``kind_label`` (e.g. :data:`REPLAY_LABEL`) is drawn white on red, top-right.
    Returns a new (H,W,3) uint8 array.

    Example:
        >>> out = draw_overlay(np.zeros((60, 100, 3), np.uint8), ["t=1.00s"], bar=(0.5, "btn"))
        >>> out.shape, int(out.sum()) > 0
        ((60, 100, 3), True)
    """
    im = Image.fromarray(np.asarray(img, dtype=np.uint8))
    d = ImageDraw.Draw(im)
    f = _font(font_size)
    h, w = img.shape[:2]
    y = 3
    if title:
        tw = d.textlength(title, font=f)
        ty = h - font_size - 6 if title_bottom else y
        d.text(((w - tw) / 2 + 1, ty + 1), title, fill=(0, 0, 0), font=f)
        d.text(((w - tw) / 2, ty), title, fill=rgb, font=f)
        if not title_bottom:
            y += font_size + 3
    for s in lines:
        d.text((5, y + 1), s, fill=(0, 0, 0), font=f)
        d.text((4, y), s, fill=rgb, font=f)
        y += font_size + 2
    if bar is not None:
        frac, cap = bar
        x0, x1, y1 = 6, w - 6, h - 6
        d.rectangle([x0, y1 - 6, x1, y1], outline=(200, 200, 200), fill=(30, 30, 30))
        d.rectangle([x0, y1 - 6, x0 + (x1 - x0) * float(np.clip(frac, 0, 1)), y1], fill=(240, 120, 40))
        d.text((x0, y1 - 8 - font_size), cap, fill=rgb, font=f)
    if kind_label:
        kw = d.textlength(kind_label, font=f)
        x0 = max(0, int(w - kw - 8))
        d.rectangle([x0, 2, w - 2, font_size + 7], fill=(200, 20, 20))
        d.text((x0 + 3, 4), kind_label, fill=(255, 255, 255), font=f)
    return np.asarray(im)
