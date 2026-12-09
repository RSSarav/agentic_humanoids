"""Burned-in per-frame banner of run videos: sim time, skill / phase, attachment state, video source (any env, Pillow).

A banner is a list of :class:`BannerLine` (text + style). The recorder builds it per captured step from
:func:`base_lines` plus every registered **overlay hook**: a callable ``hook(ctx) -> list[str | BannerLine]`` that gets
``ctx = {"step", "t_sim", "camera"}`` and returns extra lines (an empty list adds nothing). Styles: ``info`` (white),
``attached`` (yellow, used for the attachment-grasp disclosure) and ``alert`` (white on red, used for
``KINEMATIC REPLAY - no physics``).

Example:
    >>> lines = base_lines(1.234, {"skill": "pick_side_table", "phase": "pick"}, attached="cube_red")
    >>> [ln.text for ln in lines]
    ['t = 1.23 s   skill: pick_side_table   phase: pick', 'ATTACHED: cube_red (sim weld, not a physical grasp)']
    >>> img = burn_banner(np.zeros((72, 128, 3), np.uint8), lines, source="Isaac RTX"); img.shape
    (72, 128, 3)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

__all__ = ["BannerLine", "OverlayHook", "attached_text", "base_lines", "normalize_lines", "wrap_lines", "burn_banner", "font_px_for"]

#: ``hook(ctx) -> lines``; ``ctx`` = ``{"step": int, "t_sim": float, "camera": str}``
OverlayHook = Callable[[Mapping[str, Any]], Sequence[Any]]

_FONTS: dict[int, Any] = {}


@dataclass(frozen=True)
class BannerLine:
    """One banner line: ``text`` and ``style`` (``info`` | ``attached`` | ``alert``).

    Example:
        >>> BannerLine("hello").style
        'info'
    """

    text: str
    style: str = "info"


def attached_text(object_id: str) -> str:
    """Disclosure line of the attachment grasp (SONIC's G1 has fixed fingers; the object is welded to the palm).

    Example:
        >>> attached_text("cube_red")
        'ATTACHED: cube_red (sim weld, not a physical grasp)'
    """
    return f"ATTACHED: {object_id} (sim weld, not a physical grasp)"


def base_lines(t_sim: float | None, labels: Mapping[str, Any] | None = None, attached: str | None = None,
               alert: str | None = None) -> list[BannerLine]:
    """Standard banner: an optional ``alert`` line first, then sim time and the labels (``key: value``, None skipped),
    then the attachment line when an object is attached.

    Example:
        >>> [ln.style for ln in base_lines(0.5, {"phase": "hold"}, alert="KINEMATIC REPLAY - no physics")]
        ['alert', 'info']
        >>> base_lines(None, {"phase": None})[0].text
        't = - s'
    """
    head = "t = - s" if t_sim is None else f"t = {float(t_sim):.2f} s"
    parts = [head] + [f"{k}: {v}" for k, v in (labels or {}).items() if v is not None and v != ""]
    out = [BannerLine(alert, "alert")] if alert else []
    out.append(BannerLine("   ".join(parts)))
    if attached:
        out.append(BannerLine(attached_text(attached), "attached"))
    return out


def normalize_lines(lines: Iterable[Any]) -> list[BannerLine]:
    """Accept ``str`` or :class:`BannerLine` items (what hooks return); drops empty strings.

    Example:
        >>> [(x.text, x.style) for x in normalize_lines(["a", "", BannerLine("b", "alert")])]
        [('a', 'info'), ('b', 'alert')]
    """
    out = []
    for ln in lines:
        if isinstance(ln, BannerLine):
            out.append(ln)
        elif ln:
            out.append(BannerLine(str(ln)))
    return out


def wrap_lines(lines: Sequence[BannerLine], width_fn: Callable[[str], float], max_w: float) -> list[BannerLine]:
    """Wrap banner lines to ``max_w`` (``width_fn(text)`` = rendered width): break first between labels (3 spaces), then
    between words; a single word wider than ``max_w`` stays on its own line. Each piece keeps its line's style.

    Example:
        >>> ln = [BannerLine("t = 1.00 s   skill: pick   last: pick_side_table(cube_red) SUCCEEDED", "info")]
        >>> [x.text for x in wrap_lines(ln, len, 32)]
        ['t = 1.00 s   skill: pick', 'last: pick_side_table(cube_red)', 'SUCCEEDED']
        >>> [x.text for x in wrap_lines(ln, len, 200)] == [ln[0].text]
        True
    """
    out: list[BannerLine] = []
    for ln in lines:
        if width_fn(ln.text) <= max_w:
            out.append(ln)
            continue
        cur = ""
        for part in ln.text.split("   "):
            cand = part if not cur else cur + "   " + part
            if width_fn(cand) <= max_w:
                cur = cand
                continue
            if cur:
                out.append(BannerLine(cur, ln.style))
                cur = ""
            if width_fn(part) <= max_w:
                cur = part
                continue
            for word in part.split(" "):  # a label wider than the frame: break between words
                cand = word if not cur else cur + " " + word
                if width_fn(cand) <= max_w or not cur:
                    cur = cand
                else:
                    out.append(BannerLine(cur, ln.style))
                    cur = word
        if cur:
            out.append(BannerLine(cur, ln.style))
    return out


def font_px_for(height: int, font_px: int = 0, min_px: int = 10) -> int:
    """Banner font size: ``font_px`` if set, else ``height / 30`` (24 px at 720 p), at least ``min_px``
    (``video.record.font_min_px``).

    Example:
        >>> font_px_for(720), font_px_for(240), font_px_for(720, 18), font_px_for(240, 0, 6)
        (24, 10, 18, 8)
    """
    return int(font_px) if font_px > 0 else max(int(min_px), int(round(height / 30)))


def _font(px: int):
    if px not in _FONTS:
        from PIL import ImageFont

        try:
            _FONTS[px] = ImageFont.load_default(size=px)
        except TypeError:  # Pillow < 10.1: fixed bitmap font
            _FONTS[px] = ImageFont.load_default()
    return _FONTS[px]


def burn_banner(img: np.ndarray, lines: Sequence[Any], font_px: int = 0, source: str | None = None,
                record: Any = None) -> np.ndarray:
    """Draw ``lines`` top-left on a translucent dark strip and ``source`` bottom-right; returns a new uint8 array.
    Lines wider than the image are wrapped (:func:`wrap_lines`), so a narrow panel never cuts the banner off.

    ``record`` (``settings.RecordConfig``, default ``RecordConfig()``) gives the line colours (``banner_colors``) and the
    font floor (``font_min_px``).

    Example:
        >>> out = burn_banner(np.full((120, 200, 3), 128, np.uint8), ["t = 0.10 s", BannerLine("REPLAY", "alert")])
        >>> out.shape, bool((out[:30] != 128).any()), bool((out[-5:, :5] == 128).all())
        ((120, 200, 3), True, True)
    """
    from PIL import Image, ImageDraw

    from agentic_humanoids.sim.cameras.settings import RecordConfig

    record = record or RecordConfig()
    styles = record.banner_colors
    lines = normalize_lines(lines)
    im = Image.fromarray(np.ascontiguousarray(np.asarray(img, dtype=np.uint8)[..., :3])).convert("RGBA")
    h = im.height
    px = font_px_for(h, font_px, record.font_min_px)
    f = _font(px)
    pad, gap = max(3, px // 4), max(2, px // 6)
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if lines:
        lines = wrap_lines(lines, lambda t: d.textlength(t, font=f), im.width - 2 * pad - 2)
        widths = [d.textlength(ln.text, font=f) for ln in lines]
        box_h = pad * 2 + len(lines) * px + (len(lines) - 1) * gap
        d.rectangle([0, 0, int(max(widths)) + 2 * pad, box_h], fill=(0, 0, 0, 150))
        y = pad
        for ln, w in zip(lines, widths):
            fg, bg = styles.get(ln.style, styles["info"])
            if bg is not None:
                d.rectangle([pad - 2, y - 1, pad + int(w) + 2, y + px + 1], fill=(*bg, 255))
            d.text((pad + 1, y + 1), ln.text, fill=(0, 0, 0, 255), font=f)
            d.text((pad, y), ln.text, fill=(*fg, 255), font=f)
            y += px + gap
    if source:
        spx = max(record.font_min_px, int(px * 0.75))
        sf = _font(spx)
        w = d.textlength(source, font=sf)
        x0, y0 = im.width - int(w) - 2 * pad, h - spx - 2 * pad
        d.rectangle([x0, y0, im.width, h], fill=(0, 0, 0, 150))
        d.text((x0 + pad, y0 + pad), source, fill=(230, 230, 230, 255), font=sf)
    return np.asarray(Image.alpha_composite(im, layer).convert("RGB"))
