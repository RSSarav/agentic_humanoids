"""Claude as the detector when OWLv2 cannot find the object (``locate`` method ``claude``).

:class:`ClaudeBoxLocator` sends Claude ONE head-camera RGB frame (downscaled to ``vlm_locate.image_max_side_px``, with
a labelled pixel grid every ``vlm_locate.grid_px`` pixels for box accuracy) and the object phrase, and asks for strict
JSON (:data:`VLM_BOX_SCHEMA`)::

    {"visible": true, "box": [x0, y0, x1, y1], "point": [x, y], "confidence": "certain" | "likely" | "unsure",
     "reason": "one short sentence"}

pixels of the SENT image (origin top-left, x right, y down; ``point`` optional, one pixel on the object). Not visible:
``{"visible": false, "confidence": ..., "reason": ...}``. Code then (:func:`parse_box_reply`) scales the box back to
camera pixels, clips it, refuses boxes under ``min_box_px``, drops a point outside the box, and maps the label to a
candidate score with ``vlm_locate.scores`` (certain 0.6 / likely 0.3 / unsure 0.1): ``unsure`` stays below
``perception.min_confidence``, so the C0 gate asks the user (KnowNo). The caller
(:meth:`.locate.LivePerceiver.locate_rb`) prompts SAM with the box (``segment(box=...)``) and runs the same depth /
workspace / extents path as a detection. :meth:`ClaudeBoxLocator.locate` never raises: a failure is ``error``.

Example (a scripted backend; no network):
    >>> import numpy as np
    >>> rgb = np.zeros((120, 160, 3), np.uint8); rgb[40:80, 60:100] = (200, 30, 25)
    >>> class B:
    ...     def ask_image(self, png, q, system=None, schema=None):
    ...         return {"visible": True, "box": [60, 40, 100, 80], "point": [80, 60], "confidence": "Likely", "reason": "red box"}
    >>> r = ClaudeBoxLocator(B()).locate(rgb, "red box"); r["box"], r["point"], r["confidence"], r["score"], r["error"]
    ([60.0, 40.0, 100.0, 80.0], [80.0, 60.0], 'likely', 0.3, None)
    >>> box_iou([0, 0, 10, 10], [5, 0, 15, 10])
    0.333
"""

from __future__ import annotations

import io
import json
import time
from typing import Any

import numpy as np

from agentic_humanoids.taskloop.perceive.config import VlmLocateCfg

__all__ = ["ClaudeBoxLocator", "VLM_BOX_SCHEMA", "SYSTEM", "box_iou", "grid_image", "parse_box_reply", "prompt"]

VLM_BOX_SCHEMA: dict[str, Any] = {
    "type": "object", "required": ["visible", "confidence", "reason"],
    "properties": {"visible": {"type": "boolean"},
                   "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                   "point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                   "confidence": {"type": "string", "enum": ["certain", "likely", "unsure"]},
                   "reason": {"type": "string"}}}  # fmt: skip

SYSTEM = (
    "You are the eyes of a Unitree G1 humanoid robot. You get one image from its head camera and the name of one "
    "object. If that object is visible, give a TIGHT bounding box around exactly that object (all of it, nothing "
    "else) in the image's pixel coordinates: origin at the top-left corner, x to the right, y down; [x0, y0, x1, y1] "
    "with x0 < x1 and y0 < y1. Use the labelled grid lines to read coordinates. Optionally give one pixel [x, y] that "
    "lies on the object. Rate yourself: certain (clearly that object), likely (probably it), unsure (could be "
    "something else, or barely visible). If it is not visible, say so (visible false) instead of guessing. Give a "
    "one-sentence reason. Reply with JSON only.")  # fmt: skip


def prompt(phrase: str, w: int, h: int, grid_px: int) -> str:
    """The question for one frame (``w`` x ``h``: the sent image's size).

    Example:
        >>> prompt("cup", 640, 480, 80)[:60]
        "Object: 'cup'. The image is 640 x 480 pixels; grid lines eve"
    """
    grid = f"grid lines every {grid_px} px, labelled with their pixel coordinate" if grid_px else "no grid"
    return (f"Object: {phrase!r}. The image is {w} x {h} pixels; {grid}.\n"
            'Reply: {"visible": true|false, "box": [x0, y0, x1, y1], "point": [x, y], '
            '"confidence": "certain"|"likely"|"unsure", "reason": "..."}')  # fmt: skip


def grid_image(rgb: np.ndarray, max_side: int = 1024, grid_px: int = 80) -> tuple[bytes, float]:
    """PNG bytes of the frame for Claude, downscaled to ``max_side`` (never upscaled), with a labelled pixel grid every
    ``grid_px`` pixels of the SENT image (0: none); and the scale (sent pixels per camera pixel).

    Example:
        >>> png, s = grid_image(np.zeros((480, 640, 3), np.uint8), 320, 80); png[:4], s
        (b'\\x89PNG', 0.5)
    """
    from PIL import Image, ImageDraw

    im = Image.fromarray(np.asarray(rgb, np.uint8)).convert("RGB")
    s = min(1.0, max_side / max(im.size))
    if s < 1.0:
        im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))))
    if grid_px > 0:
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        w, h = im.size
        for x in range(grid_px, w, grid_px):
            d.line([(x, 0), (x, h)], fill=(255, 255, 0, 110), width=1)
            d.text((x + 2, 1), str(x), fill=(255, 255, 0, 230))
        for y in range(grid_px, h, grid_px):
            d.line([(0, y), (w, y)], fill=(255, 255, 0, 110), width=1)
            d.text((2, y + 1), str(y), fill=(255, 255, 0, 230))
        im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue(), s


def box_iou(a: Any, b: Any) -> float:
    """Intersection over union of two ``[x0, y0, x1, y1]`` boxes (3 decimals; 0 for an empty union).

    Example:
        >>> box_iou([0, 0, 10, 10], [0, 0, 10, 10]), box_iou([0, 0, 1, 1], [2, 2, 3, 3])
        (1.0, 0.0)
    """
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return round(float(inter / union), 3) if union > 0 else 0.0


def parse_box_reply(reply: dict[str, Any] | str, scale: float, wh: tuple[int, int], cfg: VlmLocateCfg | None = None) -> dict[str, Any]:
    """Validate Claude's reply (code checks the box, not Claude): ``{visible, box, point, confidence, score, reason,
    error}`` in CAMERA pixels (``scale``: sent pixels per camera pixel; ``wh``: the camera image's width, height).
    An unknown confidence label counts as ``unsure``.

    Example:
        >>> parse_box_reply('{"visible": true, "box": [20, 10, 4, 30], "confidence": "certain", "reason": "r"}', 0.5, (64, 48))["box"]
        [8.0, 20.0, 40.0, 48.0]
        >>> r = parse_box_reply({"visible": False, "confidence": "certain", "reason": "only a desk"}, 1.0, (64, 48))
        >>> r["visible"], r["box"], r["score"], r["error"]
        (False, None, 0.0, None)
        >>> parse_box_reply({"visible": True, "box": [1, 1, 2, 2], "confidence": "sure"}, 1.0, (64, 48))["error"]
        'box [1.0, 1.0, 2.0, 2.0] is smaller than min_box_px 4'
        >>> parse_box_reply("no json here", 1.0, (64, 48))["error"]
        'reply is not JSON: no json here'
    """
    c = cfg or VlmLocateCfg()
    out: dict[str, Any] = {"visible": False, "box": None, "point": None, "confidence": None, "score": 0.0, "reason": "", "error": None}
    if isinstance(reply, str):
        try:
            reply = json.loads(reply[reply.find("{") : reply.rfind("}") + 1])
        except ValueError:
            return out | {"error": f"reply is not JSON: {reply}"[:200]}
    if not isinstance(reply, dict):
        return out | {"error": f"reply is not a JSON object: {reply!r}"[:200]}
    lab = str(reply.get("confidence") or "unsure").strip().lower()
    lab = lab if lab in c.scores else "unsure"
    out |= {"confidence": lab, "reason": str(reply.get("reason") or "")[:300]}
    vis = reply.get("visible")
    if vis is False or (isinstance(vis, str) and vis.strip().lower() in ("false", "no")) or reply.get("box") is None:
        return out
    try:
        b = [float(v) / scale for v in reply["box"]]
        if len(b) != 4:
            raise ValueError
    except (TypeError, ValueError):
        return out | {"error": f"box {reply.get('box')!r} is not [x0, y0, x1, y1]"[:200]}
    w, h = wh
    x0, x1 = sorted((min(max(b[0], 0.0), w), min(max(b[2], 0.0), w)))
    y0, y1 = sorted((min(max(b[1], 0.0), h), min(max(b[3], 0.0), h)))
    box = [round(x0, 1) + 0.0, round(y0, 1) + 0.0, round(x1, 1) + 0.0, round(y1, 1) + 0.0]
    if x1 - x0 < c.min_box_px or y1 - y0 < c.min_box_px:
        return out | {"error": f"box {box} is smaller than min_box_px {c.min_box_px:g}"}
    pt = None
    try:
        if reply.get("point") is not None:
            u, v = (float(x) / scale for x in reply["point"])
            pt = [round(u, 1) + 0.0, round(v, 1) + 0.0] if x0 <= u <= x1 and y0 <= v <= y1 else None
    except (TypeError, ValueError):
        pt = None
    return out | {"visible": True, "box": box, "point": pt, "score": float(c.scores[lab])}


class ClaudeBoxLocator:
    """Claude's box for a phrase on one RGB frame through an LLM backend with ``ask_image`` (``agent/llm/backends.py``;
    the same backend the hypothesis ranker uses). :meth:`locate` never raises.

    Example: see the module docstring.
    """

    def __init__(self, backend: Any, cfg: VlmLocateCfg | None = None) -> None:
        self.backend, self.cfg = backend, cfg or VlmLocateCfg()
        self.last_reply: Any = None

    @classmethod
    def from_settings(cls, cfg: VlmLocateCfg | None = None) -> ClaudeBoxLocator:
        """With the active backend of ``configs/llm.yaml`` (credentials from the git-ignored secrets file).

        Example::

            loc = ClaudeBoxLocator.from_settings()
        """
        from agentic_humanoids.agent.llm.backends import make_backend

        return cls(make_backend(), cfg)

    def locate(self, rgb: np.ndarray, phrase: str) -> dict[str, Any]:
        """One Claude call: :func:`parse_box_reply` fields + ``latency_s``, ``model``, ``image_wh`` (the sent size).

        Example: see the module docstring.
        """
        rgb = np.asarray(rgb, np.uint8)
        h, w = rgb.shape[:2]
        png, s = grid_image(rgb, self.cfg.image_max_side_px, self.cfg.grid_px)
        sw, sh = max(1, round(w * s)), max(1, round(h * s))
        t0 = time.time()
        try:
            self.last_reply = self.backend.ask_image(png, prompt(phrase, sw, sh, self.cfg.grid_px), system=SYSTEM, schema=VLM_BOX_SCHEMA)
        except Exception as e:  # noqa: BLE001 - reported as a NotFound reason by the caller
            return parse_box_reply({}, 1.0, (w, h), self.cfg) | {"error": f"Claude call failed: {type(e).__name__}: {e}"[:300],
                                                                  "latency_s": round(time.time() - t0, 2), "model": None}  # fmt: skip
        r = parse_box_reply(self.last_reply, s, (w, h), self.cfg)
        meta = self.last_reply if isinstance(self.last_reply, dict) else {}
        return r | {"latency_s": round(time.time() - t0, 2), "model": meta.get("model"), "image_wh": [sw, sh]}
