"""Agent-facing perception tools besides ``perceive()`` (P1, plan section 4b): ``locate(phrase)`` and
``inspect(question)``. The agent decides **what** to look for; configuration decides **how**
(``configs/perception.yaml: tools``). Pure numpy apart from the configured grounder / VLM.

* :func:`locate` - the configured grounder (``tools.locate.grounder``: OWLv2 / Grounding DINO box + SAM 2.1 mask, or the
  HSV colour mask) finds the phrase in the frame; the mask's sensor-depth points give the 3D point (the centroid of the
  visible surface, MAD depth outliers dropped); the result carries the detector confidence. The id follows the
  multi-instance rule (:mod:`.instances`: ``<class>_<colour>`` when the phrase names a known class, else
  ``<id_prefix>_<k>``); an estimate within ``merge_radius_m`` of a known object of the same class returns that
  object's id instead of a duplicate.
* :func:`inspect` - a vision-language model (an injected callable ``vlm(png_bytes, question) -> {"answer", "reason",
  "model"}``; the orchestrator wires ``agent.llm.claude_cli.ClaudeCliProvider.ask_image``) answers a yes / no question
  about a crop of the frame around a world point. Never a source of coordinates.

Example (synthetic frame with a red patch; an injected stand-in grounder and VLM, no models):
    >>> import numpy as np
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> from agentic_humanoids.perception.interop.grounders import HsvGrounder
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> cfg = load_perception_config(["localize.min_pixels=10"])
    >>> f = PerceptionFrame.synthetic_example()
    >>> r = locate(f, "a red button", cfg, grounder=HsvGrounder(open_px=0))
    >>> r["status"], r["object_id"], [round(v, 2) for v in r["position_w"]]
    ('ok', 'button_1', [0.99, 0.0, 1.0])
    >>> a = inspect(f, "is the button red?", r["position_w"], cfg, vlm=lambda png, q: {"answer": "yes", "reason": "red cap", "model": "stub"})
    >>> a["answer"], a["crop_px"][2] - a["crop_px"][0] > 0
    ('yes', True)
"""

from __future__ import annotations

import io
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from agentic_humanoids.perception.color import dominant_color_name
from agentic_humanoids.perception.config import PerceptionConfig
from agentic_humanoids.perception.instances import instance_id, is_multi_instance
from agentic_humanoids.perception.types import PerceptionFrame

__all__ = ["locate", "inspect", "make_grounder", "phrase_class", "project_point", "crop_box"]


def make_grounder(cfg: PerceptionConfig) -> Any:
    """The ``locate`` grounder of ``tools.locate.grounder`` (no model is loaded until the first call).

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> make_grounder(load_perception_config()).name, make_grounder(load_perception_config(["tools.locate.grounder=hsv"])).name
        ('owlv2+sam', 'hsv')
    """
    g = cfg.tools.locate.grounder
    if g == "hsv":
        from agentic_humanoids.perception.interop.grounders import HsvGrounder

        return HsvGrounder.from_config(cfg)
    from agentic_humanoids.perception.interop.grounders import OpenVocabGrounder

    lc = cfg.learned
    model_id = lc.owlv2_model if g == "owlv2" else lc.grounding_dino_model
    return OpenVocabGrounder.from_config(cfg, kind=g, model_id=model_id, threshold=cfg.tools.locate.min_confidence)


def phrase_class(phrase: str, cfg: PerceptionConfig) -> str | None:
    """The known class named in a phrase (``objects`` classes and ``learned.prompts`` keys; plural ``s`` allowed).

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> phrase_class("the small red cubes", load_perception_config()), phrase_class("a lamp", load_perception_config())
        ('cube', None)
    """
    known = {m.class_name for m in cfg.objects.values()} | set(cfg.learned.prompts)
    for w in re.findall(r"[a-z]+", phrase.lower()):
        for cand in (w, w[:-1] if w.endswith("s") else None):
            if cand and cand in known:
                return cand
    return None


def locate(frame: PerceptionFrame, phrase: str, cfg: PerceptionConfig, *, grounder: Any = None,
           known: dict[str, dict[str, Any]] | None = None, taken: set[str] | None = None) -> dict[str, Any]:  # fmt: skip
    """Find ``phrase`` in ``frame`` (module doc). ``known`` = ``{object_id: {"class_name", "position_w"}}`` of objects
    already in the scene graph (merge rule); ``taken`` = ids in use. Returns ``{"status": ok | not_found | no_depth |
    low_confidence, "object_id", "class_name", "color_name", "position_w", "confidence", "n_points", "mask_px",
    "merged", "point"}``. Never raises for a miss.

    Example: see the module docstring.
    """
    tc = cfg.tools.locate
    g = grounder if grounder is not None else make_grounder(cfg)
    rgb = frame.obs.rgb
    out: dict[str, Any] = {"phrase": phrase, "grounder": getattr(g, "name", type(g).__name__), "object_id": None,
                           "position_w": None, "confidence": None}  # fmt: skip
    if rgb is None:
        return out | {"status": "no_image"}
    dets = sorted(g.ground(rgb, phrase), key=lambda d: -float(d.score))
    if not dets:
        return out | {"status": "not_found"}
    d = dets[0]
    out["confidence"] = round(float(d.score), 3)
    if float(d.score) < tc.min_confidence:
        return out | {"status": "low_confidence"}
    from agentic_humanoids.perception.interop.convert import detection2d_to_mask
    from agentic_humanoids.perception.localize_tabletop import mask_points_w

    mask, kind = detection2d_to_mask(d, rgb.shape[:2])
    o = frame.obs
    pts = mask_points_w(mask, o.depth, o.K, o.T_world_cam, cfg.localize.mad_k)
    out |= {"mask_px": int(mask.sum()), "n_points": int(len(pts)), "mask_kind": kind}
    if len(pts) < cfg.localize.min_pixels:
        return out | {"status": "no_depth"}
    pos = np.median(pts, axis=0) if len(pts) else None
    cls = phrase_class(phrase, cfg)
    col = dominant_color_name(rgb[mask])
    for oid, k in (known or {}).items():  # the same object already in the scene graph: its id, not a duplicate
        if k.get("class_name") == cls and np.linalg.norm(np.asarray(k["position_w"], float) - pos) <= tc.merge_radius_m:
            return out | {"status": "ok", "object_id": oid, "class_name": cls, "color_name": col, "merged": True,
                          "position_w": [round(float(v), 4) for v in pos], "point": "visible_surface_median"}  # fmt: skip
    used = set(taken or ()) | set(known or ())
    if cls is not None and is_multi_instance(cfg, cls):
        oid = instance_id(cls, col, used)
    elif cls is not None:
        oid = instance_id(cls, None, used)
    else:
        oid = instance_id(tc.id_prefix, None, used)
    return out | {"status": "ok", "object_id": oid, "class_name": cls or "object", "color_name": col, "merged": False,
                  "position_w": [round(float(v), 4) for v in pos], "point": "visible_surface_median"}  # fmt: skip


def project_point(frame: PerceptionFrame, point_w) -> tuple[float, float] | None:
    """Pixel ``(u, v)`` (continuous coordinates) of a world point, or None when it is behind the camera.

    Example:
        >>> f = PerceptionFrame.synthetic_example()
        >>> [round(v, 1) for v in project_point(f, [1.0, 0.0, 1.0])]
        [32.0, 24.0]
    """
    p = frame.obs.T_world_cam.inverse().apply(np.asarray(point_w, float))
    if p[2] <= 1e-6:
        return None
    uv = frame.obs.K @ p
    return float(uv[0] / uv[2]), float(uv[1] / uv[2])


def crop_box(frame: PerceptionFrame, point_w, size_m: float, cfg: PerceptionConfig) -> list[int]:
    """``[x0, y0, x1, y1]`` image crop around a world point: the projected object size plus ``crop_margin_px``, at least
    ``min_crop_px``, clipped to the image; the whole image when ``inspect.crop`` is ``frame`` or the point is behind
    the camera.

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> f = PerceptionFrame.synthetic_example()
        >>> crop_box(f, [1.0, 0.0, 1.0], 0.08, load_perception_config(["tools.inspect.min_crop_px=16", "tools.inspect.crop_margin_px=2"]))
        [24, 16, 40, 32]
    """
    ic = cfg.tools.inspect
    h, w = frame.obs.depth.shape
    uv = project_point(frame, point_w) if ic.crop == "object" else None
    if uv is None:
        return [0, 0, int(w), int(h)]
    depth = float(np.linalg.norm(frame.obs.T_world_cam.inverse().apply(np.asarray(point_w, float))))
    half = max(ic.min_crop_px / 2.0, float(frame.obs.K[0, 0]) * size_m / max(depth, 1e-3) / 2.0 + ic.crop_margin_px)
    x0, y0 = int(max(0, np.floor(uv[0] - half))), int(max(0, np.floor(uv[1] - half)))
    x1, y1 = int(min(w, np.ceil(uv[0] + half))), int(min(h, np.ceil(uv[1] + half)))
    return [x0, y0, x1, y1]


def inspect(frame: PerceptionFrame, question: str, point_w, cfg: PerceptionConfig, *,
            vlm: Callable[[bytes, str], dict[str, Any]], size_m: float = 0.1) -> dict[str, Any]:  # fmt: skip
    """Ask the VLM ``question`` about the crop of ``frame`` around ``point_w`` (``None``: the whole frame). Returns
    ``{"answer": yes | no | unsure, "reason", "model", "crop_px", "png_bytes"}``; no coordinates.

    Example: see the module docstring.
    """
    from PIL import Image

    if frame.obs.rgb is None:
        return {"answer": "unsure", "reason": "no camera image", "model": None, "crop_px": None, "png_bytes": 0}
    box = crop_box(frame, point_w, size_m, cfg) if point_w is not None else [0, 0, frame.obs.rgb.shape[1], frame.obs.rgb.shape[0]]
    crop = np.asarray(frame.obs.rgb, np.uint8)[box[1] : box[3], box[0] : box[2]]
    buf = io.BytesIO()
    Image.fromarray(crop).save(buf, "PNG")
    png = buf.getvalue()
    r = dict(vlm(png, question))
    ans = str(r.get("answer", "unsure")).lower()
    return {"answer": ans if ans in ("yes", "no", "unsure") else "unsure", "reason": str(r.get("reason", ""))[:400],
            "model": r.get("model"), "crop_px": box, "png_bytes": len(png), "_png": png}  # fmt: skip
