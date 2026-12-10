"""Real-robot backends of the skill library's perception entries (``library/perception.yaml``), registered with
``@register(entry_id, backend="real")``. Thin wrappers: the work stays in :mod:`agentic_humanoids.real.ask`
(``Primitives``: detect / segment / deproject / colour_of / locate on one head-camera frame) and
:mod:`agentic_humanoids.real.head_camera` (``grab_rs_rgbd``: PC2's rs_stream_server). Nothing here is rewritten.

``ctx`` of the frame primitives is the frame's :class:`~agentic_humanoids.real.ask.Primitives`; ``ctx`` of
``capture_frame`` is ``{"host", "port"}`` (or a callable returning the rgbd dict).

``locate`` takes two retry knobs Claude may set after a failed call (decision (d)):

* ``method``: ``auto`` (the service's grounder), ``detect_segment`` (open-vocabulary detector + SAM; refused when the
  service only has the colour grounder), ``colour`` (colour components, ``interop.grounders.HsvGrounder``; the phrase
  must name a colour);
* ``depth_source``: ``sensor`` (D435i aligned depth) or ``mono`` (Depth Anything V2, ``configs/perception.yaml``
  ``learned.depth_model``, loaded on first use on the grounder's device).

Example (synthetic frame, colour grounder; no model):
    >>> from agentic_humanoids.real.ask import Primitives, grounder_for, synthetic_rgbd
    >>> p = Primitives(synthetic_rgbd(), grounder_for("hsv"), {"max_n": 3})
    >>> r = locate(p, "red box", method="colour"); r["n"], r["method"], r["detections"][0]["distance_m"]
    (1, 'colour', 0.7)
    >>> locate(p, "red box", method="detect_segment")["error"][:40]
    'method detect_segment needs an open-voca'
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.library.registry import register

__all__ = ["capture_frame", "detect", "segment", "deproject", "colour_of", "locate"]


@register("capture_frame", backend="real")
def capture_frame(ctx: Any, camera: str = "head_d435") -> dict[str, Any]:
    """One head-camera frame: ``ctx`` = ``{"host", "port"}`` of rs_stream_server (``real.head_camera.grab_rs_rgbd``) or a
    callable returning the rgbd dict (dry run). Returns the rgbd dict (``rgb``, ``depth_m``, ``K``, ``stamp``, ``source``).

    Example:
        >>> from agentic_humanoids.real.ask import synthetic_rgbd
        >>> capture_frame(lambda: synthetic_rgbd())["rgb"].shape
        (120, 160, 3)
    """
    if callable(ctx):
        return dict(ctx())
    from agentic_humanoids.real.head_camera import grab_rs_rgbd

    host, port = ctx["host"], int(ctx.get("port") or 5005)
    return dict(grab_rs_rgbd(host, port)) | {"source": f"rs_stream {host}:{port}", "camera": camera}


@register("detect", backend="real")
def detect(ctx: Any, phrase: str, max_n: int | None = None) -> dict[str, Any]:
    """``Primitives.detect`` (boxes + scores for ``phrase``).

    Example:
        >>> from agentic_humanoids.real.ask import Primitives, grounder_for, synthetic_rgbd
        >>> detect(Primitives(synthetic_rgbd(), grounder_for("hsv"), {}), "red box")["n"]
        1
    """
    return ctx.detect(phrase, max_n)


@register("segment", backend="real")
def segment(ctx: Any, det_id: str) -> dict[str, Any]:
    """``Primitives.segment`` (mask of one detection).

    Example:
        >>> from agentic_humanoids.real.ask import Primitives, grounder_for, synthetic_rgbd
        >>> p = Primitives(synthetic_rgbd(), grounder_for("hsv"), {}); _ = p.detect("red box"); segment(p, "d1")["area_px"]
        768
    """
    return ctx.segment(det_id)


@register("deproject", backend="real")
def deproject(ctx: Any, mask_id: str) -> dict[str, Any]:
    """``Primitives.deproject`` (3D point of a mask, camera frame).

    Example:
        >>> from agentic_humanoids.real.ask import Primitives, grounder_for, synthetic_rgbd
        >>> p = Primitives(synthetic_rgbd(), grounder_for("hsv"), {}); _ = p.locate("red box"); deproject(p, "m1")["distance_m"]
        0.7
    """
    return ctx.deproject(mask_id)


@register("colour_of", backend="real")
def colour_of(ctx: Any, mask_id: str) -> dict[str, Any]:
    """``Primitives.colour_of`` (colour name of a mask).

    Example:
        >>> from agentic_humanoids.real.ask import Primitives, grounder_for, synthetic_rgbd
        >>> p = Primitives(synthetic_rgbd(), grounder_for("hsv"), {}); _ = p.locate("red box"); colour_of(p, "m1")["colour"]
        'red'
    """
    return ctx.colour_of(mask_id)


def _is_colour_grounder(g: Any) -> bool:
    return not hasattr(g, "_detector")


def _mono_depth(ctx: Any) -> np.ndarray:
    """Depth Anything V2 depth (metres) of the frame, cached on the frame's primitives."""
    if "_mono_depth" not in ctx.__dict__:
        from agentic_humanoids.perception.config import load_perception_config
        from agentic_humanoids.perception.models.mono_depth import MonoDepth

        lc = load_perception_config().learned
        md = MonoDepth(lc.depth_model, device=str(getattr(ctx.g, "device", None) or lc.device), offline=bool(getattr(ctx.g, "offline", lc.hf_offline)))
        ctx.__dict__["_mono_depth"] = np.asarray(md.depth(ctx.rgb), np.float32)
    return ctx.__dict__["_mono_depth"]


@register("locate", backend="real")
def locate(ctx: Any, phrase: str, max_n: int | None = None, method: str = "auto", depth_source: str = "sensor") -> dict[str, Any]:
    """``Primitives.locate`` with the retry knobs ``method`` and ``depth_source`` (module docstring). The service's
    grounder and the sensor depth are restored afterwards; masks made here keep their ids for later calls.

    Example: see the module docstring.
    """
    from agentic_humanoids.real.ask import grounder_for

    g0, rgbd0 = ctx.g, ctx.rgbd
    if method == "detect_segment" and _is_colour_grounder(g0):
        return {"error": "method detect_segment needs an open-vocabulary detector; this service has only the colour grounder "
                         f"({getattr(g0, 'name', type(g0).__name__)}): use method auto or colour"}  # fmt: skip
    try:
        if method == "colour" and not _is_colour_grounder(g0):
            ctx.g = grounder_for("hsv")
        if depth_source == "mono":
            try:
                ctx.rgbd = dict(rgbd0) | {"depth_m": _mono_depth(ctx)}
            except Exception as e:  # noqa: BLE001 - a missing model is a tool error, not a crash
                return {"error": f"depth_source mono unavailable: {type(e).__name__}: {e}"[:300]}
        out = ctx.locate(phrase, max_n)
    finally:
        ctx.g, ctx.rgbd = g0, rgbd0
    return out | {"method": method if method != "auto" else f"auto ({getattr(g0, 'name', type(g0).__name__)})", "depth_source": depth_source}
