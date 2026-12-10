"""``GrounderBackend``: any ``Grounder`` (their Protocol -- e.g. a teammate's DINO / SAM / HSV skill, or ours) as the
mask source of our sensing pipeline. Pure numpy apart from the grounder itself.

Adapted from humanoid_skill_execution@c14f5de (``perception/api/interfaces.py: Grounder``). The
backend is a ``SensingBackend`` whose learned masks come from ``grounder.ground(rgb, text)`` (text per class:
``learned.prompts[class][0]`` or the class name, ``interop.yaml: query_text``); depth = ``sensor`` or ``mono``; 3D =
our ``estimate_from_mask`` (buttons) or the 071 tabletop rules (``localize_tabletop(frame, cfg, backend=instance)``).
Masks of ``tabletop.graspable_classes`` are eroded by ``grounder.tabletop_shrink_px`` (anti-aliased edge pixels carry the
depth of the surface behind; the 071 rules use every mask pixel); other masks stay full (``estimate_from_mask`` erodes for
its plane fit only: the centroid of an eroded off-axis face is biased). When the grounder finds no table (e.g. HSV: the beige table is unsaturated), the table mask can come from the RANSAC
support plane (``grounder.table_fallback: ransac``). **Not registered** in the backend registry: ``available_backends()``,
the sweeps and every default stay as they were; use it through ``BackendPerceiver(GrounderBackend(...), source)`` or
``localize_tabletop(frame, cfg, backend)``.

Example (HSV grounder on the synthetic button frame):
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> b = make_grounder_backend(load_perception_config(["localize.min_pixels=10"]))
    >>> r = b.observe_detailed(PerceptionFrame.synthetic_example(), "button")
    >>> r.backend, r.scene_graph.ids(), r.objects["button_1"]["position_w"], r.objects["button_1"]["sources"]
    ('grounder', ['button_1'], [0.99, 0.0, 1.0], {'mask': 'hsv:mask', 'depth': 'sensor'})
"""

from __future__ import annotations

import importlib
import time

import numpy as np

from agentic_humanoids.common.errors import AHError, ErrorInfo, perception_failed
from agentic_humanoids.perception.backends.sensing import _DEPTH_WORDS, Candidate, SensingBackend
from agentic_humanoids.perception.color import color_name, dominant_color_name
from agentic_humanoids.perception.config import PerceptionConfig
from agentic_humanoids.perception.interop.config import InteropConfig, load_interop_config
from agentic_humanoids.perception.interop.convert import detection2d_to_mask, uv_api_to_ours
from agentic_humanoids.perception.instances import instance_id, is_multi_instance, nms
from agentic_humanoids.perception.interop.planes import ransac_surface_mask
from agentic_humanoids.perception.localize import erode
from agentic_humanoids.perception.types import PerceptionFrame


def load_grounder(spec: str):
    """Instantiate ``"package.module:Class"`` (no arguments; a ``from_config()`` classmethod is preferred).

    Example:
        >>> load_grounder("agentic_humanoids.perception.interop.grounders:HsvGrounder").name
        'hsv'
    """
    mod, _, cls = spec.partition(":")
    if not cls:
        raise ValueError(f"grounder spec must be 'module:Class', got {spec!r}")
    k = getattr(importlib.import_module(mod), cls)
    return k.from_config() if hasattr(k, "from_config") else k()


class GrounderBackend(SensingBackend):
    """Sensing backend with a ``Grounder`` mask source (module doc).

    Args:
        cfg: perception config (``localize``, ``learned.prompts`` / ``default_classes``, ``objects``, ``tabletop``).
        grounder: any object with ``ground(rgb, query) -> [Detection2D]`` (their or our ``Detection2D``).
        icfg: interop config (``query_text``, ``grounder.*``, ``ransac``); default = ``configs/perception/interop.yaml``.
        depth_source: ``sensor`` | ``mono``; default ``icfg.grounder.depth_source``.
        name: name recorded in results (``grounder``).

    ``last_detections`` keeps ``{class: [Detection2D, ...]}`` of the last frame (all classes queried on it), for a
    locator's ``detection`` / ``confidence``.

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> from agentic_humanoids.perception.interop.grounders import HsvGrounder
        >>> GrounderBackend(load_perception_config(), HsvGrounder()).describe()
        'grounder (hsv mask + simulator depth)'
    """

    def __init__(self, cfg: PerceptionConfig, grounder, icfg: InteropConfig | None = None,
                 depth_source: str | None = None, name: str = "grounder") -> None:
        self.icfg = icfg or load_interop_config()
        super().__init__(cfg, "learned", depth_source or self.icfg.grounder.depth_source, name)
        if not callable(getattr(grounder, "ground", None)):
            raise TypeError(f"{type(grounder).__name__} has no ground(rgb, query) method")
        self.grounder = grounder
        self.last_detections: dict[str, list] = {}
        self._det_key: str | None = None

    def describe(self) -> str:
        """Tier label: grounder name + depth source.

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> class G:
            ...     def ground(self, rgb, q): return []
            >>> GrounderBackend(load_perception_config(), G(), depth_source="mono").describe()
            'grounder (G mask + monocular metric depth)'
        """
        g = getattr(self.grounder, "name", None) or type(self.grounder).__name__
        return f"{self.name} ({g} mask + {_DEPTH_WORDS[self.depth_source]})"

    def query_text(self, cls: str) -> str:
        """Text sent to the grounder for class ``cls`` (``query_text: prompt`` -> first ``learned.prompts`` entry).

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> from agentic_humanoids.perception.interop.grounders import HsvGrounder
            >>> b = GrounderBackend(load_perception_config(), HsvGrounder())
            >>> b.query_text("mug"), b.query_text("lamp")
            ('a red mug', 'lamp')
        """
        if self.icfg.query_text == "prompt":
            p = self.cfg.learned.prompts.get(cls)
            if p:
                return p[0]
        return cls

    def _table_fallback(self, frame: PerceptionFrame, timings: dict[str, float]) -> Candidate | None:
        t0 = time.perf_counter()
        o = frame.obs
        mask, plane = ransac_surface_mask(self._depth(frame, timings), o.K, o.T_world_cam, self.icfg.ransac)
        timings["ransac_table"] = 1000.0 * (time.perf_counter() - t0)
        if plane is None or not mask.any():
            return None
        tc = self.cfg.tabletop
        return Candidate(tc.table_id, tc.table_class, None, mask, 1.0, None, "ransac_plane")

    def _learned_masks(self, frame: PerceptionFrame, query: str | None, errors: list[ErrorInfo],
                       timings: dict[str, float]) -> list[Candidate]:
        rgb = frame.obs.rgb
        if rgb is None:
            raise AHError(perception_failed("grounder masks need an RGB image", stage="perception"))
        gc = self.icfg.grounder
        classes = [query] if query else list(self.cfg.learned.default_classes)
        out: list[Candidate] = []
        key = f"{frame.source}:{frame.frame_id}"
        if key != self._det_key:  # one dict per frame (localize_tabletop queries each class separately)
            self.last_detections, self._det_key = {}, key
        taken: set[str] = set()
        for cls in classes:
            multi = is_multi_instance(self.cfg, cls)
            texts = self.instance_queries(cls) if multi else [self.query_text(cls)]
            text = texts[0]
            t0 = time.perf_counter()
            dets = [d for t in texts for d in self.grounder.ground(rgb, t)]
            timings[f"ground_{cls}"] = 1000.0 * (time.perf_counter() - t0)
            self.last_detections[cls] = dets
            if not dets:
                if cls == self.cfg.tabletop.table_class and gc.table_fallback == "ransac":
                    c = self._table_fallback(frame, timings)
                    if c is not None:
                        out.append(c)
                        continue
                errors.append(perception_failed(f"no {cls} detected (grounder {self.describe()})", stage="perception",
                                                detail={"class": cls, "query_text": text}))
                continue
            if multi:  # P1: every detection (after box NMS) is its own object <class>_<colour>
                lc = self.cfg.learned
                boxes = [self._box_of(d, rgb.shape[:2]) for d in dets]
                chosen = [dets[i] for i in nms(boxes, [float(d.score) for d in dets], lc.nms_iou, lc.max_instances)]
            else:
                chosen = [dets[0]]  # one instance per class, as the learned backend
            for d in chosen:
                mask, kind = detection2d_to_mask(d, rgb.shape[:2], gc.mask_fallback, gc.inner_crop, gc.disc_radius_px)
                if gc.tabletop_shrink_px and cls in self.cfg.tabletop.graspable_classes:
                    core = erode(mask, gc.tabletop_shrink_px)
                    if core.any():
                        mask = core
                box = None if d.box is None else [round(float(v), 1) for v in
                                                  uv_api_to_ours(np.asarray(d.box, float).reshape(2, 2)).reshape(4)]
                g = getattr(self.grounder, "name", None) or type(self.grounder).__name__
                if multi and getattr(self.grounder, "needs_color", False) and getattr(d, "label", None):
                    col = str(d.label)  # an HSV mask's colour is the hue bin it was found with
                else:
                    col = dominant_color_name(rgb[mask], self.cfg.learned.instance_color) if multi else color_name(rgb[mask])
                oid = instance_id(cls, col, taken) if multi else f"{cls}_1"
                out.append(Candidate(oid, cls, col, mask, float(d.score), box, f"{g}:{kind}"))
        return out

    def instance_queries(self, cls: str) -> list[str]:
        """Grounder texts of a multi-instance class: the class text, or for a grounder that needs a colour word (HSV)
        one ``"a <colour> <class>"`` per ``interop.yaml hsv.instance_colors``.

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> from agentic_humanoids.perception.interop.grounders import HsvGrounder
            >>> GrounderBackend(load_perception_config(), HsvGrounder()).instance_queries("cube")[:2]
            ['a red cube', 'a orange cube']
        """
        if getattr(self.grounder, "needs_color", False):
            return [f"a {c} {cls}" for c in self.icfg.hsv.instance_colors]
        return [self.query_text(cls)]

    @staticmethod
    def _box_of(d, shape) -> list[float]:
        """``[x0, y0, x1, y1]`` of a detection (its box, else its mask's extent) for NMS."""
        if d.box is not None:
            return [float(v) for v in np.asarray(d.box, float).reshape(4)]
        m = getattr(d, "mask", None)
        if m is not None and np.asarray(m).any():
            r, c = np.nonzero(np.asarray(m))
            return [float(c.min()), float(r.min()), float(c.max() + 1), float(r.max() + 1)]
        u, v = d.uv
        return [float(u) - 1, float(v) - 1, float(u) + 1, float(v) + 1]


def make_grounder_backend(cfg: PerceptionConfig, grounder=None, icfg: InteropConfig | None = None,
                          **kw) -> GrounderBackend:
    """``GrounderBackend`` with ``grounder`` (an object), else ``icfg.grounder.spec`` (``"module:Class"``), else our
    ``HsvGrounder.from_config(cfg)``.

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> make_grounder_backend(load_perception_config()).describe()
        'grounder (hsv mask + simulator depth)'
    """
    icfg = icfg or load_interop_config()
    if grounder is None:
        if icfg.grounder.spec:
            grounder = load_grounder(icfg.grounder.spec)
        else:
            from agentic_humanoids.perception.interop.grounders import HsvGrounder

            grounder = HsvGrounder.from_config(cfg, icfg)
    return GrounderBackend(cfg, grounder, icfg, **kw)
