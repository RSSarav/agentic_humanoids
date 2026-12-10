"""Sensing backends = (mask source) x (depth source), the R5 2x2 factorial (issues 069/070/154).

========== ============ ============ ==================================================================
backend    mask         depth        what it isolates
========== ============ ============ ==================================================================
oracle     oracle       sensor       segmentation ids + exact sim depth ("oracle segmentation" tier)
hybrid     learned      sensor       learned 2D detection/segmentation error only (default hybrid cell)
learned    learned      mono         fully learned: detector (+SAM 2.1) on RGB + monocular metric depth
(hybrid)   oracle       mono         set ``hybrid.mask_source=oracle, hybrid.depth_source=mono``: depth error only
========== ============ ============ ==================================================================

Oracle masks come from the renderer's segmentation via ``PerceptionFrame.labels``; class/colour of an oracle object
come from scene metadata (``configs/perception.yaml: objects``). Learned masks come from an open-vocabulary detector
(OWLv2 / Grounding DINO, text prompts per class) and SAM 2.1 box prompts; their colour is read from the RGB pixels.

Example:
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> b = SensingBackend(load_perception_config(["localize.min_pixels=10"]), "oracle", "sensor", name="oracle")
    >>> r = b.observe_detailed(PerceptionFrame.synthetic_example())
    >>> r.scene_graph.ids(), r.objects["button_1"]["sources"]
    (['button_1'], {'mask': 'oracle', 'depth': 'sensor'})
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from agentic_humanoids.common.errors import AHError, ErrorInfo, perception_failed
from agentic_humanoids.perception.backends.base import BackendBase, register_backend
from agentic_humanoids.perception.color import color_name, dominant_color_name
from agentic_humanoids.perception.config import PerceptionConfig
from agentic_humanoids.perception.instances import instance_id, is_multi_instance, nms
from agentic_humanoids.perception.localize import TargetEstimate, estimate_from_mask
from agentic_humanoids.perception.types import PerceptionFrame


def box_inner_mask(shape: tuple[int, int], box: list[float], frac: float) -> np.ndarray:
    """Centred sub-rectangle of ``box`` (keeping ``frac`` of width and height) as a boolean mask.

    Example:
        >>> int(box_inner_mask((10, 10), [0, 0, 10, 10], 0.5).sum())
        25
    """
    x0, y0, x1, y1 = box
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, frac * (x1 - x0) / 2, frac * (y1 - y0) / 2
    u = np.arange(shape[1]) + 0.5  # pixel centres, half-open [lo, hi)
    v = np.arange(shape[0]) + 0.5
    return ((v >= cy - hh) & (v < cy + hh))[:, None] & ((u >= cx - hw) & (u < cx + hw))[None, :]


@dataclass
class Candidate:
    """A mask to localize: object id/class/colour, boolean mask, score, detector box, mask provenance.

    Example:
        >>> Candidate("button_1", "button", "red", np.ones((2, 2), bool), 1.0, None, "oracle").mask_kind
        'oracle'
    """

    object_id: str
    class_name: str
    color_name: str | None
    mask: np.ndarray
    score: float
    bbox: list | None
    mask_kind: str


_MASK_WORDS = {"oracle": "renderer segmentation ids"}
_DEPTH_WORDS = {"sensor": "simulator depth", "mono": "monocular metric depth"}


class SensingBackend(BackendBase):
    """Generic mask-source x depth-source backend (see module table).

    Args:
        cfg: perception config (``localize``, ``learned``, ``objects`` metadata).
        mask_source: ``oracle`` (segmentation ids) | ``learned`` (detector + SAM 2.1 on RGB).
        depth_source: ``sensor`` (renderer z-depth) | ``mono`` (Depth-Anything-V2 metric).
        name: registry name recorded in results.

    Objects whose oracle mask is empty (not in view) are skipped without an error; extents are a robot_base AABB
    of the visible face; ``visible_fraction`` uses the metadata face area of the object id (or of its class).

    Example:
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> b = SensingBackend(load_perception_config(["localize.min_pixels=10"]), "oracle", "sensor", "oracle")
        >>> o = b.observe(PerceptionFrame.synthetic_example()).objects[0]
        >>> o.centroid, [round(v, 2) for v in o.extents], o.visible_fraction
        ([1.07, 0.0, 1.0], [0.0, 0.08, 0.08], 1.0)
    """

    def __init__(self, cfg: PerceptionConfig, mask_source: str, depth_source: str, name: str) -> None:
        super().__init__(cfg)
        if mask_source not in ("oracle", "learned") or depth_source not in ("sensor", "mono"):
            raise ValueError(f"bad sources {mask_source}/{depth_source}")
        self.mask_source, self.depth_source, self.name = mask_source, depth_source, name
        self._depth_cache: tuple[str, np.ndarray] | None = None

    def describe(self) -> str:
        """Tier label from the actual mask and depth sources (recorded in every TaskResult).

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> SensingBackend(load_perception_config(), "oracle", "mono", "hybrid").describe()
            'hybrid (renderer segmentation ids mask + monocular metric depth)'
            >>> SensingBackend(load_perception_config(), "learned", "sensor", "hybrid").describe()
            'hybrid (owlv2 + SAM 2.1 mask + simulator depth)'
        """
        lc = self.cfg.learned
        learned = f"{lc.detector} + SAM 2.1" if lc.use_sam else f"{lc.detector} box crop"
        mask = _MASK_WORDS.get(self.mask_source, learned)
        return f"{self.name} ({mask} mask + {_DEPTH_WORDS[self.depth_source]})"

    # ------------------------------------------------------------------ depth
    def _depth(self, frame: PerceptionFrame, timings: dict[str, float]) -> np.ndarray:
        if self.depth_source == "sensor":
            return frame.obs.depth
        key = f"{frame.source}:{frame.frame_id}"
        if self._depth_cache is None or self._depth_cache[0] != key:
            if frame.obs.rgb is None:
                raise AHError(perception_failed("mono depth needs an RGB image", stage="perception"))
            from agentic_humanoids.perception.models.mono_depth import MonoDepth

            lc = self.cfg.learned
            t0 = time.perf_counter()
            d = MonoDepth(lc.depth_model, lc.device, lc.hf_offline).depth(frame.obs.rgb)
            timings["mono_depth"] = 1000.0 * (time.perf_counter() - t0)
            self._depth_cache = (key, d)
        return self._depth_cache[1]

    # ------------------------------------------------------------------ masks
    def _oracle_masks(self, frame: PerceptionFrame, query: str | None) -> list[Candidate]:
        out = []
        for idx, obj_id in sorted(frame.labels.items()):
            meta = self.cfg.objects.get(obj_id)
            if meta is None or (query and meta.class_name != query):
                continue
            mask = frame.obs.instance_ids == idx
            if not mask.any():  # not in view (or parked away): not part of the graph, not an error
                continue
            out.append(Candidate(obj_id, meta.class_name, meta.color_name, mask, 1.0, None, "oracle"))
        return out

    def _learned_masks(self, frame: PerceptionFrame, query: str | None, errors: list[ErrorInfo],
                       timings: dict[str, float]) -> list[Candidate]:
        lc = self.cfg.learned
        rgb = frame.obs.rgb
        if rgb is None:
            raise AHError(perception_failed("learned masks need an RGB image", stage="perception"))
        from agentic_humanoids.perception.models.detector import OpenVocabDetector

        model_id = lc.owlv2_model if lc.detector == "owlv2" else lc.grounding_dino_model
        det = OpenVocabDetector(lc.detector, model_id, lc.device, lc.hf_offline)
        classes = [query] if query else list(lc.default_classes)
        out = []
        taken: set[str] = set()
        for cls in classes:
            prompts = lc.prompts.get(cls, [f"a {cls}"])
            t0 = time.perf_counter()
            dets = det.detect(rgb, prompts, lc.score_threshold)
            timings[f"detect_{cls}"] = 1000.0 * (time.perf_counter() - t0)
            if not dets:
                errors.append(perception_failed(f"no {cls} detected (threshold {lc.score_threshold})",
                                                stage="perception", detail={"class": cls}))
                continue
            if is_multi_instance(self.cfg, cls):  # P1: every detection is its own object, id <class>_<colour>
                keep = nms([d.box for d in dets], [d.score for d in dets], lc.nms_iou, lc.max_instances)
                chosen = [dets[i] for i in keep]
            else:
                chosen = [dets[0]]  # one instance per class (single-button scenes): id <class>_1
            for d in chosen:
                kind = f"{lc.detector}_box"
                mask = box_inner_mask(rgb.shape[:2], d.box, lc.inner_crop)
                if lc.use_sam:
                    from agentic_humanoids.perception.models.segmenter import BoxSegmenter

                    t0 = time.perf_counter()
                    sam, _ = BoxSegmenter(lc.sam_model, lc.device, lc.hf_offline).segment(rgb, d.box, lc.sam_multimask)
                    timings[f"sam_{cls}"] = timings.get(f"sam_{cls}", 0.0) + 1000.0 * (time.perf_counter() - t0)
                    box_mask = box_inner_mask(sam.shape, d.box, 1.0)
                    sam &= box_mask
                    if sam.sum() >= lc.min_mask_box_frac * max(1, box_mask.sum()):
                        mask, kind = sam, f"{lc.detector}+sam"
                    else:  # SAM returned a fragment of the object -> keep the DC-style inner box crop
                        kind = f"{lc.detector}_box(sam_fragment)"
                multi = is_multi_instance(self.cfg, cls)
                col = dominant_color_name(rgb[mask], self.cfg.learned.instance_color) if multi else color_name(rgb[mask])
                oid = instance_id(cls, col, taken) if multi else f"{cls}_1"
                out.append(Candidate(oid, cls, col, mask, d.score, [round(v, 1) for v in d.box], kind))
        return out

    # ------------------------------------------------------------------ public pieces (071 tabletop, C3p landmarks)
    def candidates(self, frame: PerceptionFrame, query: str | None = None, errors: list[ErrorInfo] | None = None,
                   timings: dict[str, float] | None = None) -> list[Candidate]:
        """Masks of this backend's mask source for one frame (``query`` = class name; None = oracle: every configured
        object in the labels, learned: ``learned.default_classes``). Misses are appended to ``errors``.

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> from agentic_humanoids.perception.types import PerceptionFrame
            >>> b = SensingBackend(load_perception_config(), "oracle", "sensor", "oracle")
            >>> c = b.candidates(PerceptionFrame.synthetic_example())[0]
            >>> c.object_id, c.class_name, int(c.mask.sum()), c.mask_kind
            ('button_1', 'button', 36, 'oracle')
        """
        errors = [] if errors is None else errors
        timings = {} if timings is None else timings
        if self.mask_source == "oracle":
            return self._oracle_masks(frame, query)
        return self._learned_masks(frame, query, errors, timings)

    def depth_image(self, frame: PerceptionFrame, timings: dict[str, float] | None = None) -> np.ndarray:
        """Depth image of this backend's depth source (``sensor``: the frame's z-depth; ``mono``: Depth Anything V2).

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> from agentic_humanoids.perception.types import PerceptionFrame
            >>> b = SensingBackend(load_perception_config(), "oracle", "sensor", "oracle")
            >>> float(b.depth_image(PerceptionFrame.synthetic_example()).max())
            1.0
        """
        return self._depth(frame, {} if timings is None else timings)

    # ------------------------------------------------------------------ main
    def _estimate(self, frame: PerceptionFrame, query: str | None, errors: list[ErrorInfo],
                  timings: dict[str, float]) -> list[TargetEstimate]:
        if self.mask_source == "oracle":
            cands = self._oracle_masks(frame, query)
        else:
            cands = self._learned_masks(frame, query, errors, timings)
        if not cands:
            return []
        depth = self._depth(frame, timings)
        T_bw = frame.robot.robot_base_w().inverse()
        out = []
        for c in cands:
            meta = self.cfg.meta_for(c.object_id, c.class_name)
            try:
                e = estimate_from_mask(c.mask, depth, frame.obs.K, frame.obs.T_world_cam, self.cfg.localize,
                                       c.object_id, c.class_name, T_base_world=T_bw,
                                       face_area_m2=meta.face_area_m2() if meta else None)
            except AHError as exc:
                errors.append(exc.info)
                continue
            e.color_name, e.confidence, e.bbox = c.color_name, c.score, c.bbox
            e.sources = {"mask": c.mask_kind, "depth": self.depth_source}
            out.append(e)
        return out


@register_backend("oracle")
def _oracle(cfg: PerceptionConfig) -> SensingBackend:
    return SensingBackend(cfg, "oracle", "sensor", "oracle")


@register_backend("learned")
def _learned(cfg: PerceptionConfig) -> SensingBackend:
    return SensingBackend(cfg, "learned", "mono", "learned")


@register_backend("hybrid")
def _hybrid(cfg: PerceptionConfig) -> SensingBackend:
    return SensingBackend(cfg, cfg.hybrid.mask_source, cfg.hybrid.depth_source, "hybrid")
